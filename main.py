# ------------------ IMPORTS ------------------
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import pickle
from PIL import Image
import os
import cv2
import time
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

os.environ["TF_USE_LEGACY_KERAS"] = "1"

# 🔥 SAFE TRANSFORMERS IMPORT
try:
    from transformers import (
        pipeline,
        VisionEncoderDecoderModel,
        ViTImageProcessor,
        AutoTokenizer
    )
    TRANSFORMERS_AVAILABLE = True

except Exception as e:
    print("Transformers import error:", e)
    TRANSFORMERS_AVAILABLE = False

import torch

# 🔊 Voice
from gtts import gTTS
import tempfile

max_length = 17

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="AI Visual Narrator ⭐️",
    page_icon="⭐️",
    layout="wide"
)

# ------------------ SAFE STYLE ------------------
st.markdown("""
<style>

.title {
    text-align: center;
    font-size: 46px;
    font-weight: 800;
    color: #38bdf8;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 30px;
}

.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.1);
}

.output {
    background: rgba(255,255,255,0.04);
    padding: 15px;
    border-radius: 12px;
    margin-top: 12px;
    border-left: 4px solid #38bdf8;
}

.stButton>button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 12px;
    padding: 12px 25px;
}

</style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODELS ------------------
@st.cache_resource
def load_all():

    model = load_model("models/model.keras")

    feature_extractor = load_model(
        "models/feature_extractor.keras"
    )

    with open("models/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    return model, feature_extractor, tokenizer


model, feature_extractor, tokenizer = load_all()

# ------------------ GPT ------------------
@st.cache_resource
def load_gpt():

    if not TRANSFORMERS_AVAILABLE:
        return None

    try:
        return pipeline(
            "text-generation",
            model="gpt2",
            framework="pt",
            device=-1
        )

    except Exception as e:
        print("GPT loading error:", e)
        return None


gpt_generator = load_gpt()

# ------------------ VISION MODEL ------------------
@st.cache_resource
def load_vit_gpt():

    if not TRANSFORMERS_AVAILABLE:
        return None, None, None, None

    try:

        model = VisionEncoderDecoderModel.from_pretrained(
            "nlpconnect/vit-gpt2-image-captioning"
        )

        processor = ViTImageProcessor.from_pretrained(
            "nlpconnect/vit-gpt2-image-captioning"
        )

        tokenizer = AutoTokenizer.from_pretrained(
            "nlpconnect/vit-gpt2-image-captioning"
        )

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model.to(device)

        return model, processor, tokenizer, device

    except Exception as e:
        print("ViT-GPT loading error:", e)
        return None, None, None, None


vit_model, vit_processor, vit_tokenizer, vit_device = load_vit_gpt()

# ------------------ CAPTIONING ------------------
def generate_caption_beam_search(
    img_array,
    beam_width=3
):

    img = preprocess_input(img_array)

    img = np.expand_dims(img, axis=0)

    features = feature_extractor.predict(
        img,
        verbose=0
    )

    features = features.reshape(
        (
            features.shape[0],
            -1,
            features.shape[-1]
        )
    )

    sequences = [["startseq", 0.0]]

    for _ in range(max_length):

        all_candidates = []

        for seq, score in sequences:

            seq_list = tokenizer.texts_to_sequences(
                [seq]
            )[0]

            seq_list = pad_sequences(
                [seq_list],
                maxlen=max_length
            )

            yhat = model.predict(
                [features, seq_list],
                verbose=0
            )[0]

            top_indices = np.argsort(
                yhat
            )[-beam_width:]

            for idx in top_indices:

                word = tokenizer.index_word.get(
                    idx,
                    ""
                )

                candidate = seq + " " + word

                candidate_score = (
                    score -
                    np.log(yhat[idx] + 1e-10)
                )

                all_candidates.append(
                    [candidate, candidate_score]
                )

        sequences = sorted(
            all_candidates,
            key=lambda x: x[1]
        )[:beam_width]

    return sequences[0][0] \
        .replace("startseq", "") \
        .replace("endseq", "") \
        .strip()

def refine_caption(raw):

    if gpt_generator is None:
        return raw

    if len(raw.split()) < 3:
        return raw

    try:

        res = gpt_generator(
            f"Rewrite this caption clearly: {raw}",
            max_new_tokens=20
        )

        return res[0]["generated_text"] \
            .split(":")[-1] \
            .strip()

    except Exception as e:
        print("GPT refine error:", e)
        return raw

def generate_vit_caption(path):

    if vit_model is None:
        return "Vision model unavailable"

    image = Image.open(path).convert("RGB")

    pixel_values = vit_processor(
        images=image,
        return_tensors="pt"
    ).pixel_values.to(vit_device)

    output_ids = vit_model.generate(
        pixel_values,
        max_length=20,
        num_beams=4
    )

    return vit_tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

def generate_voice(text):

    tts = gTTS(
        text=text,
        lang='en'
    )

    temp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp3"
    )

    tts.save(temp.name)

    return temp.name

# ------------------ VIDEO CAPTION ------------------
def caption_video_enhanced(path):

    cap = cv2.VideoCapture(path)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frames = []

    sample_count = 8

    if total_frames > 0:

        indices = np.linspace(
            0,
            total_frames - 1,
            sample_count,
            dtype=int
        )

    else:
        indices = [0]

    for idx in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            idx
        )

        success, frame = cap.read()

        if success:

            frame = cv2.resize(
                frame,
                (224, 224)
            )

            frames.append(frame)

    cap.release()

    # -------- HELPERS --------
    def is_blurry(frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        return cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var() < 50

    def clean_captions(caps):

        seen = set()
        clean = []

        for c in caps:

            c = c.strip()

            if (
                c.lower() not in seen
                and len(c.split()) > 3
            ):

                seen.add(c.lower())

                clean.append(c)

        return clean

    def is_valid_caption(text):

        bad_words = [
            "black and white dog",
            "black and white cat",
            "close up"
        ]

        text = text.lower()

        for w in bad_words:

            if w in text:
                return False

        return True

    # -------- GENERATE --------
    beam_captions = []
    vision_captions = []

    for i, frame in enumerate(frames):

        try:

            # 🔥 YOUR MODEL
            raw = generate_caption_beam_search(frame)

            if raw:
                beam_captions.append(raw)

            # 🔥 VISION MODEL
            if not is_blurry(frame):

                temp_img = f"temp_frame_{i}.jpg"

                cv2.imwrite(
                    temp_img,
                    frame
                )

                vit = generate_vit_caption(
                    temp_img
                )

                os.remove(temp_img)

                if is_valid_caption(vit):
                    vision_captions.append(vit)

        except Exception as e:
            print(
                "Frame processing error:",
                e
            )

            continue

    # -------- CLEAN --------
    beam_captions = clean_captions(
        beam_captions
    )

    vision_captions = clean_captions(
        vision_captions
    )

    # -------- RAW STORY --------
    if beam_captions:

        raw_paragraph = (
            " ".join(
                [
                    f"Scene {i+1}: {cap}."
                    for i, cap in enumerate(
                        beam_captions[:6]
                    )
                ]
            )
        )

    else:

        raw_paragraph = (
            "The video shows different activities and scenes."
        )

    # -------- GPT STORY --------
    try:

        gpt_prompt = f"""
        Convert these scene captions into a smooth,
        detailed paragraph describing the entire video:

        {raw_paragraph}
        """

        gpt_paragraph = refine_caption(
            gpt_prompt
        )

    except Exception as e:

        print(
            "GPT paragraph error:",
            e
        )

        gpt_paragraph = raw_paragraph

    # -------- VISION STORY --------
    if vision_captions:

        vision_paragraph = (
            " ".join(
                [
                      (
                    f"Scene {i+1}: {cap}."
                    if i == 0
                    else f"In another scene, {cap}."
                )
                for i, cap in enumerate(
                    vision_captions[:6]
                )
                ]
            )
        )

    else:

        vision_paragraph = (
            "The video contains multiple visual scenes."
        )

    return (
        raw_paragraph,
        gpt_paragraph,
        vision_paragraph
    )

# ------------------ IMAGE CAPTION ------------------
def caption_image_enhanced(path):

    try:

        # -------- Load image --------
        img = load_img(
            path,
            target_size=(224, 224)
        )

        img_array = img_to_array(img)

        # -------- Your DL model --------
        raw_caption = generate_caption_beam_search(
            img_array
        )

        # -------- GPT refinement --------
        gpt_caption = refine_caption(
            raw_caption
        )

        # -------- Vision Transformer --------
        vit_caption = generate_vit_caption(
            path
        )

        return (
            raw_caption,
            gpt_caption,
            vit_caption
        )

    except Exception as e:

        print(
            "❌ Error in caption_image_enhanced:",
            e
        )

        return (
            "Error generating caption",
            "Error",
            "Error"
        )

# ------------------ MAIN UI ------------------
def main():

    st.markdown(
        '<div class="title">🤖 AI Visual Narrator</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Deep Learning + Transformers Captioning</div>',
        unsafe_allow_html=True
    )

    option = st.radio(
        "",
        ["🖼 Image", "🎥 Video"],
        horizontal=True
    )

    # ---------------- IMAGE ----------------
    if option == "🖼 Image":

        uploaded = st.file_uploader(
            "Upload Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            st.markdown(
                '<div class="card">',
                unsafe_allow_html=True
            )

            path = "temp.jpg"

            with open(path, "wb") as f:
                f.write(
                    uploaded.getbuffer()
                )

            st.image(
                path,
                use_container_width=True
            )

            if st.button(
                "Generate Caption"
            ):

                with st.spinner(
                    "Processing..."
                ):

                    raw, gpt, vit = (
                        caption_image_enhanced(
                            path
                        )
                    )

                # ---------------- RAW ----------------
                st.markdown(f"""
                <div style="
                background:#111827;
                padding:18px;
                border-radius:14px;
                margin-top:15px;
                border-left:6px solid #38bdf8;
                color:white;
                font-size:17px;
                line-height:1.8;
                ">
                <h3 style="color:#38bdf8;">
                🧠 Raw Caption
                </h3>
                <p>{raw}</p>
                </div>
                """, unsafe_allow_html=True)

                # ---------------- GPT ----------------
                st.markdown(f"""
                <div style="
                background:#111827;
                padding:18px;
                border-radius:14px;
                margin-top:15px;
                border-left:6px solid #22c55e;
                color:white;
                font-size:17px;
                line-height:1.8;
                ">
                <h3 style="color:#22c55e;">
                🤖 GPT Enhanced
                </h3>
                <p>{gpt}</p>
                </div>
                """, unsafe_allow_html=True)

                # ---------------- VISION ----------------
                st.markdown(f"""
                <div style="
                background:#111827;
                padding:18px;
                border-radius:14px;
                margin-top:15px;
                border-left:6px solid #f59e0b;
                color:white;
                font-size:17px;
                line-height:1.8;
                ">
                <h3 style="color:#f59e0b;">
                👁 Vision Transformer
                </h3>
                <p>{vit}</p>
                </div>
                """, unsafe_allow_html=True)

                st.audio(
                    generate_voice(vit)
                )

            if os.path.exists(path):
                os.remove(path)

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

    # ---------------- VIDEO ----------------
    else:

        uploaded = st.file_uploader(
            "Upload Video",
            type=["mp4"]
        )

        if uploaded:

            st.markdown(
                '<div class="card">',
                unsafe_allow_html=True
            )

            path = "temp_video.mp4"

            with open(path, "wb") as f:
                f.write(uploaded.read())

            st.video(path)

            if st.button(
                "🎬 Generate Narration"
            ):

                with st.spinner(
                    "🎥 Processing video..."
                ):

                    progress = st.progress(0)

                    for i in range(100):

                        time.sleep(0.005)

                        progress.progress(i + 1)

                    raw, gpt, vit = (
                        caption_video_enhanced(
                            path
                        )
                    )

                st.success(
                    "✅ Narration Generated"
                )

                # ---------------- RAW ----------------
                st.markdown(f"""
                <div style="
                background:#111827;
                padding:18px;
                border-radius:14px;
                margin-top:15px;
                border-left:6px solid #38bdf8;
                color:white;
                font-size:17px;
                line-height:1.8;
                ">
                <h3 style="color:#38bdf8;">
                🧠 Raw Caption
                </h3>
                <p>{raw}</p>
                </div>
                """, unsafe_allow_html=True)

                # ---------------- GPT ----------------
                st.markdown(f"""
                <div style="
                background:#111827;
                padding:18px;
                border-radius:14px;
                margin-top:15px;
                border-left:6px solid #22c55e;
                color:white;
                font-size:17px;
                line-height:1.8;
                ">
                <h3 style="color:#22c55e;">
                🤖 GPT Enhanced
                </h3>
                <p>{gpt}</p>
                </div>
                """, unsafe_allow_html=True)

                # ---------------- VISION ----------------
                st.markdown(f"""
                <div style="
                background:#111827;
                padding:18px;
                border-radius:14px;
                margin-top:15px;
                border-left:6px solid #f59e0b;
                color:white;
                font-size:17px;
                line-height:1.8;
                ">
                <h3 style="color:#f59e0b;">
                👁 Vision Transformer
                </h3>
                <p>{vit}</p>
                </div>
                """, unsafe_allow_html=True)

                audio = generate_voice(vit)

                st.markdown(
                    "### 🔊 Voice Narration"
                )

                st.audio(audio)

            if os.path.exists(path):
                os.remove(path)

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

# 🔥 MAIN
if __name__ == "__main__":
    main()