# 🤖 AI Visual Narrator (Image & Video Captioning)

An advanced Deep Learning-based application that generates captions for both **images and videos** using Computer Vision and Natural Language Processing techniques.

This project combines:
- CNN + LSTM (custom trained on Flickr8k)
- Beam Search decoding
- GPT-based text refinement
- Vision Transformer (ViT-GPT2)
- Frame-based video understanding

---

## 🚀 Features

### 🖼 Image Captioning
- Deep Learning model trained on Flickr8k dataset
- Beam Search for better caption generation
- GPT-based refinement for natural language output
- Vision Transformer for enhanced captions

---

### 🎥 Video Captioning
- Extracts multiple frames from video
- Generates captions per frame
- Removes duplicate & noisy captions
- Produces **long paragraph description of entire video**
- Filters blurry frames for better accuracy

---

### 🧠 AI Enhancements
- Beam Search decoding
- Caption cleaning & deduplication
- GPT-based paragraph generation
- Vision-based scene understanding

---

### 🔊 Voice Narration
- Converts captions into speech using gTTS
- Works for both image and video outputs

---

### 🎨 UI Features
- Built with Streamlit
- Image & Video input toggle
- Smooth progress indicators
- Clean structured output (Raw / GPT / Vision)

---

## ⚠️ Limitations

- Model is trained only on **Flickr8k dataset**
  - Works best on similar images
  - May fail on complex or unseen scenes

- Vision Transformer (ViT-GPT2):
  - Can generate incorrect captions occasionally
  - Not optimized for video understanding

- Video captioning:
  - Based on frame sampling (not full temporal modeling)

---

## 🧰 Tech Stack

- Python
- TensorFlow / Keras
- PyTorch
- HuggingFace Transformers
- OpenCV
- Streamlit
- gTTS

---

## 📂 Project Structure
📂 Image Caption Project
│
├── 📂 .venv # Virtual environment
├── 📄 DL Image Caption.ipynb # Training notebook
├── 📂 Flickr8k # Dataset
├── 📂 models # Trained models
├── 📄 main.py # Streamlit app
├── 📄 requirements.txt # Dependencies
└── 📄 README.md # Documentation




## ⚙️ InstallationImage Pipeline
python3.9 -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux

pip install -r requirements.txt

streamlit run main.py




## 🧪 How It Works

Image Pipeline

Image → Feature Extractor → LSTM → Beam Search → Caption
                                 ↓
                           GPT Refinement
                                 ↓
                      Vision Transformer Caption
                                 ↓
                            Voice Output




Video Pipeline

Video → Frame Extraction → Caption per Frame
                          ↓
               Deduplication & Cleaning
                          ↓
           Paragraph Generation (Full Video)
                          ↓
            GPT Refinement + Vision Caption
                          ↓
                        Voice Output

