# Real-Time Face Emotion Detection Application 🎭

A deep-learning-powered real-time facial emotion recognition application. This project detects human faces from a live webcam feed or image frames using OpenCV and classifies emotions into seven distinct categories (**Angry**, **Disgust**, **Fear**, **Happy**, **Neutral**, **Sad**, **Surprise**) using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

---

## 🌟 Key Features

- **Live Webcam Emotion Detection**: Stream real-time video feeds directly from your browser using `streamlit-webrtc` and OpenCV.
- **FastAPI Backend Server**: RESTful backend endpoints (`server.py`) for streaming frame processing, emotion locking, and multi-frame window aggregation.
- **Deep Learning Model**: Pre-trained CNN model (`model_weights_78.h5`) achieving high accuracy on facial emotion classification.
- **Interactive UI**: Interactive dashboard built with Streamlit for seamless user navigation.
- **Face Cascade Detection**: Utilizes OpenCV Haar Cascade Classifiers for fast face detection.

---

## 🛠️ Tech Stack

- **Language**: Python 3.9+
- **Frontend / Web App Framework**: Streamlit, `streamlit-webrtc`
- **Backend API**: FastAPI, Uvicorn
- **Computer Vision**: OpenCV (`opencv-python-headless`)
- **Machine Learning / Deep Learning**: TensorFlow, Keras, NumPy

---

## 📂 Project Structure

```text
Real-Time-Face-Emotion-Detection-Application/
├── FER/                                 # Emotion recognition model files & scripts
├── Dataset/                             # Dataset references / images
├── Images Used/                         # Application screenshots and demo assets
├── haarcascade_frontalface_default.xml # OpenCV Haar Cascade file for face detection
├── model_weights_78.h5                  # Trained CNN model weights
├── streamlit_app.py                     # Streamlit frontend application
├── server.py                            # FastAPI backend server
├── requirements.txt                     # Project dependencies
├── Procfile                             # Deployment process configuration
└── setup.sh                             # Deployment setup script
```

---

## 🚀 Getting Started

### 1. Prerequisites

Make sure you have Python 3.8+ installed on your machine.

### 2. Clone the Repository

```bash
git clone https://github.com/sreeshanthkprakash-stack/Real-time-facial-emotion-detection.git
cd Real-time-facial-emotion-detection
```

### 3. Create & Activate Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 💻 Running the Application

### Running the Streamlit Web Application

To launch the real-time webcam emotion detection user interface:

```bash
streamlit run streamlit_app.py
```

Open your browser and navigate to `http://localhost:8501`. Allow camera permissions to begin live detection!

### Running the FastAPI Backend Server

If you wish to run the API backend server:

```bash
uvicorn server:app --reload --port 8000
```

Access the interactive API documentation at `http://localhost:8000/docs`.

---

## 📊 Emotion Categories

| Category | Icon | Description |
| :--- | :---: | :--- |
| **Angry** | 😠 | Detects expressions of anger or frustration |
| **Disgust** | 🤮 | Detects facial aversion or revulsion |
| **Fear** | 😨 | Detects expressions of fear or anxiety |
| **Happy** | 😀 | Detects smiling and joyful expressions |
| **Neutral** | 😐 | Baseline calm / resting facial expression |
| **Sad** | 😔 | Detects frowns or sad expressions |
| **Surprise** | 😮 | Detects raised eyebrows and surprised expressions |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/sreeshanthkprakash-stack/Real-time-facial-emotion-detection/issues).

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
