# AI Sign Language to Text Converter 🤟

An AI-powered Sign Language Recognition system that detects hand gestures through a webcam and converts them into readable text using Machine Learning and Computer Vision.

## 📌 Project Overview

The **AI Sign Language to Text Converter** aims to make communication easier between people who use sign language and those who do not understand it.

The system uses hand landmark detection and a trained deep learning model to recognize sign language gestures and convert them into corresponding text.

## ✨ Features

- Real-time hand gesture recognition using a webcam.
- Hand landmark detection using MediaPipe.
- Sign language classification using a trained Machine Learning model.
- Conversion of recognized gestures into text.
- Supports alphabet and numerical sign labels.
- Uses a pre-trained model for gesture prediction.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and webcam access |
| MediaPipe | Hand landmark detection |
| TensorFlow / Keras | Deep Learning model |
| NumPy | Numerical operations |
| Pandas | Dataset processing |
| Scikit-learn | Label encoding and ML utilities |

## 📂 Project Structure

```text
AI-Sign-Language-to-Text-Converter/
│
├── dataset/
│   └── isl_keypoints.csv
│
├── dataset_images/
│   └── Indian/
│
├── collect_keypoints.py
├── train_model.py
├── real_time_prediction.py
├── main.py
├── m.py
├── test_camera.py
├── test_mediapipe.py
│
├── sign_language_model.h5
├── label_encoder.pkl
├── requirements.txt
├── .gitignore
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/khushisaxena29/AI-Sign-Language-to-Text-Converter.git
```

### 2. Open the Project Folder

```bash
cd AI-Sign-Language-to-Text-Converter
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Start the application using:

```bash
python main.py
```

If you want to run the real-time prediction module separately:

```bash
python real_time_prediction.py
```

Make sure your webcam is connected and accessible.

## 🔄 How It Works

1. **Webcam Input:** Captures live video through the camera.
2. **Hand Detection:** MediaPipe detects hand landmarks.
3. **Feature Extraction:** Hand landmark coordinates are extracted.
4. **Model Prediction:** The trained deep learning model classifies the gesture.
5. **Text Conversion:** The recognized sign is displayed as text.

## 🧠 Model and Dataset

- The project uses a hand landmark dataset stored in `dataset/`.
- The trained model is saved as `sign_language_model.h5`.
- The label encoder is stored in `label_encoder.pkl`.
- The image dataset is maintained in `dataset_images/`.

## 🚀 Future Improvements

- Support for complete sign language sentences.
- Improved recognition under different lighting conditions.
- Better prediction accuracy and reduced detection latency.
- Development of a user-friendly web application.
- Support for multiple sign languages.

## 👩‍💻 Author

**Khushi Saxena**

B.Tech – Computer Science and Engineering (AI & ML)

- GitHub: [@khushisaxena29](https://github.com/khushisaxena29)
- Project Repository: [AI Sign Language to Text Converter](https://github.com/khushisaxena29/AI-Sign-Language-to-Text-Converter)

---

⭐ If you find this project useful, consider giving it a star!
