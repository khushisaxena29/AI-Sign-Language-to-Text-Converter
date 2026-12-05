# AI Sign Language to Text Converter

An AI-powered computer vision application that recognizes hand gestures and translates them into text using hand landmark detection and a trained machine learning model.

<p align="center">
  <b>Bridging communication through Artificial Intelligence and Computer Vision</b>
</p>

---

## Overview

The **AI Sign Language to Text Converter** is designed to make communication more accessible by converting sign language gestures into readable text.

The application uses a webcam to capture hand gestures, extracts hand landmarks using MediaPipe, and processes these features through a trained deep learning model to predict the corresponding sign.

This project demonstrates the practical application of Computer Vision, Machine Learning, and Deep Learning in an accessibility-focused solution.

## Key Features

- **Real-Time Gesture Recognition:** Captures hand gestures through a webcam.
- **Hand Landmark Detection:** Uses MediaPipe to identify and extract hand landmarks.
- **Gesture Classification:** Uses a trained deep learning model to classify hand gestures.
- **Text Conversion:** Converts predicted gestures into corresponding text labels.
- **Dataset Processing:** Supports landmark-based dataset preparation and model training.
- **Modular Implementation:** Separate scripts for data collection, training, prediction, and testing.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Hand Tracking | MediaPipe |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Machine Learning Utilities | Scikit-learn |
| Model Storage | HDF5 (`.h5`), Pickle |
| Development Tools | VS Code, Jupyter Notebook, Git, GitHub |

## System Workflow

```text
       Webcam Input
             |
             v
     Video Frame Capture
             |
             v
   Hand Detection (MediaPipe)
             |
             v
    Landmark Extraction
             |
             v
   Feature Preprocessing
             |
             v
   Trained ML/DL Model
             |
             v
    Gesture Prediction
             |
             v
       Text Output
```

## Project Structure

```text
AI-Sign-Language-to-Text-Converter/
│
├── dataset/
│   └── isl_keypoints.csv
│
├── dataset_images/
│
├── collect_keypoints.py
├── train_model.py
├── real_time_prediction.py
├── main.py
├── m.py
│
├── test_camera.py
├── test_mediapipe.py
│
├── sign_language_model.h5
├── label_encoder.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `collect_keypoints.py` | Collects hand landmark data for dataset preparation. |
| `train_model.py` | Trains the gesture classification model. |
| `real_time_prediction.py` | Performs real-time gesture prediction. |
| `main.py` | Main application entry point. |
| `test_camera.py` | Tests webcam access. |
| `test_mediapipe.py` | Tests MediaPipe hand detection. |
| `sign_language_model.h5` | Saved trained model. |
| `label_encoder.pkl` | Saved label encoder. |
| `isl_keypoints.csv` | Landmark dataset. |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/khushisaxena29/AI-Sign-Language-to-Text-Converter.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Sign-Language-to-Text-Converter
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** MediaPipe and TensorFlow compatibility depends on your Python version and operating system. Use compatible package versions if installation errors occur.

## Running the Application

Run the main application:

```bash
python main.py
```

Alternatively, run the real-time prediction module:

```bash
python real_time_prediction.py
```

Ensure that your webcam is connected and accessible.

The exact execution script may depend on the application's configured entry point.

## Model Development Pipeline

The project follows a machine learning workflow:

1. **Data Collection:** Gather hand gesture images and landmark information.
2. **Feature Extraction:** Detect hand landmarks using MediaPipe.
3. **Data Preparation:** Process and organize extracted landmark features.
4. **Model Training:** Train a classification model using the prepared dataset.
5. **Model Saving:** Save the trained model and label encoder.
6. **Real-Time Inference:** Predict gestures from live webcam input.
7. **Text Generation:** Display the corresponding predicted label.

## Applications

- Assistive communication systems.
- Sign language learning and education.
- Human-computer interaction.
- Accessibility-focused applications.
- AI-powered gesture recognition systems.

## Future Enhancements

- Support for continuous sign language sentence recognition.
- Improved recognition under different lighting and background conditions.
- Better prediction stability and reduced inference latency.
- Support for additional gestures and sign language variations.
- Text-to-speech functionality.
- Web-based application with an interactive user interface.
- Mobile application integration.

## Limitations

- Prediction performance may depend on lighting, camera quality, and hand visibility.
- The current implementation focuses on gesture classification rather than complete continuous sentence translation.
- Recognition is limited to the gestures represented in the training dataset.

## Author

**Khushi Saxena**

B.Tech | Computer Science and Engineering (AI & ML)

- GitHub: [@khushisaxena29](https://github.com/khushisaxena29)
- Project Repository: [AI Sign Language to Text Converter](https://github.com/khushisaxena29/AI-Sign-Language-to-Text-Converter)

---

## Acknowledgements

This project was developed as a practical implementation of concepts in Artificial Intelligence, Machine Learning, Deep Learning, and Computer Vision.

---

**If you find this project interesting, consider giving the repository a star!** ⭐
