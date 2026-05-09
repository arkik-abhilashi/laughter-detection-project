# Laughter Detection and Prediction for Emotional State Analysis

A real-time facial emotion recognition and laughter analysis system using a CNN-based FER emotion model combined with MediaPipe facial landmark analysis.

The project detects:

- Normal laughter
- Nervous laughter
- No laughter state

using facial emotions, smile intensity, eye movement, brow movement, and temporal behavior analysis.

---

# Project Structure

```text
project/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── models/
│   └── emotion_model1.h5
│
├── results/
│   └── research_graphs/
│
├── src/
│   ├── main_mediapipe.py
│   ├── generate_results.py
│   ├── train.py
│   ├── test.py
│   ├── landmark_features.py
│   ├── emotion_logic.py
│   └── utils.py
│
└── README.md
```

---

# Main Files

## `src/main_mediapipe.py`

Final real-time laughter and nervous laughter detection system using:

- FER-trained CNN emotion model
- MediaPipe Face Mesh landmarks
- Rule-based laughter classification
- Temporal smoothing

---

## `src/generate_results.py`

Generates:

- Confusion matrix
- Classification metrics
- Dataset distribution graphs
- Confidence distribution graphs
- MediaPipe threshold visualizations
- Evaluation reports

Generated outputs are saved inside:

```text
results/research_graphs
```

---

## `models/emotion_model1.h5`

Trained CNN facial emotion recognition model.

---

## `dataset/train` and `dataset/test`

FER-2013 dataset folders used for training and evaluation.

---

# Features

- Real-time webcam emotion detection
- CNN-based facial emotion recognition
- MediaPipe facial landmark extraction
- Nervous laughter detection
- Smile intensity analysis
- Eye squint analysis
- Brow movement analysis
- Temporal history smoothing
- Live OpenCV visualization
- Automatic graph and result generation

---

# Dataset Information

This project uses the FER-2013 facial emotion recognition dataset for training the CNN-based emotion classification model.

## Dataset Source

Dataset Link: https://www.kaggle.com/datasets/msambare/fer2013

---

## Dataset Details

- Dataset Name: FER-2013
- Image Size: 48×48 grayscale facial images
- Number of Classes: 7 emotion categories

### Emotion Labels

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

---

## Dataset Structure

```text
dataset/
├── train/
└── test/
```

---

# Feature Extraction and Emotion Analysis

The CNN model predicts facial emotion classes using FER-2013 images.

The system primarily uses the following emotion outputs during laughter analysis:

- Happy
- Neutral

The final system improves laughter detection accuracy using MediaPipe facial landmark analysis.

---

# MediaPipe Landmark Features Used

The project extracts facial landmark measurements using MediaPipe Face Mesh.

## Features Extracted

### Smile Ratio

Measures mouth width relative to face width.

Used to detect:

- Smile intensity
- Strong laughter expressions

---

### Eye Ratio

Measures eye openness and squint intensity.

Used for:

- Nervous laughter analysis
- Eye squint detection

---

### Brow Raise Ratio

Measures eyebrow elevation relative to facial structure.

Used for:

- Nervous laughter prediction
- Emotional tension analysis

---

# Laughter Detection Logic

The final prediction system combines:

- CNN emotion predictions
- Emotion confidence scores
- Smile ratio thresholds
- Eye squint measurements
- Brow raise measurements
- Temporal history smoothing

The system then classifies facial behavior into:

- Laugh
- Laugh (Nervous)
- No Laugh

---

# CNN Model Architecture

The emotion recognition model is trained using TensorFlow/Keras.

## Architecture Includes

- Convolutional Neural Networks (CNN)
- Batch Normalization
- Max Pooling Layers
- Dropout Regularization
- Softmax Output Layer

---

# Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- MediaPipe
- NumPy
- Matplotlib
- Scikit-learn

---

# Environment Setup

Activate the conda environment:

```bat
conda activate vision_env
```

Install required libraries if needed:

```bat
pip install tensorflow opencv-python mediapipe matplotlib scikit-learn numpy
```

---

# Run Real-Time Detection

Navigate to the source folder:

```bat
cd src
```

Run the detection system:

```bat
python main_mediapipe.py
```

Press `Q` to exit the webcam window.

---

# Generate Research Results

Navigate to the source folder:

```bat
cd src
```

Run:

```bat
python generate_results.py
```

Generated graphs and reports will be saved in:

```text
results/research_graphs
```

---

# Model Evaluation Outputs

The system generates:

- Raw confusion matrix
- Normalized confusion matrix
- Classification report
- Accuracy and loss summary
- Confidence distribution graph
- Dataset distribution graphs
- MediaPipe threshold analysis graphs

---

# Research Objective

The objective of this project is to analyze facial emotions and detect laughter patterns in real time using deep learning and facial landmark analysis.

The system focuses on distinguishing between:

- Genuine laughter
- Nervous laughter
- Neutral/non-laughter states

for emotional state analysis and behavioral understanding.

---

# Future Improvements

- Audio-based laughter analysis
- Multimodal emotion detection
- Improved nervous laughter classification
- Custom laughter dataset training
- Higher real-time accuracy
- Web application deployment
- Mobile deployment support

---

# Authors

Project developed for academic and research purposes in the field of:

- Machine Learning
- Computer Vision
- Emotion Recognition
- Human Behavior Analysis
