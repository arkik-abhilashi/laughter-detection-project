# Laughter Detection and Prediction for Emotional State Analysis

Final working system: real-time facial emotion recognition using the FER-trained CNN model with MediaPipe landmark rules for laughter and nervous laughter detection.

## Active Files

- `src/main_mediapipe.py` - final real-time detection program
- `src/generate_results.py` - final graph/result generation script
- `models/emotion_model1.h5` - trained FER emotion model
- `dataset/train` and `dataset/test` - FER emotion dataset folders

## Run Real-Time Detection

```bat
conda activate vision_env
cd "C:\Users\arkik\OneDrive\Desktop\Laughter Detection Project\src"
python main_mediapipe.py
```

Press `Q` to exit the webcam window.

## Generate Research Results

```bat
conda activate vision_env
cd "C:\Users\arkik\OneDrive\Desktop\Laughter Detection Project\src"
python generate_results.py
```

Generated graphs and reports are saved in:

```text
results\research_graphs
```
