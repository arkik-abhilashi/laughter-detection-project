import cv2
import numpy as np
from tensorflow.keras.models import load_model
from utils import preprocess_face, draw_label
from emotion_logic import classify_laugh

model = load_model("../models/emotion_model.h5")

class_labels = [
    "angry", "disgust", "fear",
    "happy", "sad", "surprise", "neutral"
]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        processed = preprocess_face(face)

        prediction = model.predict(processed, verbose=0)
        emotion_index = np.argmax(prediction)
        emotion_label = class_labels[emotion_index]

        laugh_label = classify_laugh(emotion_label)

        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
        draw_label(frame, f"{laugh_label} ({emotion_label})", x, y)

    cv2.imshow("Nervous Laugh Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()