import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 224

def preprocess_face(face):
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
    face = preprocess_input(face)
    face = np.reshape(face, (1, IMG_SIZE, IMG_SIZE, 3))
    return face

def draw_label(frame, text, x, y):
    cv2.putText(frame, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0,255,0), 2)