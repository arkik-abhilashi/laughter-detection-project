import cv2
import numpy as np

IMG_SIZE = 48

def preprocess_face(face):
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face / 255.0
    face = np.reshape(face, (1, IMG_SIZE, IMG_SIZE, 1))
    return face

def draw_label(frame, text, x, y):
    cv2.putText(
        frame,
        text,
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )