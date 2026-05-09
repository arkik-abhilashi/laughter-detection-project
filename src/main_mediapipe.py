import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from collections import deque

# ─────────────────────────────────────────
#  PATHS  –  adjust if needed
# ─────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model1.h5")  
SHOW_CALIBRATION_VALUES = False

# ─────────────────────────────────────────
#  LOAD OLD CNN MODEL  (FER-7 classes)
# ─────────────────────────────────────────
model = load_model(MODEL_PATH)
IMG_SIZE = 48   # CNN was trained at 48x48 grayscale

# FER dataset label order (alphabetical = what Keras uses)
CLASS_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# ─────────────────────────────────────────
#  MEDIAPIPE FACE MESH  (landmark only)
# ─────────────────────────────────────────
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_landmark_features(frame):
    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res  = face_mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark

    def pt(i):
        return np.array([lm[i].x * w, lm[i].y * h])

    mouth_w   = np.linalg.norm(pt(61)  - pt(291))
    face_w    = np.linalg.norm(pt(234) - pt(454))   # cheek-to-cheek
    smile_r   = mouth_w / (face_w + 1e-6) * 10      # ~0-6 range

    leh = np.linalg.norm(pt(159) - pt(145))
    lew = np.linalg.norm(pt(33)  - pt(133))
    reh = np.linalg.norm(pt(386) - pt(374))
    rew = np.linalg.norm(pt(362) - pt(263))
    eye_r = ((leh / (lew + 1e-6)) + (reh / (rew + 1e-6))) / 2.0

    left_brow_eye = np.linalg.norm(pt(105) - pt(159))
    right_brow_eye = np.linalg.norm(pt(334) - pt(386))
    brow_r = ((left_brow_eye + right_brow_eye) / 2.0) / (face_w + 1e-6) * 10

    return smile_r, eye_r, brow_r

# ─────────────────────────────────────────
#  HISTORY SMOOTHING
# ─────────────────────────────────────────
history = deque(maxlen=12)

# Tuned from the pasted calibration run:
#   neutral/rest: mostly 3.0-3.6
#   unsure/mid smile: 3.8-4.2
#   clear laugh: mostly 4.4-5.2
SMILE_LAUGH_MIN = 4.35
SMILE_STRONG_LAUGH_MIN = 4.60
SMILE_NERVOUS_MIN = 3.65
EYE_SQUINT_MAX = 0.23
EYE_HARD_SQUINT_MAX = 0.18
EYE_RAISED_BROW_MIN = 0.32
BROW_RAISE_MIN = 1.80
GENUINE_HAPPY_CONF_MIN = 0.97

def classify(cnn_emotion, cnn_conf, smile_r, eye_r, brow_r):
  
    has_landmarks = smile_r is not None and eye_r is not None and brow_r is not None
    clear_laugh = has_landmarks and smile_r >= SMILE_LAUGH_MIN
    strong_laugh = has_landmarks and smile_r >= SMILE_STRONG_LAUGH_MIN
    brow_raised = has_landmarks and brow_r >= BROW_RAISE_MIN
    cnn_happy_with_smile = has_landmarks and cnn_emotion == "happy" and smile_r >= 4.10
    genuine_happy = cnn_happy_with_smile and cnn_conf >= GENUINE_HAPPY_CONF_MIN

    nervous_landmark = has_landmarks and (SMILE_NERVOUS_MIN <= smile_r < SMILE_LAUGH_MIN and brow_raised)

    if clear_laugh or genuine_happy:
        history.append("happy")
    elif nervous_landmark:
        history.append("nervous")
        recent = list(history)[-3:]
        if recent.count("nervous") >= 2:
            return "Laugh (Nervous)", (0, 200, 255)
        if clear_laugh or cnn_happy_with_smile:
            return "Laugh", (0, 255, 0)
        return "No Laugh", (100, 100, 100)
    elif cnn_happy_with_smile:
        history.append("happy")
    else:
        history.append("neutral")

    total     = len(history)
    h_ratio   = history.count("happy")   / total

    if h_ratio >= 0.35:           
        return "Laugh",           (0, 255, 0)
    else:
        return "No Laugh",        (100, 100, 100)

# ─────────────────────────────────────────
#  FACE DETECTOR
# ─────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ─────────────────────────────────────────
#  PREPROCESS FOR CNN  (48x48 grayscale)
# ─────────────────────────────────────────
def preprocess(face_gray):
    face = cv2.resize(face_gray, (IMG_SIZE, IMG_SIZE))
    face = face / 255.0
    return face.reshape(1, IMG_SIZE, IMG_SIZE, 1)

# ─────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Camera not accessible")

print("Running — press Q to quit")
print("Landmark calibration values print below. Note smile_r at neutral/laugh/nervous.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Landmarks on full frame (more stable than cropped face)
    lm_data = get_landmark_features(frame)
    smile_r  = lm_data[0] if lm_data else None
    eye_r    = lm_data[1] if lm_data else None
    brow_r   = lm_data[2] if lm_data else None

    if lm_data and SHOW_CALIBRATION_VALUES:
        print(f"smile:{smile_r:.2f}  eye:{eye_r:.2f}  brow:{brow_r:.2f}")   # remove once calibrated

    for (x, y, w, h) in faces:
        face      = gray[y:y+h, x:x+w]
        processed = preprocess(face)
        preds     = model.predict(processed, verbose=0)[0]
        top_label = CLASS_LABELS[np.argmax(preds)]
        top_conf  = float(np.max(preds))

        label, color = classify(top_label, top_conf, smile_r, eye_r, brow_r)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Small debug line below box
        dbg = f"cnn:{top_label}({top_conf:.2f})  smile:{smile_r:.2f}  brow:{brow_r:.2f}" if smile_r else f"cnn:{top_label}"
        cv2.putText(frame, dbg, (x, y + h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    cv2.imshow("Laughter Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
