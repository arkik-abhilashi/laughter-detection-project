import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_landmark_features(frame):
    """
    Returns smile_ratio and eye_ratio from MediaPipe face landmarks.

    CALIBRATION GUIDE — run this with CALIBRATE=True below and observe
    the printed values while making each expression:
      - Neutral face:      smile_ratio typically 1.0–2.0
      - Gentle smile:      smile_ratio typically 2.0–3.5
      - Big laugh:         smile_ratio typically 3.5–6.0
      - Eye squint (nervous laugh): eye_ratio drops below 0.20

    Set CALIBRATE = True temporarily to print live values to console.
    """
    CALIBRATE = False  # <-- set True to print values for your own face

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return None

    landmarks = result.multi_face_landmarks[0]

    def get_point(idx):
        lm = landmarks.landmark[idx]
        return np.array([lm.x * w, lm.y * h])

    # Mouth corners and lip points
    left_mouth  = get_point(61)
    right_mouth = get_point(291)
    top_lip     = get_point(13)
    bottom_lip  = get_point(14)

    # Left eye points
    left_eye_top    = get_point(159)
    left_eye_bottom = get_point(145)
    left_eye_left   = get_point(33)
    left_eye_right  = get_point(133)

    # Right eye points (for average eye ratio — more stable than single eye)
    right_eye_top    = get_point(386)
    right_eye_bottom = get_point(374)
    right_eye_left   = get_point(362)
    right_eye_right  = get_point(263)

    mouth_width  = np.linalg.norm(left_mouth  - right_mouth)
    mouth_height = np.linalg.norm(top_lip     - bottom_lip)

    left_eye_h  = np.linalg.norm(left_eye_top  - left_eye_bottom)
    left_eye_w  = np.linalg.norm(left_eye_left - left_eye_right)
    right_eye_h = np.linalg.norm(right_eye_top  - right_eye_bottom)
    right_eye_w = np.linalg.norm(right_eye_left - right_eye_right)

    # Smile ratio: wider mouth relative to opening = bigger smile
    # Use face width as normaliser to be robust to distance from camera
    face_width = np.linalg.norm(get_point(234) - get_point(454))  # cheek-to-cheek
    smile_ratio = mouth_width / (face_width + 1e-6) * 10  # scaled to ~0–6 range

    # Eye openness (average both eyes for stability)
    left_eye_ratio  = left_eye_h  / (left_eye_w  + 1e-6)
    right_eye_ratio = right_eye_h / (right_eye_w + 1e-6)
    eye_ratio = (left_eye_ratio + right_eye_ratio) / 2.0

    if CALIBRATE:
        print(f"[CALIBRATE] smile_ratio={smile_ratio:.3f}  eye_ratio={eye_ratio:.3f}")

    return {
        "smile_ratio": smile_ratio,
        "eye_ratio":   eye_ratio
    }
