from collections import deque

# Stores the last N emotion predictions
emotion_history = deque(maxlen=15)

def classify_laugh(emotion):
    """
    Converts raw emotion label into one of: Laugh, Laugh (Nervous), No Laugh.

    History smoothing prevents single-frame flickers from changing the label.
    Thresholds are intentionally low because "happy" was previously under-predicted —
    tune upward if you get too many false positives.
    """
    emotion = emotion.lower()
    emotion_history.append(emotion)

    happy_count   = emotion_history.count("happy")
    nervous_count = emotion_history.count("nervous_laughter")
    total         = len(emotion_history)

    # Use ratios instead of raw counts so the window size doesn't matter
    happy_ratio   = happy_count   / total
    nervous_ratio = nervous_count / total

    # Nervous laugh — even a small sustained ratio is meaningful
    # Tune: raise to 0.20 if you get too many false nervous detections
    if nervous_ratio >= 0.15:
        return "Laugh (Nervous)"

    # Normal laugh — needs a moderate happy presence
    # Tune: raise to 0.30 if you get laugh false positives
    elif happy_ratio >= 0.30:
        return "Laugh"

    else:
        return "No Laugh"
