from collections import deque

emotion_history = deque(maxlen=10)

def classify_laugh(emotion):
    emotion_history.append(emotion)

    happy_count = emotion_history.count("happy")
    surprise_count = emotion_history.count("surprise")

    if happy_count >= 3 and surprise_count >= 2:
        return "Nervous Laugh"

    elif happy_count >= 5:
        return "Normal Laugh"

    else:
        return "No Laugh"