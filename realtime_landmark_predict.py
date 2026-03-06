# realtime_landmark_predict.py
import cv2
import mediapipe as mp
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from collections import deque
from utils import normalize_landmarks

MODEL_PATH = 'models/landmark_model.h5'
LE_PATH = 'artifacts/label_encoder.pkl'

# Load model and label encoder
model = load_model(MODEL_PATH)

with open(LE_PATH, 'rb') as f:
    le = pickle.load(f)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Smoothing to reduce flickering
SMOOTHING_WINDOW = 5
history = deque(maxlen=SMOOTHING_WINDOW)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        prediction_text = "No hand"
        conf = 0.0

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]

            # Draw the hand landmarks
            mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            # Normalize and predict
            landmarks = lm.landmark
            vec = normalize_landmarks(landmarks)
            X = np.array(vec).reshape(1, -1)

            probs = model.predict(X)
            idx = np.argmax(probs)
            label = le.inverse_transform([idx])[0]
            conf = float(probs[0][idx])

            # Smoothing (majority vote)
            history.append(label)
            prediction_text = max(set(history), key=history.count)

        cv2.putText(frame, f"{prediction_text} ({conf:.2f})",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 2)

        cv2.imshow("Sign Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()
