# collect_landmarks.py
import cv2
import mediapipe as mp
import csv
import os
from utils import normalize_landmarks

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

OUT_DIR = "landmark_data"
os.makedirs(OUT_DIR, exist_ok=True)

if __name__ == '__main__':

    LABEL = input("Enter label for this recording (e.g., A): ").strip()
    out_csv = os.path.join(OUT_DIR, f"{LABEL}.csv")

    cap = cv2.VideoCapture(0)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands, open(out_csv, "a", newline='') as f:

        writer = csv.writer(f)
        print("Starting capture. Press SPACE to record a sample. Press ESC to exit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS
                )

            cv2.putText(
                frame,
                f"Label: {LABEL}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Capture", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break

            if key == 32:  # SPACE
                if results.multi_hand_landmarks:
                    lm_list = results.multi_hand_landmarks[0].landmark
                    vec = normalize_landmarks(lm_list)
                    writer.writerow([LABEL] + vec)
                    print("Saved sample.")
                else:
                    print("No hand detected — sample not saved.")

    cap.release()
    cv2.destroyAllWindows()
