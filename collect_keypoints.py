import cv2
import mediapipe as mp
import pandas as pd
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# make dataset folder
if not os.path.exists("dataset"):
    os.makedirs("dataset")

label = input("Enter the sign label (e.g., A, Hello): ").strip()
csv_path = os.path.join("dataset", f"{label}.csv")

all_data = []

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    print("Press 'q' to quit and save data")
    while True:
        success, frame = cap.read()
        if not success:
            continue

        # flip for mirror view
        frame = cv2.flip(frame, 1)
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # get x, y for 21 keypoints
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append(lm.x)
                    landmarks.append(lm.y)

                landmarks.append(label)
                all_data.append(landmarks)

        cv2.imshow("Collecting Keypoints", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# save to CSV
cols = [f"x{i}" for i in range(1, 22)] + [f"y{i}" for i in range(1, 22)] + ["label"]
pd.DataFrame(all_data, columns=cols).to_csv(csv_path, index=False)

print(f"Data saved in {csv_path}")
