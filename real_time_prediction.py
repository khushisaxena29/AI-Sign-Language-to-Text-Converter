import cv2
import numpy as np
import mediapipe as mp
from tensorflow import keras

# Load the trained model
model = keras.models.load_model('sign_language_model.h5')

labels = {
    0: 'A',
    1: 'B',
    2: 'C',
    3: 'D',
    4: 'E'
}

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            keypoints = []

            for lm in hand_landmarks.landmark:
                keypoints.append([lm.x, lm.y])

            keypoints = np.array(keypoints)

            # ====== IMPORTANT FIX (NORMALIZATION) ======
            # Makes your model work on ANY laptop / ANY camera
            keypoints = (keypoints - np.min(keypoints)) / (np.max(keypoints) - np.min(keypoints))
            # ===========================================

            keypoints = np.expand_dims(keypoints, axis=0)

            prediction = model.predict(keypoints)
            predicted_class = np.argmax(prediction)

            letter = labels.get(predicted_class, "Unknown")

            cv2.putText(frame, f"Prediction: {letter}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()