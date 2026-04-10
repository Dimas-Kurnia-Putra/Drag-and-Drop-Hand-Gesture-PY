import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# inisialisasi hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror biar natural
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # ambil semua landmark (x,y)
            landmarks = np.array([(lm.x, lm.y) for lm in hand_landmarks.landmark])

            # 1) bikin relatif ke wrist (index 0)
            wrist = landmarks[0]
            relative_landmarks = landmarks - wrist

            # 2) normalisasi biar skala seragam
            max_val = np.max(np.abs(relative_landmarks))
            normalized_landmarks = relative_landmarks / max_val

            # print hasil normalisasi (1 sample gesture)
            print("Normalized landmarks:", normalized_landmarks.flatten())
            print("=====================================================")

    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC untuk keluar
        break

cap.release()
cv2.destroyAllWindows()
