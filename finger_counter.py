import cv2
import mediapipe as mp



# Initialize MediaPipe Models
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Read Webcam
webcam = cv2.VideoCapture(0)
while True:
    ret, frame = webcam.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, c = frame.shape

    results = hands.process(rgb_frame)
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = handedness.classification[0].label  # "Left" or "Right"
            lm = hand_landmarks.landmark

            fingers = []

            # Get thumb according to hand, compare it with X cordinate
            if hand_label == "Right":
                if lm[4].x < lm[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:  
                if lm[4].x > lm[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)

            # Other fingers, compare with pip joint's y cordinate
            tip_ids = [8, 12, 16, 20]
            pip_ids = [6, 10, 14, 18]
            for tip, pip in zip(tip_ids, pip_ids):
                if lm[tip].y < lm[pip].y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            # Draw finger tips
            for idx, status in zip([4, 8, 12, 16, 20], fingers):
                cx, cy = int(lm[idx].x * w), int(lm[idx].y * h)
                color = (0, 255, 0)
                if status == 0:
                    color = (0, 0, 255)
                cv2.circle(frame, (cx, cy), 4, color, cv2.FILLED)

            # Show finger count
            cv2.putText(
                frame, 
                f"{hand_label}: {sum(fingers)}", (10, 30 if hand_label == "Right" else 60),
                cv2.FONT_HERSHEY_COMPLEX, 0.8, (252, 3, 19), 2
            )

            # Draw landmarks
            # mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    if ret:
        cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break



webcam.release()
cv2.destroyAllWindows()
