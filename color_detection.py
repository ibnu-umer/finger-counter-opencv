import cv2
import numpy as np


# color range to detect
lower_limit = np.array([280, 150, 20])
upper_limit = np.array([315, 255, 255])


# Open webcam
webcam = cv2.VideoCapture(0)

while True:
    ret, frame = webcam.read()
    if not ret or frame is None:
        continue

    frame = cv2.flip(frame, 1)  # mirror view
    H, W, _ = frame.shape

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_frame, lower_limit, upper_limit)


    cv2.imshow('Webcam', frame)
    cv2.imshow('mask', mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()
