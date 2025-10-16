import cv2
import mediapipe as mp

# Initialize MediaPipe face detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# Open webcam
webcam = cv2.VideoCapture(0)

while True:
    ret, frame = webcam.read()
    if not ret or frame is None:
        continue

    frame = cv2.flip(frame, 1)  # mirror view
    H, W, _ = frame.shape

    # Convert to RGB and process
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)
     
    # Draw detections
    if results.detections:
        confidence = results.detections[0].score
        
        for detection, conf in zip(results.detections, confidence):
            if conf > 0.5:
                bbox = detection.location_data.relative_bounding_box
                x1, y1 = int(bbox.xmin * W), int(bbox.ymin * H)
                w, h = int(bbox.width * W), int(bbox.height * H)
                
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(x1 + w, W)
                y2 = min(y1 + h, H)
                
                # cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (0, 255, 0), 2)
                frame[y1:y2, x1:x2] = cv2.blur(frame[y1:y2, x1:x2], (30, 30))

    cv2.imshow('Webcam - Face Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()
