import cv2
import mediapipe as mp
from mediapipe.python.solutions import face_detection as mp_face_detection
from mediapipe.python.solutions import drawing_utils as mp_drawing
import time
#MediaPipe — это готовый «движок» от Google

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
# model_selection=1 — это Long-range модель (до 5 метров и дальше)
#model_selection=0: Значит, что модель оптимизирована для лиц в пределах 2-х метров от камеры
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)
log_file = open("audience_log.txt", "a")
last_log_time = time.time()
print("Запуск... Нажми 'q' для выхода.")
while cap.isOpened():
    success, image = cap.read()
    if not success: break

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image_rgb)

    count = 0
    if results.detections:
        count = len(results.detections)
        for detection in results.detections:
            mp_drawing.draw_detection(image, detection)
   
    if time.time() - last_log_time >= 5:
        timestamp = time.strftime("%H:%M:%S")
        log_file.write(f"{timestamp} - People: {count}\n")
        log_file.flush()
        last_log_time = time.time()

    cv2.putText(image, f'Count: {count}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('MediaPipe Detector', image)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
log_file.close()
cv2.destroyAllWindows()