import cv2
import os
from deepface import DeepFace
import threading
import queue

harcascade = "models/haarcascade_frontalface_default.xml"
DATASET_PATH = "datasets"

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(3, 880)
cap.set(4, 720)

facecascade = cv2.CascadeClassifier(harcascade)

frame_queue = queue.Queue(maxsize=1)
result_lock = threading.Lock()
last_name = "Scanning..."

def recognition_worker():
    global last_name
    while True:
        face_roi = frame_queue.get()
        if face_roi is None:
            break
        try:
            result = DeepFace.find(
                img_path=face_roi,
                db_path=DATASET_PATH,
                model_name="ArcFace",
                detector_backend='opencv',
                enforce_detection=False,
                silent=True
            )
            if len(result) > 0 and not result[0].empty:
                identity_path = result[0]["identity"][0]
                name = os.path.basename(os.path.dirname(identity_path))
                with result_lock:
                    last_name = name
            else:
                with result_lock:
                    last_name = "Unknown"
        except Exception as e:
            print("Lỗi DeepFace:", e)
            with result_lock:
                last_name = "No Face"

# Tạo luồng xử lý DeepFace
t = threading.Thread(target=recognition_worker, daemon=True)
t.start()

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = facecascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w].copy()
        if not frame_queue.full():
            frame_queue.put(face_roi)

        with result_lock:
            name_display = last_name

        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img, name_display, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(img, "Press Q to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    cv2.imshow("Face Recognition (ArcFace - CPU, Threaded)", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        frame_queue.put(None)
        break

cap.release()
cv2.destroyAllWindows()
