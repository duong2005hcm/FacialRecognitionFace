"""
main.py
--------
Mô tả pipeline nhận diện nhanh:
    1. Tải model ArcFace và build embedding cho thư mục `datasets/`.
    2. Mở webcam, dùng Haar cascade phát hiện khuôn mặt.
    3. Gửi frame sang luồng nền chạy DeepFace để tạo embedding và so sánh.
    4. Vẽ bounding box + tên lên frame và ghi log điểm danh.
"""

import cv2
import math
import os
import threading
import time
from queue import Empty, Full, Queue

import numpy as np
from deepface import DeepFace


harcascade = "models/haarcascade_frontalface_default.xml"
DATASET_PATH = os.path.abspath("datasets")
MODEL_NAME = "ArcFace"
RECOGNITION_INTERVAL = 0.8  # Khoảng cách (giây) giữa các lần gọi DeepFace để tránh nghẽn.
MATCH_DISTANCE_THRESHOLD = 220  # Độ lệch pixel tối đa khi ghép bounding box.
FACE_PADDING_RATIO = 0.15  # Tỉ lệ mở rộng ROI quanh khuôn mặt trước khi trích embedding.
MAX_IMAGES_PER_FOLDER = 30  # Giới hạn số ảnh xử lý cho mỗi thư mục để giảm thời gian chờ.


DEFAULT_DISTANCE_THRESHOLD = 0.8  # Ngưỡng khoảng cách Euclid cho embedding ArcFace.
DATASET_EMBEDDINGS = np.empty((0, 512), dtype="float32")
DATASET_LABELS = []
DATASET_CACHE = {}  # Map ten -> danh sach embedding (phuc vu incremental update).


def build_dataset_embeddings():
    """Tiền tính và chuẩn hóa embedding cho toàn bộ ảnh trong thư mục datasets/."""
    global DATASET_EMBEDDINGS, DATASET_LABELS
    embeddings = []  # Danh sách vector 512 chiều sau chuẩn hóa.
    labels = []  # Nhãn (tên thư mục) tương ứng với từng vector.
    if not os.path.exists(DATASET_PATH):
        # Không có dữ liệu để build.
        DATASET_EMBEDDINGS = np.empty((0, 512), dtype="float32")
        DATASET_LABELS = []
        return
    for person in sorted(os.listdir(DATASET_PATH)):
        person_dir = os.path.join(DATASET_PATH, person)
        if not os.path.isdir(person_dir):
            continue
        # Duyệt từng ảnh của một thành viên.
        processed = 0
        for filename in os.listdir(person_dir):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            if processed >= MAX_IMAGES_PER_FOLDER:
                break
            image_path = os.path.join(person_dir, filename)
            try:
                reps = DeepFace.represent(
                    img_path=image_path,
                    model_name=MODEL_NAME,
                    detector_backend="opencv",
                    enforce_detection=False,
                    align=True,
                    normalization="base",
                )
            except Exception as err:
                print("Khong tao duoc embedding cho", image_path, err)
                continue
            rep = reps[0]["embedding"] if isinstance(reps, list) else reps["embedding"]
            vec = np.array(rep, dtype="float32")
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm  # Chuẩn hóa vector để phép đo giống dạng cosine.
            embeddings.append(vec)
            labels.append(person)
            processed += 1
    if embeddings:
        DATASET_EMBEDDINGS = np.stack(embeddings)
        DATASET_LABELS = labels
        DATASET_CACHE.clear()
        for name, vec in zip(labels, embeddings):
            DATASET_CACHE.setdefault(name, []).append(vec)
        print(f"Da nap {len(labels)} embeddings tu {len(set(labels))} thanh vien.")
    else:
        DATASET_EMBEDDINGS = np.empty((0, 512), dtype="float32")
        DATASET_LABELS = []
        DATASET_CACHE.clear()
        print("Khong tim thay du lieu trong datasets/.")


def append_embeddings_for_folder(folder_name):
    """Tính embedding cho thư mục mới và ghép vào bộ dữ liệu hiện tại."""
    global DATASET_EMBEDDINGS, DATASET_LABELS
    folder_path = os.path.join(DATASET_PATH, folder_name)
    if not os.path.isdir(folder_path):
        return

    new_vectors = []
    processed = 0
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        if processed >= MAX_IMAGES_PER_FOLDER:
            break
        image_path = os.path.join(folder_path, filename)
        try:
            reps = DeepFace.represent(
                img_path=image_path,
                model_name=MODEL_NAME,
                detector_backend="opencv",
                enforce_detection=False,
                align=True,
                normalization="base",
            )
        except Exception:
            continue
        rep = reps[0]["embedding"] if isinstance(reps, list) else reps["embedding"]
        vec = np.array(rep, dtype="float32")
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        new_vectors.append(vec)
        processed += 1

    if not new_vectors:
        return

    new_vectors = np.stack(new_vectors)
    if DATASET_EMBEDDINGS.size == 0:
        DATASET_EMBEDDINGS = new_vectors
        DATASET_LABELS = [folder_name] * len(new_vectors)
    else:
        DATASET_EMBEDDINGS = np.vstack([DATASET_EMBEDDINGS, new_vectors])
        DATASET_LABELS.extend([folder_name] * len(new_vectors))

    DATASET_CACHE.setdefault(folder_name, []).extend(new_vectors)


def recognize_faces(faces, frame):
    """Nhận danh sách khuôn mặt từ cascade, trả về kết quả nhận diện."""
    recognized = []
    for (x, y, w, h) in faces:
        pad_w = int(w * FACE_PADDING_RATIO)
        pad_h = int(h * FACE_PADDING_RATIO)
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(frame.shape[1], x + w + pad_w)
        y2 = min(frame.shape[0], y + h + pad_h)
        face_roi = frame[y1:y2, x1:x2]
        name = "Unknow"
        confidence = 0.0
        try:
            reps = DeepFace.represent(
                img_path=face_roi,
                model_name=MODEL_NAME,
                detector_backend="skip",
                enforce_detection=False,
                align=True,
                normalization="base",
            )

            embedding = (
                np.array(reps[0]["embedding"], dtype="float32")
                if isinstance(reps, list)
                else np.array(reps["embedding"], dtype="float32")
            )
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            if DATASET_EMBEDDINGS.size > 0:
                diffs = DATASET_EMBEDDINGS - embedding  # Trừ từng vector chuẩn bị so sánh.
                dists = np.linalg.norm(diffs, axis=1)  # Tính khoảng cách Euclid tới từng vector dataset.
                idx = int(np.argmin(dists))  # Chọn khoảng cách nhỏ nhất là ứng viên tốt nhất.
                distance = float(dists[idx])
                if distance <= DEFAULT_DISTANCE_THRESHOLD:
                    name = DATASET_LABELS[idx]
                    confidence = max(0.0, min(1.0, 1.0 - (distance / DEFAULT_DISTANCE_THRESHOLD)))
                else:
                    name = "Unknown"
            else:
                name = "No Face"
        except Exception as err:
            print("Loi trong DeepFace.represent:", err)
            name = "No Face"
            confidence = 0.0

        recognized.append({"rect": (x, y, w, h), "name": name, "confidence": confidence})
    return recognized


def recognition_worker(request_queue, result_queue):
    """Luồng nền: lấy frame từ queue, gọi DeepFace rồi đẩy kết quả về UI."""
    while True:
        payload = request_queue.get()
        if payload is None:
            # Nhận tín hiệu dừng từ UI.
            break
        faces, frame = payload
        try:
            recognized = recognize_faces(faces, frame)
        except Exception as err:
            print("Loi trong recognition_worker:", err)
            recognized = []

        try:
            result_queue.put_nowait(recognized)
        except Full:
            try:
                result_queue.get_nowait()
            except Empty:
                pass
            try:
                result_queue.put_nowait(recognized)
            except Full:
                pass


def pick_name_for_face(face_rect, recognized_faces):
    """
    Ghép bounding box hiện tại với kết quả nhận diện gần nhất để tránh nhảy tên.
    Dùng khoảng cách tâm bounding box làm tiêu chí.
    """
    if not recognized_faces:
        return "Scanning...", 0.0

    x, y, w, h = face_rect
    cx, cy = x + w / 2, y + h / 2
    dynamic_threshold = max(MATCH_DISTANCE_THRESHOLD, max(w, h) * 0.8)

    best_entry = None
    best_dist = float("inf")

    for entry in recognized_faces:
        rx, ry, rw, rh = entry["rect"]
        rcx, rcy = rx + rw / 2, ry + rh / 2
        dist = math.hypot(cx - rcx, cy - rcy)
        if dist < best_dist:
            best_dist = dist
            best_entry = entry

    if best_entry and best_dist <= dynamic_threshold:
        return best_entry.get("name", "Scanning..."), float(best_entry.get("confidence", 0.0))
    return "Scanning...", 0.0


def main():
    """Chương trình thử nhanh bằng OpenCV, không cần giao diện Tk."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if cap is None or not cap.isOpened():
        raise RuntimeError("Khong mo duoc camera.")
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 880)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    facecascade = cv2.CascadeClassifier(harcascade)  # Cascade Haar để tìm khuôn mặt.
    last_lookup_time = 0.0
    recognized_faces = []

    DeepFace.build_model(MODEL_NAME)
    build_dataset_embeddings()
    recognition_queue = Queue(maxsize=1)  # Đẩy frame vào để worker xử lý.
    result_queue = Queue(maxsize=2)  # Lưu trữ kết quả DeepFace mới nhất.
    worker = threading.Thread(target=recognition_worker, args=(recognition_queue, result_queue), daemon=True)
    worker.start()
    cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)

    try:
        # Vòng lặp đọc frame -> detect -> gửi worker -> vẽ kết quả.
        while True:
            success, img = cap.read()
            if not success:
                break

            img = cv2.flip(img, 1)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = facecascade.detectMultiScale(gray, 1.1, 4)

            now = time.time()
            if len(faces) > 0 and (now - last_lookup_time) >= RECOGNITION_INTERVAL:
                try:
                    recognition_queue.put_nowait((faces, img.copy()))
                    last_lookup_time = now
                except Full:
                    pass
            elif len(faces) == 0:
                recognized_faces = []

            while True:
                try:
                    recognized_faces = result_queue.get_nowait()
                except Empty:
                    break

            for rect in faces:
                x, y, w, h = rect
                name, confidence = pick_name_for_face(rect, recognized_faces)
                label = name
                if name not in {"Unknown", "Unknow", "No Face", "Scanning..."}:
                    label = f"{name} ({confidence * 100:.0f}%)"
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    img,
                    label,
                    (x, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (0, 255, 0),
                    3,
                )

            cv2.putText(
                img,
                "Press Q to quit",
                (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 0),
                2,
            )
            cv2.imshow("Face Recognition", img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            window_state = cv2.getWindowProperty("Face Recognition", cv2.WND_PROP_VISIBLE)
            if window_state < 1:
                break
    finally:
        cap.release()
        try:
            recognition_queue.put_nowait(None)  # Request worker shutdown.
        except Full:
            try:
                recognition_queue.get_nowait()
            except Empty:
                pass
            recognition_queue.put_nowait(None)
        worker.join(timeout=2.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
