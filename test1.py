import os
import cv2

# Đường dẫn ảnh test
TEST_IMAGE = r"D:\myProjectapp\test.jpg"

# Đường dẫn file HaarCascade (giống trong project chính của bạn)
HAARCASCADE_PATH = r"D:\myProjectapp\models\haarcascade_frontalface_default.xml"

# Thư mục lưu ảnh face ROI cắt ra
OUTPUT_DIR = r"D:\myProjectapp\faces_from_test"


def main():
    # Kiểm tra file ảnh tồn tại
    if not os.path.exists(TEST_IMAGE):
        raise FileNotFoundError(f"Không tìm thấy ảnh kiểm tra: {TEST_IMAGE}")

    # Kiểm tra file cascade
    if not os.path.exists(HAARCASCADE_PATH):
        raise FileNotFoundError(f"Không tìm thấy file HaarCascade: {HAARCASCADE_PATH}")

    # Tạo thư mục output nếu chưa có
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load cascade
    face_cascade = cv2.CascadeClassifier(HAARCASCADE_PATH)

    # Đọc ảnh gốc
    img = cv2.imread(TEST_IMAGE)
    if img is None:
        raise ValueError("Không đọc được ảnh, kiểm tra lại TEST_IMAGE")

    # Chuyển sang gray để detect
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Phát hiện khuôn mặt
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    print(f"Tìm thấy {len(faces)} khuôn mặt trong ảnh.")

    count = 0
    for (x, y, w, h) in faces:
        # Cắt vùng khuôn mặt (face_roi)
        face_roi = img[y:y+h, x:x+w]

        # Lưu ảnh khuôn mặt ra file
        out_path = os.path.join(OUTPUT_DIR, f"face_{count}.jpg")
        cv2.imwrite(out_path, face_roi)
        print(f"Đã lưu face_roi #{count} -> {out_path}")

        # Vẽ khung lên ảnh gốc để xem
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        count += 1

    # Hiển thị ảnh có vẽ khung mặt
    cv2.imshow("Detected Faces (HaarCascade)", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
