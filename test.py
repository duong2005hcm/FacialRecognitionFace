import os
from deepface import DeepFace

DATASET_PATH = r"D:\myProjectapp\datasets"
TEST_IMAGE = r"D:\myProjectapp\test.jpg"
MODEL_NAME = "ArcFace"
DETECTOR = "retinaface"


def main():
    if not os.path.exists(TEST_IMAGE):
        raise FileNotFoundError(f"Không tìm thấy ảnh kiểm tra: {TEST_IMAGE}")
    if not os.path.isdir(DATASET_PATH):
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {DATASET_PATH}")

    print(">>> Đang tải model ArcFace...")
    model = DeepFace.build_model(MODEL_NAME)
    print(">>> Model ArcFace đã sẵn sàng!")

    print(">>> Bắt đầu nhận diện với ảnh test có sẵn...")
    results = DeepFace.find(
        img_path=TEST_IMAGE,
        db_path=DATASET_PATH,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR,
    )
    print(">>> Kết quả nhận diện:")
    print(results)


if __name__ == "__main__":
    main()
