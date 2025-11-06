from deepface import DeepFace
import torch
os.environ["DEEPFACE_BACKEND"] = "torch"
import os

DATASET_PATH = r"D:\myProjectapp\datasets"
TEST_IMG = r"D:\myProjectapp\test.jpg"

print(">>> Đang build model ArcFace...")
DeepFace.build_model("ArcFace")
print(">>> Model ArcFace đã load xong!")

print(">>> Bắt đầu nhận diện...")
result = DeepFace.find(
    img_path=TEST_IMG,
    db_path=DATASET_PATH,
    model_name="ArcFace",
    detector_backend="retinaface"
)
print(">>> Kết quả nhận diện:")
print(result)
