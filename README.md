# FacialRecognitionFace
Nhận diện khuôn mặt để điểm danh, sử dụng Haarcascade và DeepFace(ArcFace)

# 📷 HỆ THỐNG ĐIỂM DANH NHẬN DIỆN KHUÔN MẶT  
## Môn: Xử Lý Ảnh và Thị Giác Máy Tính  

**Sinh viên thực hiện:** Nguyễn Ngọc Anh Dương  

---

## 1. Giới thiệu đề tài

Đề tài xây dựng hệ thống **điểm danh và xác minh danh tính bằng nhận diện khuôn mặt** ứng dụng các kiến thức trong lĩnh vực Xử lý ảnh và Thị giác máy tính.

Hệ thống cho phép:

- Phát hiện khuôn mặt từ camera thời gian thực  
- Nhận diện và xác minh danh tính người dùng  
- Điểm danh và lưu kết quả vào file `attendance.csv`  

---

## 2. Công nghệ sử dụng

- **Python 3.11+**
- **OpenCV**
  - Sử dụng thuật toán **HaarCascade** để phát hiện khuôn mặt
- **DeepFace**
  - Sử dụng mô hình **ArcFace** để trích xuất đặc trưng và nhận diện khuôn mặt

---

## 3. Thuật toán HaarCascade và chức năng

### 🔹 Nguyên lý hoạt động

HaarCascade là thuật toán phát hiện đối tượng dựa trên:

- Haar-like Features  
- Integral Image  
- AdaBoost  
- Cascade Classifier  

Thuật toán hoạt động theo cơ chế phân tầng (Cascade) giúp loại bỏ nhanh các vùng không chứa khuôn mặt để tăng tốc độ xử lý.

### 🔹 Vai trò trong hệ thống

Trong project này, HaarCascade được sử dụng để:

- Phát hiện vị trí khuôn mặt trong ảnh/video  
- Cắt vùng khuôn mặt làm đầu vào cho mô hình DeepFace  
- Tối ưu tốc độ trước khi thực hiện nhận diện  

---

## 4. Cấu trúc thư mục project

```
MYPROJECTAPP/
│
├── __pycache__/                        # Thư mục cache của Python
├── .idea/                              # Cấu hình IDE
├── .venv/                              # Môi trường ảo
│
├── datasets/                           # Dữ liệu ảnh khuôn mặt theo từng người
│   ├── Duong/
│   ├── Khanh_Hoang/
│   ├── Khiem/
│   ├── Thanh_Luan/
│   └── Thien_Nhan/
│
├── models/
│   └── haarcascade_frontalface_default.xml   # Model HaarCascade
│
├── attendance.csv                      # File lưu kết quả điểm danh
├── firebase_config.py                  # Cấu hình Firebase
├── index.py                            # Giao diện chính dùng để điểm danh và xác minh danh tính
├── main.py                             # Thực hiện các chức năng nhận diện mặt
├── ui.py                               # Xây dựng giao diện người dùng
└── README.md                           # Tài liệu mô tả project
```

---

## 5. Chức năng chính của hệ thống

### 📌 index.py
- Giao diện chính của chương trình  
- Thực hiện điểm danh  
- Xác minh danh tính người dùng  

### 📌 main.py
- Phát hiện khuôn mặt bằng HaarCascade  
- Nhận diện khuôn mặt bằng DeepFace (ArcFace)  
- So sánh đặc trưng (embedding) để xác định danh tính  

---

## 6. Quy trình hoạt động

1. Camera thu hình ảnh thời gian thực  
2. HaarCascade phát hiện khuôn mặt  
3. Cắt vùng khuôn mặt  
4. DeepFace (ArcFace) trích xuất đặc trưng  
5. So sánh với dữ liệu trong thư mục `datasets`  
6. Nếu trùng khớp → Ghi nhận điểm danh  

---

## 7. Hướng dẫn chạy chương trình

Cài đặt thư viện:

```bash
pip install opencv-python deepface
```

Chạy chương trình:

```bash
python index.py
```

---

## 8. Kết luận

Hệ thống kết hợp giữa:

- Thuật toán phát hiện khuôn mặt truyền thống (HaarCascade)  
- Mô hình Deep Learning hiện đại (ArcFace)  

Giải pháp đảm bảo:

- Tốc độ xử lý nhanh  
- Độ chính xác cao  
- Dễ mở rộng thêm dữ liệu người dùng  

---

**Project được thực hiện phục vụ cho môn học Xử Lý Ảnh và Thị Giác Máy Tính.**
