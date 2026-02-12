import tkinter as tk
from tkinter import *
from tkinter import simpledialog, messagebox
import cv2
import os
import pandas as pd
from datetime import datetime
import time
import subprocess
import sys

current_name = None
BASE_FOLDER = "C:/Users/luan1/OneDrive/Desktop/train/datasets"


def dang_ky_khuon_mat():
    global current_name
    current_name = simpledialog.askstring("Đăng ký khuôn mặt", "Nhập tên người dùng:")

    if current_name:
        folder = f"{BASE_FOLDER}/{current_name}"
        os.makedirs(folder, exist_ok=True)
        messagebox.showinfo("Thành công", f"Đã tạo hồ sơ cho: {current_name}\nĐường dẫn: {folder}")
    else:
        messagebox.showwarning("Lỗi", "Tên không hợp lệ!")


def chay_them_khuon_mat():
    if not current_name:
        messagebox.showerror("Lỗi", "Bạn phải đăng ký tên trước!")
        return

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    folder = f"{BASE_FOLDER}/{current_name}"
    img_count = 0
    last_capture_time = 0
    DELAY_SECONDS = 2.5

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        current_time = time.time()

        for (x, y, w, h) in faces:
            if current_time - last_capture_time >= DELAY_SECONDS:
                img_count += 1
                face_img = gray[y:y + h, x:x + w]
                cv2.imwrite(f"{folder}/{current_name}_{img_count}.jpg", face_img)
                last_capture_time = current_time
                
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, f"Da chup: {img_count}/50", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            time_left = max(0, DELAY_SECONDS - (current_time - last_capture_time))
            cv2.putText(frame, f"Tiep theo sau: {time_left:.1f}s", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        cv2.imshow("Thu thap khuon mat", frame)

        if cv2.waitKey(1) == 27 or img_count >= 50:
            break

    cap.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Xong", f"Đã lưu {img_count} ảnh khuôn mặt!")


def diem_danh():
    """Chạy file main.py và lưu lịch sử điểm danh"""
    main_py_path = "main.py"
    
    if not os.path.exists(main_py_path):
        messagebox.showerror("Lỗi", f"Không tìm thấy file {main_py_path}!\nVui lòng đặt file cùng thư mục với UI.")
        return
    
    try:
        messagebox.showinfo("Thông báo", "Đang khởi động điểm danh...\nNhấn 'Q' trong cửa sổ camera để kết thúc.")
        subprocess.run([sys.executable, main_py_path], check=True)
        
        xem_lich_su()
        messagebox.showinfo("Hoàn thành", "Điểm danh đã kết thúc!")
        
    except subprocess.CalledProcessError as e:
        messagebox.showerror("Lỗi", f"Không thể chạy main.py:\n{e}")
    except Exception as e:
        messagebox.showerror("Lỗi", f"Lỗi không xác định:\n{e}")


def xem_lich_su():
    """Hiển thị lịch sử điểm danh từ file CSV"""
    if os.path.exists("attendance.csv"):
        try:
            df = pd.read_csv("attendance.csv")
            
            if df.empty:
                label_info.config(text="Chưa có dữ liệu điểm danh!")
                return
            
            history_text = "LỊCH SỬ ĐIỂM DANH\n" + "=" * 40 + "\n\n"
            
            total_records = len(df)
            unique_people = df['Name'].nunique() if 'Name' in df.columns else 0
            
            history_text += f"📊 Tổng số lượt: {total_records}\n"
            history_text += f"👥 Số người: {unique_people}\n"
            history_text += "-" * 40 + "\n\n"
            
            for idx, row in df.iterrows():
                name = row.get('Name', 'N/A')
                timestamp = row.get('Time', 'N/A')
                confidence = row.get('Confidence', '')
                
                if confidence and confidence != '':
                    history_text += f"✓ {name} ({confidence})\n   {timestamp}\n\n"
                else:
                    history_text += f"✓ {name}\n   {timestamp}\n\n"
            
            label_info.config(text=history_text)
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể đọc file attendance.csv:\n{e}")
    else:
        label_info.config(text="Chưa có lịch sử điểm danh!\n\nNhấn 'Bắt đầu điểm danh' để tạo dữ liệu.")


def xoa_lich_su():
    """Xóa file lịch sử điểm danh"""
    if os.path.exists("attendance.csv"):
        reply = messagebox.askyesno("Xác nhận", "Bạn có chắc muốn xóa toàn bộ lịch sử điểm danh?")
        if reply:
            try:
                os.remove("attendance.csv")
                label_info.config(text="Đã xóa lịch sử!\n\nNhấn 'Bắt đầu điểm danh' để tạo dữ liệu mới.")
                messagebox.showinfo("Thành công", "Đã xóa lịch sử điểm danh!")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể xóa file:\n{e}")
    else:
        messagebox.showinfo("Thông báo", "Không có lịch sử để xóa!")


def xuat_excel():
    """Xuất lịch sử sang file Excel"""
    if os.path.exists("attendance.csv"):
        try:
            df = pd.read_csv("attendance.csv")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            excel_file = f"attendance_{timestamp}.xlsx"
            df.to_excel(excel_file, index=False)
            messagebox.showinfo("Thành công", f"Đã xuất file:\n{excel_file}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể xuất Excel:\n{e}\n\nCài đặt: pip install openpyxl")
    else:
        messagebox.showinfo("Thông báo", "Chưa có dữ liệu để xuất!")


def tao_nut(parent, text, command, y_pos):
    btn = Button(parent, text=text, font=("Arial", 12), command=command,
                 bg="#e0e0e0", fg="black", relief="raised", bd=2, cursor="hand2")
    btn.place(x=30, y=y_pos, width=280, height=130)
    return btn


root = tk.Tk()
root.title("Hệ Thống Điểm Danh Khuôn Mặt")
root.geometry("900x600+200+50")
root.configure(bg="#f5f5f5")

Label(root, text="HỆ THỐNG ĐIỂM DANH KHUÔN MẶT",
      font=("Arial", 20, "bold"), bg="#f5f5f5", fg="#333").pack(pady=20)

frame = Frame(root, bg="#f5f5f5")
frame.place(relx=0.5, rely=0.58, anchor="center", width=850, height=480)

tao_nut(frame, "Đăng ký khuôn mặt", dang_ky_khuon_mat, 0)
tao_nut(frame, "Thu thập khuôn mặt", chay_them_khuon_mat, 150)
tao_nut(frame, "Bắt đầu điểm danh", diem_danh, 300)

frame_lichsu = Frame(frame, bg="white", bd=2, relief="solid")
frame_lichsu.place(x=340, y=0, width=480, height=450)

Label(frame_lichsu, text="LỊCH SỬ ĐIỂM DANH",
      font=("Arial", 14, "bold"), bg="white").pack(pady=10)

btn_frame = Frame(frame_lichsu, bg="white")
btn_frame.pack(pady=5)

Button(btn_frame, text="🔄 Xem lịch sử", font=("Arial", 10), command=xem_lich_su,
       bg="#4CAF50", fg="white", relief="raised", bd=2, cursor="hand2",
       width=12, height=1).pack(side=LEFT, padx=3)

Button(btn_frame, text="🗑️ Xóa", font=("Arial", 10), command=xoa_lich_su,
       bg="#f44336", fg="white", relief="raised", bd=2, cursor="hand2",
       width=8, height=1).pack(side=LEFT, padx=3)

Button(btn_frame, text="📊 Excel", font=("Arial", 10), command=xuat_excel,
       bg="#2196F3", fg="white", relief="raised", bd=2, cursor="hand2",
       width=8, height=1).pack(side=LEFT, padx=3)

label_info = Label(frame_lichsu, text="Chưa có dữ liệu\n\nNhấn '🔄 Xem lịch sử' để hiển thị",
                   font=("Arial", 10), bg="white", fg="#666",
                   justify=LEFT, wraplength=440, anchor="nw")
label_info.pack(expand=True, fill=BOTH, padx=15, pady=10)

root.after(500, xem_lich_su)

root.mainloop()