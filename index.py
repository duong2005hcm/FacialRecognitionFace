import csv
import os
import threading
import time
from datetime import datetime
from queue import Empty, Full, Queue

import cv2
import tkinter as tk
from tkinter import messagebox, ttk
from PIL import Image, ImageTk
from deepface import DeepFace

from main import (
    DATASET_PATH,
    MODEL_NAME,
    RECOGNITION_INTERVAL,
    append_embeddings_for_folder,
    build_dataset_embeddings,
    harcascade,
    pick_name_for_face,
    recognize_faces,
)

ATTENDANCE_FILE = "attendance.csv"
CAMERA_INDEX = 0
STATUS_HOLD_SECONDS = 2.5
STABLE_SECONDS = 0.7  # Yeu cau giu nguyen khuon mat it nhat 0.7s truoc khi nhan dien.
FACE_JITTER_THRESHOLD = 20  # Do lech pixel cho phep giua hai bounding box.
ENROLL_FPS = 10
ENROLL_DURATION = 10
ENROLL_DEFAULT_MESSAGE = 'Nhap ten roi nhan "Bat dau ghi" de thu du lieu.'


class AttendanceApp:
    """Giao diện Tkinter điều khiển camera điểm danh và phần ghi danh."""
    def __init__(self, root):
        self.root = root
        self.root.title("He thong diem danh khuon mat")
        self.root.geometry("980x640")
        self.root.resizable(False, False)

        self.status_var = tk.StringVar(value="Dang tai mo hinh nhan dien...")  # Thông báo phía dưới UI.
        self.history_var = tk.StringVar(value="Chua co du lieu diem danh.")
        self.absent_summary_var = tk.StringVar(value="")
        self.video_running = False  # Camera hiện tại có đang bật hay không.
        self.cap = None
        self.facecascade = cv2.CascadeClassifier(harcascade)
        self.model_ready = threading.Event()  # Đánh dấu DeepFace.build_model xong.
        self.embeddings_ready = threading.Event()  # Đánh dấu build_dataset_embeddings xong.
        self.model_error = None
        self.video_label = None
        self.tree = None
        self.absent_window = None
        self.absent_tree = None

        self.recognition_queue = None
        self.recognition_result_queue = None
        self.worker_thread = None
        self.recognition_results = []
        self.last_lookup_time = 0.0
        self.status_hold_until = 0.0
        self.table_dirty = False
        self.previous_faces = []
        self.face_stable_since = None
        self.logged_names = self._load_logged_names()
        self.previous_faces = []
        self.face_stable_since = None

        self.enroll_window = None
        self.enroll_cap = None
        self.enroll_status_var = None
        self.enroll_name_var = None
        self.enroll_video_label = None
        self.enroll_active = False
        self.enroll_target_dir = None
        self.enroll_start_time = 0.0
        self.enroll_saved = 0

        self._build_ui()
        self._set_camera_placeholder("Camera chua san sang.\nNhan 'Bat dau diem danh' sau khi mo hinh tai xong.")
        self.update_table()
        self.refresh_history()
        self.refresh_absent_list()

        threading.Thread(target=self._load_model_async, daemon=True).start()  # Load ArcFace + embeddings in background.

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        header = tk.Label(
            self.root,
            text="He thong diem danh khuon mat",
            font=("Arial", 20, "bold"),
            fg="#2C3E50",
        )
        header.pack(pady=(12, 4))

        container = tk.Frame(self.root, bg="#f5f5f5")
        container.pack(fill="both", expand=True, padx=12, pady=8)

        left_panel = tk.Frame(container, width=220, bg="#f5f5f5")
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)

        self.start_btn = tk.Button(
            left_panel,
            text="Bat dau diem danh",
            font=("Arial", 12, "bold"),
            bg="#27AE60",
            fg="white",
            relief="raised",
            command=self.toggle_recognition,
            state="disabled",
        )
        self.start_btn.pack(fill="x", pady=6)

        tk.Button(
            left_panel,
            text="Xem danh sach",
            font=("Arial", 12, "bold"),
            bg="#2980B9",
            fg="white",
            relief="raised",
            command=self.view_attendance,
        ).pack(fill="x", pady=6)

        tk.Button(
            left_panel,
            text="Them thanh vien",
            font=("Arial", 12, "bold"),
            bg="#16A085",
            fg="white",
            relief="raised",
            command=self.open_enroll_window,
        ).pack(fill="x", pady=6)

        tk.Button(
            left_panel,
            text="Danh sach vang",
            font=("Arial", 12, "bold"),
            bg="#C0392B",
            fg="white",
            relief="raised",
            command=self.open_absent_window,
        ).pack(fill="x", pady=6)

        tk.Button(
            left_panel,
            text="Lam moi lich su",
            font=("Arial", 11),
            bg="#8E44AD",
            fg="white",
            relief="raised",
            command=self.refresh_history,
        ).pack(fill="x", pady=(24, 4))

        tk.Button(
            left_panel,
            text="Xoa lich su",
            font=("Arial", 11),
            bg="#E67E22",
            fg="white",
            relief="raised",
            command=self.clear_history,
        ).pack(fill="x", pady=4)

        history_box = tk.LabelFrame(left_panel, text="Thong tin nhanh", padx=8, pady=8)
        history_box.pack(fill="both", expand=True, pady=(12, 0))
        self.history_label = tk.Label(
            history_box,
            textvariable=self.history_var,
            justify="left",
            anchor="nw",
            wraplength=180,
            font=("Arial", 10),
        )
        self.history_label.pack(fill="both", expand=True)
        right_panel = tk.Frame(container, bg="#ecf0f1")
        right_panel.pack(side="right", fill="both", expand=True)

        self.video_frame = tk.Frame(right_panel, width=700, height=420, bg="#000000")
        self.video_frame.pack(fill="x")
        self.video_frame.pack_propagate(False)
        self.video_label = tk.Label(
            self.video_frame,
            bg="#000000",
            fg="#BDC3C7",
            justify="center",
            wraplength=360,
        )
        self.video_label.pack(fill="both", expand=True)

        table_frame = tk.LabelFrame(right_panel, text="Danh sach diem danh", padx=4, pady=4)
        table_frame.pack(fill="both", expand=True, pady=(12, 0))

        columns = ("Name", "Time")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=10)
        self.tree.heading("Name", text="Ten")
        self.tree.heading("Time", text="Thoi gian")
        self.tree.column("Name", width=260)
        self.tree.column("Time", width=200)
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Arial", 11),
            anchor="w",
            fg="#555555",
        )
        status_bar.pack(fill="x", padx=12, pady=(4, 8))

    def toggle_recognition(self):
        if self.video_running:
            self.stop_recognition()
        else:
            self.start_recognition()

    def start_recognition(self):
        if self.model_error is not None:
            messagebox.showerror("Thong bao", f"Khong tai duoc mo hinh: {self.model_error}")
            return
        if not self.model_ready.is_set():
            messagebox.showinfo("Thong bao", "Mo hinh van dang tai, vui long doi.")
            return
        if not self.embeddings_ready.is_set():
            self._update_status("He thong dang cap nhat du lieu nhan dien, vui long doi.", force=True)
            return
        if self.video_running:
            return
        if self.enroll_active:
            messagebox.showinfo("Thong bao", "Vui long hoan tat cua so them thanh vien truoc.")
            return

        self.cap = self._create_capture()
        if self.cap is None:
            messagebox.showerror("Thong bao", "Khong mo duoc camera.")
            return

        self.video_running = True
        self.recognition_queue = Queue(maxsize=1)  # Queue chứa frame chờ gửi sang luồng DeepFace.
        self.recognition_result_queue = Queue(maxsize=2)  # Lưu kết quả nhận diện mới nhất.
        self.worker_thread = threading.Thread(target=self.recognition_worker, daemon=True)
        self.worker_thread.start()
        self.recognition_results = []
        self.last_lookup_time = 0.0
        self.status_hold_until = 0.0
        self.table_dirty = False
        self.start_btn.configure(text="Dung diem danh", bg="#E74C3C")
        self._set_camera_placeholder("Dang bat camera, vui long cho...")
        self._update_status("He thong dang hoat dong. Nhin thang vao camera.", force=True)
        self.show_video()

    def stop_recognition(self):
        self.video_running = False
        if self.cap:
            self.cap.release()
            self.cap = None

        if self.recognition_queue is not None:
            try:
                self.recognition_queue.put_nowait(None)
            except Full:
                self.recognition_queue.put(None)

        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.5)

        self.recognition_queue = None
        self.recognition_result_queue = None
        self.worker_thread = None
        self.recognition_results = []
        self.start_btn.configure(text="Bat dau diem danh", bg="#27AE60")
        self._set_camera_placeholder("Camera da tat. Nhan 'Bat dau diem danh' de tiep tuc.")
        self._update_status("Da tat camera.", force=True)

    def show_video(self):
        """Đọc frame, gửi worker và cập nhật ảnh trên Label."""
        if not self.video_running or self.cap is None:
            return
        self._drain_recognition_results()

        success, frame = self.cap.read()
        if not success:
            self.stop_recognition()
            messagebox.showerror("Thong bao", "Khong doc duoc du lieu camera.")
            return

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_raw = self.facecascade.detectMultiScale(gray, 1.1, 4)
        faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces_raw]

        now = time.time()
        stable_ready = self._faces_stable_enough(faces, now)

        if faces and stable_ready and (now - self.last_lookup_time) >= RECOGNITION_INTERVAL:
            payload = (faces, frame.copy())
            if self.recognition_queue is not None:
                try:
                    self.recognition_queue.put_nowait(payload)
                    self.last_lookup_time = now
                    self._update_status("Dang xac thuc, vui long doi...", force=False)
                except Full:
                    pass
        elif not faces:
            self.recognition_results = []
            self._update_status("Khong thay khuon mat, vui long tien gan camera.", force=False)
            self.previous_faces = []
            self.face_stable_since = None
        elif faces and not stable_ready:
            remaining = max(0.0, STABLE_SECONDS - (now - (self.face_stable_since or now)))
            self._update_status(f"Vui long giu yen {remaining:.1f}s de nhan dien.", force=False)

        draw_frame = frame.copy()
        for rect in faces:
            x, y, w, h = rect
            name, confidence = pick_name_for_face(rect, self.recognition_results)
            label = name
            if name not in {"Unknown", "Unknow", "No Face", "Scanning..."} and confidence > 0:
                label = f"{name} ({confidence * 100:.0f}%)"
            cv2.rectangle(draw_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                draw_frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        rgb_frame = cv2.cvtColor(draw_frame, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb_frame))
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk, text="")

        if self.table_dirty:
            self.update_table()
            self.refresh_history()
            self.table_dirty = False

        self.root.after(10, self.show_video)

    def _faces_stable_enough(self, faces, now):
        """Kiem tra bounding box co giu nguyen trong STABLE_SECONDS hay khong."""
        if not faces:
            return False
        normalized = self._normalize_faces(faces)
        if self.previous_faces and self._faces_similar(normalized, self.previous_faces):
            if self.face_stable_since is None:
                self.face_stable_since = now
        else:
            self.previous_faces = normalized
            self.face_stable_since = now
        if self.face_stable_since is None:
            return False
        return (now - self.face_stable_since) >= STABLE_SECONDS

    def _faces_similar(self, current, previous):
        if len(current) != len(previous):
            return False
        for (x1, y1, w1, h1), (x2, y2, w2, h2) in zip(current, previous):
            diffs = [abs(x1 - x2), abs(y1 - y2), abs(w1 - w2), abs(h1 - h2)]
            if any(diff > FACE_JITTER_THRESHOLD for diff in diffs):
                return False
        return True

    def _normalize_faces(self, faces):
        return sorted([tuple(face) for face in faces], key=lambda f: (f[0], f[1], f[2], f[3]))

    def _drain_recognition_results(self):
        """Lấy toàn bộ kết quả còn trong queue để tránh trễ."""
        result_queue = self.recognition_result_queue
        if not result_queue:
            return
        while True:
            try:
                recognized = result_queue.get_nowait()
            except Empty:
                break
            self._handle_recognition_results(recognized)

    def _handle_recognition_results(self, recognized):
        """Cập nhật danh sách nhận diện và chấm công ngay nếu đủ điều kiện."""
        if recognized is None:
            self.recognition_results = []
            return
        self.recognition_results = recognized
        for item in recognized:
            name = item.get("name", "Unknown")
            if name in {"Unknown", "Unknow", "No Face", "Scanning..."}:
                continue
            self.log_attendance(name)

    def recognition_worker(self):
        """Luồng nền: lấy frame từ queue và gọi recognize_faces trong main.py."""
        while True:
            if self.recognition_queue is None:
                break
            payload = self.recognition_queue.get()
            if payload is None:
                break

            faces, frame = payload
            try:
                recognized = recognize_faces(faces, frame)
            except Exception as err:
                print("Loi trong recognition_worker:", err)
                recognized = []

            result_queue = self.recognition_result_queue
            if result_queue is None:
                self.recognition_results = recognized
                continue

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

    def _update_status(self, message, force=False):
        if not force and time.time() < self.status_hold_until:
            return
        self.status_var.set(message)

    def _set_camera_placeholder(self, message):
        if not self.video_label:
            return
        self.video_label.imgtk = None
        self.video_label.configure(
            image="",
            text=message,
            fg="#BDC3C7",
            font=("Arial", 13),
            bg="#000000",
        )

    def _create_capture(self):
        """Tạo đối tượng VideoCapture, ưu tiên backend DirectShow trên Windows."""
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            return cap
        if cap:
            cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if cap is not None and cap.isOpened():
            return cap
        if cap:
            cap.release()
        return None

    def _load_model_async(self):
        """Initialize DeepFace model and precompute dataset embeddings."""
        try:
            DeepFace.build_model(MODEL_NAME)
        except Exception as err:
            self.model_error = err
            self.root.after(0, lambda: self._on_model_failure(err))
            return

        self.root.after(0, lambda: self._update_status("Dang tai du lieu diem danh tu datasets...", force=True))
        try:
            build_dataset_embeddings()
        except Exception as err:
            print("Khong the tai embeddings datasets:", err)
        finally:
            self.embeddings_ready.set()

        self.model_ready.set()
        self.root.after(0, self._on_model_ready)

    def _on_model_ready(self):
        self.start_btn.configure(state="normal")
        self._set_camera_placeholder("Camera dang tat. Nhan 'Bat dau diem danh' de su dung.")
        self._update_status("San sang bat dau diem danh.", force=True)

    def _on_model_failure(self, err):
        self.start_btn.configure(state="disabled")
        self._set_camera_placeholder("Khong tai duoc mo hinh nhan dien.")
        self._update_status("Khong tai duoc mo hinh nhan dien.", force=True)
        messagebox.showerror("Thong bao", f"Khong tai duoc mo hinh nhan dien: {err}")

    def log_attendance(self, name):
        """Ghi log điểm danh vào CSV và cập nhật bảng trong UI."""
        if name in self.logged_names:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_exists = os.path.exists(ATTENDANCE_FILE)
        with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=["Name", "Time"])
            if not file_exists:
                writer.writeheader()
            writer.writerow({"Name": name, "Time": timestamp})

        self.logged_names.add(name)
        self.table_dirty = True
        self.status_hold_until = time.time() + STATUS_HOLD_SECONDS
        self._update_status(f"Da diem danh {name} luc {timestamp}.", force=True)
        self.refresh_absent_list()

    def update_table(self):
        """Đổ dữ liệu từ CSV vào bảng Treeview."""
        if not self.tree:
            return
        for row in self.tree.get_children():
            self.tree.delete(row)
        if not os.path.exists(ATTENDANCE_FILE):
            return
        try:
            with open(ATTENDANCE_FILE, newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    self.tree.insert("", "end", values=(row.get("Name", ""), row.get("Time", "")))
        except Exception as err:
            messagebox.showerror("Thong bao", f"Khong doc duoc file diem danh: {err}")
            return

        self.refresh_history()
        self.refresh_absent_list()

    def refresh_history(self):
        """Hiển thị thống kê tổng quan và 3 lượt mới nhất."""
        if not os.path.exists(ATTENDANCE_FILE):
            self.history_var.set("Chua co du lieu diem danh.")
            return
        try:
            with open(ATTENDANCE_FILE, newline="", encoding="utf-8") as csvfile:
                reader = list(csv.DictReader(csvfile))
        except Exception as err:
            self.history_var.set(f"Khong doc du lieu: {err}")
            return
        if not reader:
            self.history_var.set("Chua co du lieu diem danh.")
            return
        total = len(reader)
        last_entries = reader[-3:]
        lines = [f"Tong so luot: {total}", "Gan nhat:"]
        for row in reversed(last_entries):
            lines.append(f"- {row.get('Name','')} @ {row.get('Time','')}")
        self.history_var.set("\n".join(lines))

    def clear_history(self):
        if not os.path.exists(ATTENDANCE_FILE):
            messagebox.showinfo("Thong bao", "Khong co du lieu de xoa.")
            return
        confirm = messagebox.askyesno("Xac nhan", "Ban chac chan muon xoa toan bo lich su diem danh?")
        if not confirm:
            return
        try:
            os.remove(ATTENDANCE_FILE)
        except Exception as err:
            messagebox.showerror("Thong bao", f"Khong xoa duoc file: {err}")
            return
        self.logged_names.clear()
        self.update_table()
        self.refresh_history()
        self.refresh_absent_list()
        messagebox.showinfo("Thong bao", "Da xoa lich su diem danh.")

    def view_attendance(self):
        self.update_table()
        self.refresh_history()
        messagebox.showinfo("Thong bao", "Da cap nhat danh sach diem danh.")

    def _load_logged_names(self):
        if not os.path.exists(ATTENDANCE_FILE):
            return set()
        try:
            with open(ATTENDANCE_FILE, newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                return {row.get("Name", "") for row in reader if row.get("Name")}
        except Exception:
            return set()

    def _dataset_students(self):
        """Trả về danh sách thư mục sinh viên trong datasets/."""
        if not os.path.exists(DATASET_PATH):
            return []
        names = []
        for entry in sorted(os.listdir(DATASET_PATH)):
            path = os.path.join(DATASET_PATH, entry)
            if os.path.isdir(path):
                names.append(entry)
        return names

    def refresh_absent_list(self):
        """Cập nhật danh sách vắng nếu cửa sổ đang mở."""
        if not self.absent_tree or not self.absent_tree.winfo_exists():
            return
        for row in self.absent_tree.get_children():
            self.absent_tree.delete(row)

        students = self._dataset_students()
        absent = [name for name in students if name not in self.logged_names]
        for name in absent:
            self.absent_tree.insert("", "end", values=(name,))

        summary = f"Chua diem danh: {len(absent)} / {len(students)}"
        self.absent_summary_var.set(summary)

    def open_absent_window(self):
        """Mở cửa sổ hiển thị danh sách sinh viên chưa điểm danh."""
        if self.absent_window and self.absent_window.winfo_exists():
            self.absent_window.lift()
            self.refresh_absent_list()
            return

        self.absent_window = tk.Toplevel(self.root)
        self.absent_window.title("Danh sach vang")
        self.absent_window.geometry("320x400")
        self.absent_window.resizable(False, False)
        self.absent_window.protocol("WM_DELETE_WINDOW", self._close_absent_window)

        tk.Label(
            self.absent_window,
            text="Sinh vien chua diem danh",
            font=("Arial", 12, "bold"),
        ).pack(pady=(8, 4))

        self.absent_tree = ttk.Treeview(self.absent_window, columns=("Name",), show="headings", height=12)
        self.absent_tree.heading("Name", text="Sinh vien")
        self.absent_tree.column("Name", width=260)
        absent_scroll = ttk.Scrollbar(self.absent_window, orient="vertical", command=self.absent_tree.yview)
        self.absent_tree.configure(yscrollcommand=absent_scroll.set)
        self.absent_tree.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=(0, 8))
        absent_scroll.pack(side="right", fill="y", padx=(0, 8), pady=(0, 8))

        tk.Label(
            self.absent_window,
            textvariable=self.absent_summary_var,
            anchor="w",
            font=("Arial", 10),
        ).pack(fill="x", padx=8, pady=(0, 8))

        self.refresh_absent_list()

    def _close_absent_window(self):
        if self.absent_window and self.absent_window.winfo_exists():
            self.absent_window.destroy()
        self.absent_window = None
        self.absent_tree = None

    # ------------------ Enrollment window ------------------
    def open_enroll_window(self):
        """Mở cửa sổ ghi danh nếu camera điểm danh đang tắt."""
        if self.video_running:
            messagebox.showinfo("Thong bao", "Vui long tat camera diem danh truoc.")
            return
        if self.enroll_window and self.enroll_window.winfo_exists():
            self.enroll_window.lift()
            return

        self.enroll_window = tk.Toplevel(self.root)
        self.enroll_window.title("Them thanh vien")
        self.enroll_window.geometry("640x520")
        self.enroll_window.resizable(False, False)
        self.enroll_window.protocol("WM_DELETE_WINDOW", self._close_enroll_window)

        tk.Label(
            self.enroll_window,
            text="Nhap ten thanh vien va nhan 'Bat dau ghi' de thu thap khuon mat.",
            wraplength=580,
        ).pack(pady=8)

        form = tk.Frame(self.enroll_window)
        form.pack(fill="x", padx=12, pady=(0, 8))
        tk.Label(form, text="Ten thanh vien:").pack(anchor="w")
        self.enroll_name_var = tk.StringVar()
        tk.Entry(form, textvariable=self.enroll_name_var).pack(fill="x", pady=4)

        button_row = tk.Frame(self.enroll_window)
        button_row.pack(pady=6)
        self.enroll_status_var = tk.StringVar(value=ENROLL_DEFAULT_MESSAGE)
        tk.Button(
            button_row,
            text="Bat dau ghi",
            bg="#27AE60",
            fg="white",
            command=self._start_enrollment_capture,
        ).pack(side="left", padx=6)
        tk.Button(
            button_row,
            text="Dung",
            bg="#E67E22",
            fg="white",
            command=self._stop_enrollment_capture,
        ).pack(side="left", padx=6)

        self.enroll_video_label = tk.Label(
            self.enroll_window,
            width=600,
            height=360,
            bg="#000000",
            fg="#BDC3C7",
            wraplength=420,
            justify="center",
        )
        self.enroll_video_label.pack(padx=12, pady=4, fill="both", expand=True)
        tk.Label(self.enroll_window, textvariable=self.enroll_status_var, wraplength=580).pack(pady=(0, 8))

    def _start_enrollment_capture(self):
        """Mở camera thu thập ảnh khuôn mặt cho thành viên mới."""
        if self.enroll_active:
            return
        if not self.enroll_name_var:
            return
        name = self.enroll_name_var.get().strip()
        if not name:
            messagebox.showinfo("Thong bao", "Vui long nhap ten truoc.")
            return

        safe_name = self._sanitize_folder_name(name)
        target_dir = os.path.join(DATASET_PATH, safe_name)
        os.makedirs(target_dir, exist_ok=True)

        cap = self._create_capture()
        if cap is None:
            messagebox.showerror("Thong bao", "Khong mo duoc camera.")
            return
        cap.set(cv2.CAP_PROP_FPS, ENROLL_FPS)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.enroll_cap = cap
        self.enroll_active = True
        self.enroll_target_dir = target_dir
        self.enroll_start_time = time.time()
        self.enroll_saved = 0
        if self.enroll_status_var:
            self.enroll_status_var.set(f"Dang ghi du lieu cho {safe_name}...")
        self._update_enrollment_video()

    def _update_enrollment_video(self):
        """Đọc frame trong chế độ ghi danh và lưu từng khuôn mặt ra file."""
        if not self.enroll_active or self.enroll_cap is None:
            return
        ret, frame = self.enroll_cap.read()
        if not ret:
            self._finish_enrollment("Khong doc duoc camera.", success=False)
            return

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.facecascade.detectMultiScale(gray, 1.1, 4)

        for idx, (x, y, w, h) in enumerate(faces):
            face_img = frame[y : y + h, x : x + w]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = os.path.join(self.enroll_target_dir, f"{timestamp}_{idx}.jpg")
            try:
                saved_ok = cv2.imwrite(filename, face_img)
                if saved_ok:
                    self.enroll_saved += 1
            except Exception:
                pass
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        remaining = ENROLL_DURATION - (time.time() - self.enroll_start_time)
        if remaining <= 0:
            self._finish_enrollment(f"Da luu {self.enroll_saved} anh.")
            return

        status_text = f"Dang ghi... con {remaining:.1f}s | Da luu {self.enroll_saved} anh."
        if self.enroll_status_var:
            self.enroll_status_var.set(status_text)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb_frame))
        if self.enroll_video_label:
            self.enroll_video_label.imgtk = imgtk
            self.enroll_video_label.configure(image=imgtk, text="")

        delay_ms = int(1000 / ENROLL_FPS)
        self.root.after(delay_ms, self._update_enrollment_video)

    def _stop_enrollment_capture(self):
        if self.enroll_active:
            self._finish_enrollment("Da dung qua trinh ghi hinh.", success=False)

    def _finish_enrollment(self, message, success=True):
        self.enroll_active = False
        if self.enroll_cap:
            self.enroll_cap.release()
            self.enroll_cap = None
        target_dir = self.enroll_target_dir
        self.enroll_target_dir = None
        if self.enroll_status_var:
            final = message
            if success and target_dir:
                final = f"{message}\nThu muc: {target_dir}"
            self.enroll_status_var.set(final)
        new_folder = os.path.basename(target_dir) if success and target_dir else None
        if success:
            messagebox.showinfo("Thong bao", message)
            if self.enroll_saved > 0:
                self._reload_embeddings_async(new_folder=new_folder)
        elif "Khong doc duoc camera" in message:
            messagebox.showerror("Thong bao", message)

    def _close_enroll_window(self):
        self._stop_enrollment_capture()
        if self.enroll_window and self.enroll_window.winfo_exists():
            self.enroll_window.destroy()
        self.enroll_window = None
        self.enroll_status_var = None
        self.enroll_name_var = None
        self.enroll_video_label = None

    def _reload_embeddings_async(self, new_folder=None):
        """Refresh DATASET_EMBEDDINGS sau khi thêm thành viên mới."""
        def task():
            self.embeddings_ready.clear()
            self.root.after(0, lambda: self._update_status("Dang cap nhat du lieu nhan dien...", force=True))
            if not self.video_running:
                self.root.after(0, lambda: self.start_btn.configure(state="disabled"))
            try:
                if new_folder:
                    append_embeddings_for_folder(new_folder)
                else:
                    build_dataset_embeddings()
                success = True
            except Exception as err:
                print("Khong the cap nhat embeddings:", err)
                success = False
            finally:
                self.embeddings_ready.set()
            def finish():
                if not self.video_running:
                    self.start_btn.configure(state="normal")
                if success:
                    self._update_status("Du lieu nhan dien da cap nhat.", force=True)
                    self.refresh_absent_list()
                else:
                    self._update_status("Khong cap nhat duoc du lieu nhan dien.", force=True)
            self.root.after(0, finish)

        threading.Thread(target=task, daemon=True).start()

    def _sanitize_folder_name(self, name):
        """Chuẩn hóa tên thư mục (loại dấu và ký tự đặc biệt)."""
        cleaned = "".join(ch if (ch.isalnum() or ch in {" ", "-", "_"}) else " " for ch in name)
        condensed = "_".join(part for part in cleaned.split() if part)
        sanitized = condensed.strip("_")
        return sanitized or "unknown_member"

    def on_close(self):
        self.stop_recognition()
        self._close_enroll_window()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = AttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
