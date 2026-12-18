import tkinter as tk
from tkinter import messagebox
import time
import cv2

from camera import open_camera, read_frame, release_camera
from db import add_user, list_users, log_attendance, recent_attendance
from face_model import save_face_samples, train_model, load_model, predict_user_id, CONFIDENCE_THRESHOLD

class AttendanceUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Face Attendance (OpenCV)")
        self.root.geometry("760x480")

        self.status_var = tk.StringVar(value="Ready")
        self.model_var = tk.StringVar(value="Model: not trained")

        self._build_layout()

        self.recognizer = load_model()
        if self.recognizer:
            self.model_var.set("Model: loaded")
        self.cap = None

    def _build_layout(self):
        header = tk.Label(self.root, text="Face Recognition Attendance", font=("Arial", 16, "bold"))
        header.pack(pady=10)

        top = tk.Frame(self.root)
        top.pack(fill="x", padx=12)

        tk.Label(top, text="Name:").pack(side="left")
        self.name_entry = tk.Entry(top, width=30)
        self.name_entry.pack(side="left", padx=8)

        tk.Button(top, text="Enroll User", command=self.enroll_user).pack(side="left", padx=6)
        tk.Button(top, text="Train Model", command=self.train).pack(side="left", padx=6)
        tk.Button(top, text="Mark Attendance", command=self.mark_attendance).pack(side="left", padx=6)

        info = tk.Frame(self.root)
        info.pack(fill="x", padx=12, pady=8)

        tk.Label(info, textvariable=self.model_var).pack(side="left")
        tk.Label(info, text="   ").pack(side="left")
        tk.Label(info, textvariable=self.status_var).pack(side="left")

        body = tk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=12, pady=8)

        left = tk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(body)
        right.pack(side="right", fill="both", expand=True)

        tk.Label(left, text="Registered Users", font=("Arial", 12, "bold")).pack(anchor="w")
        self.users_list = tk.Listbox(left, height=12)
        self.users_list.pack(fill="both", expand=True)

        tk.Button(left, text="Refresh Users", command=self.refresh_users).pack(pady=6)

        tk.Label(right, text="Recent Attendance", font=("Arial", 12, "bold")).pack(anchor="w")
        self.att_list = tk.Listbox(right, height=12)
        self.att_list.pack(fill="both", expand=True)

        tk.Button(right, text="Refresh Attendance", command=self.refresh_attendance).pack(pady=6)

        self.refresh_users()
        self.refresh_attendance()

    def _set_status(self, msg: str):
        self.status_var.set(msg)
        self.root.update_idletasks()

    def refresh_users(self):
        self.users_list.delete(0, tk.END)
        for uid, name in list_users():
            self.users_list.insert(tk.END, f"{uid} - {name}")

    def refresh_attendance(self):
        self.att_list.delete(0, tk.END)
        for ts, name in recent_attendance(limit=12):
            self.att_list.insert(tk.END, f"{ts} - {name}")

    def _capture_frames(self, seconds: int = 8, fps: int = 8):
        """
        Captures frames for a short duration. Keeps it simple.
        """
        if self.cap is None:
            self.cap = open_camera(0)

        frames = []
        end = time.time() + seconds
        delay = 1.0 / max(fps, 1)

        while time.time() < end:
            frame = read_frame(self.cap)
            if frame is None:
                continue

            frames.append(frame)

            # show preview window (lightweight feedback)
            cv2.imshow("Capture (press Q to stop)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

            time.sleep(delay)

        cv2.destroyAllWindows()
        return frames

    def enroll_user(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Missing name", "Enter a name to enroll.")
            return

        user_id = add_user(name)
        self._set_status(f"Enrolling {name} (id={user_id}) — look at the camera")

        try:
            frames = self._capture_frames(seconds=10, fps=8)
            saved = save_face_samples(user_id, frames, max_samples=25)
        finally:
            self._cleanup_camera()

        if saved < 10:
            messagebox.showwarning("Low samples", f"Only saved {saved} face samples. Try enrolling again in better lighting.")
        else:
            messagebox.showinfo("Enrolled", f"Saved {saved} face samples for {name}.")

        self.refresh_users()
        self._set_status("Ready")

    def train(self):
        self._set_status("Training model...")
        try:
            path = train_model()
            self.recognizer = load_model()
            self.model_var.set("Model: trained")
            messagebox.showinfo("Training complete", f"Model saved: {path}")
        except Exception as e:
            messagebox.showerror("Training failed", str(e))
        finally:
            self._set_status("Ready")

    def mark_attendance(self):
        if not self.recognizer:
            messagebox.showerror("No model", "Train the model first.")
            return

        self._set_status("Marking attendance — look at the camera")
        try:
            if self.cap is None:
                self.cap = open_camera(0)

            # sample a few frames and take the best match
            best = None  # (user_id, conf)
            best_box = None

            for _ in range(35):
                frame = read_frame(self.cap)
                if frame is None:
                    continue

                uid, conf, box = predict_user_id(self.recognizer, frame, confidence_threshold=CONFIDENCE_THRESHOLD)
                if box:
                    x, y, w, h = box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                label = f"conf={conf:.1f}" if conf is not None else "no face"
                cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

                cv2.imshow("Mark Attendance (press Q to stop)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break

                if uid is not None:
                    if best is None or conf < best[1]:
                        best = (uid, conf)
                        best_box = box

            cv2.destroyAllWindows()

            if not best:
                messagebox.showwarning("No match", "Could not recognize a user. Try again in better lighting.")
                return

            user_id, conf = best
            log_attendance(user_id)
            self.refresh_attendance()
            messagebox.showinfo("Attendance marked", f"Marked attendance for user_id={user_id} (conf={conf:.1f})")

        finally:
            self._cleanup_camera()
            self._set_status("Ready")

    def _cleanup_camera(self):
        if self.cap is not None:
            release_camera(self.cap)
            self.cap = None