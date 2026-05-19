"""
Standalone Face Recognition Desktop App
Requires: opencv-contrib-python, numpy, Pillow
Run:  python app.py
"""

import os
import pickle
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(__file__), "face_data")
LABELS_FILE = os.path.join(DATA_DIR, "labels.pkl")
MODEL_FILE = os.path.join(DATA_DIR, "lbph_model.xml")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

FRAME_W, FRAME_H = 640, 480
CONFIDENCE_THRESHOLD = 70   # lower = stricter match (LBPH distance)


# ---------------------------------------------------------------------------
# Face database helpers
# ---------------------------------------------------------------------------

def load_labels() -> dict:
    if os.path.exists(LABELS_FILE):
        with open(LABELS_FILE, "rb") as f:
            return pickle.load(f)
    return {}   # {label_id: name}


def save_labels(labels: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(LABELS_FILE, "wb") as f:
        pickle.dump(labels, f)


def load_recognizer():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if os.path.exists(MODEL_FILE):
        recognizer.read(MODEL_FILE)
        return recognizer
    return None


def save_recognizer(recognizer) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    recognizer.write(MODEL_FILE)


def retrain(face_images: list, face_labels: list):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(face_images, np.array(face_labels))
    save_recognizer(recognizer)
    return recognizer


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class FaceRecogApp(tk.Tk):
    """
    Tkinter desktop app for face enrolment and real-time recognition.

    Naming note: this class intentionally avoids `_register` as a method
    name to prevent the tkinter-internal naming conflict
    (Misc._register is called internally by wm_protocol).
    """

    def __init__(self):
        super().__init__()
        self.title("Face Recognition System")
        self.resizable(False, False)

        # State
        self._cap: cv2.VideoCapture | None = None
        self._running = False
        self._mode = "idle"          # idle | enroll | recognize
        self._enroll_name: str = ""
        self._enroll_frames: list = []
        self._enroll_target = 30     # frames to capture per person

        self._labels: dict = load_labels()          # {id: name}
        self._recognizer = load_recognizer()
        self._detector = cv2.CascadeClassifier(CASCADE_PATH)

        self._lock = threading.Lock()
        self._current_frame = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._open_camera()
        self._poll_frame()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Video canvas
        self._canvas = tk.Canvas(self, width=FRAME_W, height=FRAME_H, bg="black")
        self._canvas.grid(row=0, column=0, columnspan=3, padx=8, pady=8)

        # Buttons
        btn_cfg = {"width": 18, "pady": 6}
        self._btn_enroll = tk.Button(
            self, text="Enroll New Face",
            command=self._start_enroll, bg="#2196F3", fg="white", **btn_cfg
        )
        self._btn_enroll.grid(row=1, column=0, padx=8, pady=4)

        self._btn_recognize = tk.Button(
            self, text="Start Recognition",
            command=self._toggle_recognition, bg="#4CAF50", fg="white", **btn_cfg
        )
        self._btn_recognize.grid(row=1, column=1, padx=8, pady=4)

        self._btn_clear = tk.Button(
            self, text="Clear All Faces",
            command=self._clear_database, bg="#f44336", fg="white", **btn_cfg
        )
        self._btn_clear.grid(row=1, column=2, padx=8, pady=4)

        # Progress bar (enrolment)
        self._progress_var = tk.IntVar(value=0)
        self._progress = ttk.Progressbar(
            self, variable=self._progress_var, maximum=self._enroll_target, length=FRAME_W
        )
        self._progress.grid(row=2, column=0, columnspan=3, padx=8, pady=2)

        # Status label
        self._status_var = tk.StringVar(value="Ready – open camera to begin.")
        self._status_lbl = tk.Label(
            self, textvariable=self._status_var,
            font=("Helvetica", 11), anchor="w", width=60
        )
        self._status_lbl.grid(row=3, column=0, columnspan=3, padx=8, pady=(2, 8))

        # Enrolled persons list
        frame_list = tk.LabelFrame(self, text="Enrolled Persons", padx=6, pady=6)
        frame_list.grid(row=4, column=0, columnspan=3, padx=8, pady=(0, 8), sticky="ew")

        self._person_listbox = tk.Listbox(frame_list, height=5, width=70)
        self._person_listbox.pack(fill="both", expand=True)
        self._refresh_person_list()

    # ------------------------------------------------------------------
    # Camera management
    # ------------------------------------------------------------------

    def _open_camera(self):
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera (index 0).")
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self._running = True
        self._set_status("Camera ready.")

    def _poll_frame(self):
        """Read one frame, process it, and schedule the next read."""
        if self._running and self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                display = self._process_frame(frame)
                self._show_frame(display)
        # Schedule next poll regardless (so the UI stays alive even on error)
        self.after(30, self._poll_frame)

    def _show_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas.create_image(0, 0, anchor="nw", image=img)
        self._canvas.image = img   # keep reference to avoid GC

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]

            if self._mode == "enroll":
                frame = self._handle_enroll_frame(frame, face_roi, x, y, w, h)

            elif self._mode == "recognize":
                frame = self._handle_recognize_frame(frame, face_roi, x, y, w, h)

            else:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 200), 2)

        return frame

    # ------------------------------------------------------------------
    # Enrolment
    # ------------------------------------------------------------------

    def _start_enroll(self):
        name = simpledialog.askstring(
            "Enrol Face", "Enter person's name:", parent=self
        )
        if not name or not name.strip():
            return
        self._enroll_name = name.strip()
        self._enroll_frames = []
        self._mode = "enroll"
        self._progress_var.set(0)
        self._set_status(f"Enrolling '{self._enroll_name}' – look at the camera…")

    def _handle_enroll_frame(self, frame, face_roi, x, y, w, h) -> np.ndarray:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 165, 0), 2)
        self._enroll_frames.append(cv2.resize(face_roi, (100, 100)))
        self._progress_var.set(len(self._enroll_frames))

        remaining = self._enroll_target - len(self._enroll_frames)
        cv2.putText(
            frame, f"Capturing… {remaining} left",
            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2
        )

        if len(self._enroll_frames) >= self._enroll_target:
            self._finish_enroll()
        return frame

    def _finish_enroll(self):
        self._mode = "idle"
        name = self._enroll_name
        frames = list(self._enroll_frames)
        self._enroll_frames = []

        # Assign a new integer label
        new_id = max(self._labels.keys(), default=-1) + 1
        self._labels[new_id] = name
        save_labels(self._labels)

        # Collect ALL existing labelled images + new ones and retrain
        existing_images, existing_labels = self._load_all_saved_faces()
        new_labels = [new_id] * len(frames)
        all_images = existing_images + frames
        all_labels = existing_labels + new_labels

        # Persist the new face images
        person_dir = os.path.join(DATA_DIR, str(new_id))
        os.makedirs(person_dir, exist_ok=True)
        for i, img in enumerate(frames):
            cv2.imwrite(os.path.join(person_dir, f"{i}.jpg"), img)

        self._recognizer = retrain(all_images, all_labels)
        self._refresh_person_list()
        self._set_status(f"'{name}' enrolled successfully with {len(frames)} samples.")
        messagebox.showinfo("Done", f"'{name}' has been enrolled.")

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------

    def _toggle_recognition(self):
        if self._mode == "recognize":
            self._mode = "idle"
            self._btn_recognize.config(text="Start Recognition", bg="#4CAF50")
            self._set_status("Recognition stopped.")
        else:
            if self._recognizer is None:
                messagebox.showwarning(
                    "No Faces", "No faces enrolled yet. Please enrol at least one person first."
                )
                return
            self._mode = "recognize"
            self._btn_recognize.config(text="Stop Recognition", bg="#FF9800")
            self._set_status("Recognition active – point camera at a known face.")

    def _handle_recognize_frame(self, frame, face_roi, x, y, w, h) -> np.ndarray:
        face_resized = cv2.resize(face_roi, (100, 100))
        label_id, confidence = self._recognizer.predict(face_resized)

        if confidence < CONFIDENCE_THRESHOLD:
            name = self._labels.get(label_id, "Unknown")
            color = (0, 255, 0)
            text = f"{name} ({confidence:.1f})"
        else:
            name = "Unknown"
            color = (0, 0, 255)
            text = f"Unknown ({confidence:.1f})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame, text,
            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )
        self._set_status(f"Detected: {name}  (confidence distance: {confidence:.1f})")
        return frame

    # ------------------------------------------------------------------
    # Database management
    # ------------------------------------------------------------------

    def _load_all_saved_faces(self):
        images, labels = [], []
        for label_id in self._labels:
            person_dir = os.path.join(DATA_DIR, str(label_id))
            if not os.path.isdir(person_dir):
                continue
            for fname in os.listdir(person_dir):
                img = cv2.imread(os.path.join(person_dir, fname), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
                    labels.append(label_id)
        return images, labels

    def _clear_database(self):
        if not messagebox.askyesno(
            "Confirm", "Delete ALL enrolled faces? This cannot be undone."
        ):
            return
        import shutil
        if os.path.isdir(DATA_DIR):
            shutil.rmtree(DATA_DIR)
        self._labels = {}
        self._recognizer = None
        self._mode = "idle"
        self._refresh_person_list()
        self._btn_recognize.config(text="Start Recognition", bg="#4CAF50")
        self._set_status("All face data cleared.")

    def _refresh_person_list(self):
        self._person_listbox.delete(0, tk.END)
        if not self._labels:
            self._person_listbox.insert(tk.END, "(no persons enrolled yet)")
            return
        for label_id, name in sorted(self._labels.items()):
            person_dir = os.path.join(DATA_DIR, str(label_id))
            count = len(os.listdir(person_dir)) if os.path.isdir(person_dir) else 0
            self._person_listbox.insert(tk.END, f"  {name}  [{count} samples]")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_status(self, msg: str):
        self._status_var.set(msg)

    def _on_close(self):
        self._running = False
        self._mode = "idle"
        if self._cap:
            self._cap.release()
        self.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = FaceRecogApp()
    app.mainloop()
