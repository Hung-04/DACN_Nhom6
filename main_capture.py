import sys
import os
import cv2
import numpy as np
import time
from keras.models import load_model
from pygame import mixer
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFrame
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QTimer, Qt

# ==========================
# 1️⃣ INIT MODEL + SOUND
# ==========================
mixer.init()
sound = mixer.Sound('alarm.wav')
model = load_model('models/cnncat2.keras')
class_labels = ['Close', 'Open']

face_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_frontalface_alt.xml')
leye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_lefteye_2splits.xml')
reye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_righteye_2splits.xml')

# ==========================
# 2️⃣ APP CLASS
# ==========================
class DrowsinessApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🚗 Driver Drowsiness Detection (CNNCat2)")
        self.setGeometry(200, 100, 900, 600)
        self.setStyleSheet("background-color: #2e2e2e;")

        # Video display
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFrameStyle(QFrame.Panel | QFrame.Sunken)
        self.video_label.setStyleSheet("border: 2px solid #555;")

        # State label
        self.state_label = QLabel("State: Idle")
        self.state_label.setAlignment(Qt.AlignCenter)
        self.state_label.setFont(QFont("Arial", 18, QFont.Bold))
        self.state_label.setStyleSheet("color: white; background-color: gray; padding: 8px; border-radius: 5px;")

        # Buttons
        self.start_btn = QPushButton("Start Detection")
        self.start_btn.clicked.connect(self.start_detection)
        self.start_btn.setStyleSheet("background-color: #4CAF50; color: white; font-size: 16px; padding: 6px; border-radius: 5px;")

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.stop_btn.setStyleSheet("background-color: #f44336; color: white; font-size: 16px; padding: 6px; border-radius: 5px;")

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)

        layout = QVBoxLayout()
        layout.addWidget(self.video_label, stretch=3)
        layout.addWidget(self.state_label)
        layout.addLayout(btn_layout)
        self.setLayout(layout)

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # Variables
        self.cap = None
        self.score = 0
        self.thicc = 2
        self.snapshot_dir = "snapshots"
        os.makedirs(self.snapshot_dir, exist_ok=True)

    # ==========================
    # 3️⃣ PROCESS FRAME
    # ==========================
    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        left_eye = leye_cascade.detectMultiScale(gray)
        right_eye = reye_cascade.detectMultiScale(gray)

        state = "Alert"
        lpred = [99]
        rpred = [99]

        # Detect right eye
        for (x, y, w, h) in right_eye:
            r_eye = gray[y:y+h, x:x+w]
            r_eye = cv2.resize(r_eye, (24, 24)) / 255.0
            r_eye = r_eye.reshape(1, 24, 24, 1)
            pred = model.predict(r_eye, verbose=0)
            rpred = np.argmax(pred, axis=1)
            break

        # Detect left eye
        for (x, y, w, h) in left_eye:
            l_eye = gray[y:y+h, x:x+w]
            l_eye = cv2.resize(l_eye, (24, 24)) / 255.0
            l_eye = l_eye.reshape(1, 24, 24, 1)
            pred = model.predict(l_eye, verbose=0)
            lpred = np.argmax(pred, axis=1)
            break

        # State logic
        if rpred[0] == 0 and lpred[0] == 0:
            self.score += 1
            state = "Sleepy"
        else:
            self.score = max(0, self.score - 1)
            state = "Alert"

        # Alarm logic
        if self.score > 15:
            if not mixer.get_busy():
                sound.play()
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), self.thicc)
            self.thicc = self.thicc + 2 if self.thicc < 16 else 2

        # Update GUI state
        color = "#4CAF50" if state == "Alert" else "#f44336"
        self.state_label.setText(f"State: {state}")
        self.state_label.setStyleSheet(f"color: white; background-color: {color}; padding: 8px; border-radius: 5px;")

        # Overlay text
        cv2.putText(frame, f'State: {state}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(frame, f'Score: {self.score}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        # Convert frame to Qt format
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img))

        # Save log
        with open("drowsiness_log.csv", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{state},{self.score}\n")

    # ==========================
    # 4️⃣ CAMERA CONTROL
    # ==========================
    def start_detection(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)
        self.score = 0
        self.state_label.setText("State: Detecting...")

    def stop_detection(self):
        self.timer.stop()
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                filename = os.path.join(
                    self.snapshot_dir,
                    f"snapshot_{time.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                )
                cv2.imwrite(filename, frame)
            self.cap.release()
            self.cap = None
        self.video_label.clear()
        self.state_label.setText("State: Stopped")
        self.score = 0

# ==========================
# 5️⃣ RUN APP
# ==========================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = DrowsinessApp()
    win.show()
    sys.exit(app.exec_())
