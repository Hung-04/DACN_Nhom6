import sys
import cv2
import numpy as np
from keras.models import load_model
from pygame import mixer
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFrame
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QTimer, Qt
import time
import os

# ==========================
# 1️⃣ INIT MODEL + SOUND
# ==========================
mixer.init()
sound = mixer.Sound('alarm.wav')
model = load_model('models/lenet5_model.keras')
class_labels = ['closed', 'open', 'yawn', 'no_yawn']

face_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_frontalface_alt.xml')
leye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_lefteye_2splits.xml')
reye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_righteye_2splits.xml')
mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# ==========================
# 2️⃣ APP CLASS
# ==========================
class DrowsinessApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🚗 Driver Drowsiness Detection (Lenet5)")
        self.setGeometry(200, 100, 900, 600)
        self.setStyleSheet("background-color: #2e2e2e;")

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFrameStyle(QFrame.Panel | QFrame.Sunken)
        self.video_label.setStyleSheet("border: 2px solid #555;")

        self.state_label = QLabel("State: Idle")
        self.state_label.setAlignment(Qt.AlignCenter)
        self.state_label.setFont(QFont("Arial", 18, QFont.Bold))
        self.state_label.setStyleSheet("color: white; background-color: gray; padding: 8px; border-radius: 5px;")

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

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.cap = None
        self.score = 0
        self.thicc = 2
        self.last_frame = None

        # Đảm bảo thư mục lưu ảnh tồn tại
        os.makedirs("snapshots", exist_ok=True)

    # ==========================
    # 3️⃣ PROCESS FRAME
    # ==========================
    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        self.last_frame = frame.copy()  # Lưu khung hình hiện tại để chụp khi dừng

        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        state = "Normal"
        eyes_closed = False
        is_yawning = False

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]

            left_eye = leye_cascade.detectMultiScale(roi_gray)
            right_eye = reye_cascade.detectMultiScale(roi_gray)
            mouth = mouth_cascade.detectMultiScale(roi_gray, 1.5, 11)

            eye_rois = []
            if len(left_eye) > 0:
                lx, ly, lw, lh = left_eye[0]
                eye_rois.append(cv2.resize(roi_gray[ly:ly+lh, lx:lx+lw], (24,24))/255.0)
            if len(right_eye) > 0:
                rx, ry, rw, rh = right_eye[0]
                eye_rois.append(cv2.resize(roi_gray[ry:ry+rh, rx:rx+rw], (24,24))/255.0)

            if eye_rois:
                batch = np.array(eye_rois).reshape(-1,24,24,1)
                preds = np.argmax(model.predict(batch, verbose=0), axis=1)
                eyes_closed = any(class_labels[p]=='closed' for p in preds)

            if len(mouth) > 0:
                mx, my, mw, mh = mouth[0]
                mouth_roi = cv2.resize(roi_gray[my:my+mh, mx:mx+mw], (24,24))/255.0
                pred = np.argmax(model.predict(mouth_roi.reshape(1,24,24,1), verbose=0), axis=1)[0]
                is_yawning = (class_labels[pred] == 'yawn')

        if eyes_closed or is_yawning:
            self.score += 1
            state = "Sleepy / Yawning"
        else:
            self.score = max(0, self.score-1)
            state = "Alert"

        if self.score > 15 and not mixer.get_busy():
            sound.play()
            cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0,0,255), self.thicc)
            self.thicc = 2 if self.thicc>16 else self.thicc+2

        color = "#4CAF50" if state == "Alert" else "#f44336"
        self.state_label.setText(f"State: {state}")
        self.state_label.setStyleSheet(f"color: white; background-color: {color}; padding: 8px; border-radius: 5px;")

        cv2.putText(frame, f'State: {state}', (10,30), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        cv2.putText(frame, f'Score: {self.score}', (10,70), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img))

        # Ghi log kết quả (append thay vì overwrite)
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
            # Lưu ảnh chụp cuối cùng vào thư mục snapshots/
            if self.last_frame is not None:
                timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"snapshots/snapshot_{timestamp}.jpg"
                cv2.imwrite(filename, self.last_frame)
                print(f"✅ Saved snapshot: {filename}")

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
