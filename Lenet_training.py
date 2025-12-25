import os
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras import Input
from tensorflow.keras.layers import (
    Dropout,
    Conv2D,
    Flatten,
    Dense,
    AveragePooling2D
)

# ============================
# 1️⃣ HÀM TẠO GENERATOR
# ============================
def generator(
    dir,
    gen=ImageDataGenerator(rescale=1.0 / 255),
    shuffle=True,
    batch_size=1,
    target_size=(24, 24),
    class_mode="categorical",
):
    return gen.flow_from_directory(
        dir,
        batch_size=batch_size,
        shuffle=shuffle,
        color_mode="grayscale",
        class_mode=class_mode,
        target_size=target_size,
    )

# ============================
# 2️⃣ CẤU HÌNH BATCH & KÍCH THƯỚC ẢNH
# ============================
BS = 32
TS = (24, 24)

# ============================
# 3️⃣ TẠO DỮ LIỆU TRAIN & VALIDATION
# ============================
train_batch = generator("dataset/train", shuffle=True, batch_size=BS, target_size=TS)
valid_batch = generator("dataset/test", shuffle=True, batch_size=BS, target_size=TS)

SPE = int(np.ceil(len(train_batch.classes) / BS))
VS = int(np.ceil(len(valid_batch.classes) / BS))


# ============================
# 4️⃣ XEM THỬ 1 BATCH
# ============================
img, labels = next(train_batch)
print("Image shape:", img.shape)

# ============================
# 5️⃣ MÔ HÌNH LENET-5
# ============================
lenet_model = Sequential([
    # Layer 1: Convolution + ReLU
    Input(shape=(24, 24, 1)),  # ✅ thêm Input ở đây
    Conv2D(6, kernel_size=(5, 5), activation='relu', padding='same'),
    # Pooling 1
    AveragePooling2D(pool_size=(2,2)),

    # Layer 2: Convolution + ReLU
    Conv2D(16, kernel_size=(5,5), activation='relu'),
    # Pooling 2
    AveragePooling2D(pool_size=(2,2)),

    # Flatten + Fully Connected
    Flatten(),
    Dense(120, activation='relu'),
    Dense(84, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')  # 4 lớp đầu ra (tùy thuộc số lớp của bạn)
])

lenet_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

lenet_model.summary()

# ============================
# 6️⃣ HUẤN LUYỆN MÔ HÌNH
# ============================
history = lenet_model.fit(
    train_batch,
    validation_data=valid_batch,
    epochs=50,
    steps_per_epoch=SPE,
    validation_steps=VS,
)

# ============================
# 7️⃣ ĐÁNH GIÁ MÔ HÌNH
# ============================
val_loss, val_acc = lenet_model.evaluate(valid_batch)
print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

# ============================
# 8️⃣ LƯU MÔ HÌNH
# ============================
os.makedirs("models", exist_ok=True)
lenet_model.save("models/lenet5_model.keras", overwrite=True)

# ============================
# 9️⃣ VẼ BIỂU ĐỒ HUẤN LUYỆN
# ============================
plt.figure(figsize=(12, 5))

# Độ chính xác
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('LeNet-5 Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Hàm mất mát
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('LeNet-5 Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
