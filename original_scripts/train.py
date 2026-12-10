import os
import cv2
import numpy as np
from tensorflow import keras

# SETTINGS
data_dir = "train"
img_size = 128
classes = ["left", "right"]

data = []
labels = []

# PREPROCESS
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (img_size, img_size))
    gray = cv2.equalizeHist(gray)
    return gray

print("Loading dataset...")

for label, category in enumerate(classes):
    path = os.path.join(data_dir, category)

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        processed = preprocess(img)
        data.append(processed)
        labels.append(label)

data = np.array(data) / 255.0
labels = np.array(labels)

print("Dataset shape:", data.shape)

# MODEL
model = keras.Sequential([
    keras.layers.Reshape((128,128,1), input_shape=(128,128)),

    keras.layers.Conv2D(32, (3,3), activation='relu'),
    keras.layers.MaxPooling2D(2,2),

    keras.layers.Conv2D(64, (3,3), activation='relu'),
    keras.layers.MaxPooling2D(2,2),

    keras.layers.Conv2D(128, (3,3), activation='relu'),
    keras.layers.MaxPooling2D(2,2),

    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(2, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Training...")
model.fit(data, labels, epochs=25)

model.save("palm_model.h5")
print("Model saved!")
