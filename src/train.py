"""
Train the palm vein CNN.

Dataset layout (not included in this repo):
    train/
        left/   *.jpg
        right/  *.jpg

Usage:
    python src/train.py --data train --epochs 25 --out palm_model.h5
"""
import argparse
import os

import cv2
import numpy as np
from tensorflow import keras

from preprocess import IMG_SIZE, CLASSES, preprocess


def load_dataset(data_dir):
    data, labels = [], []
    for label, category in enumerate(CLASSES):
        path = os.path.join(data_dir, category)
        for img_name in os.listdir(path):
            img = cv2.imread(os.path.join(path, img_name))
            if img is None:
                continue
            data.append(preprocess(img))
            labels.append(label)
    data = np.array(data, dtype=np.float32) / 255.0
    return data, np.array(labels)


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE)),
        keras.layers.Reshape((IMG_SIZE, IMG_SIZE, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Conv2D(128, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="palm_model.h5")
    args = ap.parse_args()

    print("Loading dataset...")
    data, labels = load_dataset(args.data)
    print("Dataset shape:", data.shape)

    model = build_model()
    model.summary()
    print("Training...")
    model.fit(data, labels, epochs=args.epochs)
    model.save(args.out)
    print(f"Model saved to {args.out}")


if __name__ == "__main__":
    main()
