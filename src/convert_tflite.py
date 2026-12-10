"""
Convert the trained Keras model to TensorFlow Lite for the Raspberry Pi.

Usage:
    python src/convert_tflite.py --model palm_model.h5 --out models/palm_model.tflite
"""
import argparse

import tensorflow as tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="palm_model.h5")
    ap.add_argument("--out", default="models/palm_model.tflite")
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # smaller, faster on the Pi
    tflite_model = converter.convert()

    with open(args.out, "wb") as f:
        f.write(tflite_model)
    print(f"Conversion complete: {args.out}")


if __name__ == "__main__":
    main()
