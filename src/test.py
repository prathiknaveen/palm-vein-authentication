"""
Run the Keras model on one image (PC).

Combines the CNN prediction with a simple geometry check: if the CNN is
less than 70% confident, the brightness-distribution check decides.

Usage:
    python src/test.py --image images/l.jpg --model palm_model.h5
"""
import argparse
import sys

import cv2
import numpy as np
from tensorflow import keras

from preprocess import CLASSES, preprocess


def geometry_check(img):
    """Compare mean brightness of the left and right halves of the image."""
    h, w = img.shape[:2]
    left_part, right_part = img[:, :w // 2], img[:, w // 2:]
    return "left" if np.mean(left_part) > np.mean(right_part) else "right"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="images/l.jpg")
    ap.add_argument("--model", default="palm_model.h5")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Image not found: {args.image}")

    model = keras.models.load_model(args.model)

    proc = preprocess(img).astype(np.float32) / 255.0
    pred = model.predict(np.array([proc]))
    idx = int(np.argmax(pred))
    cnn_result, confidence = CLASSES[idx], float(pred[0][idx])
    print(f"CNN Prediction: {cnn_result} ({confidence:.2f})")

    geo_result = geometry_check(img)
    print("Geometry Prediction:", geo_result)

    final = cnn_result if confidence > args.threshold else geo_result
    print("Final Prediction:", final)

    if not args.no_display:
        cv2.putText(img, final, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Result", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
