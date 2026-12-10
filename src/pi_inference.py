"""
Run the TFLite model on the Raspberry Pi.

Takes an image file, or captures a fresh frame from the NoIR camera with
--capture (needs picamera2 on Raspberry Pi OS Bookworm).

Usage:
    python3 src/pi_inference.py --image images/l.jpg
    python3 src/pi_inference.py --capture
"""
import argparse
import sys

import cv2
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:  # fall back to full TensorFlow if tflite_runtime is missing
    import tensorflow.lite as tflite

from preprocess import CLASSES, preprocess


def capture_frame(path="pic.jpg"):
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.start()
    cam.capture_file(path)
    cam.stop()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="capture.jpg")
    ap.add_argument("--model", default="models/palm_model.tflite")
    ap.add_argument("--capture", action="store_true", help="capture from the Pi camera first")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    if args.capture:
        args.image = capture_frame(args.image)

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Image not found: {args.image}")

    interpreter = tflite.Interpreter(model_path=args.model)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    # Same preprocessing as training (incl. histogram equalisation), shape (1, 128, 128)
    x = (preprocess(img).astype(np.float32) / 255.0)[np.newaxis, ...]
    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()
    output = interpreter.get_tensor(out["index"]).reshape(-1)

    idx = int(np.argmax(output))
    result, confidence = CLASSES[idx], float(output[idx])
    print(f"Prediction: {result}  Confidence: {confidence:.2f}")

    if not args.no_display:
        cv2.putText(img, f"{result} ({confidence:.2f})", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Palm Detection", img)
        while cv2.waitKey(1) & 0xFF != 27:  # ESC to quit
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
