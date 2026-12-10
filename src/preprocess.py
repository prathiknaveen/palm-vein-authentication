"""Shared image preprocessing so training and inference see the same input."""
import cv2

IMG_SIZE = 128
CLASSES = ["left", "right"]


def preprocess(img):
    """BGR image -> 128x128 grayscale with histogram equalisation (uint8)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    gray = cv2.equalizeHist(gray)
    return gray
