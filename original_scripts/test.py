import cv2
import numpy as np
from tensorflow import keras

# LOAD MODEL
model = keras.models.load_model("palm_model.h5")

classes = ["left", "right"]
img_size = 128

# PREPROCESS
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (img_size, img_size))
    gray = cv2.equalizeHist(gray)
    return gray

# GEOMETRY CHECK FUNCTION
def geometry_check(img):
    h, w = img.shape[:2]

    left_part = img[:, :w//2]
    right_part = img[:, w//2:]

    # Compare brightness distribution
    if np.mean(left_part) > np.mean(right_part):
        return "left"
    else:
        return "right"

# LOAD IMAGE
img_path = "l.jpg"
img = cv2.imread(img_path)

if img is None:
    print("Image not found!")
    exit()

# CNN PREDICTION
proc = preprocess(img) / 255.0
pred = model.predict(np.array([proc]))

cnn_result = classes[np.argmax(pred)]
print("CNN Prediction:", cnn_result)

# GEOMETRY PREDICTION
geo_result = geometry_check(img)
print("Geometry Prediction:", geo_result)

# FINAL DECISION (SMART COMBINATION)
if pred[0][np.argmax(pred)] > 0.7:
    final = cnn_result
else:
    final = geo_result

print("Final Prediction:", final)

# DISPLAY
cv2.putText(img, final, (50,50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
