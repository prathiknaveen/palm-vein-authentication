import cv2
import numpy as np
import tflite_runtime.interpreter as tflite

# =========================
# LOAD TFLITE MODEL
# =========================
interpreter = tflite.Interpreter(model_path="palm_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model expects shape:", input_details[0]['shape'])  # Debug

classes = ["left", "right"]
img_size = 128

# =========================
# PREPROCESS FUNCTION
# =========================
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (img_size, img_size))
    gray = gray / 255.0

    # ✅ Correct shape → (1, 128, 128)
    gray = np.expand_dims(gray, axis=0).astype(np.float32)
    return gray

# =========================
# LOAD IMAGE
# =========================
img_path = "pic.jpg"
img = cv2.imread(img_path)

if img is None:
    print("❌ Image not found!")
    exit()

# =========================
# RUN INFERENCE
# =========================
input_data = preprocess(img)

print("Input shape given:", input_data.shape)  # Debug

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])

# =========================
# RESULT
# =========================
pred_index = np.argmax(output)

# Handle both output shapes safely
if len(output.shape) == 1:
    confidence = output[pred_index]
else:
    confidence = output[0][pred_index]

result = classes[pred_index]

print("✅ Prediction:", result)
print("✅ Confidence:", float(confidence))

# =========================
# DISPLAY RESULT
# =========================
cv2.putText(img,
            f"{result} ({float(confidence):.2f})",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2)

cv2.imshow("Palm Detection", img)

while True:
    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC
        break

cv2.destroyAllWindows()
