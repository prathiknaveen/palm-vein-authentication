import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model("palm_model.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Optimization (important for Raspberry Pi)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

# Save
with open("palm_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Conversion complete!")
