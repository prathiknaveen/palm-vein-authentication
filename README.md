# Palm Vein Authentication System

Contactless biometric recognition using **near-infrared (NIR) palm vein imaging**, a **CNN (TensorFlow/Keras)** and a **Raspberry Pi 3 Model B** with a NoIR camera.

> Engineering Clinics project, VIT-AP University, under the guidance of **Sucharitha M.**

| Left palm detected | Right palm detected |
|---|---|
| ![Left palm demo](images/demo_left_palm.jpg) | ![Right palm demo](images/demo_right_palm.jpg) |

*Live run: the vein pattern goes through preprocessing and the model labels the palm.*

---

## Why palm veins?

Passwords, PINs and access cards can be stolen or copied, and fingerprints sit on the skin surface where they can be lifted. Palm veins lie **under the skin**. Haemoglobin absorbs near-infrared light, so under IR illumination the veins show up darker than the surrounding tissue, which gives a pattern that is unique, internal and hard to fake.

## How it works

```
IR LEDs + NoIR camera  ->  Preprocessing (OpenCV)  ->  CNN (Keras)  ->  Decision
                           grayscale, 128x128,         3 conv blocks     CNN confidence > 0.7
                           histogram equalisation      + dense layers    else geometry check
```

1. **Image acquisition:** infrared LEDs light the palm and the Raspberry Pi NoIR camera captures the vein pattern.
2. **Preprocessing:** grayscale conversion, resizing to 128×128, histogram equalisation for contrast.
3. **Feature extraction and classification:** a 3-layer CNN (32 → 64 → 128 filters) followed by dense layers.
4. **Hybrid decision:** if the CNN is less than 70% confident, a brightness-distribution geometry check decides.
5. **Edge deployment:** the Keras model is converted to an optimised **TensorFlow Lite** model and runs on the Pi.

## Hardware

| Component | Purpose |
|---|---|
| Raspberry Pi 3 Model B | Processing unit |
| Raspberry Pi NoIR camera module | Captures the palm without an IR filter |
| Infrared LEDs | Light up the vein pattern |

## Repository structure

```
src/
  preprocess.py      shared preprocessing (used by every script)
  train.py           train the CNN on the dataset         (report: Train.py)
  test.py            CNN + geometry check on a PC         (report: test.py)
  convert_tflite.py  Keras -> TFLite conversion           (report: ras_train.py)
  pi_inference.py    TFLite inference on the Raspberry Pi (report: ras_test.py)
images/              demo screenshots
```

## Getting started

### 1. Train on a PC

```bash
pip install -r requirements.txt
# dataset: train/left/*.jpg and train/right/*.jpg
python src/train.py --data train --epochs 25
python src/test.py --image sample.jpg
python src/convert_tflite.py
```

### 2. Run on the Raspberry Pi

Copy `palm_model.tflite` and the `src/` folder to the Pi, then:

```bash
pip install -r requirements-pi.txt
python3 src/pi_inference.py --image pic.jpg
python3 src/pi_inference.py --capture      # capture straight from the NoIR camera
```

> The dataset and trained model files are not included (see `.gitignore`).

## Tech stack

Python · OpenCV · TensorFlow / Keras · TensorFlow Lite · Raspberry Pi OS · NumPy

## Current scope and future work

The trained model is a proof of concept. It tells **left-palm from right-palm vein images**, which shows that the capture, preprocessing, CNN and on-device inference work end to end. Next steps:

- Enrol individual users and match each person's vein pattern (true identity verification)
- A larger dataset for better accuracy
- Real-time cloud integration and an access-control front end
- Deployment in banks, hospitals and secure facilities

## Team

- Natalia Rakesh
- Jahnvi Shrivastava
- Harshit Tiwari
- Pulugari Rishik
- Vishal Kamisetty
- **Prathik N.**

Guide: **Sucharitha M.**, VIT-AP University

## References

1. OpenCV documentation
2. TensorFlow and Keras documentation
3. Raspberry Pi NoIR camera specifications
4. Research papers on palm vein biometrics
