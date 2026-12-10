# Original scripts

These are the scripts as they were first written and run in the project, kept unchanged for reference.
The maintained versions are in [`../src`](../src).

| Original | Maintained version | What it does |
|---|---|---|
| `train.py` | `src/train.py` | Trains the CNN on `train/left` and `train/right` |
| `test.py` | `src/test.py` | CNN prediction plus the brightness geometry check, on a PC |
| `ras_train.py` | `src/convert_tflite.py` | Converts `palm_model.h5` to `palm_model.tflite` |
| `ras_test.py` | `src/pi_inference.py` | Runs the TFLite model on the Raspberry Pi |

Note: `ras_test.py` does not apply histogram equalisation, while `train.py` does. The maintained `src/pi_inference.py` fixes this by sharing one `preprocess()` function.
