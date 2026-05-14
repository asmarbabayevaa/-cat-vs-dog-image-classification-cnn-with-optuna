# Cat vs Dog Image Classification — CNN with Optuna

A Convolutional Neural Network (CNN) binary image classifier that distinguishes between cats and dogs, built with **TensorFlow/Keras** and tuned using **Optuna** (TPE sampler). Includes data augmentation, spatial dropout regularization, and single-image inference.

---

##  Pipeline Overview

### 1. Import Libraries & Version Check
Core libraries: `tensorflow`, `keras`, `numpy`, `pandas`, `scipy`, `optuna`, `sklearn`

### 2. Mount Google Drive & Extract Data
Mounts Google Drive and extracts `training_set.zip`, `test_set.zip`, and `single_prediction.zip` to `/content/dataset`.

### 3. Load & Augment Training Data
`ImageDataGenerator` with:
- Rescaling to `[0, 1]`
- Shear, zoom, and horizontal flip augmentations
- Target image size: **64×64**, batch size: **32**, binary class mode

### 4. Load Test Data
Test images rescaled to `[0, 1]` with no augmentation (evaluation only).

### 5. Define CNN Architecture (Optuna Search Space)
Optuna tunes:
- Conv layer filters (layer 1 & 2)
- Kernel size and pool size
- Strides
- SpatialDropout rates (conv layers) and Dropout rates (dense layers)
- Dense layer units (layer 1 & 2)
- Optimizer (`adam`, `sgd`, `rmsprop`, `adagrad`) and learning rate

### 6. Hyperparameter Tuning with Optuna
- **Sampler:** TPESampler with `seed=42` for reproducibility
- **Trials:** 5 (increase to 20–30 for better results)
- **Objective:** Maximize AUC on test set
- Each trial trains for 10 epochs with validation data

### 7. Build Final Model
Reconstructs the CNN using the best hyperparameters from Optuna.

### 8. Train Final Model
Trains for 20 epochs on the full training set with test set validation.

### 9. Evaluate
Reports **Accuracy** and **Loss** for both train and test sets in a DataFrame.

### 10. Single Image Prediction
Loads all images from the `single_prediction` folder, predicts class (`cat` or `dog`) for each, and displays inline image + prediction in a formatted HTML table.

---

## Model Architecture

```
Input (64×64×3)
   ↓
Conv2D(filters1, kernel_size, relu)
MaxPool2D → SpatialDropout2D
   ↓
Conv2D(filters2, kernel_size, relu)
MaxPool2D → SpatialDropout2D
   ↓
Flatten
   ↓
Dense(units1, relu) → Dropout
Dense(units2, relu) → Dropout
   ↓
Dense(1, sigmoid)   ← binary output
```

---

##  Metrics

| Metric | Description |
|--------|-------------|
| AUC | Used as Optuna objective during tuning |
| Accuracy | Final train/test accuracy reported after full training |
| Loss | Binary cross-entropy loss |

---

---

## 🔍 Single Image Inference

```python
from keras.preprocessing import image
import numpy as np

img = image.load_img('your_image.jpg', target_size=(64, 64))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

result = fin_mod.predict(img_array)
label = 'dog' if result[0][0] > 0.5 else 'cat'
print(label)
```
