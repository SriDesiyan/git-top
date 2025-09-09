# indoor_outdoor.py
# Simple Indoor vs Outdoor image classifier
# Directory layout expected:
# dataset/
#   train/
#     indoor/
#     outdoor/
#   val/
#     indoor/
#     outdoor/

import os
import random
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# -----------------------
# Config / hyperparams
# -----------------------
seed = 42
random.seed(seed)
np.random.seed(seed)

IMG_WIDTH, IMG_HEIGHT = 150, 150
BATCH_SIZE = 16
EPOCHS = 10           # change to 20-30 if you have more images
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
MODEL_PATH = "indoor_outdoor.h5"

# -----------------------
# Data generators
# -----------------------
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_gen = ImageDataGenerator(rescale=1./255)

train_flow = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True,
    seed=seed
)

val_flow = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False,
    seed=seed
)

# Print mapping
print("Class indices:", train_flow.class_indices)

# -----------------------
# Simple CNN model
# -----------------------
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)))
model.add(MaxPooling2D(2, 2))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))  # binary: indoor/outdoor

model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# -----------------------
# Callbacks and training
# -----------------------
checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)

history = model.fit(
    train_flow,
    steps_per_epoch=max(1, train_flow.samples // BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=val_flow,
    validation_steps=max(1, val_flow.samples // BATCH_SIZE),
    callbacks=[checkpoint]
)

# -----------------------
# Evaluate final model (best weights saved)
# -----------------------
print("Loading best model from", MODEL_PATH)
from tensorflow.keras.models import load_model
best_model = load_model(MODEL_PATH)

loss, acc = best_model.evaluate(val_flow, steps=max(1, val_flow.samples // BATCH_SIZE))
print(f"Validation loss: {loss:.4f} - Validation accuracy: {acc:.4f}")

# -----------------------
# Utility: predict a single image
# -----------------------
def predict_image(img_path, model, target_size=(IMG_WIDTH, IMG_HEIGHT)):
    """Load an image file, preprocess and predict indoor/outdoor."""
    img = load_img(img_path, target_size=target_size)
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    prob = model.predict(arr)[0][0]
    # Here we rely on class_indices printed earlier: commonly {'indoor': 0, 'outdoor': 1}
    # But that mapping can vary. We will infer which index corresponds to label 1.
    mapping = {v: k for k, v in train_flow.class_indices.items()}
    # prob close to 1 => class '1'
    label_index = 1 if prob >= 0.5 else 0
    label_name = mapping[label_index]
    print(f"Image: {os.path.basename(img_path)} -> {label_name} ({prob:.3f})")
    return label_name, float(prob)

# quick demo: predict a random image from validation folder (if available)
try:
    all_val_images = []
    for root, _, files in os.walk(VAL_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_val_images.append(os.path.join(root, f))
    if len(all_val_images) > 0:
        sample = random.choice(all_val_images)
        predict_image(sample, best_model)
    else:
        print("No images found in validation folder to demo prediction.")
except Exception as e:
    print("Prediction demo failed:", e)

# Save history (optional)
import json
with open('training_history.json', 'w') as f:
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    json.dump(hist, f)
print("Done. Model saved to", MODEL_PATH)
