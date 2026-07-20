import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. CONFIG
DATASET_DIR = os.path.join("Garbage classification", "Garbage classification")
# Confirmed structure: smart_waste_segregation/Garbage classification/Garbage classification/<class folders>

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 12
MODEL_SAVE_PATH = os.path.join("model", "smartsort_model.h5")
CLASS_INDEX_PATH = os.path.join("model", "class_indices.json")

# 2. LOAD DATASET (80/20 train-val split)
print("Loading dataset from:", DATASET_DIR)

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
print("Classes found:", class_names)

if not os.path.exists("model"):
    os.makedirs("model")

with open(CLASS_INDEX_PATH, "w") as f:
    json.dump(class_names, f)

# Data augmentation applied BEFORE preprocess_input normalization
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.1),
    layers.RandomContrast(0.1),
])

def preprocess_train(image, label):
    image = data_augmentation(image)
    image = preprocess_input(image)
    return image, label

def preprocess_val(image, label):
    image = preprocess_input(image)
    return image, label

train_ds = train_ds.map(preprocess_train).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess_val).prefetch(tf.data.AUTOTUNE)

# 3. BUILD MODEL (Transfer Learning with MobileNetV2)
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# 4. TRAIN
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)

# 5. SAVE MODEL
model.save(MODEL_SAVE_PATH)
print(f"\nModel saved to {MODEL_SAVE_PATH}")
print(f"Class indices saved to {CLASS_INDEX_PATH}")

final_acc = history.history["val_accuracy"][-1]
print(f"Final validation accuracy: {final_acc:.2%}")