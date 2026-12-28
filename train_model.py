from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# Configuration
# -----------------------------

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 40
SEED = 42

CLASSES = [
    "normal",
    "missing_pixels",
    "unexpected_pixels",
    "multiple_anomalies"
]

tf.keras.utils.set_random_seed(SEED)
MODEL_DIR.mkdir(exist_ok=True)

# -----------------------------
# Load dataset
# -----------------------------

images = []
labels = []

for label, category in enumerate(CLASSES):
    folder = DATASET_DIR / category

    image_paths = sorted(folder.glob("*.png"))

    if not image_paths:
        raise ValueError(f"No images found in {folder}")

    for path in image_paths:
        image = tf.keras.utils.load_img(
            path,
            target_size=IMAGE_SIZE
        )

        image = tf.keras.utils.img_to_array(image)
        image = image / 255.0

        images.append(image)
        labels.append(label)

X = np.asarray(images, dtype=np.float32)
y = np.asarray(labels, dtype=np.int32)

print("Total images:", len(X))

# -----------------------------
# Split dataset
# -----------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Test images:", len(X_test))

# -----------------------------
# Data augmentation
# -----------------------------

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomTranslation(
        height_factor=0.04,
        width_factor=0.04
    ),
    tf.keras.layers.RandomContrast(0.15)
])

# -----------------------------
# Build compact CNN
# -----------------------------

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),

    augmentation,

    tf.keras.layers.Conv2D(
        16, 3,
        padding="same",
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        32, 3,
        padding="same",
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, 3,
        padding="same",
        activation="relu"
    ),
    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        len(CLASSES),
        activation="softmax"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Training callbacks
# -----------------------------

best_model_path = MODEL_DIR / "pixelguard_best.keras"

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_loss",
        save_best_only=True
    )
]

# -----------------------------
# Train
# -----------------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# -----------------------------
# Evaluate on test data
# -----------------------------

best_model = tf.keras.models.load_model(
    best_model_path
)

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

probabilities = best_model.predict(
    X_test,
    verbose=0
)

predictions = np.argmax(probabilities, axis=1)

report = classification_report(
    y_test,
    predictions,
    target_names=CLASSES,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions
)

print("\nFINAL TEST RESULTS")
print("------------------")
print("Test loss:", round(float(test_loss), 4))
print("Test accuracy:", round(float(test_accuracy), 4))

print("\nCLASSIFICATION REPORT")
print(report)

print("\nCONFUSION MATRIX")
print(matrix)

# -----------------------------
# Save evaluation results
# -----------------------------

with open(MODEL_DIR / "class_names.json", "w") as file:
    json.dump(CLASSES, file, indent=4)

with open(MODEL_DIR / "evaluation.txt", "w") as file:
    file.write("PIXELGUARD - EXPERIMENT 2\n\n")
    file.write(f"Test accuracy: {test_accuracy:.4f}\n\n")
    file.write(report)
    file.write("\nConfusion matrix:\n")
    file.write(str(matrix))

np.savetxt(
    MODEL_DIR / "confusion_matrix.csv",
    matrix,
    delimiter=",",
    fmt="%d"
)

print("\nBest model saved:", best_model_path)
print("Evaluation files saved in:", MODEL_DIR)

print("\nExperiment 2 training complete!")