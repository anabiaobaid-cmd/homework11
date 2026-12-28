from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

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

# Load images
images = []
labels = []

for label, category in enumerate(CLASSES):
    folder = DATASET_DIR / category

    for path in sorted(folder.glob("*.png")):
        image = tf.keras.utils.load_img(
            path,
            target_size=IMAGE_SIZE
        )
        image = tf.keras.utils.img_to_array(image) / 255.0

        images.append(image)
        labels.append(label)

X = np.asarray(images, dtype=np.float32)
y = np.asarray(labels, dtype=np.int32)

print("Total images:", len(X))

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# Calculate class weights
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = {
    int(index): float(weight)
    for index, weight in enumerate(weights)
}

# Give multiple_anomalies additional emphasis
class_weights[3] *= 1.5

print("Class weights:", class_weights)

# Data augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomTranslation(
        height_factor=0.025,
        width_factor=0.025
    ),
    tf.keras.layers.RandomContrast(0.10)
])

# Compact CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),
    augmentation,

    tf.keras.layers.Conv2D(
        16, 3, padding="same", activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        32, 3, padding="same", activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, 3, padding="same", activation="relu"
    ),
    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(4, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

best_path = MODEL_DIR / "pixelguard_experiment4.keras"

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
        filepath=str(best_path),
        monitor="val_loss",
        save_best_only=True
    )
]

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

# Evaluate
best_model = tf.keras.models.load_model(best_path)

test_loss, test_accuracy = best_model.evaluate(
    X_test, y_test, verbose=0
)

predictions = np.argmax(
    best_model.predict(X_test, verbose=0),
    axis=1
)

report = classification_report(
    y_test,
    predictions,
    target_names=CLASSES,
    zero_division=0
)

matrix = confusion_matrix(y_test, predictions)

print("\nEXPERIMENT 4 RESULTS")
print("Test loss:", round(float(test_loss), 4))
print("Test accuracy:", round(float(test_accuracy), 4))
print("\nClassification report:\n", report)
print("\nConfusion matrix:\n", matrix)

with open(MODEL_DIR / "experiment4_evaluation.txt", "w") as file:
    file.write("PIXELGUARD - EXPERIMENT 4\n\n")
    file.write(f"Test loss: {test_loss:.4f}\n")
    file.write(f"Test accuracy: {test_accuracy:.4f}\n\n")
    file.write(report)
    file.write("\nConfusion matrix:\n")
    file.write(str(matrix))

np.savetxt(
    MODEL_DIR / "experiment4_confusion_matrix.csv",
    matrix,
    delimiter=",",
    fmt="%d"
)

print("\nExperiment 4 complete!")
print("Model:", best_path)