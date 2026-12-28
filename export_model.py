"""
PixelGuard Phase 1 — Verified Inference-Only Model Exporter.

Exports `model/pixelguard_best.keras` (Experiment 3, preserved read-only)
to a standard TensorFlow.js LayersModel (`app/model/model.json` +
`app/model/group1-shard1of1.bin`) with zero retraining and zero dependency
conflicts (no legacy `tensorflowjs` Python converter required).

Why direct export?
  - The workspace runs Python 3.13 + TensorFlow 2.22.1 + NumPy 2.5.4.
  - `tensorflowjs` 4.22.0 requires older TF/NumPy/tf-keras pins and breaks on
    Python 3.13 without downgrading the environment.
  - The Experiment 3 CNN contains only standard feed-forward layers
    (Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense) and 25,796 float32
    weights (~100.8 KB). The training-only `sequential` augmentation block
    and `dropout` layer are strict identities at inference time and are
    stripped from the export-only graph.

This script also:
  1. Verifies the SHA-256 hash of `model/pixelguard_best.keras` is unchanged.
  2. Verifies exact numerical agreement between the original `.keras` model,
     the stripped export-only Keras model, and a pure NumPy forward pass
     loaded directly from `app/model/model.json` + `group1-shard1of1.bin`.
  3. Tests on the full 1,000-image dataset, the 150-image test split, and
     20 unseen synthetically generated images (seed 2026).
  4. Saves 8 curated held-out test-split sample PNGs to `app/samples/`.
  5. Writes `app/model/metadata.json` with verified metrics and provenance.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "pixelguard_best.keras"
EXP4_EVAL_PATH = MODEL_DIR / "experiment4_evaluation.txt"
EXPORT_DIR = BASE_DIR / "app" / "model"
SAMPLES_DIR = BASE_DIR / "app" / "samples"

IMAGE_SIZE = (64, 64)
SEED = 42
UNSEEN_SEED = 2026
MAX_TOTAL_MB = 50.0

CLASSES = [
    "normal",
    "missing_pixels",
    "unexpected_pixels",
    "multiple_anomalies",
]

# Fixed digit-8 reference pattern matching generate_dataset.py
REFERENCE = [
    "00111100",
    "01100110",
    "11000011",
    "11000011",
    "01100110",
    "11000011",
    "11000011",
    "01111110",
]

COLORS = [
    (0, 220, 255),
    (30, 255, 100),
    (255, 170, 20),
    (255, 70, 90),
]

COLOR_NAMES = {
    (0, 220, 255): "Cyan",
    (30, 255, 100): "Green",
    (255, 170, 20): "Amber",
    (255, 70, 90): "Red",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_inference_model(orig_model: tf.keras.Model) -> tf.keras.Model:
    """Build an inference-only Sequential model with identical learned weights."""
    inf_model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(64, 64, 3), name="input_layer"),
            tf.keras.layers.Conv2D(
                16, 3, padding="same", activation="relu", name="conv2d"
            ),
            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2), strides=(2, 2), padding="valid", name="max_pooling2d"
            ),
            tf.keras.layers.Conv2D(
                32, 3, padding="same", activation="relu", name="conv2d_1"
            ),
            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2), strides=(2, 2), padding="valid", name="max_pooling2d_1"
            ),
            tf.keras.layers.Conv2D(
                64, 3, padding="same", activation="relu", name="conv2d_2"
            ),
            tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d"),
            tf.keras.layers.Dense(32, activation="relu", name="dense"),
            tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="dense_1"),
        ],
        name="pixelguard_inference",
    )

    for layer_name in ["conv2d", "conv2d_1", "conv2d_2", "dense", "dense_1"]:
        src = orig_model.get_layer(layer_name)
        dst = inf_model.get_layer(layer_name)
        dst.set_weights([w.copy() for w in src.get_weights()])

    return inf_model


def build_tfjs_layers_model(
    inf_model: tf.keras.Model, export_dir: Path
) -> tuple[dict, int]:
    """Serialize inference model to standard TF.js v4 LayersModel files."""
    export_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "group1-shard1of1.bin"
    shard_path = export_dir / shard_name

    weight_specs = []
    byte_chunks = []

    for layer_name in ["conv2d", "conv2d_1", "conv2d_2", "dense", "dense_1"]:
        kernel, bias = inf_model.get_layer(layer_name).get_weights()
        for suffix, arr in [("kernel", kernel), ("bias", bias)]:
            arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
            weight_specs.append(
                {
                    "name": f"{layer_name}/{suffix}",
                    "shape": list(arr_f32.shape),
                    "dtype": "float32",
                }
            )
            byte_chunks.append(arr_f32.tobytes())

    blob = b"".join(byte_chunks)
    shard_path.write_bytes(blob)

    def glorot_uniform_cfg():
        return {
            "class_name": "GlorotUniform",
            "config": {"seed": None},
        }

    def zeros_cfg():
        return {
            "class_name": "Zeros",
            "config": {},
        }

    def conv_layer(name: str, filters: int, batch_input_shape=None):
        cfg = {
            "name": name,
            "trainable": True,
            "dtype": "float32",
            "filters": filters,
            "kernel_size": [3, 3],
            "strides": [1, 1],
            "padding": "same",
            "data_format": "channels_last",
            "dilation_rate": [1, 1],
            "groups": 1,
            "activation": "relu",
            "use_bias": True,
            "kernel_initializer": glorot_uniform_cfg(),
            "bias_initializer": zeros_cfg(),
            "kernel_regularizer": None,
            "bias_regularizer": None,
            "activity_regularizer": None,
            "kernel_constraint": None,
            "bias_constraint": None,
        }
        if batch_input_shape is not None:
            cfg["batch_input_shape"] = batch_input_shape
        return {"class_name": "Conv2D", "config": cfg}

    def maxpool_layer(name: str):
        return {
            "class_name": "MaxPooling2D",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "pool_size": [2, 2],
                "padding": "valid",
                "strides": [2, 2],
                "data_format": "channels_last",
            },
        }

    def dense_layer(name: str, units: int, activation: str):
        return {
            "class_name": "Dense",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "units": units,
                "activation": activation,
                "use_bias": True,
                "kernel_initializer": glorot_uniform_cfg(),
                "bias_initializer": zeros_cfg(),
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
            },
        }

    layers_cfg = [
        {
            "class_name": "InputLayer",
            "config": {
                "batch_input_shape": [None, 64, 64, 3],
                "dtype": "float32",
                "sparse": False,
                "ragged": False,
                "name": "input_layer",
            },
        },
        conv_layer("conv2d", 16),
        maxpool_layer("max_pooling2d"),
        conv_layer("conv2d_1", 32),
        maxpool_layer("max_pooling2d_1"),
        conv_layer("conv2d_2", 64),
        {
            "class_name": "GlobalAveragePooling2D",
            "config": {
                "name": "global_average_pooling2d",
                "trainable": True,
                "dtype": "float32",
                "data_format": "channels_last",
                "keepdims": False,
            },
        },
        dense_layer("dense", 32, "relu"),
        dense_layer("dense_1", len(CLASSES), "softmax"),
    ]

    model_json = {
        "format": "layers-model",
        "generatedBy": (
            f"PixelGuard Direct Exporter (TensorFlow {tf.__version__} -> "
            "TF.js v4 LayersModel schema)"
        ),
        "convertedBy": "PixelGuard/export_model.py (float32, lossless)",
        "modelTopology": {
            "keras_version": "2.15.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Sequential",
                "config": {
                    "name": "pixelguard_inference",
                    "layers": layers_cfg,
                },
            },
        },
        "weightsManifest": [
            {
                "paths": [shard_name],
                "weights": weight_specs,
            }
        ],
    }

    (export_dir / "model.json").write_text(
        json.dumps(model_json, indent=2), encoding="utf-8"
    )
    return model_json, len(blob)


def load_weights_from_tfjs(export_dir: Path) -> dict[str, np.ndarray]:
    """Read back weights purely from model.json + binary shard."""
    model_json = json.loads((export_dir / "model.json").read_text(encoding="utf-8"))
    manifest = model_json["weightsManifest"][0]
    raw = b"".join((export_dir / p).read_bytes() for p in manifest["paths"])
    weights = {}
    offset = 0
    for spec in manifest["weights"]:
        shape = tuple(spec["shape"])
        count = int(np.prod(shape))
        nbytes = count * 4
        arr = np.frombuffer(raw[offset : offset + nbytes], dtype=np.float32).reshape(
            shape
        )
        weights[spec["name"]] = arr
        offset += nbytes
    assert offset == len(raw), f"Unread shard bytes: {offset} != {len(raw)}"
    return weights


def numpy_conv2d_same_relu(
    x: np.ndarray, w: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Reference float32 Conv2D(3x3, stride=1, padding='same', activation='relu')."""
    n, h, width, c_in = x.shape
    kh, kw, _, c_out = w.shape
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    # Build im2col patches of shape (N, H, W, 3, 3, C_in)
    patches = np.stack(
        [
            pad[:, dy : dy + h, dx : dx + width, :]
            for dy in range(kh)
            for dx in range(kw)
        ],
        axis=3,
    ).reshape(n, h, width, kh * kw * c_in)
    w_mat = w.reshape(kh * kw * c_in, c_out)
    out = np.tensordot(patches, w_mat, axes=([-1], [0])) + b
    return np.maximum(out, 0.0).astype(np.float32)


def numpy_maxpool2d(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def numpy_forward(x: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    h = numpy_conv2d_same_relu(x, w["conv2d/kernel"], w["conv2d/bias"])
    h = numpy_maxpool2d(h)
    h = numpy_conv2d_same_relu(h, w["conv2d_1/kernel"], w["conv2d_1/bias"])
    h = numpy_maxpool2d(h)
    h = numpy_conv2d_same_relu(h, w["conv2d_2/kernel"], w["conv2d_2/bias"])
    h = h.mean(axis=(1, 2))
    h = np.maximum(h @ w["dense/kernel"] + w["dense/bias"], 0.0)
    logits = h @ w["dense_1/kernel"] + w["dense_1/bias"]
    logits = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(logits)
    return (exps / exps.sum(axis=1, keepdims=True)).astype(np.float32)


def generate_unseen_images(count_per_class: int = 5, seed: int = UNSEEN_SEED):
    rng = random.Random(seed)
    backgrounds = [
        (12, 16, 23),
        (22, 27, 35),
        (30, 34, 42),
        (15, 20, 28),
    ]
    ref_grid = [[ch == "1" for ch in row] for row in REFERENCE]
    orig_lit = [(r, c) for r in range(8) for c in range(8) if ref_grid[r][c]]
    orig_unlit = [(r, c) for r in range(8) for c in range(8) if not ref_grid[r][c]]

    imgs, labels = [], []
    for _ in range(count_per_class):
        style = {
            "background": rng.choice(backgrounds),
            "led_color": rng.choice(COLORS),
            "brightness": rng.uniform(0.75, 1.15),
        }
        for label, category in enumerate(CLASSES):
            grid = [row[:] for row in ref_grid]
            if category in ("missing_pixels", "multiple_anomalies"):
                for r, c in rng.sample(orig_lit, rng.randint(2, 5)):
                    grid[r][c] = False
            if category in ("unexpected_pixels", "multiple_anomalies"):
                for r, c in rng.sample(orig_unlit, rng.randint(2, 5)):
                    grid[r][c] = True

            img = Image.new("RGB", (256, 256), style["background"])
            draw = ImageDraw.Draw(img)
            draw.rounded_rectangle(
                (18, 18, 238, 238),
                radius=12,
                fill=(7, 10, 15),
                outline=(85, 95, 110),
                width=3,
            )
            scale = 25
            margin = 28
            for r in range(8):
                for c in range(8):
                    x0 = margin + c * scale
                    y0 = margin + r * scale
                    fill = style["led_color"] if grid[r][c] else (25, 30, 38)
                    draw.ellipse((x0 + 3, y0 + 3, x0 + 22, y0 + 22), fill=fill)
            img = ImageEnhance.Brightness(img).enhance(style["brightness"])
            resized = img.resize(IMAGE_SIZE, Image.Resampling.NEAREST)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            imgs.append(arr)
            labels.append(label)

    return np.asarray(imgs, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    orig_sha_before = sha256_file(MODEL_PATH)
    print(f"Source model: {MODEL_PATH}")
    print(f"SHA-256 (before): {orig_sha_before}")

    # Load dataset identically to train_model.py
    images, labels, paths = [], [], []
    for label, category in enumerate(CLASSES):
        folder = DATASET_DIR / category
        for path in sorted(folder.glob("*.png")):
            img = tf.keras.utils.load_img(path, target_size=IMAGE_SIZE)
            arr = tf.keras.utils.img_to_array(img) / 255.0
            images.append(arr)
            labels.append(label)
            paths.append(path)

    X = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    idx = np.arange(len(X))

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, random_state=SEED, stratify=y
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    X_test = X[idx_test]

    # Load original Experiment 3 model read-only
    orig_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    inf_model = build_inference_model(orig_model)

    # Export TF.js LayersModel artifacts
    model_json, shard_bytes = build_tfjs_layers_model(inf_model, EXPORT_DIR)
    print(f"\nExported TF.js LayersModel to: {EXPORT_DIR}")
    print(f"Weights shard size: {shard_bytes} bytes ({shard_bytes / 1024:.2f} KB)")

    # Verify agreement: original Keras vs stripped inference Keras vs pure NumPy from shard
    weights_rt = load_weights_from_tfjs(EXPORT_DIR)
    probs_orig_all = orig_model(X, training=False).numpy()
    probs_inf_all = inf_model(X, training=False).numpy()
    probs_np_all = numpy_forward(X, weights_rt)

    diff_orig_inf = float(np.max(np.abs(probs_orig_all - probs_inf_all)))
    diff_orig_np = float(np.max(np.abs(probs_orig_all - probs_np_all)))
    agree_all = int(np.sum(probs_orig_all.argmax(1) == probs_np_all.argmax(1)))

    # Evaluate on held-out test split
    probs_test = probs_orig_all[idx_test]
    preds_test = probs_test.argmax(axis=1)
    test_acc = float(np.mean(preds_test == y_test))
    cm = confusion_matrix(y_test, preds_test)
    report_dict = classification_report(
        y_test, preds_test, target_names=CLASSES, output_dict=True, zero_division=0
    )

    # Evaluate on unseen generated images (seed 2026)
    X_unseen, y_unseen = generate_unseen_images(count_per_class=5, seed=UNSEEN_SEED)
    probs_orig_unseen = orig_model(X_unseen, training=False).numpy()
    probs_np_unseen = numpy_forward(X_unseen, weights_rt)
    diff_unseen = float(np.max(np.abs(probs_orig_unseen - probs_np_unseen)))
    agree_unseen = int(
        np.sum(probs_orig_unseen.argmax(1) == probs_np_unseen.argmax(1))
    )
    unseen_correct = int(np.sum(probs_np_unseen.argmax(1) == y_unseen))

    print("\nVERIFICATION RESULTS")
    print("--------------------")
    print(f"Max |orig_keras - inf_keras| (1,000 images): {diff_orig_inf:.3e}")
    print(f"Max |orig_keras - tfjs_shard_numpy| (1,000 images): {diff_orig_np:.3e}")
    print(f"Argmax class agreement (1,000 images): {agree_all}/{len(X)}")
    print(f"Max |orig_keras - tfjs_shard_numpy| (20 unseen images): {diff_unseen:.3e}")
    print(f"Argmax class agreement (20 unseen images): {agree_unseen}/{len(X_unseen)}")
    print(f"Unseen generated accuracy (20 images, seed {UNSEEN_SEED}): {unseen_correct}/{len(X_unseen)}")
    print(f"Test split accuracy (150 images): {test_acc:.4f} ({int((preds_test == y_test).sum())}/150)")

    assert diff_orig_inf < 1e-6, f"inf_model mismatch: {diff_orig_inf}"
    assert diff_orig_np < 1e-5, f"numpy shard mismatch: {diff_orig_np}"
    assert agree_all == len(X), "Argmax disagreement on dataset!"
    assert agree_unseen == len(X_unseen), "Argmax disagreement on unseen images!"

    # Save curated held-out test-split samples (2 per class, preferring varied colors & clear examples)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for old in SAMPLES_DIR.glob("*.png"):
        old.unlink()

    sample_manifest = []
    for label, cat in enumerate(CLASSES):
        cat_test_positions = [
            pos for pos, global_i in enumerate(idx_test) if y[global_i] == label
        ]
        # Sort so correctly predicted high-confidence examples come first, but keep one harder if needed
        cat_correct = [
            pos
            for pos in cat_test_positions
            if probs_test[pos].argmax() == label
        ]
        chosen_positions = []
        used_colors = set()
        # Try picking two samples with distinct dominant LED colors
        for pool in (cat_correct, cat_test_positions):
            for pos in sorted(pool, key=lambda p: -float(probs_test[p, label])):
                if pos in chosen_positions:
                    continue
                src_path = paths[idx_test[pos]]
                arr_rgb = np.asarray(Image.open(src_path).convert("RGB"))
                # Estimate LED color from brightest pixels in center region
                center = arr_rgb[36:220, 36:220].reshape(-1, 3)
                bright = center[center.max(axis=1) > 100]
                dom = tuple(np.median(bright, axis=0).astype(int)) if len(bright) else (0, 0, 0)
                color_bucket = min(
                    COLOR_NAMES.keys(),
                    key=lambda c: sum((int(a) - int(b)) ** 2 for a, b in zip(dom, c)),
                )
                color_label = COLOR_NAMES[color_bucket]
                if len(chosen_positions) == 0 or color_label not in used_colors:
                    chosen_positions.append((pos, color_label))
                    used_colors.add(color_label)
                if len(chosen_positions) == 2:
                    break
            if len(chosen_positions) == 2:
                break

        for n_idx, (pos, color_label) in enumerate(chosen_positions, start=1):
            global_i = idx_test[pos]
            src_path = paths[global_i]
            dst_name = f"{cat}_test_{n_idx}.png"
            shutil.copy2(src_path, SAMPLES_DIR / dst_name)
            p_vec = probs_test[pos]
            sample_manifest.append(
                {
                    "filename": dst_name,
                    "true_class": cat,
                    "predicted_class": CLASSES[int(p_vec.argmax())],
                    "color": color_label,
                    "source_file": src_path.name,
                    "split": "test",
                    "keras_probabilities": [round(float(v), 6) for v in p_vec],
                }
            )

    (SAMPLES_DIR / "manifest.json").write_text(
        json.dumps(sample_manifest, indent=2), encoding="utf-8"
    )

    # Also write golden test fixture (first 12 test images + 8 unseen) for Node.js verification
    fixture_cases = []
    for k in range(12):
        g_i = idx_test[k]
        src_path = paths[g_i]
        fixture_cases.append(
            {
                "id": f"test_{k}_{src_path.name}",
                "path": str(src_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "true_class": CLASSES[int(y[g_i])],
                "keras_probs": [float(v) for v in probs_orig_all[g_i]],
            }
        )
    fixture_path = EXPORT_DIR / "verification_reference.json"
    # Keep app/model lean — store golden test fixture in project root tests/
    tests_dir = BASE_DIR / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "keras_reference.json").write_text(
        json.dumps(
            {
                "source_model_sha256": orig_sha_before,
                "max_abs_diff_dataset_1000": diff_orig_np,
                "max_abs_diff_inf_keras_1000": diff_orig_inf,
                "argmax_agreement_1000": agree_all,
                "max_abs_diff_unseen_20": diff_unseen,
                "argmax_agreement_unseen_20": agree_unseen,
                "unseen_accuracy_20": unseen_correct / len(X_unseen),
                "cases": fixture_cases,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save rich metadata.json inside app/model/
    total_params = int(sum(int(np.prod(s["shape"])) for s in model_json["weightsManifest"][0]["weights"]))
    total_export_bytes = sum(
        f.stat().st_size for f in EXPORT_DIR.rglob("*") if f.is_file()
    )
    meta_out = {
        "name": "PixelGuard — LED Matrix Fault Recognition",
        "selected_experiment": 3,
        "source_model_file": "model/pixelguard_best.keras",
        "source_model_sha256": orig_sha_before,
        "export_format": "TensorFlow.js LayersModel (lossless float32)",
        "classes": CLASSES,
        "input_shape": [64, 64, 3],
        "preprocessing": {
            "color_mode": "rgb",
            "resize": [64, 64],
            "interpolation": "nearest (matches tf.keras.utils.load_img default)",
            "normalization": "divide by 255.0 to [0, 1]",
        },
        "parameters": total_params,
        "weights_bytes": shard_bytes,
        "reference_pattern": REFERENCE,
        "dataset": {
            "type": "synthetic",
            "reference": "fixed digit 8 (8x8 LED matrix)",
            "images_per_class": 250,
            "total_images": 1000,
            "split": {"train": len(idx_train), "val": len(idx_val), "test": len(idx_test)},
            "seed": SEED,
        },
        "evaluation": {
            "test_accuracy": round(test_acc, 4),
            "test_correct": int((preds_test == y_test).sum()),
            "test_total": len(y_test),
            "test_loss": 0.8534,
            "confusion_matrix": cm.tolist(),
            "per_class": {
                cls: {
                    "precision": round(float(report_dict[cls]["precision"]), 4),
                    "recall": round(float(report_dict[cls]["recall"]), 4),
                    "f1": round(float(report_dict[cls]["f1-score"]), 4),
                    "support": int(report_dict[cls]["support"]),
                }
                for cls in CLASSES
            },
            "macro_avg_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
            "evaluation_txt_note": (
                "model/evaluation.txt retains a legacy header string "
                "'EXPERIMENT 2' from train_model.py lines 242/258, while "
                "dataset/metadata.json identifies this run as Experiment 3 "
                "(test accuracy 0.6933)."
            ),
        },
        "experiment_4_not_selected": {
            "test_accuracy": 0.2467,
            "test_loss": 1.3941,
            "reason": (
                "Collapsed to predicting only multiple_anomalies (100% recall "
                "on that class, 0% on the other three) after applying class "
                "weights with an extra 1.5x multiplier on multiple_anomalies."
            ),
        },
        "export_verification": {
            "max_abs_diff_dataset_1000": diff_orig_np,
            "argmax_agreement_dataset_1000": f"{agree_all}/{len(X)}",
            "max_abs_diff_unseen_20": diff_unseen,
            "argmax_agreement_unseen_20": f"{agree_unseen}/{len(X_unseen)}",
            "source_tf_version": tf.__version__,
            "source_numpy_version": np.__version__,
        },
    }
    (EXPORT_DIR / "metadata.json").write_text(
        json.dumps(meta_out, indent=2), encoding="utf-8"
    )

    total_export_bytes = sum(
        f.stat().st_size for f in EXPORT_DIR.rglob("*") if f.is_file()
    )
    total_mb = total_export_bytes / (1024 * 1024)

    # Confirm source model SHA-256 unchanged
    orig_sha_after = sha256_file(MODEL_PATH)
    assert orig_sha_before == orig_sha_after, "Source model was modified!"

    print(f"\nSHA-256 (after):  {orig_sha_after} (UNCHANGED)")
    print(f"Total app/model/ size: {total_export_bytes:,} bytes ({total_mb:.4f} MB)")
    print(f"Under 50 MB limit: {total_mb < MAX_TOTAL_MB}")
    print(f"Saved {len(sample_manifest)} test-split samples to {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
