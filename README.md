# PixelGuard — LED Matrix Fault Recognition

A client-side computer vision web application that classifies visual fault patterns in synthetic 8×8 LED matrix images directly inside the browser. Powered by the Experiment 3 compact CNN (`model/pixelguard_best.keras`, **preserved unchanged**) exported losslessly to a standard TensorFlow.js LayersModel (`0.11 MB` total directory size) and executed locally via zero-dependency JavaScript `Float32Array` inference.

> **Privacy guarantee:** All image preprocessing and neural-network inference run 100% locally in your browser. No prediction server, cloud API, analytics, or image uploads exist.

---

## How to Use PixelGuard (Plain-English Guide)

Think of PixelGuard like a small visual checker for an **8×8 LED matrix displaying the digit `8`**. You give it an image of the LED grid, and it tells you whether the pattern looks normal, missing a few lights, showing extra lights, or both—all right inside your web browser.

### Step 1: Open the App
- **Online (after GitHub Pages is turned on):** Open `https://anabiaobaid-cmd.github.io/homework11/` in any modern browser.
- **On your own computer:** Open a terminal inside the `PixelGuard/app` folder, run:
  ```powershell
  py -m http.server 8000
  ```
  and visit [http://localhost:8000](http://localhost:8000).  
  *(Don't just double-click `app/index.html`—browsers block local model files from loading over `file://` for security reasons. If you do, the page will remind you with the exact command above.)*

Wait a moment until the pill in the top-right corner turns blue and reads **`Model Ready • 0.10 MB`**.

### Step 2: Pick an Image to Check (3 Easy Ways)
1. **Upload your own image:** Click the upload box (or drag and drop a PNG, JPG, WebP, or BMP image onto it).
2. **Try a ready-made test sample:** Click any of the **8 sample thumbnails** below the buttons (2 real held-out test images from each category, in different LED colors).
3. **Create a brand-new unseen image:** Pick a class (or **Random class**) from the dropdown at the bottom of the left panel and click **Generate Unseen Sample**. Your browser will draw a completely new synthetic LED image on the spot.

After choosing an image, you will see **two side-by-side previews**:
- **Preview:** The original image you loaded (for example `256×256`).
- **Model Input (`64×64 NN`):** The smaller pixelated version the AI actually looks at.

### Step 3: Run the Prediction
Click the bright blue **Predict Fault Pattern** button. In a fraction of a second (no internet needed!), the right panel updates with:
- **Predicted Visual Pattern:** The model's best guess and its **Confidence %** (how strongly it leans toward that guess).
- **Match badge** *(shown for samples and generated images)*: A green **✓ Matches label** badge when it guessed right, or an amber **⚠** notice when it got fooled.
- **Probability Bars:** Four bars showing the model's exact score for every class (they always add up to `100%` / `1.000000`).
- **Timing strip:** Shows how many milliseconds your browser took to analyze the image.

Click **Clear** anytime to wipe the workspace and try another image.

### What Each Result Means (In Simple Words)
- **Normal (`normal`)** — Looks like a clean, complete digit `8`.
- **Missing Pixels (`missing_pixels`)** — Looks like 2 to 5 LEDs that *should* be glowing are switched off.
- **Unexpected Pixels (`unexpected_pixels`)** — Looks like 2 to 5 LEDs that *should* stay dark are glowing by mistake.
- **Multiple Anomalies (`multiple_anomalies`)** — Looks like a mix of both: some lights are missing *and* some extra lights are on at the same time.

### Good Things to Know
- **Don't expect 100% perfection:** The model's test accuracy is **69.33%**, so it makes mistakes—especially on **`multiple_anomalies`**, which often gets confused with the other classes. Even on the built-in samples, watching where its confidence is high vs. uncertain is part of the experiment.
- **It only understands this specific digit-`8` style:** It was trained on synthetic (computer-drawn) images of a single digit `8`, not photos of real electronics, other numbers, or rotated displays.
- **Visual patterns only:** It cannot actually test electricity, wires, or broken hardware—it only looks at the image colors and shapes.
- **Your photos stay private:** Nothing you upload ever leaves your device.

---

## 1. Project Overview & Research Question

**Research question:** *Can a compact convolutional neural network (CNN) trained exclusively on synthetic 8×8 LED matrix images distinguish four visual pattern classes—`normal`, `missing_pixels`, `unexpected_pixels`, and `multiple_anomalies`—and run reliably offline in a browser with lossless numerical parity to the original Keras model?*

| Property | Value |
|---|---|
| Selected experiment | **Experiment 3** (`model/pixelguard_best.keras`) |
| Rejected experiment | **Experiment 4** (`model/pixelguard_experiment4.keras`, 24.67% test acc) |
| Source model SHA-256 | `36074a4b2921853f96644ee5f5447dbb0efb4f0127e07148a1b859d16795ef54` |
| Input tensor | RGB, `64 × 64 × 3`, `float32`, normalized to `[0, 1]` |
| Output classes (exact order) | `normal`, `missing_pixels`, `unexpected_pixels`, `multiple_anomalies` |
| Trainable parameters | `25,796` (`103,184` bytes float32 weights) |
| Experiment 3 test accuracy | **69.33%** (`104 / 150`, test loss `0.8534`) |
| Exported model folder size | **0.1100 MB** (`115,300` bytes — well under 50 MB limit) |

---

## 2. Dataset Generation & Class Definitions

All **1,000 images** (`250` per class, `256 × 256` RGB PNG) are **synthetically generated** by [`generate_dataset.py`](./generate_dataset.py) using Pillow (`seed = 42`). Every image renders a rounded LED housing containing an 8×8 grid of circular LEDs derived from a single **fixed digit-8 reference pattern**:

```text
00111100
01100110
11000011
11000011
01100110
11000011
11000011
01111110
```

Four visual styles are sampled per image group (`number = 1..250`), shared across all four classes in that group so LED color is independent of class:
- **LED colors:** Cyan `(0, 220, 255)`, Green `(30, 255, 100)`, Amber `(255, 170, 20)`, Red `(255, 70, 90)`
- **Backgrounds:** `(12, 16, 23)`, `(22, 27, 35)`, `(30, 34, 42)`, `(15, 20, 28)`
- **Brightness jitter:** Uniform `[0.75, 1.15]` via `ImageEnhance.Brightness`

### Class Definitions (exact output order)

1. **`normal`** — Exact fixed digit-8 reference pattern (no flipped cells).
2. **`missing_pixels`** — 2 to 5 originally lit LEDs are turned off.
3. **`unexpected_pixels`** — 2 to 5 originally unlit LEDs are turned on.
4. **`multiple_anomalies`** — Both 2–5 missing **and** 2–5 unexpected LEDs occur simultaneously.

*(PixelGuard recognizes visual patterns only; it does not diagnose electrical, driver, or hardware faults.)*

---

## 3. Model Architecture & Training

Defined in [`train_model.py`](./train_model.py) (`seed = 42`, Adam `lr = 0.001`, sparse categorical cross-entropy, batch size `32`, max `40` epochs with `EarlyStopping(patience=7)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, and `ModelCheckpoint(save_best_only=True)` on `val_loss`).

Stratified per-image split: **700 train / 150 validation / 150 test**.

| Layer | Type | Output Shape | Params | Inference Role |
|---|---|---|---:|---|
| `input_layer` | `InputLayer` | `(None, 64, 64, 3)` | 0 | RGB `[0, 1]` input |
| `sequential` | `RandomTranslation` + `RandomContrast` | `(None, 64, 64, 3)` | 0 | Training-only (stripped on export) |
| `conv2d` | `Conv2D(16, 3×3, same, relu)` | `(None, 64, 64, 16)` | 448 | Feature extraction |
| `max_pooling2d` | `MaxPooling2D(2×2, valid)` | `(None, 32, 32, 16)` | 0 | Spatial downsampling |
| `conv2d_1` | `Conv2D(32, 3×3, same, relu)` | `(None, 32, 32, 32)` | 4,640 | Feature extraction |
| `max_pooling2d_1` | `MaxPooling2D(2×2, valid)` | `(None, 16, 16, 32)` | 0 | Spatial downsampling |
| `conv2d_2` | `Conv2D(64, 3×3, same, relu)` | `(None, 16, 16, 64)` | 18,496 | Feature extraction |
| `global_average_pooling2d` | `GlobalAveragePooling2D` | `(None, 64)` | 0 | Global spatial pooling |
| `dense` | `Dense(32, relu)` | `(None, 32)` | 2,080 | Classifier head |
| `dropout` | `Dropout(0.4)` | `(None, 32)` | 0 | Training-only (stripped on export) |
| `dense_1` | `Dense(4, softmax)` | `(None, 4)` | 132 | 4-class probabilities |

**Total trainable parameters:** `25,796` (`100.77 KB` float32).

### Preprocessing Detail
`train_model.py` loads images with `tf.keras.utils.load_img(path, target_size=(64, 64))` without an explicit `interpolation` argument, which defaults to **nearest-neighbor (`'nearest'`)**. The browser engine ([`app/inference.js`](./app/inference.js)) replicates this exact PIL nearest-neighbor center mapping before normalizing RGB values by `1 / 255.0`.

---

## 4. Experiment 3 Evaluation (and Why Experiment 4 Was Rejected)

Verified directly by reloading `model/pixelguard_best.keras` against the 150-image held-out test split:

- **Test accuracy:** `0.6933` (**69.33%**, 104 / 150 correct)
- **Test loss:** `0.8534`
- **Macro avg F1:** `0.69`

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `normal` | 0.70 | 0.68 | 0.69 | 38 |
| `missing_pixels` | 0.76 | 0.76 | 0.76 | 37 |
| `unexpected_pixels` | 0.79 | 0.87 | 0.82 | 38 |
| `multiple_anomalies` | 0.50 | 0.46 | 0.48 | 37 |

**Confusion matrix** (rows = true, columns = predicted):

| True \ Pred | `normal` | `missing_pixels` | `unexpected_pixels` | `multiple_anomalies` |
|---|---:|---:|---:|---:|
| **`normal`** | **26** | 0 | 4 | 8 |
| **`missing_pixels`** | 0 | **28** | 0 | 9 |
| **`unexpected_pixels`** | 5 | 0 | **33** | 0 |
| **`multiple_anomalies`** | 6 | 9 | 5 | **17** |

### Why Experiment 4 Was Not Selected
[`train_experiment4.py`](./train_experiment4.py) applied balanced class weights with an extra `1.5×` multiplier on `multiple_anomalies`. This collapsed predictions into a single class (`model/experiment4_evaluation.txt`):
- **Test accuracy:** `24.67%` (37 / 150)
- **Test loss:** `1.3941`
- Every single test image (`150 / 150`) was predicted as `multiple_anomalies` (`recall = 1.00` on `multiple_anomalies`, `0.00` on the other three classes).

### Provenance Note on Existing Files
- [`model/evaluation.txt`](./model/evaluation.txt) retains a legacy header string (`PIXELGUARD - EXPERIMENT 2`) hardcoded in `train_model.py` lines 242 and 258, whereas [`dataset/metadata.json`](./dataset/metadata.json) records `"experiment": 3`. The saved metrics (`0.6933`, support `150`, identical confusion matrix) correspond directly to `model/pixelguard_best.keras`.
- `train_model.py` invokes `RandomContrast(0.15)` without `value_range=(0, 1)` on `[0, 1]`-normalized tensors (Keras 3 defaults to `[0, 255]`). Because `RandomContrast` is bypassed at inference time, this does not affect exported inference parity; it is noted here for scientific transparency.

---

## 5. Export Format, Size & Numerical Parity

The workspace runs **Python 3.13 + TensorFlow 2.22.1 + NumPy 2.5.4**. Because `tensorflowjs 4.22.0` depends on older TensorFlow/NumPy pins and fails without downgrading the main Python environment, [`export_model.py`](./export_model.py) performs a **direct, lossless float32 export** into the standard **TensorFlow.js v4 LayersModel** format:

```text
app/model/
├── model.json              # TF.js v4 LayersModel topology + weightsManifest
├── group1-shard1of1.bin    # 103,184 bytes of raw float32 weights (exact copy)
└── metadata.json           # Class order, SHA-256, verified metrics & provenance
```

- **Total `app/model/` size:** `115,300` bytes (**0.1100 MB** — **454× below** the 50 MB limit).
- **Training-only layers stripped:** `sequential` (`RandomTranslation`, `RandomContrast`) and `dropout` are exact identities at inference time and removed from the export graph only.
- **Original `.keras` preserved:** Verified identical SHA-256 before and after export.

### Export Parity Verification

| Check | Result |
|---|---|
| `max |orig_keras - inf_keras|` (1,000 dataset images) | `0.000e+00` |
| `max |orig_keras - exported_shard_numpy|` (1,000 dataset images) | `9.537e-07` |
| Argmax class agreement (1,000 dataset images) | **1,000 / 1,000** |
| `max |orig_keras - exported_shard_numpy|` (20 unseen images, seed 2026) | `4.172e-07` |
| Argmax class agreement (20 unseen images) | **20 / 20** (15 / 20 correct on unseen batch) |
| Node.js `app/inference.js` vs Keras (12 test + 8 sample PNGs, all 4 classes) | **20 / 20** argmax match, `max |diff| = 1.290e-06` |

---

## 6. Client-Side Privacy

PixelGuard's web app ([`app/`](./app)) uses **zero external CDNs, fonts, trackers, analytics, or backend endpoints**:
- Images selected via file picker or drag-and-drop are decoded locally in browser memory using `URL.createObjectURL()` and HTML5 `<canvas>`.
- The CNN forward pass runs synchronously in JavaScript using typed `Float32Array` buffers ([`app/inference.js`](./app/inference.js)).
- The in-browser unseen sample generator ([`app/generator.js`](./app/generator.js)) renders fresh synthetic LED grids locally on `<canvas>`.
- After initial page load of static assets (`HTML`/`CSS`/`JS` + `0.11 MB` model), inference operates completely offline with zero network traffic.

---

## 7. Web App Features & Testing Summary

### Features (`PixelGuard/app/`)
- Image upload (file picker & drag-and-drop with MIME type and size validation).
- Side-by-side **Preview** and **64×64 Nearest-Neighbor Model Input** canvas.
- Explicit **Predict Fault Pattern** and **Clear** controls.
- Animated four-class probability bars, predicted class badge, confidence percentage, inference latency (`ms`), and softmax probability sum check.
- Clear loading indicator, error banners, and friendly `file://` CORS guidance if opened without an HTTP server.
- **8 curated held-out test-split sample PNGs** (2 per class, varied LED colors) + **in-browser unseen synthetic image generator** for any class.
- Class definitions, Experiment 3 metrics table, color-coded confusion matrix, and prominent Scientific Integrity & Limitations disclosure.
- Responsive dark LED-inspired visual theme with accessible contrast and reduced-motion support.

### Verification Performed
- **Model export & round-trip:** `py export_model.py` (passed; 1,000/1,000 dataset + 20/20 unseen argmax agreement).
- **Node.js inference & error handling:** `node tests/verify_js_inference.js` (passed; 20/20 argmax match across all 4 classes, average latency `39.06 ms`, probability sums `1.0 ± 1e-5`, 4/4 error-handling assertions passed).
- **Real browser QA (`http://127.0.0.1:8765/`):**
  - Top status pill confirmed `Model Ready • 0.10 MB` (model JSON + binary shard).
  - Zero console errors and `17 / 17` HTTP `200 OK` local asset requests.
  - Tested held-out samples across all 4 classes (`normal`: 38.47%, `missing_pixels`: 79.17%, `unexpected_pixels`: 83.17%, `multiple_anomalies`: 45.67%), each returning probability sum `1.000000`.
  - Generated an unseen synthetic `unexpected_pixels` image in-browser (`Cyan, 1.15×`), verified both previews rendered, and predicted `unexpected_pixels` (`74.38%`, `28.90 ms`).
  - Confirmed responsive layout at mobile/narrow and desktop (`1280 × 900`) viewports, tables, confusion matrix, and scientific integrity disclosures.

---

## 8. Limitations & Scientific Integrity

- **Synthetic dataset origin:** All training, validation, and test images were generated procedurally by `generate_dataset.py`—no photographs of physical LED hardware were used.
- **Fixed digit-8 reference pattern:** Every image depicts perturbations of one fixed 8×8 digit-8 layout. The model is not trained for arbitrary characters, grid dimensions, rotations, glare, or real-world backgrounds.
- **Same-distribution evaluation & style-group split caveat:** The 150-image test split comes from the same synthetic generator. Because `train_model.py` splits image-by-image (`stratify=y`) rather than by shared visual-style group (`number`), matching color/brightness styles can appear in both train and test splits.
- **Spatial pooling ceiling:** `GlobalAveragePooling2D` discards exact LED coordinates before classification, limiting separation between `multiple_anomalies` (`F1 = 0.48`) and single-fault classes.
- **No physical generalisation or electrical diagnosis:** These results do *not* establish generalisation to real LED panels, and PixelGuard classifies *visual patterns* only—it cannot diagnose electrical faults.

---

## 9. How to Run Locally

### Run the Web App (Recommended)
Browsers block `fetch()` calls to `./model/model.json` over `file://`. Start a local static server from `PixelGuard/app`:

```powershell
cd PixelGuard/app
py -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000) in any modern browser.

### Re-run Export & Automated Verification (Optional)
From `PixelGuard/`:

```powershell
# Re-export lossless TF.js LayersModel (reads model/pixelguard_best.keras read-only)
py export_model.py

# Run Node.js numerical parity & error-handling test suite
node tests/verify_js_inference.js
```

---

## 10. GitHub Pages Deployment

`PixelGuard/app/` is a completely static, self-contained bundle with an included `.nojekyll` file and strictly relative paths (`./style.css`, `./inference.js`, `./model/model.json`, `./samples/...`).

To publish on GitHub Pages:
1. Push the repository to GitHub (or publish the contents of `PixelGuard/app/` to a dedicated repository/branch).
2. In **Settings → Pages**:
   - **Source:** *Deploy from a branch* (or use a GitHub Actions workflow uploading `PixelGuard/app` as the Pages artifact if deploying from a monorepo).
   - Select the branch/folder containing `app/index.html` and `.nojekyll`.
3. Once deployed, the entire app and its `0.11 MB` model load directly over HTTPS with zero backend configuration.

---

## 11. Tools & AI Assistance Disclosure

- **Original project scripts & training:** Python 3.13, TensorFlow 2.22.1, NumPy 2.5.4, Pillow, scikit-learn (Experiment 3 & Experiment 4 scripts and `.keras` checkpoints authored prior to export).
- **Model export, web app, verification & documentation:** Built with standard HTML5, CSS3, ES6 JavaScript (`Float32Array`, Canvas 2D API), Node.js test runner, and direct Keras-to-TF.js serialization.
- **AI assistance:** Google Antigravity (AI coding assistant) was used to design and implement the lossless direct exporter (`export_model.py`), the zero-dependency client-side inference engine (`app/inference.js`), the in-browser synthetic generator (`app/generator.js`), the responsive web UI (`app/`), automated Node.js and browser QA tests, README documentation, and the Homework 9 portfolio integration link. All reported metrics, hashes, and verification results were executed and measured directly on the project files.
