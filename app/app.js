/**
 * PixelGuard Web App Controller
 *
 * Connects the responsive LED diagnostic UI to the zero-dependency
 * client-side inference engine (`./inference.js`) and synthetic sample
 * generator (`./generator.js`).
 */

(function () {
  "use strict";

  const CLASS_INFO = {
    normal: {
      label: "Normal",
      desc: "Pattern matches the fixed digit-8 reference with no detected missing or unexpected illuminated cells.",
    },
    missing_pixels: {
      label: "Missing Pixels",
      desc: "Visual pattern resembles 2–5 reference LEDs turned off. This is a visual pattern prediction, not an electrical fault diagnosis.",
    },
    unexpected_pixels: {
      label: "Unexpected Pixels",
      desc: "Visual pattern resembles 2–5 extra illuminated LEDs outside the fixed digit-8 reference pattern.",
    },
    multiple_anomalies: {
      label: "Multiple Anomalies",
      desc: "Visual pattern resembles combined missing and unexpected LEDs. This is the hardest class for Experiment 3 (F1 = 0.48).",
    },
  };

  const CLASSES = [
    "normal",
    "missing_pixels",
    "unexpected_pixels",
    "multiple_anomalies",
  ];

  // Fallback metrics matching model/evaluation.txt & export_model.py
  const FALLBACK_META = {
    parameters: 25796,
    weights_bytes: 103184,
    source_model_sha256:
      "36074a4b2921853f96644ee5f5447dbb0efb4f0127e07148a1b859d16795ef54",
    reference_pattern: [
      "00111100",
      "01100110",
      "11000011",
      "11000011",
      "01100110",
      "11000011",
      "11000011",
      "01111110",
    ],
    evaluation: {
      test_accuracy: 0.6933,
      test_loss: 0.8534,
      confusion_matrix: [
        [26, 0, 4, 8],
        [0, 28, 0, 9],
        [5, 0, 33, 0],
        [6, 9, 5, 17],
      ],
      per_class: {
        normal: { precision: 0.7027, recall: 0.6842, f1: 0.6933, support: 38 },
        missing_pixels: { precision: 0.7568, recall: 0.7568, f1: 0.7568, support: 37 },
        unexpected_pixels: { precision: 0.7857, recall: 0.8684, f1: 0.825, support: 38 },
        multiple_anomalies: { precision: 0.5, recall: 0.4595, f1: 0.4789, support: 37 },
      },
    },
  };

  // DOM references
  const statusPill = document.getElementById("model-status-pill");
  const statusText = document.getElementById("model-status-text");
  const heroModelSize = document.getElementById("hero-model-size");
  const fileBanner = document.getElementById("file-protocol-banner");
  const errorBanner = document.getElementById("error-banner");
  const errorMessage = document.getElementById("error-message");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const previewImg = document.getElementById("preview-img");
  const previewEmpty = document.getElementById("preview-empty");
  const inputCanvas = document.getElementById("input-canvas");
  const canvasEmpty = document.getElementById("canvas-empty");
  const origDims = document.getElementById("orig-dims");
  const sourceName = document.getElementById("source-name");
  const sourceOrigin = document.getElementById("source-origin");
  const predictBtn = document.getElementById("predict-btn");
  const predictSpinner = document.getElementById("predict-spinner");
  const predictBtnLabel = document.getElementById("predict-btn-label");
  const clearBtn = document.getElementById("clear-btn");
  const sampleGrid = document.getElementById("sample-grid");
  const genSelect = document.getElementById("gen-class-select");
  const genBtn = document.getElementById("gen-btn");
  const verdictCard = document.getElementById("verdict-card");
  const verdictClass = document.getElementById("verdict-class");
  const verdictConfidence = document.getElementById("verdict-confidence");
  const verdictNote = document.getElementById("verdict-note");
  const groundTruthPill = document.getElementById("ground-truth-pill");
  const telLatency = document.getElementById("tel-latency");
  const telSum = document.getElementById("tel-sum");
  const telEngine = document.getElementById("tel-engine");
  const modelSha = document.getElementById("model-sha256");

  // Application state
  let loadedModel = null;
  let currentTensor = null;
  let currentGroundTruth = null;
  let currentObjectUrl = null;
  let activeSampleBtn = null;

  function setStatus(state, text) {
    statusPill.className = `pill status-pill ${state}`;
    statusText.textContent = text;
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.classList.add("hidden");
    errorMessage.textContent = "";
  }

  function updatePredictAvailability() {
    predictBtn.disabled = !(loadedModel && currentTensor);
    clearBtn.disabled = !currentTensor && previewImg.classList.contains("hidden");
  }

  function resetPredictionView() {
    verdictCard.setAttribute("data-class", "");
    verdictClass.textContent = currentTensor ? "Ready to analyze" : "Awaiting input";
    verdictConfidence.textContent = "—";
    verdictNote.innerHTML = currentTensor
      ? 'Click <strong>Predict Fault Pattern</strong> to run local inference in your browser.'
      : 'Upload an LED matrix image, choose a held-out test sample, or generate a new synthetic image, then click <strong>Predict Fault Pattern</strong>.';
    groundTruthPill.classList.add("hidden");
    groundTruthPill.className = "ground-truth-pill hidden";
    telLatency.textContent = "—";
    telSum.textContent = "—";

    for (const cls of CLASSES) {
      document.getElementById(`pct-${cls}`).textContent = "0.00%";
      document.getElementById(`bar-${cls}`).style.width = "0%";
      const item = document.querySelector(`.prob-item[data-class="${cls}"]`);
      if (item) item.classList.remove("top");
    }
  }

  function renderReferenceGrid(pattern) {
    const grid = document.getElementById("reference-grid");
    grid.innerHTML = "";
    for (const row of pattern) {
      for (const ch of row) {
        const dot = document.createElement("span");
        dot.className = ch === "1" ? "ref-dot on" : "ref-dot";
        grid.appendChild(dot);
      }
    }
  }

  function renderMetrics(meta) {
    const tbody = document.getElementById("metrics-tbody");
    tbody.innerHTML = "";
    const perClass = meta.evaluation.per_class;
    for (const cls of CLASSES) {
      const m = perClass[cls];
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${cls}</code></td>
        <td class="num">${m.precision.toFixed(2)}</td>
        <td class="num">${m.recall.toFixed(2)}</td>
        <td class="num">${m.f1.toFixed(2)}</td>
        <td class="num">${m.support}</td>
      `;
      tbody.appendChild(tr);
    }

    const cmTable = document.getElementById("cm-table");
    cmTable.innerHTML = "";
    const shortLabels = ["Normal", "Missing", "Unexp.", "Multiple"];
    const cm = meta.evaluation.confusion_matrix;

    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    hr.innerHTML = `<th>True \\ Pred</th>` + shortLabels.map((l) => `<th>${l}</th>`).join("");
    thead.appendChild(hr);
    cmTable.appendChild(thead);

    const tbodyCm = document.createElement("tbody");
    for (let r = 0; r < cm.length; r++) {
      const rowMax = Math.max(...cm[r], 1);
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = shortLabels[r];
      tr.appendChild(th);

      for (let c = 0; c < cm[r].length; c++) {
        const val = cm[r][c];
        const td = document.createElement("td");
        td.textContent = String(val);
        const alpha = val === 0 ? 0.04 : 0.14 + 0.55 * (val / rowMax);
        if (r === c) {
          td.style.backgroundColor = `rgba(30, 255, 100, ${alpha.toFixed(2)})`;
          td.style.color = val > 20 ? "#04130a" : "#e9fff0";
        } else if (val > 0) {
          td.style.backgroundColor = `rgba(255, 70, 90, ${(alpha * 0.85).toFixed(2)})`;
          td.style.color = "#ffe4e8";
        } else {
          td.style.backgroundColor = "rgba(148, 163, 184, 0.05)";
          td.style.color = "#64748b";
        }
        tr.appendChild(td);
      }
      tbodyCm.appendChild(tr);
    }
    cmTable.appendChild(tbodyCm);
  }

  function clearActiveSample() {
    if (activeSampleBtn) {
      activeSampleBtn.classList.remove("active");
      activeSampleBtn = null;
    }
  }

  function revokeTempUrl() {
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
  }

  function applyPreprocessedImage(element, metaLabel, originLabel, groundTruth = null) {
    clearError();
    const prep = window.PixelGuardInference.preprocessImageElement(element);
    currentTensor = prep.tensor;
    currentGroundTruth = groundTruth;

    // Render 64x64 exact nearest-neighbor model input canvas
    const ctx = inputCanvas.getContext("2d");
    const imgData = new ImageData(prep.previewRgba, 64, 64);
    ctx.putImageData(imgData, 0, 0);
    inputCanvas.classList.remove("hidden");
    canvasEmpty.classList.add("hidden");

    origDims.textContent = `${prep.originalWidth}×${prep.originalHeight}`;
    sourceName.textContent = `Source: ${metaLabel}`;
    sourceOrigin.textContent = `Origin: ${originLabel}`;

    resetPredictionView();
    updatePredictAvailability();
  }

  function loadImageFromSrc(src, metaLabel, originLabel, groundTruth = null) {
    clearError();
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        previewImg.src = src;
        previewImg.classList.remove("hidden");
        previewEmpty.classList.add("hidden");
        try {
          applyPreprocessedImage(img, metaLabel, originLabel, groundTruth);
          resolve();
        } catch (err) {
          showError(`Preprocessing error: ${err.message}`);
          reject(err);
        }
      };
      img.onerror = () => {
        const msg = "Could not decode this image file. Please select a valid PNG, JPG, WebP, or BMP image.";
        showError(msg);
        reject(new Error(msg));
      };
      img.src = src;
    });
  }

  function handleFile(file) {
    clearError();
    clearActiveSample();
    if (!file) return;

    if (!file.type || !file.type.startsWith("image/")) {
      showError(
        `Unsupported file type (${file.type || "unknown"}). Please upload a valid image (PNG, JPG, WebP, or BMP).`
      );
      return;
    }

    const maxBytes = 20 * 1024 * 1024;
    if (file.size > maxBytes) {
      showError(
        `File is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Please use an image under 20 MB.`
      );
      return;
    }

    revokeTempUrl();
    currentObjectUrl = URL.createObjectURL(file);
    loadImageFromSrc(currentObjectUrl, file.name, "User upload (local)", null).catch(() => {});
  }

  async function runPrediction() {
    if (!loadedModel) {
      showError("Model is not loaded yet. Please wait for initialization to finish.");
      return;
    }
    if (!currentTensor) {
      showError("Please upload or choose an image before clicking Predict.");
      return;
    }

    clearError();
    predictBtn.disabled = true;
    predictSpinner.classList.remove("hidden");
    predictBtnLabel.textContent = "Analyzing…";

    // Yield one frame so loading state visibly renders before sync compute
    await new Promise((r) => requestAnimationFrame(() => r()));

    try {
      const res = loadedModel.predict(currentTensor);
      const info = CLASS_INFO[res.predictedClass];

      verdictCard.setAttribute("data-class", res.predictedClass);
      verdictClass.textContent = `${info.label} (${res.predictedClass})`;
      verdictConfidence.textContent = `${(res.confidence * 100).toFixed(2)}%`;
      verdictNote.textContent = info.desc;

      if (currentGroundTruth) {
        const matched = currentGroundTruth === res.predictedClass;
        groundTruthPill.className = `ground-truth-pill ${
          matched ? "match" : "mismatch"
        }`;
        groundTruthPill.textContent = matched
          ? `✓ Matches label: ${currentGroundTruth}`
          : `⚠ Label is ${currentGroundTruth} (predicted ${res.predictedClass})`;
        groundTruthPill.classList.remove("hidden");
      } else {
        groundTruthPill.classList.add("hidden");
      }

      CLASSES.forEach((cls, idx) => {
        const pct = res.probabilities[idx] * 100;
        document.getElementById(`pct-${cls}`).textContent = `${pct.toFixed(2)}%`;
        document.getElementById(`bar-${cls}`).style.width = `${pct.toFixed(2)}%`;
        const item = document.querySelector(`.prob-item[data-class="${cls}"]`);
        if (item) item.classList.toggle("top", idx === res.predictedIndex);
      });

      telLatency.textContent = `${res.latencyMs.toFixed(2)} ms`;
      telSum.textContent = res.probabilitySum.toFixed(6);
      telEngine.textContent = "JS Float32Array";
    } catch (err) {
      showError(`Prediction failed: ${err.message}`);
    } finally {
      predictSpinner.classList.add("hidden");
      predictBtnLabel.textContent = "Predict Fault Pattern";
      updatePredictAvailability();
    }
  }

  function clearWorkspace() {
    clearError();
    clearActiveSample();
    revokeTempUrl();
    currentTensor = null;
    currentGroundTruth = null;
    fileInput.value = "";
    previewImg.classList.add("hidden");
    previewImg.removeAttribute("src");
    previewEmpty.classList.remove("hidden");
    inputCanvas.classList.add("hidden");
    canvasEmpty.classList.remove("hidden");
    origDims.textContent = "—";
    sourceName.textContent = "Source: none";
    sourceOrigin.textContent = "Origin: —";
    resetPredictionView();
    updatePredictAvailability();
  }

  async function loadSamples() {
    try {
      const resp = await fetch("./samples/manifest.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const samples = await resp.json();
      sampleGrid.innerHTML = "";

      for (const s of samples) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.title = `${s.true_class} (${s.color}, test split ${s.source_file})`;

        const shortCls = s.true_class
          .replace("unexpected_pixels", "unexpected")
          .replace("missing_pixels", "missing")
          .replace("multiple_anomalies", "multiple");

        btn.innerHTML = `
          <img src="./samples/${s.filename}" alt="${s.true_class} ${s.color} sample" loading="lazy" />
          <span>${shortCls}<br />${s.color}</span>
        `;

        btn.addEventListener("click", () => {
          clearActiveSample();
          btn.classList.add("active");
          activeSampleBtn = btn;
          revokeTempUrl();
          loadImageFromSrc(
            `./samples/${s.filename}`,
            s.filename,
            `Test split (${s.color})`,
            s.true_class
          ).catch(() => {});
        });

        sampleGrid.appendChild(btn);
      }
    } catch (err) {
      sampleGrid.innerHTML = `<div class="preview-empty" style="grid-column: 1 / -1;">Sample images unavailable (${err.message}).</div>`;
    }
  }

  async function loadMetadataAndUI() {
    let meta = FALLBACK_META;
    try {
      const resp = await fetch("./model/metadata.json", { cache: "no-store" });
      if (resp.ok) {
        meta = await resp.json();
      }
    } catch (_) {
      // Fallback metrics remain accurate for Experiment 3
    }
    renderReferenceGrid(meta.reference_pattern || FALLBACK_META.reference_pattern);
    renderMetrics(meta);
    if (meta.source_model_sha256) {
      modelSha.textContent = meta.source_model_sha256;
    }
  }

  async function init() {
    // Immediate offline fallback render for reference grid & metrics
    renderReferenceGrid(FALLBACK_META.reference_pattern);
    renderMetrics(FALLBACK_META);

    if (window.location.protocol === "file:") {
      fileBanner.classList.remove("hidden");
      setStatus("error", "Local server required");
      showError(
        "Model cannot be fetched via file:// due to browser CORS policy. Run `py -m http.server 8000` inside PixelGuard/app and open http://localhost:8000."
      );
      return;
    }

    await loadMetadataAndUI();
    await loadSamples();

    try {
      setStatus("loading", "Loading model…");
      loadedModel = await window.PixelGuardInference.loadModel("./model/model.json");
      const totalMb =
        (loadedModel.weightsBytes + loadedModel.modelJsonBytes) / (1024 * 1024);
      heroModelSize.textContent = `${totalMb.toFixed(2)} MB`;
      setStatus("ready", `Model Ready • ${totalMb.toFixed(2)} MB`);
      updatePredictAvailability();
    } catch (err) {
      setStatus("error", "Model failed to load");
      showError(
        `Unable to load ./model/model.json: ${err.message}. Verify the model files exist in app/model/ and that you are serving the site over HTTP(S).`
      );
    }
  }

  // Event bindings
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handleFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  predictBtn.addEventListener("click", runPrediction);
  clearBtn.addEventListener("click", clearWorkspace);

  genBtn.addEventListener("click", () => {
    clearActiveSample();
    revokeTempUrl();
    const chosen = genSelect.value;
    const category =
      chosen === "random"
        ? CLASSES[Math.floor(Math.random() * CLASSES.length)]
        : chosen;
    const sample = window.PixelGuardGenerator.generateSample(category);
    previewImg.src = sample.dataUrl;
    previewImg.classList.remove("hidden");
    previewEmpty.classList.add("hidden");
    applyPreprocessedImage(
      sample.canvas,
      `generated_${category}.png`,
      `Unseen synthetic (${sample.colorName}, ${sample.brightness}×)`,
      category
    );
  });

  init();
})();
