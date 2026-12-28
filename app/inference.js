/**
 * PixelGuard Client-Side Inference Engine (Zero External Dependencies)
 *
 * Loads the standard TensorFlow.js LayersModel artifacts:
 *   - ./model/model.json
 *   - ./model/group1-shard1of1.bin
 *
 * Performs exact float32 forward inference matching the exported
 * Experiment 3 Keras CNN:
 *   Input (64, 64, 3) float32 in [0, 1]
 *   -> Conv2D(16, 3x3, same, relu) -> MaxPooling2D(2x2, valid)
 *   -> Conv2D(32, 3x3, same, relu) -> MaxPooling2D(2x2, valid)
 *   -> Conv2D(64, 3x3, same, relu) -> GlobalAveragePooling2D()
 *   -> Dense(32, relu) -> Dense(4, softmax)
 *
 * Works offline in browsers and can also be imported in Node.js for
 * automated numerical parity testing against TensorFlow/Keras.
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.PixelGuardInference = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const INPUT_WIDTH = 64;
  const INPUT_HEIGHT = 64;
  const INPUT_CHANNELS = 3;

  const DEFAULT_CLASSES = [
    "normal",
    "missing_pixels",
    "unexpected_pixels",
    "multiple_anomalies",
  ];

  /**
   * Parse TF.js weightsManifest + concatenated binary shard bytes
   * into a map of { weightName: { data: Float32Array, shape: number[] } }.
   */
  function parseWeightsFromShard(modelJson, arrayBuffer) {
    const manifest = modelJson && modelJson.weightsManifest;
    if (!Array.isArray(manifest) || manifest.length === 0) {
      throw new Error("Invalid model.json: missing weightsManifest.");
    }
    const specs = manifest[0].weights;
    if (!Array.isArray(specs)) {
      throw new Error("Invalid model.json: missing weights list.");
    }

    const totalBytes = arrayBuffer.byteLength;
    const weights = {};
    let byteOffset = 0;

    for (const spec of specs) {
      if (spec.dtype !== "float32") {
        throw new Error(
          `Unsupported weight dtype "${spec.dtype}" for ${spec.name}. Expected float32.`
        );
      }
      const shape = spec.shape;
      const count = shape.reduce((acc, d) => acc * d, 1);
      const nbytes = count * 4;
      if (byteOffset + nbytes > totalBytes) {
        throw new Error(
          `Weight shard truncated while reading "${spec.name}" (need ${
            byteOffset + nbytes
          } bytes, have ${totalBytes}).`
        );
      }
      // Copy slice into aligned Float32Array (works regardless of offset alignment)
      const data = new Float32Array(
        arrayBuffer.slice(byteOffset, byteOffset + nbytes)
      );
      weights[spec.name] = { data, shape };
      byteOffset += nbytes;
    }

    if (byteOffset !== totalBytes) {
      throw new Error(
        `Weight shard length mismatch: parsed ${byteOffset} bytes, shard has ${totalBytes}.`
      );
    }

    const required = [
      "conv2d/kernel",
      "conv2d/bias",
      "conv2d_1/kernel",
      "conv2d_1/bias",
      "conv2d_2/kernel",
      "conv2d_2/bias",
      "dense/kernel",
      "dense/bias",
      "dense_1/kernel",
      "dense_1/bias",
    ];
    for (const name of required) {
      if (!weights[name]) {
        throw new Error(`Missing required weight tensor: ${name}`);
      }
    }

    return weights;
  }

  /**
   * 3x3 Conv2D, stride 1, padding='same', activation='relu' (channels_last).
   * Input shape: [H, W, cIn], Kernel shape: [3, 3, cIn, cOut].
   */
  function conv2dSameRelu(input, h, w, cIn, kernel, bias, cOut) {
    const out = new Float32Array(h * w * cOut);

    for (let y = 0; y < h; y++) {
      const yMin = y > 0 ? -1 : 0;
      const yMax = y < h - 1 ? 1 : 0;
      for (let x = 0; x < w; x++) {
        const xMin = x > 0 ? -1 : 0;
        const xMax = x < w - 1 ? 1 : 0;
        const outBase = (y * w + x) * cOut;

        // Initialize with bias
        for (let co = 0; co < cOut; co++) {
          out[outBase + co] = bias[co];
        }

        // Accumulate 3x3 neighborhood
        for (let dy = yMin; dy <= yMax; dy++) {
          const sy = y + dy;
          const ky = dy + 1;
          for (let dx = xMin; dx <= xMax; dx++) {
            const sx = x + dx;
            const kx = dx + 1;
            const inBase = (sy * w + sx) * cIn;
            const kPosBase = (ky * 3 + kx) * cIn * cOut;

            for (let ci = 0; ci < cIn; ci++) {
              const v = input[inBase + ci];
              if (v === 0) continue;
              const kCiBase = kPosBase + ci * cOut;
              for (let co = 0; co < cOut; co++) {
                out[outBase + co] += v * kernel[kCiBase + co];
              }
            }
          }
        }

        // ReLU activation
        for (let co = 0; co < cOut; co++) {
          if (out[outBase + co] < 0) out[outBase + co] = 0;
        }
      }
    }

    return out;
  }

  /**
   * 2x2 MaxPooling2D, stride 2, padding='valid' (channels_last).
   */
  function maxPool2d(input, h, w, c) {
    const outH = Math.floor(h / 2);
    const outW = Math.floor(w / 2);
    const out = new Float32Array(outH * outW * c);

    for (let y = 0; y < outH; y++) {
      const sy = y * 2;
      for (let x = 0; x < outW; x++) {
        const sx = x * 2;
        const p00 = (sy * w + sx) * c;
        const p01 = p00 + c;
        const p10 = p00 + w * c;
        const p11 = p10 + c;
        const dst = (y * outW + x) * c;

        for (let ch = 0; ch < c; ch++) {
          let m = input[p00 + ch];
          const v01 = input[p01 + ch];
          const v10 = input[p10 + ch];
          const v11 = input[p11 + ch];
          if (v01 > m) m = v01;
          if (v10 > m) m = v10;
          if (v11 > m) m = v11;
          out[dst + ch] = m;
        }
      }
    }

    return { data: out, h: outH, w: outW };
  }

  /**
   * GlobalAveragePooling2D (channels_last).
   */
  function globalAvgPool2d(input, h, w, c) {
    const out = new Float32Array(c);
    const spatial = h * w;
    for (let i = 0; i < spatial; i++) {
      const base = i * c;
      for (let ch = 0; ch < c; ch++) {
        out[ch] += input[base + ch];
      }
    }
    const inv = 1 / spatial;
    for (let ch = 0; ch < c; ch++) {
      out[ch] *= inv;
    }
    return out;
  }

  /**
   * Dense layer with optional ReLU or Softmax activation.
   */
  function dense(input, kernel, bias, inUnits, outUnits, activation) {
    const out = new Float32Array(outUnits);
    for (let o = 0; o < outUnits; o++) {
      let sum = bias[o];
      for (let i = 0; i < inUnits; i++) {
        sum += input[i] * kernel[i * outUnits + o];
      }
      out[o] = sum;
    }

    if (activation === "relu") {
      for (let o = 0; o < outUnits; o++) {
        if (out[o] < 0) out[o] = 0;
      }
    } else if (activation === "softmax") {
      let maxVal = out[0];
      for (let o = 1; o < outUnits; o++) {
        if (out[o] > maxVal) maxVal = out[o];
      }
      let sumExp = 0;
      for (let o = 0; o < outUnits; o++) {
        const e = Math.exp(out[o] - maxVal);
        out[o] = e;
        sumExp += e;
      }
      const invSum = 1 / sumExp;
      for (let o = 0; o < outUnits; o++) {
        out[o] *= invSum;
      }
    }

    return out;
  }

  /**
   * Run forward pass on normalized Float32Array of length 64 * 64 * 3 in [0, 1].
   * Returns Float32Array of 4 softmax probabilities summing to ~1.0.
   */
  function forward(inputRgbFloat32, weights) {
    const expectedLen = INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNELS;
    if (
      !inputRgbFloat32 ||
      inputRgbFloat32.length !== expectedLen
    ) {
      throw new Error(
        `Invalid input tensor length: expected ${expectedLen} (64x64x3), got ${
          inputRgbFloat32 ? inputRgbFloat32.length : 0
        }.`
      );
    }

    // Conv2D(16) -> MaxPool(2x2)
    let x = conv2dSameRelu(
      inputRgbFloat32,
      64,
      64,
      3,
      weights["conv2d/kernel"].data,
      weights["conv2d/bias"].data,
      16
    );
    let pooled = maxPool2d(x, 64, 64, 16); // 32x32x16

    // Conv2D(32) -> MaxPool(2x2)
    x = conv2dSameRelu(
      pooled.data,
      pooled.h,
      pooled.w,
      16,
      weights["conv2d_1/kernel"].data,
      weights["conv2d_1/bias"].data,
      32
    );
    pooled = maxPool2d(x, pooled.h, pooled.w, 32); // 16x16x32

    // Conv2D(64) -> GlobalAveragePooling2D
    x = conv2dSameRelu(
      pooled.data,
      pooled.h,
      pooled.w,
      32,
      weights["conv2d_2/kernel"].data,
      weights["conv2d_2/bias"].data,
      64
    );
    const gap = globalAvgPool2d(x, pooled.h, pooled.w, 64);

    // Dense(32, relu) -> Dense(4, softmax)
    const hidden = dense(
      gap,
      weights["dense/kernel"].data,
      weights["dense/bias"].data,
      64,
      32,
      "relu"
    );
    const probs = dense(
      hidden,
      weights["dense_1/kernel"].data,
      weights["dense_1/bias"].data,
      32,
      4,
      "softmax"
    );

    return probs;
  }

  /**
   * Nearest-neighbor resize of RGBA Uint8ClampedArray -> RGB Float32Array [0, 1].
   * Matches PIL's `Image.resize((64, 64), Image.Resampling.NEAREST)` used by
   * `tf.keras.utils.load_img(path, target_size=(64, 64))`.
   *
   * Also returns a 64x64 RGBA Uint8ClampedArray for rendering the exact
   * model input preview in the browser UI.
   */
  function preprocessNearestRGBA(
    srcRgba,
    srcW,
    srcH,
    dstW = INPUT_WIDTH,
    dstH = INPUT_HEIGHT
  ) {
    if (!srcRgba || srcW <= 0 || srcH <= 0) {
      throw new Error("Invalid source image dimensions for preprocessing.");
    }

    const rgbFloat = new Float32Array(dstW * dstH * 3);
    const previewRgba = new Uint8ClampedArray(dstW * dstH * 4);
    const inv255 = 1 / 255;

    for (let dy = 0; dy < dstH; dy++) {
      // Exact PIL nearest-neighbor center mapping
      const sy = Math.min(srcH - 1, Math.floor(((dy + 0.5) * srcH) / dstH));
      for (let dx = 0; dx < dstW; dx++) {
        const sx = Math.min(srcW - 1, Math.floor(((dx + 0.5) * srcW) / dstW));
        const srcIdx = (sy * srcW + sx) * 4;
        const r = srcRgba[srcIdx];
        const g = srcRgba[srcIdx + 1];
        const b = srcRgba[srcIdx + 2];

        const rgbIdx = (dy * dstW + dx) * 3;
        rgbFloat[rgbIdx] = r * inv255;
        rgbFloat[rgbIdx + 1] = g * inv255;
        rgbFloat[rgbIdx + 2] = b * inv255;

        const pIdx = (dy * dstW + dx) * 4;
        previewRgba[pIdx] = r;
        previewRgba[pIdx + 1] = g;
        previewRgba[pIdx + 2] = b;
        previewRgba[pIdx + 3] = 255;
      }
    }

    return { tensor: rgbFloat, previewRgba };
  }

  /**
   * Browser helper: extract RGBA pixels from an HTMLImageElement or
   * HTMLCanvasElement at native resolution, then apply exact nearest-neighbor
   * 64x64 RGB preprocessing matching Keras `load_img`.
   */
  function preprocessImageElement(source) {
    const srcW = source.naturalWidth || source.width;
    const srcH = source.naturalHeight || source.height;
    if (!srcW || !srcH) {
      throw new Error("Unable to read image dimensions.");
    }
    const canvas = document.createElement("canvas");
    canvas.width = srcW;
    canvas.height = srcH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    // Fill black behind transparent PNGs/WebPs so RGB extraction is deterministic
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, srcW, srcH);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(source, 0, 0, srcW, srcH);
    const imgData = ctx.getImageData(0, 0, srcW, srcH);
    const res = preprocessNearestRGBA(imgData.data, srcW, srcH, INPUT_WIDTH, INPUT_HEIGHT);
    return {
      tensor: res.tensor,
      previewRgba: res.previewRgba,
      originalWidth: srcW,
      originalHeight: srcH,
    };
  }

  /**
   * Load model.json and binary weight shard(s) over HTTP(S) / localhost.
   */
  async function loadModel(modelUrl = "./model/model.json") {
    const modelResp = await fetch(modelUrl, { cache: "no-store" });
    if (!modelResp.ok) {
      throw new Error(
        `Failed to fetch model manifest (${modelResp.status} ${modelResp.statusText}).`
      );
    }
    const modelJson = await modelResp.json();
    const manifest = modelJson.weightsManifest && modelJson.weightsManifest[0];
    if (!manifest || !Array.isArray(manifest.paths) || manifest.paths.length === 0) {
      throw new Error("Invalid model.json: missing weightsManifest[0].paths.");
    }

    const baseUrl = modelUrl.slice(0, modelUrl.lastIndexOf("/") + 1);
    const buffers = [];
    let totalBytes = 0;

    for (const relPath of manifest.paths) {
      const shardResp = await fetch(baseUrl + relPath, { cache: "no-store" });
      if (!shardResp.ok) {
        throw new Error(
          `Failed to fetch weight shard "${relPath}" (${shardResp.status} ${shardResp.statusText}).`
        );
      }
      const buf = await shardResp.arrayBuffer();
      buffers.push(buf);
      totalBytes += buf.byteLength;
    }

    const merged = new Uint8Array(totalBytes);
    let offset = 0;
    for (const buf of buffers) {
      merged.set(new Uint8Array(buf), offset);
      offset += buf.byteLength;
    }

    const weights = parseWeightsFromShard(modelJson, merged.buffer);

    const modelJsonBytes = JSON.stringify(modelJson).length;
    const totalParams = manifest.weights.reduce(
      (sum, spec) => sum + spec.shape.reduce((a, b) => a * b, 1),
      0
    );

    return {
      modelJson,
      weights,
      classes: DEFAULT_CLASSES.slice(),
      totalParams,
      weightsBytes: totalBytes,
      modelJsonBytes,
      predict(inputRgbFloat32) {
        const t0 =
          typeof performance !== "undefined" ? performance.now() : Date.now();
        const probs = forward(inputRgbFloat32, weights);
        const t1 =
          typeof performance !== "undefined" ? performance.now() : Date.now();
        let bestIdx = 0;
        let bestProb = probs[0];
        let sum = probs[0];
        for (let i = 1; i < probs.length; i++) {
          sum += probs[i];
          if (probs[i] > bestProb) {
            bestProb = probs[i];
            bestIdx = i;
          }
        }
        return {
          predictedIndex: bestIdx,
          predictedClass: DEFAULT_CLASSES[bestIdx],
          confidence: bestProb,
          probabilities: Array.from(probs),
          probabilitySum: sum,
          latencyMs: t1 - t0,
        };
      },
    };
  }

  return {
    INPUT_WIDTH,
    INPUT_HEIGHT,
    INPUT_CHANNELS,
    DEFAULT_CLASSES,
    parseWeightsFromShard,
    forward,
    preprocessNearestRGBA,
    preprocessImageElement,
    loadModel,
  };
});
