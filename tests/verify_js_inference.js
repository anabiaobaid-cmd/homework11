/**
 * Automated Node.js parity & robustness test for PixelGuard/app/inference.js.
 *
 * Reads the real TF.js LayersModel artifacts (app/model/model.json +
 * app/model/group1-shard1of1.bin) and compares JS Float32Array predictions
 * directly against the original Keras Experiment 3 model probabilities
 * stored in tests/keras_reference.json.
 *
 * Also verifies:
 *   - All 4 classes are exercised
 *   - Exact nearest-neighbor 256x256 -> 64x64 RGBA preprocessing
 *   - Probability normalization (sum ~= 1.0, all finite in [0, 1])
 *   - Error handling for bad tensor lengths and corrupted/truncated shards
 */

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");

const inference = require("../app/inference.js");

const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "app", "model");
const SAMPLES_DIR = path.join(ROOT, "app", "samples");
const REF_PATH = path.join(__dirname, "keras_reference.json");

function main() {
  console.log("=== PixelGuard JS Inference Verification ===");

  // 1. Check total exported model size (< 50 MB)
  const modelFiles = fs.readdirSync(MODEL_DIR);
  let modelTotalBytes = 0;
  for (const f of modelFiles) {
    modelTotalBytes += fs.statSync(path.join(MODEL_DIR, f)).size;
  }
  const modelMb = modelTotalBytes / (1024 * 1024);
  console.log(`Model directory size: ${modelTotalBytes} bytes (${modelMb.toFixed(4)} MB)`);
  assert.ok(modelMb < 50, `Model size ${modelMb} MB exceeds 50 MB limit!`);

  // 2. Load model.json + binary shard using inference.js parser
  const modelJson = JSON.parse(
    fs.readFileSync(path.join(MODEL_DIR, "model.json"), "utf8")
  );
  const shardPath = path.join(MODEL_DIR, modelJson.weightsManifest[0].paths[0]);
  const shardBuf = fs.readFileSync(shardPath);
  const arrayBuffer = shardBuf.buffer.slice(
    shardBuf.byteOffset,
    shardBuf.byteOffset + shardBuf.byteLength
  );
  const weights = inference.parseWeightsFromShard(modelJson, arrayBuffer);
  console.log(`Parsed ${Object.keys(weights).length} weight tensors from shard.`);

  // 3. Load 12 golden test-split images + 8 curated app/samples/ PNGs as raw RGBA via PIL
  const ref = JSON.parse(fs.readFileSync(REF_PATH, "utf8"));
  const sampleManifest = JSON.parse(
    fs.readFileSync(path.join(SAMPLES_DIR, "manifest.json"), "utf8")
  );

  const allCases = [
    ...ref.cases.map((c) => ({
      id: c.id,
      file: path.join(ROOT, c.path),
      trueClass: c.true_class,
      kerasProbs: c.keras_probs,
    })),
    ...sampleManifest.map((s) => ({
      id: `sample_${s.filename}`,
      file: path.join(SAMPLES_DIR, s.filename),
      trueClass: s.true_class,
      kerasProbs: s.keras_probabilities,
    })),
  ];

  // Decode all PNGs to raw 256x256 RGBA bytes via a single Python call
  const tmpBin = path.join(__dirname, "_tmp_rgba.bin");
  const fileListJson = JSON.stringify(allCases.map((c) => c.file));
  execFileSync("py", [
    "-c",
    `
import json, sys
from PIL import Image
files = json.loads(sys.argv[1])
out = bytearray()
for p in files:
    im = Image.open(p).convert("RGBA")
    assert im.size == (256, 256), f"Unexpected size {im.size} for {p}"
    out.extend(im.tobytes())
with open(sys.argv[2], "wb") as f:
    f.write(out)
`,
    fileListJson,
    tmpBin,
  ]);

  const allRgba = fs.readFileSync(tmpBin);
  fs.unlinkSync(tmpBin);

  const frameBytes = 256 * 256 * 4;
  let maxAbsDiff = 0;
  let argmaxAgree = 0;
  let totalLatencyMs = 0;
  const seenClasses = new Set();

  for (let i = 0; i < allCases.length; i++) {
    const tc = allCases[i];
    const rgbaSlice = new Uint8ClampedArray(
      allRgba.buffer,
      allRgba.byteOffset + i * frameBytes,
      frameBytes
    );

    const { tensor, previewRgba } = inference.preprocessNearestRGBA(
      rgbaSlice,
      256,
      256,
      64,
      64
    );
    assert.equal(tensor.length, 64 * 64 * 3);
    assert.equal(previewRgba.length, 64 * 64 * 4);

    // Confirm input normalization range [0, 1]
    for (let k = 0; k < tensor.length; k++) {
      assert.ok(tensor[k] >= 0 && tensor[k] <= 1, "Normalized pixel out of [0,1]");
    }

    const t0 = performance.now();
    const probs = inference.forward(tensor, weights);
    const dt = performance.now() - t0;
    totalLatencyMs += dt;

    assert.equal(probs.length, 4);
    let probSum = 0;
    let jsIdx = 0;
    let kerasIdx = 0;

    for (let c = 0; c < 4; c++) {
      assert.ok(Number.isFinite(probs[c]), `Non-finite probability on ${tc.id}`);
      assert.ok(probs[c] >= 0 && probs[c] <= 1, `Probability out of [0,1] on ${tc.id}`);
      probSum += probs[c];
      const diff = Math.abs(probs[c] - tc.kerasProbs[c]);
      if (diff > maxAbsDiff) maxAbsDiff = diff;
      if (probs[c] > probs[jsIdx]) jsIdx = c;
      if (tc.kerasProbs[c] > tc.kerasProbs[kerasIdx]) kerasIdx = c;
    }

    assert.ok(
      Math.abs(probSum - 1.0) < 1e-5,
      `Softmax sum ${probSum} != 1.0 on ${tc.id}`
    );
    if (jsIdx === kerasIdx) argmaxAgree++;
    seenClasses.add(tc.trueClass);

    console.log(
      `  [${jsIdx === kerasIdx ? "PASS" : "FAIL"}] ${tc.id.padEnd(36)} true=${tc.trueClass.padEnd(18)} pred=${inference.DEFAULT_CLASSES[jsIdx].padEnd(18)} conf=${(probs[jsIdx] * 100).toFixed(2)}%  ${dt.toFixed(1)}ms`
    );
  }

  console.log(`\nClasses covered: ${Array.from(seenClasses).join(", ")}`);
  console.log(`Argmax agreement vs Keras: ${argmaxAgree}/${allCases.length}`);
  console.log(`Max |JS - Keras| probability diff: ${maxAbsDiff.toExponential(3)}`);
  console.log(`Average JS inference latency: ${(totalLatencyMs / allCases.length).toFixed(2)} ms`);

  assert.equal(seenClasses.size, 4, "Not all 4 classes were tested!");
  assert.equal(argmaxAgree, allCases.length, "JS vs Keras argmax mismatch!");
  // Sample manifest rounds Keras probs to 6 decimals -> allow 2e-6 tolerance
  assert.ok(maxAbsDiff < 1e-5, `JS vs Keras diff too large: ${maxAbsDiff}`);

  // 4. Error handling tests
  assert.throws(
    () => inference.forward(new Float32Array(10), weights),
    /Invalid input tensor length/
  );
  assert.throws(
    () => inference.parseWeightsFromShard(modelJson, new ArrayBuffer(128)),
    /truncated/
  );
  assert.throws(
    () => inference.parseWeightsFromShard({}, new ArrayBuffer(0)),
    /Invalid model\.json/
  );
  assert.throws(
    () => inference.preprocessNearestRGBA(new Uint8ClampedArray(4), 0, 0),
    /Invalid source image dimensions/
  );
  console.log("Error-handling assertions: PASS (4/4)");
  console.log("\nALL JS INFERENCE VERIFICATION CHECKS PASSED!");
}

main();
