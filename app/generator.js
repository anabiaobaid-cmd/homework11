/**
 * PixelGuard In-Browser Synthetic Test Image Generator
 *
 * Mirrors `generate_dataset.py` (fixed digit-8 reference on an 8x8 LED matrix)
 * strictly client-side in HTML5 Canvas so visitors can generate brand-new
 * unseen synthetic images without leaving the browser or uploading anything.
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.PixelGuardGenerator = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const IMAGE_SIZE = 256;

  const REFERENCE = [
    "00111100",
    "01100110",
    "11000011",
    "11000011",
    "01100110",
    "11000011",
    "11000011",
    "01111110",
  ];

  const COLORS = [
    { name: "Cyan", rgb: [0, 220, 255] },
    { name: "Green", rgb: [30, 255, 100] },
    { name: "Amber", rgb: [255, 170, 20] },
    { name: "Red", rgb: [255, 70, 90] },
  ];

  const BACKGROUNDS = [
    [12, 16, 23],
    [22, 27, 35],
    [30, 34, 42],
    [15, 20, 28],
  ];

  function randInt(min, max) {
    return min + Math.floor(Math.random() * (max - min + 1));
  }

  function sampleUnique(arr, count) {
    const copy = arr.slice();
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
    }
    return copy.slice(0, count);
  }

  function createGrid(category) {
    const grid = REFERENCE.map((row) =>
      row.split("").map((ch) => ch === "1")
    );
    const lit = [];
    const unlit = [];
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        if (grid[r][c]) lit.push([r, c]);
        else unlit.push([r, c]);
      }
    }

    let missingCount = 0;
    let unexpectedCount = 0;

    if (category === "missing_pixels" || category === "multiple_anomalies") {
      missingCount = randInt(2, 5);
      for (const [r, c] of sampleUnique(lit, missingCount)) {
        grid[r][c] = false;
      }
    }

    if (category === "unexpected_pixels" || category === "multiple_anomalies") {
      unexpectedCount = randInt(2, 5);
      for (const [r, c] of sampleUnique(unlit, unexpectedCount)) {
        grid[r][c] = true;
      }
    }

    return { grid, missingCount, unexpectedCount };
  }

  function scaleRgb(rgb, factor) {
    return [
      Math.max(0, Math.min(255, Math.round(rgb[0] * factor))),
      Math.max(0, Math.min(255, Math.round(rgb[1] * factor))),
      Math.max(0, Math.min(255, Math.round(rgb[2] * factor))),
    ];
  }

  function rgbCss(rgb) {
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  /**
   * Generates a 256x256 canvas matching generate_dataset.py's visual style.
   * Returns { canvas, dataUrl, trueClass, colorName, brightness, missingCount, unexpectedCount }.
   */
  function generateSample(category) {
    const color = COLORS[randInt(0, COLORS.length - 1)];
    const bg = BACKGROUNDS[randInt(0, BACKGROUNDS.length - 1)];
    const brightness = 0.75 + Math.random() * 0.4; // [0.75, 1.15]
    const { grid, missingCount, unexpectedCount } = createGrid(category);

    const canvas = document.createElement("canvas");
    canvas.width = IMAGE_SIZE;
    canvas.height = IMAGE_SIZE;
    const ctx = canvas.getContext("2d");

    // Background (pre-multiplied by brightness factor to mirror PIL ImageEnhance.Brightness)
    ctx.fillStyle = rgbCss(scaleRgb(bg, brightness));
    ctx.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);

    // Outer matrix housing
    roundRectPath(ctx, 18, 18, 220, 220, 12);
    ctx.fillStyle = rgbCss(scaleRgb([7, 10, 15], brightness));
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = rgbCss(scaleRgb([85, 95, 110], brightness));
    ctx.stroke();

    // 8x8 LED circles (matching generate_dataset.py scale=25, margin=28, ellipse +3..+22)
    const scale = 25;
    const margin = 28;
    const ledOn = rgbCss(scaleRgb(color.rgb, brightness));
    const ledOff = rgbCss(scaleRgb([25, 30, 38], brightness));

    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const cx = margin + c * scale + 12.5;
        const cy = margin + r * scale + 12.5;
        ctx.beginPath();
        ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
        ctx.fillStyle = grid[r][c] ? ledOn : ledOff;
        ctx.fill();
      }
    }

    return {
      canvas,
      dataUrl: canvas.toDataURL("image/png"),
      trueClass: category,
      colorName: color.name,
      brightness: Number(brightness.toFixed(2)),
      missingCount,
      unexpectedCount,
      grid,
    };
  }

  return {
    IMAGE_SIZE,
    REFERENCE,
    COLORS,
    generateSample,
  };
});
