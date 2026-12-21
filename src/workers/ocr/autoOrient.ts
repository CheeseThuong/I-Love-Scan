import type { RotationAngle } from '../../types/scanner';

export interface ProjectionOrientationMetrics {
  /** Whether vertical text lines dominate (page photographed sideways by 90°/270°) */
  isSideways: boolean;
  /** Ratio of vertical projection variance to horizontal projection variance */
  verticalToHorizontalRatio: number;
  /** Fraction of dark ink pixels in the analyzed area (0..1) */
  inkRatio: number;
}

/**
 * Pure algorithmic Auto-Orientation 90° detector using Horizontal vs Vertical
 * Projection Profile Variance on grayscale pixel data.
 *
 * Horizontal printed lines create high row-to-row ink variance (text rows alternating
 * with white inter-line spacing) and flatter column variance. Sideways text flips
 * this signature cleanly (varV >> varH).
 */
export function detectTextOrientation90(
  gray: Uint8Array,
  width: number,
  height: number
): ProjectionOrientationMetrics {
  if (width < 32 || height < 32) {
    return { isSideways: false, verticalToHorizontalRatio: 1, inkRatio: 0 };
  }

  // Crop 6% border margin so dark desk borders or scanner edges don't skew projections
  const x0 = Math.floor(width * 0.06);
  const y0 = Math.floor(height * 0.06);
  const x1 = Math.ceil(width * 0.94);
  const y1 = Math.ceil(height * 0.94);
  const roiW = Math.max(1, x1 - x0);
  const roiH = Math.max(1, y1 - y0);

  // Compute Otsu threshold over ROI to isolate ink pixels robustly under varied lighting
  const hist = new Uint32Array(256);
  let totalPixels = 0;
  for (let y = y0; y < y1; y++) {
    const rowOff = y * width;
    for (let x = x0; x < x1; x++) {
      hist[gray[rowOff + x]]++;
      totalPixels++;
    }
  }

  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];

  let sumB = 0;
  let wB = 0;
  let maxBetween = -1;
  let threshold = 150;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = totalPixels - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxBetween) {
      maxBetween = between;
      threshold = t;
    }
  }
  // Guard threshold against pure white blank sheets
  const inkCutoff = Math.min(205, Math.max(40, threshold));

  const rowCounts = new Float64Array(roiH);
  const colCounts = new Float64Array(roiW);
  let inkPixels = 0;

  for (let y = 0; y < roiH; y++) {
    const rowOff = (y0 + y) * width + x0;
    let rSum = 0;
    for (let x = 0; x < roiW; x++) {
      if (gray[rowOff + x] < inkCutoff) {
        rSum++;
        colCounts[x]++;
      }
    }
    rowCounts[y] = rSum / roiW;
    inkPixels += rSum;
  }

  for (let x = 0; x < roiW; x++) {
    colCounts[x] = colCounts[x] / roiH;
  }

  const inkRatio = inkPixels / Math.max(1, totalPixels);
  if (inkRatio < 0.008 || inkRatio > 0.65) {
    return { isSideways: false, verticalToHorizontalRatio: 1, inkRatio };
  }

  const variance = (arr: Float64Array): number => {
    let mean = 0;
    for (let i = 0; i < arr.length; i++) mean += arr[i];
    mean /= Math.max(1, arr.length);
    let sumSq = 0;
    for (let i = 0; i < arr.length; i++) {
      const diff = arr[i] - mean;
      sumSq += diff * diff;
    }
    return sumSq / Math.max(1, arr.length);
  };

  // Compute local gradient energy of projection profiles (captures sharp line-gap periodicity
  // even better than raw variance when columns/margins vary)
  const profileEnergy = (arr: Float64Array): number => {
    let energy = 0;
    for (let i = 1; i < arr.length; i++) {
      const d = arr[i] - arr[i - 1];
      energy += d * d;
    }
    return energy / Math.max(1, arr.length - 1);
  };

  const scoreH = variance(rowCounts) * 0.65 + profileEnergy(rowCounts) * 4.0;
  const scoreV = variance(colCounts) * 0.65 + profileEnergy(colCounts) * 4.0;
  const ratio = scoreV / Math.max(1e-9, scoreH);

  return {
    isSideways: ratio > 1.55,
    verticalToHorizontalRatio: Number(ratio.toFixed(3)),
    inkRatio: Number(inkRatio.toFixed(4)),
  };
}

/**
 * Analyzes an ImageBitmap inside a Web Worker using OffscreenCanvas to determine
 * whether the document text is lying sideways (90°/270°).
 */
export function analyzeBitmapSideways(bitmap: ImageBitmap): ProjectionOrientationMetrics {
  if (typeof OffscreenCanvas === 'undefined') {
    return { isSideways: false, verticalToHorizontalRatio: 1, inkRatio: 0 };
  }
  const maxDim = 420;
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(32, Math.round(bitmap.width * scale));
  const h = Math.max(32, Math.round(bitmap.height * scale));

  const canvas = new OffscreenCanvas(w, h);
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      return { isSideways: false, verticalToHorizontalRatio: 1, inkRatio: 0 };
    }
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(bitmap, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      gray[i] = Math.round(rgba[p] * 0.299 + rgba[p + 1] * 0.587 + rgba[p + 2] * 0.114);
    }
    return detectTextOrientation90(gray, w, h);
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

/**
 * Rotates an ImageBitmap clockwise by 90°, 180°, or 270° on OffscreenCanvas,
 * returning both the rotated full-res JPEG Blob and a lightweight 360px JPEG thumbnail Blob.
 */
export async function rotateBitmapToBlobs(
  bitmap: ImageBitmap,
  angleDeg: RotationAngle,
  thumbnailMaxEdge = 360
): Promise<{
  blob: Blob;
  thumbnailBlob: Blob;
  width: number;
  height: number;
}> {
  const swap = angleDeg === 90 || angleDeg === 270;
  const outW = swap ? bitmap.height : bitmap.width;
  const outH = swap ? bitmap.width : bitmap.height;

  const canvas = new OffscreenCanvas(outW, outH);
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, outW, outH);
    ctx.save();
    ctx.translate(outW / 2, outH / 2);
    ctx.rotate((angleDeg * Math.PI) / 180);
    ctx.drawImage(bitmap, -bitmap.width / 2, -bitmap.height / 2);
    ctx.restore();

    const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.92 });

    // Generate 360px JPEG 0.75 thumbnail for 60fps page grid
    const thumbScale = Math.min(1, thumbnailMaxEdge / Math.max(outW, outH));
    const thumbW = Math.max(24, Math.round(outW * thumbScale));
    const thumbH = Math.max(24, Math.round(outH * thumbScale));
    const thumbCanvas = new OffscreenCanvas(thumbW, thumbH);
    let thumbnailBlob: Blob;
    try {
      const tCtx = thumbCanvas.getContext('2d');
      if (!tCtx) throw new Error('OffscreenCanvas thumbnail context không khả dụng.');
      tCtx.imageSmoothingEnabled = true;
      tCtx.imageSmoothingQuality = 'high';
      tCtx.drawImage(canvas, 0, 0, thumbW, thumbH);
      thumbnailBlob = await thumbCanvas.convertToBlob({
        type: 'image/jpeg',
        quality: 0.75,
      });
    } finally {
      thumbCanvas.width = 0;
      thumbCanvas.height = 0;
    }

    return { blob, thumbnailBlob, width: outW, height: outH };
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

/**
 * Scores an OCR recognition pass to compare upright vs 180°-rotated candidates.
 * Combines Tesseract mean confidence with valid alphanumeric word volume.
 */
export function scoreOcrPass(
  confidence: number,
  words: Array<{ text: string; confidence: number }>
): number {
  let validChars = 0;
  let highConfWords = 0;
  for (const w of words) {
    const letters = w.text.replace(/[^a-zA-Z0-9\u00C0-\u1EF9]/g, '');
    if (letters.length >= 2) {
      validChars += letters.length;
      if (w.confidence >= 55) highConfWords++;
    }
  }
  return confidence * Math.log2(validChars + 2) + highConfWords * 4;
}

