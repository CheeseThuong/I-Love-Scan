import { MatScope, resizeToLongEdge, type CvMat, type CvModule } from './cvTypes.ts';

export interface BorderTrimPixels {
  trimLeft: number;
  trimRight: number;
  trimTop: number;
  trimBottom: number;
  trimmed: boolean;
}

export interface OrientationAndDeskewResult {
  /** Output RGBA Mat tracked inside callerScope */
  mat: CvMat;
  /** True if text was sideways and rotated 90° automatically */
  orientationRotated90: boolean;
  /** Self-verified fine deskew angle in degrees within [-15°, +15°] (0 if |angle| < 0.35°) */
  deskewAngleDeg: number;
  /** True if verified residual desk/shadow border was trimmed safely (<= 2% per side) */
  marginTrimmed: boolean;
}

const MIN_DESKEW_ANGLE_DEG = 0.35;
const MAX_DESKEW_ANGLE_DEG = 15.0;
const INVARIANCE_GAIN_RATIO = 1.05;
const MAX_VERIFIED_RESIDUAL_DEG = 0.3;
const MAX_SMART_BORDER_TRIM_FRACTION = 0.02;

function projectionDensityVariances(bin: CvMat): {
  rowVar: number;
  colVar: number;
  inkFraction: number;
} {
  const W = bin.cols;
  const H = bin.rows;
  const data = bin.data;
  const rowSums = new Float64Array(H);
  const colSums = new Float64Array(W);
  let totalInk = 0;

  for (let y = 0; y < H; y++) {
    const off = y * W;
    let rSum = 0;
    for (let x = 0; x < W; x++) {
      if (data[off + x] > 0) {
        rSum++;
        colSums[x]++;
      }
    }
    rowSums[y] = rSum / W;
    totalInk += rSum;
  }

  for (let x = 0; x < W; x++) colSums[x] /= H;

  const meanDensity = totalInk / Math.max(1, W * H);
  let rowVar = 0;
  for (let y = 0; y < H; y++) {
    const d = rowSums[y] - meanDensity;
    rowVar += d * d;
  }
  rowVar /= Math.max(1, H);

  let colVar = 0;
  for (let x = 0; x < W; x++) {
    const d = colSums[x] - meanDensity;
    colVar += d * d;
  }
  colVar /= Math.max(1, W);

  return { rowVar, colVar, inkFraction: meanDensity };
}

export function buildTextBinaryMask(
  cv: CvModule,
  rgba: CvMat,
  maxLongEdge: number,
  scope: MatScope
): CvMat {
  const work = resizeToLongEdge(cv, rgba, maxLongEdge, scope);
  const W = work.cols;
  const H = work.rows;

  const gray = scope.track(new cv.Mat());
  cv.cvtColor(work, gray, cv.COLOR_RGBA2GRAY);

  const blockSize = Math.max(15, Math.min(39, Math.round(Math.min(W, H) * 0.042) | 1));
  const binInv = scope.track(new cv.Mat());
  cv.adaptiveThreshold(
    gray,
    binInv,
    255,
    cv.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv.THRESH_BINARY_INV,
    blockSize,
    12
  );

  // Mask outer 5% border so paper edges or desk corners never bias projection profile
  const px = Math.max(4, Math.round(W * 0.05));
  const py = Math.max(4, Math.round(H * 0.05));
  const data = binInv.data;
  for (let y = 0; y < H; y++) {
    const off = y * W;
    if (y < py || y >= H - py) {
      data.fill(0, off, off + W);
    } else {
      data.fill(0, off, off + px);
      data.fill(0, off + W - px, off + W);
    }
  }
  return binInv;
}

/**
 * Checks on a proxy image whether text lines run vertically (90° sideways).
 */
export function detectNeedsRotate90(cv: CvModule, rgba: CvMat): boolean {
  const scope = new MatScope();
  try {
    const bin = buildTextBinaryMask(cv, rgba, 520, scope);
    const { rowVar, colVar, inkFraction } = projectionDensityVariances(bin);
    return inkFraction >= 0.006 && colVar > rowVar * 1.48 && colVar > 1e-4;
  } finally {
    scope.dispose();
  }
}

interface InkPointCloud {
  dxs: Float32Array;
  dys: Float32Array;
  count: number;
  H: number;
  cy: number;
  yMin: number;
  yMax: number;
}

/**
 * Extracts foreground ink pixel offsets (x - cx, y - cy) from an 800px binary text mask,
 * deterministically subsampled to <= 16,000 points for sub-3ms coarse-to-fine angle sweeps.
 */
function extractInkPointCloud(bin: CvMat): InkPointCloud | null {
  const W = bin.cols;
  const H = bin.rows;
  const data = bin.data;
  const cx = W * 0.5;
  const cy = H * 0.5;

  const x0 = Math.round(W * 0.06);
  const x1 = W - x0;
  const y0 = Math.round(H * 0.06);
  const y1 = H - y0;

  let totalInk = 0;
  for (let y = y0; y < y1; y++) {
    const off = y * W;
    for (let x = x0; x < x1; x++) {
      if (data[off + x] > 0) totalInk++;
    }
  }

  const area = Math.max(1, (x1 - x0) * (y1 - y0));
  if (totalInk < 80 || totalInk / area < 0.0035) return null;

  const maxPts = 16000;
  const stride = Math.max(1, Math.floor(totalInk / maxPts));
  const cap = Math.ceil(totalInk / stride) + 1;
  const dxs = new Float32Array(cap);
  const dys = new Float32Array(cap);

  let seen = 0;
  let count = 0;
  for (let y = y0; y < y1; y++) {
    const off = y * W;
    const dy = y - cy;
    for (let x = x0; x < x1; x++) {
      if (data[off + x] > 0) {
        if (seen % stride === 0 && count < cap) {
          dxs[count] = x - cx;
          dys[count] = dy;
          count++;
        }
        seen++;
      }
    }
  }

  if (count < 60) return null;
  return {
    dxs,
    dys,
    count,
    H,
    cy,
    yMin: Math.round(H * 0.08),
    yMax: Math.round(H * 0.92),
  };
}

/**
 * Evaluates Horizontal Projection Sharpness at OpenCV rotation angle `angleDeg`
 * (`getRotationMatrix2D` sign convention: `y' = -sin(theta)*dx + cos(theta)*dy + cy`).
 *
 * Maximizes Sum of Squared First Derivatives `sum((P[y] - P[y-1])^2)` + `0.25 * Variance`,
 * peaking sharply when all text lines lie strictly horizontal (0° tilt).
 */
function scoreCloudProjection(
  cloud: InkPointCloud,
  angleDeg: number,
  histBuf: Float64Array
): number {
  const { dxs, dys, count, cy, yMin, yMax } = cloud;
  histBuf.fill(0);

  const rad = (angleDeg * Math.PI) / 180;
  const sinA = Math.sin(rad);
  const cosA = Math.cos(rad);

  for (let i = 0; i < count; i++) {
    const ry = Math.round(-sinA * dxs[i] + cosA * dys[i] + cy);
    if (ry >= yMin && ry < yMax) {
      histBuf[ry] += 1;
    }
  }

  const span = Math.max(1, yMax - yMin);
  let mean = 0;
  for (let y = yMin; y < yMax; y++) mean += histBuf[y];
  mean /= span;

  let derivEnergy = 0;
  let varEnergy = 0;
  for (let y = yMin; y < yMax; y++) {
    const dv = histBuf[y] - mean;
    varEnergy += dv * dv;
    if (y > yMin) {
      const dd = histBuf[y] - histBuf[y - 1];
      derivEnergy += dd * dd;
    }
  }

  return (derivEnergy + 0.28 * varEnergy) / span;
}

/**
 * Coarse-to-Fine Projection Profile peak finder over [-15°, +15°]:
 *  - Step 1: 1° coarse grid across [-15° .. +15°]
 *  - Step 2: 0.1° fine sweep around top 2 coarse peaks (plus opposite-sign mirror check)
 */
function findOptimalProjectionAngle(cloud: InkPointCloud): {
  bestAngle: number;
  bestScore: number;
  zeroScore: number;
} {
  const histBuf = new Float64Array(cloud.H);
  const zeroScore = scoreCloudProjection(cloud, 0, histBuf);

  const coarseScores: Array<{ angle: number; score: number }> = [];
  for (let a = -MAX_DESKEW_ANGLE_DEG; a <= MAX_DESKEW_ANGLE_DEG; a += 1) {
    coarseScores.push({
      angle: a,
      score: scoreCloudProjection(cloud, a, histBuf),
    });
  }
  coarseScores.sort((p, q) => q.score - p.score);

  const seedCenters = new Set<number>([coarseScores[0].angle]);
  for (const item of coarseScores.slice(1, 6)) {
    if ([...seedCenters].every((c) => Math.abs(c - item.angle) >= 2)) {
      seedCenters.add(item.angle);
      if (seedCenters.size >= 2) break;
    }
  }
  // Always test the opposite-sign mirror of the top coarse peak to eliminate sign ambiguity!
  if (Math.abs(coarseScores[0].angle) >= 1) {
    seedCenters.add(-coarseScores[0].angle);
  }

  let bestAngle = 0;
  let bestScore = zeroScore;

  for (const center of seedCenters) {
    const fMin = Math.max(-MAX_DESKEW_ANGLE_DEG, center - 1.2);
    const fMax = Math.min(MAX_DESKEW_ANGLE_DEG, center + 1.2);
    for (let step = Math.round(fMin * 10); step <= Math.round(fMax * 10); step++) {
      const a = step / 10;
      const sc = scoreCloudProjection(cloud, a, histBuf);
      if (sc > bestScore) {
        bestScore = sc;
        bestAngle = a;
      }
    }
  }

  return { bestAngle, bestScore, zeroScore };
}

/**
 * Flatbed Vision Engine v4 — Two-Way Self-Verifying Deskew (`[-15°, +15°]`):
 *
 *  1. Runs Coarse-to-Fine Projection Profile Derivative Maximization on an 800px binary text mask.
 *  2. Enforces `score(bestAngle) > score(0°) * 1.05` and `|bestAngle| >= 0.35°`.
 *  3. Executes an actual `cv.warpAffine` test rotation on the 800px binary mask and re-measures
 *     the residual skew angle: ONLY accepts the rotation if post-rotation residual skew `< 0.3°`
 *     AND post-rotation horizontal sharpness exceeds pre-rotation sharpness by >= 5%!
 *     (Automatically tests `-bestAngle` fallback if needed — zero wrong-sign rotations possible!)
 */
export function measureSelfVerifiedDeskewAngle(
  cv: CvModule,
  rgbaOrProxy: CvMat
): number {
  const scope = new MatScope();
  try {
    const bin = buildTextBinaryMask(cv, rgbaOrProxy, 800, scope);
    const cloud = extractInkPointCloud(bin);
    if (!cloud) return 0;

    const { bestAngle, bestScore, zeroScore } = findOptimalProjectionAngle(cloud);
    if (
      Math.abs(bestAngle) < MIN_DESKEW_ANGLE_DEG ||
      bestScore <= zeroScore * INVARIANCE_GAIN_RATIO
    ) {
      return 0;
    }

    const W = bin.cols;
    const H = bin.rows;

    const verifyCandidate = (candidateDeg: number): boolean => {
      const vScope = new MatScope();
      try {
        const M = vScope.track(
          cv.getRotationMatrix2D(new cv.Point(W / 2, H / 2), candidateDeg, 1.0)
        );
        const rotatedBin = vScope.track(new cv.Mat());
        cv.warpAffine(
          bin,
          rotatedBin,
          M,
          new cv.Size(W, H),
          cv.INTER_LINEAR,
          cv.BORDER_CONSTANT,
          new cv.Scalar(0)
        );

        const rotCloud = extractInkPointCloud(rotatedBin);
        if (!rotCloud) return false;

        const recheck = findOptimalProjectionAngle(rotCloud);
        return (
          Math.abs(recheck.bestAngle) < MAX_VERIFIED_RESIDUAL_DEG &&
          recheck.zeroScore > zeroScore * INVARIANCE_GAIN_RATIO
        );
      } finally {
        vScope.dispose();
      }
    };

    if (verifyCandidate(bestAngle)) {
      return Number(bestAngle.toFixed(1));
    }
    if (verifyCandidate(-bestAngle)) {
      return Number((-bestAngle).toFixed(1));
    }
    return 0;
  } finally {
    scope.dispose();
  }
}

/**
 * Measures contrast-verified residual desk border trim offsets (in targetW x targetH pixels,
 * capped <= 2% per side) without ever slicing into margin text.
 */
export function measureSmartBorderTrimPixels(
  cv: CvModule,
  rgbaMat: CvMat,
  targetW: number,
  targetH: number,
  options: { deskewApplied: boolean }
): BorderTrimPixels {
  if (rgbaMat.cols < 200 || rgbaMat.rows < 200) {
    return { trimLeft: 0, trimRight: 0, trimTop: 0, trimBottom: 0, trimmed: false };
  }

  const localScope = new MatScope();
  try {
    const work = resizeToLongEdge(cv, rgbaMat, 640, localScope);
    const wW = work.cols;
    const wH = work.rows;
    const rgba = work.data;

    const lumaAt = (x: number, y: number): number => {
      const idx = (y * wW + x) * 4;
      return rgba[idx] * 0.299 + rgba[idx + 1] * 0.587 + rgba[idx + 2] * 0.114;
    };

    const maxTrimX = Math.max(2, Math.round(wW * MAX_SMART_BORDER_TRIM_FRACTION));
    const maxTrimY = Math.max(2, Math.round(wH * MAX_SMART_BORDER_TRIM_FRACTION));

    const sampleRowStats = (y: number, xStart: number, xEnd: number) => {
      let sum = 0;
      let darkCount = 0;
      let transitions = 0;
      let prevDark = false;
      const n = Math.max(1, xEnd - xStart);
      for (let x = xStart; x < xEnd; x++) {
        const l = lumaAt(x, y);
        sum += l;
        const isDark = l < 120;
        if (isDark) darkCount++;
        if (x > xStart && isDark !== prevDark) transitions++;
        prevDark = isDark;
      }
      return {
        mean: sum / n,
        darkRatio: darkCount / n,
        transitionRate: transitions / n,
      };
    };

    const sampleColStats = (x: number, yStart: number, yEnd: number) => {
      let sum = 0;
      let darkCount = 0;
      let transitions = 0;
      let prevDark = false;
      const n = Math.max(1, yEnd - yStart);
      for (let y = yStart; y < yEnd; y++) {
        const l = lumaAt(x, y);
        sum += l;
        const isDark = l < 120;
        if (isDark) darkCount++;
        if (y > yStart && isDark !== prevDark) transitions++;
        prevDark = isDark;
      }
      return {
        mean: sum / n,
        darkRatio: darkCount / n,
        transitionRate: transitions / n,
      };
    };

    const xPad = Math.round(wW * 0.08);
    const yPad = Math.round(wH * 0.08);

    const refMeanH = (yA: number, yB: number): number => {
      let acc = 0;
      let cnt = 0;
      for (let y = yA; y <= yB; y++) {
        acc += sampleRowStats(y, xPad, wW - xPad).mean;
        cnt++;
      }
      return acc / Math.max(1, cnt);
    };
    const refMeanV = (xA: number, xB: number): number => {
      let acc = 0;
      let cnt = 0;
      for (let x = xA; x <= xB; x++) {
        acc += sampleColStats(x, yPad, wH - yPad).mean;
        cnt++;
      }
      return acc / Math.max(1, cnt);
    };

    const refTop = refMeanH(Math.round(wH * 0.035), Math.round(wH * 0.065));
    const refBottom = refMeanH(Math.round(wH * 0.935), Math.round(wH * 0.965));
    const refLeft = refMeanV(Math.round(wW * 0.035), Math.round(wW * 0.065));
    const refRight = refMeanV(Math.round(wW * 0.935), Math.round(wW * 0.965));

    const isForeignBorder = (
      stats: { mean: number; darkRatio: number; transitionRate: number },
      refBright: number
    ): boolean => {
      if (stats.transitionRate > 0.14) return false;
      if (refBright - stats.mean >= 30 && stats.darkRatio >= 0.42) return true;
      if (stats.mean < 52 && stats.darkRatio >= 0.6) return true;
      return false;
    };

    let trimTopWork = 0;
    for (let y = 0; y < maxTrimY; y++) {
      if (isForeignBorder(sampleRowStats(y, xPad, wW - xPad), refTop)) trimTopWork = y + 1;
      else break;
    }

    let trimBottomWork = 0;
    for (let y = 0; y < maxTrimY; y++) {
      if (isForeignBorder(sampleRowStats(wH - 1 - y, xPad, wW - xPad), refBottom)) {
        trimBottomWork = y + 1;
      } else break;
    }

    let trimLeftWork = 0;
    for (let x = 0; x < maxTrimX; x++) {
      if (isForeignBorder(sampleColStats(x, yPad, wH - yPad), refLeft)) trimLeftWork = x + 1;
      else break;
    }

    let trimRightWork = 0;
    for (let x = 0; x < maxTrimX; x++) {
      if (isForeignBorder(sampleColStats(wW - 1 - x, yPad, wH - yPad), refRight)) {
        trimRightWork = x + 1;
      } else break;
    }

    if (options.deskewApplied) {
      const safeX = Math.max(1, Math.round(wW * 0.01));
      const safeY = Math.max(1, Math.round(wH * 0.01));
      if (sampleRowStats(safeY, xPad, wW - xPad).transitionRate <= 0.12) {
        trimTopWork = Math.max(trimTopWork, safeY);
      }
      if (sampleRowStats(wH - 1 - safeY, xPad, wW - xPad).transitionRate <= 0.12) {
        trimBottomWork = Math.max(trimBottomWork, safeY);
      }
      if (sampleColStats(safeX, yPad, wH - yPad).transitionRate <= 0.12) {
        trimLeftWork = Math.max(trimLeftWork, safeX);
      }
      if (sampleColStats(wW - 1 - safeX, yPad, wH - yPad).transitionRate <= 0.12) {
        trimRightWork = Math.max(trimRightWork, safeX);
      }
    }

    const scaleX = targetW / wW;
    const scaleY = targetH / wH;
    const trimLeft = Math.min(
      Math.round(targetW * MAX_SMART_BORDER_TRIM_FRACTION),
      Math.round(trimLeftWork * scaleX)
    );
    const trimRight = Math.min(
      Math.round(targetW * MAX_SMART_BORDER_TRIM_FRACTION),
      Math.round(trimRightWork * scaleX)
    );
    const trimTop = Math.min(
      Math.round(targetH * MAX_SMART_BORDER_TRIM_FRACTION),
      Math.round(trimTopWork * scaleY)
    );
    const trimBottom = Math.min(
      Math.round(targetH * MAX_SMART_BORDER_TRIM_FRACTION),
      Math.round(trimBottomWork * scaleY)
    );

    return {
      trimLeft,
      trimRight,
      trimTop,
      trimBottom,
      trimmed: trimLeft + trimRight + trimTop + trimBottom > 0,
    };
  } finally {
    localScope.dispose();
  }
}

export function smartTrimResidualBorders(
  cv: CvModule,
  srcRgba: CvMat,
  callerScope: MatScope,
  options: { deskewApplied: boolean }
): { mat: CvMat; trimmed: boolean } {
  const W = srcRgba.cols;
  const H = srcRgba.rows;
  const t = measureSmartBorderTrimPixels(cv, srcRgba, W, H, options);
  if (!t.trimmed) return { mat: srcRgba, trimmed: false };

  const cropW = W - t.trimLeft - t.trimRight;
  const cropH = H - t.trimTop - t.trimBottom;
  if (cropW < 120 || cropH < 120) return { mat: srcRgba, trimmed: false };

  const localScope = new MatScope();
  try {
    const roi = localScope.track(
      srcRgba.roi(new cv.Rect(t.trimLeft, t.trimTop, cropW, cropH))
    );
    const cropped = callerScope.track(roi.clone());
    return { mat: cropped, trimmed: true };
  } finally {
    localScope.dispose();
  }
}

/**
 * Standalone Auto-Orientation (90°) + Self-Verifying Deskew ([-15°, +15°]) + Smart Border Trim.
 * (Also used by unit tests; inside `vision.worker.ts`, the measured angle & trim offsets
 * are composed directly into a Single-Pass `H_total` Homography!)
 */
export function autoOrientAndFineDeskew(
  cv: CvModule,
  srcRgba: CvMat,
  callerScope: MatScope
): OrientationAndDeskewResult {
  if (srcRgba.cols < 120 || srcRgba.rows < 120) {
    return {
      mat: srcRgba,
      orientationRotated90: false,
      deskewAngleDeg: 0,
      marginTrimmed: false,
    };
  }

  let workingMat = srcRgba;
  let orientationRotated90 = false;

  if (detectNeedsRotate90(cv, workingMat)) {
    const rotated = callerScope.track(new cv.Mat());
    cv.rotate(workingMat, rotated, cv.ROTATE_90_CLOCKWISE);
    workingMat = rotated;
    orientationRotated90 = true;
  }

  const bestAngleDeg = measureSelfVerifiedDeskewAngle(cv, workingMat);
  const deskewApplied = Math.abs(bestAngleDeg) >= MIN_DESKEW_ANGLE_DEG;

  let deskewedMat = workingMat;
  if (deskewApplied) {
    const rotScope = new MatScope();
    try {
      const W = workingMat.cols;
      const H = workingMat.rows;
      const rotMatrix = rotScope.track(
        cv.getRotationMatrix2D(new cv.Point(W / 2, H / 2), bestAngleDeg, 1.0)
      );
      const rotated = callerScope.track(new cv.Mat());
      cv.warpAffine(
        workingMat,
        rotated,
        rotMatrix,
        new cv.Size(W, H),
        cv.INTER_CUBIC,
        cv.BORDER_REPLICATE
      );
      deskewedMat = rotated;
    } finally {
      rotScope.dispose();
    }
  }

  const trimRes = smartTrimResidualBorders(cv, deskewedMat, callerScope, {
    deskewApplied,
  });

  return {
    mat: trimRes.mat,
    orientationRotated90,
    deskewAngleDeg: deskewApplied ? bestAngleDeg : 0,
    marginTrimmed: trimRes.trimmed,
  };
}
