import { MatScope, resizeToLongEdge, type CvMat, type CvModule } from './cvTypes.ts';

export interface DewarpFieldModel {
  applied: boolean;
  /** Peak vertical bow in normalized page height units */
  medianBowNorm: number;
  fittedLineCount: number;
  curves: Array<{
    vCenter: number;
    uMin: number;
    uMax: number;
    bowCoeffs: [number, number, number];
  }>;
}

export interface DewarpResult {
  /** Output RGBA Mat tracked inside callerScope (same handle as srcRgba when skipped!) */
  mat: CvMat;
  /** True if genuine paper bow/curvature exceeded 1.2% with >= 4 parallel lines and cv.remap ran */
  applied: boolean;
  /** Peak nonlinear vertical bow detected (in output image pixels) */
  maxBowPx: number;
  /** Number of coherent parallel baseline curves fitted */
  fittedLineCount: number;
}

interface BaselineCurve {
  /** Mean vertical position normalized [0..1] */
  vCenter: number;
  /** Horizontal coverage span [uMin..uMax] */
  uMin: number;
  uMax: number;
  /**
   * Degree-2 quadratic bow coefficients [c0, c1, c2] representing ONLY the nonlinear
   * surface curvature dy(u) / workH (linear tilt removed so Fine Deskew handles rotation).
   */
  bowCoeffs: [number, number, number];
  /** Signed peak bow (positive = downward sag, negative = upward arch) in normalized workH units */
  signedPeakBowNorm: number;
  /** Absolute peak bow in normalized workH units */
  peakBowNorm: number;
  /** Inlier R^2 goodness of fit */
  r2: number;
}

/** Vision Engine v3 Safe Auto-Dewarp thresholds */
const DEWARP_ANALYSIS_LONG_EDGE = 800;
const MIN_BOW_NORM = 0.012; // 1.2% of page height
const MIN_PARALLEL_LINES = 4;

/**
 * Solves a 3x3 linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solve3x3(A: number[][], b: number[]): [number, number, number] | null {
  const M = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]],
  ];

  for (let col = 0; col < 3; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < 3; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= 3; j++) M[col][j] /= pivot;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let j = col; j <= 3; j++) M[r][j] -= f * M[col][j];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

function evalQuad(c: [number, number, number], u: number): number {
  return c[0] + c[1] * u + c[2] * u * u;
}

function fitQuadraticOLS(
  us: number[],
  ys: number[],
  indices: number[]
): [number, number, number] | null {
  if (indices.length < 3) return null;
  const A = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const b = [0, 0, 0];

  for (const idx of indices) {
    const u = us[idx];
    const y = ys[idx];
    const p = [1, u, u * u];
    for (let r = 0; r < 3; r++) {
      b[r] += p[r] * y;
      for (let c = 0; c < 3; c++) {
        A[r][c] += p[r] * p[c];
      }
    }
  }
  A[0][0] += 1e-7;
  A[1][1] += 1e-7;
  A[2][2] += 1e-7;

  return solve3x3(A, b);
}

/**
 * Deterministic RANSAC quadratic polynomial fitter (`y(u) = c0 + c1*u + c2*u^2`).
 * Robust against stray logos, table intersections, or merged descenders on a text baseline.
 */
function fitQuadraticRansac(
  us: number[],
  ys: number[]
): { coeffs: [number, number, number]; r2: number; inlierRatio: number } | null {
  const n = us.length;
  if (n < 10) return null;

  const inlierTol = 0.0045; // 0.45% of page height
  let bestInliers: number[] = [];

  // Deterministic well-spread triples (left / mid / right thirds) for repeatable RANSAC
  const third = Math.max(1, Math.floor(n / 3));
  const leftPool = [0, Math.floor(third * 0.35), Math.floor(third * 0.7), third - 1];
  const midPool = [
    third,
    Math.floor(n * 0.45),
    Math.floor(n * 0.52),
    Math.min(n - 2, third * 2 - 1),
  ];
  const rightPool = [
    Math.min(n - 1, third * 2),
    Math.min(n - 1, Math.floor(n * 0.78)),
    Math.min(n - 1, Math.floor(n * 0.9)),
    n - 1,
  ];

  for (let i = 0; i < leftPool.length; i++) {
    for (let j = 0; j < midPool.length; j++) {
      const i0 = leftPool[i];
      const i1 = midPool[j];
      const i2 = rightPool[(i + j) % rightPool.length];
      if (i0 === i1 || i1 === i2 || i0 === i2) continue;

      const model = fitQuadraticOLS(us, ys, [i0, i1, i2]);
      if (!model) continue;

      const inliers: number[] = [];
      for (let k = 0; k < n; k++) {
        if (Math.abs(ys[k] - evalQuad(model, us[k])) <= inlierTol) {
          inliers.push(k);
        }
      }
      if (inliers.length > bestInliers.length) {
        bestInliers = inliers;
      }
    }
  }

  const inlierRatio = bestInliers.length / n;
  if (bestInliers.length < 8 || inlierRatio < 0.62) return null;

  // Refit quadratic cleanly on all RANSAC inliers
  const coeffs = fitQuadraticOLS(us, ys, bestInliers);
  if (!coeffs) return null;

  let meanY = 0;
  for (const idx of bestInliers) meanY += ys[idx];
  meanY /= bestInliers.length;

  let ssTot = 0;
  let ssRes = 0;
  for (const idx of bestInliers) {
    const err = ys[idx] - evalQuad(coeffs, us[idx]);
    ssRes += err * err;
    const dm = ys[idx] - meanY;
    ssTot += dm * dm;
  }

  const r2 = ssTot > 1e-10 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  return { coeffs, r2, inlierRatio };
}

function detrendQuadratic(
  coeffs: [number, number, number],
  uMin: number,
  uMax: number
): {
  bowCoeffs: [number, number, number];
  signedPeakBowNorm: number;
  peakBowNorm: number;
} {
  const y0 = evalQuad(coeffs, uMin);
  const y1 = evalQuad(coeffs, uMax);
  const span = Math.max(1e-4, uMax - uMin);
  const slope = (y1 - y0) / span;
  const intercept = y0 - slope * uMin;

  const bowCoeffs: [number, number, number] = [
    coeffs[0] - intercept,
    coeffs[1] - slope,
    coeffs[2],
  ];

  let signedPeak = 0;
  let peakAbs = 0;
  for (let s = 0; s <= 24; s++) {
    const u = uMin + (span * s) / 24;
    const v = evalQuad(bowCoeffs, u);
    if (Math.abs(v) > peakAbs) {
      peakAbs = Math.abs(v);
      signedPeak = v;
    }
  }

  return { bowCoeffs, signedPeakBowNorm: signedPeak, peakBowNorm: peakAbs };
}

function medianOf(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] ?? 0;
}

/**
 * Vision Engine v3 — Safe Auto Surface Dewarping:
 *
 *  1. Analyzes text baselines on a ~1000px scaled copy (crisp character connectivity + fast).
 *  2. Fits degree-2 quadratic polynomials via RANSAC to reject images, logos, and table noise.
 *  3. Filters outlier curves via cross-line MAD consistency check (ensuring curves represent
 *     coherent parallel paper curvature rather than arbitrary graphic arcs).
 *  4. Applies full-resolution `cv.remap` (`INTER_CUBIC`, `BORDER_REPLICATE`) ONLY when:
 *       - At least 4 parallel coherent text lines are verified, AND
 *       - Median nonlinear bow exceeds 1.2% of page height.
 *     Flat pages, product boxes, and photo-heavy pages skip remap completely.
 */
/**
 * Analyzes text-line curvature on a proxy image (<= 800-1000px) and returns a
 * resolution-independent normalized vertical bow field `dyNorm(u, v)` that can be
 * composed directly with an inverse Homography for Single-Pass Full-Res `cv.remap`!
 */
export function estimateDewarpField(
  cv: CvModule,
  proxyOrFullRgba: CvMat
): DewarpFieldModel {
  const W = proxyOrFullRgba.cols;
  const H = proxyOrFullRgba.rows;
  if (W < 260 || H < 260) {
    return { applied: false, medianBowNorm: 0, fittedLineCount: 0, curves: [] };
  }

  const localScope = new MatScope();
  try {
    const work = resizeToLongEdge(cv, proxyOrFullRgba, DEWARP_ANALYSIS_LONG_EDGE, localScope);
    const wW = work.cols;
    const wH = work.rows;

    const gray = localScope.track(new cv.Mat());
    cv.cvtColor(work, gray, cv.COLOR_RGBA2GRAY);

    const blockSize = Math.max(15, Math.min(41, Math.round(Math.min(wW, wH) * 0.04) | 1));
    const binInv = localScope.track(new cv.Mat());
    cv.adaptiveThreshold(
      gray,
      binInv,
      255,
      cv.ADAPTIVE_THRESH_GAUSSIAN_C,
      cv.THRESH_BINARY_INV,
      blockSize,
      11
    );

    const padX = Math.max(6, Math.round(wW * 0.03));
    const padY = Math.max(6, Math.round(wH * 0.03));
    const binData = binInv.data;
    for (let y = 0; y < wH; y++) {
      const rowOff = y * wW;
      if (y < padY || y >= wH - padY) {
        binData.fill(0, rowOff, rowOff + wW);
      } else {
        binData.fill(0, rowOff, rowOff + padX);
        binData.fill(0, rowOff + wW - padX, rowOff + wW);
      }
    }

    const horizLen = Math.max(17, Math.min(45, Math.round(wW * 0.046) | 1));
    const closeKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(horizLen, 3))
    );
    const strips = localScope.track(new cv.Mat());
    cv.morphologyEx(binInv, strips, cv.MORPH_CLOSE, closeKernel);

    const dilateKernel = localScope.track(
      cv.getStructuringElement(
        cv.MORPH_RECT,
        new cv.Size(Math.max(5, Math.round(horizLen * 0.35) | 1), 1)
      )
    );
    const connected = localScope.track(new cv.Mat());
    cv.dilate(strips, connected, dilateKernel);

    const sepKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(1, 3))
    );
    const cleanStrips = localScope.track(new cv.Mat());
    cv.morphologyEx(connected, cleanStrips, cv.MORPH_OPEN, sepKernel);

    const contours = localScope.track(new cv.MatVector());
    const hierarchy = localScope.track(new cv.Mat());
    cv.findContours(cleanStrips, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    const stripData = cleanStrips.data;
    const rawCurves: BaselineCurve[] = [];

    for (let i = 0; i < contours.size(); i++) {
      const cnt = localScope.track(contours.get(i));
      const rect = cv.boundingRect(cnt);

      if (rect.width < wW * 0.36) continue;
      if (rect.height < 4 || rect.height > wH * 0.13) continue;
      if (rect.width / Math.max(1, rect.height) < 3.5) continue;

      const step = Math.max(2, Math.round(rect.width / 36));
      const us: number[] = [];
      const ys: number[] = [];
      let colHeightSum = 0;
      let colCount = 0;

      for (let x = rect.x; x < rect.x + rect.width; x += step) {
        let sumY = 0;
        let count = 0;
        let minY = rect.y + rect.height;
        let maxY = rect.y;
        for (let y = rect.y; y < rect.y + rect.height; y++) {
          if (stripData[y * wW + x] > 0) {
            sumY += y;
            count++;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
        if (count > 0) {
          const thickness = maxY - minY + 1;
          if (thickness <= wH * 0.05) {
            us.push((x + 0.5) / wW);
            ys.push(sumY / count / wH);
            colHeightSum += thickness;
            colCount++;
          }
        }
      }

      if (colCount < 12) continue;
      if (colHeightSum / colCount > wH * 0.042) continue;

      const fit = fitQuadraticRansac(us, ys);
      if (!fit || fit.r2 < 0.6) continue;

      const uMin = us[0];
      const uMax = us[us.length - 1];
      const { bowCoeffs, signedPeakBowNorm, peakBowNorm } = detrendQuadratic(
        fit.coeffs,
        uMin,
        uMax
      );
      if (peakBowNorm > 0.085) continue;

      const vCenter = ys.reduce((a, b) => a + b, 0) / ys.length;
      rawCurves.push({
        vCenter,
        uMin,
        uMax,
        bowCoeffs,
        signedPeakBowNorm,
        peakBowNorm,
        r2: fit.r2,
      });
    }

    if (rawCurves.length < MIN_PARALLEL_LINES) {
      return { applied: false, medianBowNorm: 0, fittedLineCount: rawCurves.length, curves: [] };
    }

    const medianSignedBow = medianOf(rawCurves.map((c) => c.signedPeakBowNorm));
    const absDevs = rawCurves.map((c) => Math.abs(c.signedPeakBowNorm - medianSignedBow));
    const mad = Math.max(0.004, medianOf(absDevs));
    const dominantSign = medianSignedBow >= 0 ? 1 : -1;

    const coherentLines = rawCurves.filter(
      (c) =>
        Math.abs(c.signedPeakBowNorm - medianSignedBow) <= mad * 2.6 &&
        c.signedPeakBowNorm * dominantSign >= 0
    );

    if (coherentLines.length < MIN_PARALLEL_LINES) {
      return {
        applied: false,
        medianBowNorm: 0,
        fittedLineCount: coherentLines.length,
        curves: [],
      };
    }

    coherentLines.sort((a, b) => a.vCenter - b.vCenter);
    const verticalSpan =
      coherentLines[coherentLines.length - 1].vCenter - coherentLines[0].vCenter;
    if (verticalSpan < 0.18) {
      return {
        applied: false,
        medianBowNorm: 0,
        fittedLineCount: coherentLines.length,
        curves: [],
      };
    }

    const medianBowNorm = medianOf(coherentLines.map((c) => c.peakBowNorm));
    if (medianBowNorm < MIN_BOW_NORM) {
      return {
        applied: false,
        medianBowNorm,
        fittedLineCount: coherentLines.length,
        curves: [],
      };
    }

    return {
      applied: true,
      medianBowNorm,
      fittedLineCount: coherentLines.length,
      curves: coherentLines.map((c) => ({
        vCenter: c.vCenter,
        uMin: c.uMin,
        uMax: c.uMax,
        bowCoeffs: c.bowCoeffs,
      })),
    };
  } finally {
    localScope.dispose();
  }
}

/**
 * Evaluates precomputed column bow profiles `curveProfiles` for a `DewarpFieldModel`
 * across width `W` and height `H`.
 */
export function buildDewarpColumnProfiles(
  field: DewarpFieldModel,
  W: number,
  H: number
): Float32Array[] {
  const maxShiftPx = H * 0.075;
  return field.curves.map((curve) => {
    const prof = new Float32Array(W);
    for (let x = 0; x < W; x++) {
      const u = Math.max(curve.uMin, Math.min(curve.uMax, (x + 0.5) / W));
      const shiftPx = evalQuad(curve.bowCoeffs, u) * H;
      prof[x] = Math.max(-maxShiftPx, Math.min(maxShiftPx, shiftPx));
    }
    return prof;
  });
}

export function autoDewarpSurface(
  cv: CvModule,
  srcRgba: CvMat,
  callerScope: MatScope
): DewarpResult {
  const W = srcRgba.cols;
  const H = srcRgba.rows;
  const field = estimateDewarpField(cv, srcRgba);
  const maxBowPx = Math.round(field.medianBowNorm * H * 10) / 10;

  if (!field.applied || field.curves.length === 0) {
    return {
      mat: srcRgba,
      applied: false,
      maxBowPx,
      fittedLineCount: field.fittedLineCount,
    };
  }

  const localScope = new MatScope();
  try {
    const curveProfiles = buildDewarpColumnProfiles(field, W, H);
    const mapX = localScope.track(new cv.Mat(H, W, cv.CV_32FC1));
    const mapY = localScope.track(new cv.Mat(H, W, cv.CV_32FC1));
    const mx = mapX.data32F;
    const my = mapY.data32F;
    const numCurves = field.curves.length;

    for (let y = 0; y < H; y++) {
      const v = (y + 0.5) / H;
      let k0 = 0;
      let k1 = 0;
      let alpha = 0;
      if (v <= field.curves[0].vCenter) {
        k0 = 0;
        k1 = 0;
      } else if (v >= field.curves[numCurves - 1].vCenter) {
        k0 = numCurves - 1;
        k1 = numCurves - 1;
      } else {
        for (let k = 0; k < numCurves - 1; k++) {
          if (v >= field.curves[k].vCenter && v <= field.curves[k + 1].vCenter) {
            k0 = k;
            k1 = k + 1;
            const spanV = Math.max(
              1e-5,
              field.curves[k1].vCenter - field.curves[k0].vCenter
            );
            alpha = (v - field.curves[k0].vCenter) / spanV;
            break;
          }
        }
      }

      const p0 = curveProfiles[k0];
      const p1 = curveProfiles[k1];
      const oneMinusA = 1 - alpha;
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        mx[rowOff + x] = x;
        const dy = k0 === k1 ? p0[x] : p0[x] * oneMinusA + p1[x] * alpha;
        my[rowOff + x] = y + dy;
      }
    }

    const dewarped = callerScope.track(new cv.Mat());
    cv.remap(
      srcRgba,
      dewarped,
      mapX,
      mapY,
      cv.INTER_CUBIC,
      cv.BORDER_REPLICATE,
      new cv.Scalar(255, 255, 255, 255)
    );

    return {
      mat: dewarped,
      applied: true,
      maxBowPx,
      fittedLineCount: field.fittedLineCount,
    };
  } finally {
    localScope.dispose();
  }
}
