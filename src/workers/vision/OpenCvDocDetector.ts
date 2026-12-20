import type { Point2D, QuadPoints } from '../../types/scanner';
import {
  clampQuad,
  cornerAnglesDeg,
  orderQuadPoints,
  quadArea,
} from '../../utils/geometry.ts';
import {
  MatScope,
  resizeToLongEdge,
  type CvMat,
  type CvModule,
  type CvRotatedRect,
} from './cvTypes.ts';
import { recoverQuadFromPolygon } from './quadRecovery.ts';

export interface QuadCandidate {
  corners: QuadPoints;
  /** Composite weighted ranking score */
  score: number;
  /** Normalized confidence in [0..0.96] */
  confidence: number;
  /** Feature channel + strategy label (e.g. 'lab-L:canny-median', 'hsv-S:otsu-inv:recovered') */
  strategy: string;
  /** Feature channel source ('lab-L' | 'hsv-S') */
  channel: 'lab-L' | 'hsv-S';
  /** Measured border edge gradient support [0..1] */
  edgeGradientStrength: number;
  /** True when reconstructed from a 5–8 vertex occluded/chipped hull via 4-line intersections */
  recoveredFromOcclusion: boolean;
}

export interface OpenCvDetectOptions {
  /** Long edge (px) used for analysis. ~380 for live (fast), ~720 for stills (precise). */
  workLongEdge: number;
  /** Minimum quad area fraction (defaults to 0.05; ideal scoring zone is 0.15–0.94) */
  minAreaFraction?: number;
}

interface CannyPass {
  low: number;
  high: number;
  label: string;
}

/**
 * Multi-Strategy 4-Corner Document Detector (OpenCV.js WASM):
 *
 *  1. Text & Table Erasure Preprocessing:
 *     Applies 3-iteration 5x5 Morphological Closing (`MORPH_CLOSE`) on each feature
 *     channel to flood printed text lines and interior table grids before edge detection.
 *
 *  2. Dual Color-Space Parallel Feature Maps:
 *     (a) Lab L-channel enhanced with CLAHE (eliminates uneven shadows / lighting).
 *     (b) HSV Saturation (S) channel (cleanly isolates low-saturation white paper from
 *         wooden, colored, or patterned desks).
 *
 *  3. Occluded / Chipped Corner Recovery:
 *     When a contour's convex hull simplifies to 5–8 vertices (e.g. finger covering a
 *     corner or folded edge), fits the 4 longest document sides and computes their 4
 *     mathematical line intersections to reconstruct the exact original corners.
 *
 *  4. Smart Weighted Quad Scoring:
 *     Ranks every candidate using OpenCV `isContourConvex`, valid frame area ratio
 *     (15%–94% sweet spot), right-angle quality (65°–115° interior angles), real Sobel
 *     border gradient strength along all 4 sides, contour fill ratio, and cross-channel
 *     Lab/HSV consensus.
 */
export class OpenCvDocDetector {
  private readonly cv: CvModule;

  constructor(cv: CvModule) {
    this.cv = cv;
  }

  detect(rgba: CvMat, options: OpenCvDetectOptions): QuadCandidate | null {
    const cv = this.cv;
    const minAreaFraction = options.minAreaFraction ?? 0.05;
    const scope = new MatScope();

    try {
      const work = resizeToLongEdge(cv, rgba, options.workLongEdge, scope);
      const W = work.cols;
      const H = work.rows;

      const rgb = scope.track(new cv.Mat());
      if (work.channels() === 4) {
        cv.cvtColor(work, rgb, cv.COLOR_RGBA2RGB);
      } else if (work.channels() === 3) {
        work.copyTo(rgb);
      } else {
        const tmpRgba = scope.track(new cv.Mat());
        cv.cvtColor(work, tmpRgba, cv.COLOR_GRAY2RGBA);
        cv.cvtColor(tmpRgba, rgb, cv.COLOR_RGBA2RGB);
      }

      // Reusable 5x5 kernel + anchor for 3-iteration Morphological Closing (text/table erasure)
      const kernel5 = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5)));
      const anchor = new cv.Point(-1, -1);

      // ===== CHANNEL A: Lab L-channel + CLAHE (Shadow-Resistant Luminance) =====
      const lab = scope.track(new cv.Mat());
      cv.cvtColor(rgb, lab, cv.COLOR_RGB2Lab);
      const labPlanes = scope.track(new cv.MatVector());
      cv.split(lab, labPlanes);
      const lRaw = scope.track(labPlanes.get(0));

      const clahe = scope.track(
        cv.createCLAHE
          ? cv.createCLAHE(2.4, new cv.Size(8, 8))
          : new cv.CLAHE(2.4, new cv.Size(8, 8))
      );
      const lClahe = scope.track(new cv.Mat());
      clahe.apply(lRaw, lClahe);

      // Erase interior printed text & table borders: MORPH_CLOSE 5x5 x 3 iterations
      const lClosed = scope.track(new cv.Mat());
      cv.morphologyEx(lClahe, lClosed, cv.MORPH_CLOSE, kernel5, anchor, 3);

      const lSmooth = scope.track(new cv.Mat());
      const bilD = W * H > 260_000 ? 7 : 5;
      cv.bilateralFilter(lClosed, lSmooth, bilD, 55, 55, cv.BORDER_DEFAULT);

      // ===== CHANNEL B: HSV Saturation (S) Channel (White Paper vs Colored/Wooden Desk) =====
      const hsv = scope.track(new cv.Mat());
      cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
      const hsvPlanes = scope.track(new cv.MatVector());
      cv.split(hsv, hsvPlanes);
      const sRaw = scope.track(hsvPlanes.get(1));

      // Clear colored ink/stamps inside low-saturation white paper & smooth desk grain
      const sClosed = scope.track(new cv.Mat());
      cv.morphologyEx(sRaw, sClosed, cv.MORPH_CLOSE, kernel5, anchor, 3);
      const sClean = scope.track(new cv.Mat());
      cv.morphologyEx(sClosed, sClean, cv.MORPH_OPEN, kernel5, anchor, 2);

      const sSmooth = scope.track(new cv.Mat());
      cv.bilateralFilter(sClean, sSmooth, bilD, 50, 50, cv.BORDER_DEFAULT);

      // ===== COMBINED SOBEL GRADIENT MAP (FOR 4-EDGE BORDER GRADIENT SCORING) =====
      const gradL = computeGradientMagnitude(cv, lSmooth, scope);
      const gradS = computeGradientMagnitude(cv, sSmooth, scope);
      const combinedGrad = scope.track(new cv.Mat());
      cv.max(gradL, gradS, combinedGrad);
      const gradScale = computeRobustGradScale(combinedGrad.data32F);

      // ===== EXTRACT CANDIDATES FROM BOTH FEATURE MAPS IN PARALLEL LOGIC =====
      const candidates: QuadCandidate[] = [];

      this.scanFeatureMap(
        lSmooth,
        'lab-L',
        W,
        H,
        minAreaFraction,
        combinedGrad,
        gradScale,
        candidates
      );

      // Only scan HSV-S if image actually has color saturation variance (skip pure B&W scans)
      const sMean = scope.track(new cv.Mat());
      const sStd = scope.track(new cv.Mat());
      cv.meanStdDev(sSmooth, sMean, sStd);
      const sVariance = sStd.data64F?.[0] ?? 0;
      if (sVariance >= 6) {
        this.scanFeatureMap(
          sSmooth,
          'hsv-S',
          W,
          H,
          minAreaFraction,
          combinedGrad,
          gradScale,
          candidates
        );
      }

      if (candidates.length === 0) return null;

      // Cross-strategy & cross-channel consensus bonus (Lab-L + HSV-S agreeing = very high trust)
      for (const c of candidates) {
        let sameChannelSupport = 0;
        let crossChannelSupport = 0;
        for (const o of candidates) {
          if (o === c || o.strategy === c.strategy) continue;
          let maxD = 0;
          for (let i = 0; i < 4; i++) {
            maxD = Math.max(
              maxD,
              Math.abs(o.corners[i].x - c.corners[i].x),
              Math.abs(o.corners[i].y - c.corners[i].y)
            );
          }
          if (maxD < 0.028) {
            if (o.channel !== c.channel) crossChannelSupport++;
            else sameChannelSupport++;
          }
        }
        const bonus =
          1 +
          Math.min(2, sameChannelSupport) * 0.045 +
          Math.min(2, crossChannelSupport) * 0.085;
        c.score *= bonus;
      }

      candidates.sort((a, b) => b.score - a.score);
      const best = candidates[0];
      best.confidence = Math.max(0.25, Math.min(0.96, best.score));
      return best;
    } finally {
      scope.dispose();
    }
  }

  private scanFeatureMap(
    channelMat: CvMat,
    channel: 'lab-L' | 'hsv-S',
    W: number,
    H: number,
    minAreaFraction: number,
    combinedGrad: CvMat,
    gradScale: number,
    out: QuadCandidate[]
  ): void {
    const cv = this.cv;
    const scope = new MatScope();
    try {
      const kClose = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5)));
      const kDilate = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3)));
      const anchor = new cv.Point(-1, -1);

      const median = computeMedian(channelMat.data);
      const otsuBin = scope.track(new cv.Mat());
      const otsu = cv.threshold(
        channelMat,
        otsuBin,
        0,
        255,
        cv.THRESH_BINARY + cv.THRESH_OTSU
      );

      // Multi-threshold Canny passes
      const passes = dedupePasses([
        {
          low: Math.max(8, 0.66 * median),
          high: Math.min(255, Math.max(28, 1.33 * median)),
          label: 'canny-median',
        },
        {
          low: Math.max(8, otsu * 0.45),
          high: Math.max(24, otsu),
          label: 'canny-otsu',
        },
        { low: 20, high: 65, label: 'canny-wide' },
        { low: 65, high: 170, label: 'canny-strong' },
      ]);

      for (const pass of passes) {
        const edges = scope.track(new cv.Mat());
        cv.Canny(channelMat, edges, pass.low, pass.high, 3, true);
        const closedEdges = scope.track(new cv.Mat());
        cv.morphologyEx(edges, closedEdges, cv.MORPH_CLOSE, kClose, anchor, 1);
        const dilated = scope.track(new cv.Mat());
        cv.dilate(closedEdges, dilated, kDilate);

        this.extractCandidatesFromBinary(
          dilated,
          channel,
          `${channel}:${pass.label}`,
          1.0,
          W,
          H,
          minAreaFraction,
          combinedGrad,
          gradScale,
          out
        );
      }

      // Otsu foreground mask (high L paper on dark desk)
      const maskOpen = scope.track(new cv.Mat());
      cv.morphologyEx(otsuBin, maskOpen, cv.MORPH_OPEN, kClose, anchor, 1);
      this.extractCandidatesFromBinary(
        maskOpen,
        channel,
        `${channel}:otsu`,
        channel === 'lab-L' ? 0.98 : 0.9,
        W,
        H,
        minAreaFraction,
        combinedGrad,
        gradScale,
        out
      );

      // Inverted Otsu mask (crucial for HSV-S: low-saturation white paper on colored desk!)
      const otsuInv = scope.track(new cv.Mat());
      cv.threshold(channelMat, otsuInv, otsu, 255, cv.THRESH_BINARY_INV);
      const invOpen = scope.track(new cv.Mat());
      cv.morphologyEx(otsuInv, invOpen, cv.MORPH_OPEN, kClose, anchor, 1);
      this.extractCandidatesFromBinary(
        invOpen,
        channel,
        `${channel}:otsu-inv`,
        channel === 'hsv-S' ? 1.02 : 0.9,
        W,
        H,
        minAreaFraction,
        combinedGrad,
        gradScale,
        out
      );
    } finally {
      scope.dispose();
    }
  }

  private extractCandidatesFromBinary(
    binary: CvMat,
    channel: 'lab-L' | 'hsv-S',
    strategyBase: string,
    strategyWeight: number,
    W: number,
    H: number,
    minAreaFraction: number,
    combinedGrad: CvMat,
    gradScale: number,
    out: QuadCandidate[]
  ): void {
    const cv = this.cv;
    const scope = new MatScope();
    try {
      const contours = scope.track(new cv.MatVector());
      const hierarchy = scope.track(new cv.Mat());
      cv.findContours(binary, contours, hierarchy, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);

      const imgArea = W * H;
      const ranked: Array<{ idx: number; area: number }> = [];
      for (let i = 0; i < contours.size(); i++) {
        const cnt = scope.track(contours.get(i));
        const area = cv.contourArea(cnt);
        if (area >= imgArea * minAreaFraction && area <= imgArea * 0.98) {
          ranked.push({ idx: i, area });
        }
      }
      ranked.sort((a, b) => b.area - a.area);

      for (const cand of ranked.slice(0, 7)) {
        const cnt = scope.track(contours.get(cand.idx));
        const hull = scope.track(new cv.Mat());
        cv.convexHull(cnt, hull, false, true);
        const hullArea = Math.max(1, cv.contourArea(hull));
        const peri = cv.arcLength(hull, true);
        if (peri < 40) continue;

        let directQuad: QuadPoints | null = null;
        let recoveredQuad: QuadPoints | null = null;

        for (const eps of [0.012, 0.018, 0.025, 0.038, 0.055, 0.075]) {
          const approx = scope.track(new cv.Mat());
          cv.approxPolyDP(hull, approx, eps * peri, true);
          const vCount = approx.rows;

          if (vCount === 4 && !directQuad) {
            directQuad = clampQuad(orderQuadPoints(matToNormalizedPoints(approx, W, H)));
          } else if (vCount >= 5 && vCount <= 8 && !recoveredQuad) {
            // Finger-occluded corner or chipped edge: fit 4 longest lines & compute 4 intersections
            const polyPx = matToPixelPoints(approx);
            recoveredQuad = recoverQuadFromPolygon(polyPx, W, H);
          }

          if (directQuad && recoveredQuad) break;
          if (vCount < 4) break;
        }

        // Also attempt recovery on fine hull polygon when a corner is softly occluded
        if (!recoveredQuad && hull.rows >= 5) {
          const fineApprox = scope.track(new cv.Mat());
          cv.approxPolyDP(hull, fineApprox, 0.008 * peri, true);
          if (fineApprox.rows >= 5 && fineApprox.rows <= 12) {
            recoveredQuad = recoverQuadFromPolygon(matToPixelPoints(fineApprox), W, H);
          }
        }

        // Fallback to rotated bounding rect only if neither direct nor line-recovered quad found
        if (!directQuad && !recoveredQuad) {
          const rect = cv.minAreaRect(hull);
          const rectArea = rect.size.width * rect.size.height;
          if (rectArea > 0 && hullArea / rectArea >= 0.8) {
            directQuad = rotatedRectToQuad(rect, W, H);
            const scored = scoreQuadSmart(
              cv,
              directQuad,
              W,
              H,
              hullArea,
              minAreaFraction,
              combinedGrad,
              gradScale,
              strategyWeight * 0.84
            );
            if (scored) {
              out.push({
                corners: directQuad,
                score: scored.score,
                confidence: 0,
                strategy: `${strategyBase}:minrect`,
                channel,
                edgeGradientStrength: scored.edgeGradientStrength,
                recoveredFromOcclusion: false,
              });
            }
          }
          continue;
        }

        if (directQuad) {
          const scored = scoreQuadSmart(
            cv,
            directQuad,
            W,
            H,
            hullArea,
            minAreaFraction,
            combinedGrad,
            gradScale,
            strategyWeight
          );
          if (scored) {
            out.push({
              corners: directQuad,
              score: scored.score,
              confidence: 0,
              strategy: strategyBase,
              channel,
              edgeGradientStrength: scored.edgeGradientStrength,
              recoveredFromOcclusion: false,
            });
          }
        }

        if (recoveredQuad) {
          const scored = scoreQuadSmart(
            cv,
            recoveredQuad,
            W,
            H,
            hullArea,
            minAreaFraction,
            combinedGrad,
            gradScale,
            strategyWeight * 1.01
          );
          if (scored) {
            out.push({
              corners: recoveredQuad,
              score: scored.score,
              confidence: 0,
              strategy: `${strategyBase}:recovered`,
              channel,
              edgeGradientStrength: scored.edgeGradientStrength,
              recoveredFromOcclusion: true,
            });
          }
        }
      }
    } finally {
      scope.dispose();
    }
  }
}

/**
 * Smart Weighted Quadrilateral Scoring Function:
 *  - Hard convexity check via OpenCV `cv.isContourConvex`
 *  - Valid area ratio sweet spot: 15%–94% of frame area (smooth ramp for smaller ID cards)
 *  - Right-angle quality: strongly rewards interior angles in 65°–115° (pixel space)
 *  - Real Sobel border gradient strength sampled along all 4 sides
 *  - Contour fill alignment & frame-border artifact penalty
 */
export function scoreQuadSmart(
  cv: CvModule,
  quad: QuadPoints,
  W: number,
  H: number,
  contourAreaPx: number,
  minAreaFraction: number,
  gradMag: CvMat | null,
  gradScale: number,
  weight: number
): { score: number; edgeGradientStrength: number } | null {
  const areaFrac = quadArea(quad);
  if (areaFrac < Math.max(0.03, minAreaFraction * 0.85) || areaFrac > 0.985) {
    return null;
  }

  // 1. OpenCV native convexity verification
  const scope = new MatScope();
  try {
    const quadInt = scope.track(
      cv.matFromArray(4, 1, cv.CV_32SC2, [
        Math.round(quad[0].x * W),
        Math.round(quad[0].y * H),
        Math.round(quad[1].x * W),
        Math.round(quad[1].y * H),
        Math.round(quad[2].x * W),
        Math.round(quad[2].y * H),
        Math.round(quad[3].x * W),
        Math.round(quad[3].y * H),
      ])
    );
    if (!cv.isContourConvex(quadInt)) return null;
  } finally {
    scope.dispose();
  }

  // 2. Interior right-angle check (ideal: 65°–115°, hard reject outside 50°–130°)
  const angles = cornerAnglesDeg(quad, W, H);
  if (angles.some((a) => a < 50 || a > 130)) return null;

  const devs = angles.map((a) => Math.abs(a - 90));
  const meanDev = devs.reduce((a, b) => a + b, 0) / 4;
  const maxDev = Math.max(...devs);
  const inIdealAngleBand = maxDev <= 25; // every corner in [65°, 115°]
  const angleScore =
    Math.max(0, Math.min(1, 1 - meanDev / 32)) * (inIdealAngleBand ? 1.0 : 0.78);

  // 3. Valid area ratio score (15%–94% ideal range)
  let areaScore: number;
  if (areaFrac >= 0.15 && areaFrac <= 0.94) {
    // Reward crisp full-document framing smoothly within 15%..94%
    areaScore = 0.78 + 0.22 * Math.min(1, (areaFrac - 0.15) / 0.55);
  } else if (areaFrac < 0.15) {
    areaScore = 0.78 * (areaFrac / 0.15);
  } else {
    // Penalize near-full-frame (> 94%) false border contours
    areaScore = Math.max(0.15, 0.78 * (1 - (areaFrac - 0.94) / 0.05));
  }

  // 4. Real Sobel gradient strength along all 4 perimeter edges
  const edgeGradientStrength = gradMag
    ? computeBorderGradientStrength(quad, gradMag, gradScale)
    : 0.5;

  // 5. Contour fill quality (hull area vs reconstructed quad area)
  const quadPxArea = Math.max(1, areaFrac * W * H);
  const fillRatio = Math.min(1, contourAreaPx / quadPxArea);
  const fillScore = Math.max(0, Math.min(1, fillRatio));

  // Border-hugging artifact penalty
  const border = 0.012;
  const cornersOnBorder = quad.filter(
    (p) => p.x <= border || p.x >= 1 - border || p.y <= border || p.y >= 1 - border
  ).length;
  const borderPenalty =
    cornersOnBorder >= 4 ? 0.45 : cornersOnBorder === 3 ? 0.65 : cornersOnBorder === 2 ? 0.88 : 1.0;

  const rawScore =
    (0.25 * areaScore +
      0.3 * angleScore +
      0.3 * edgeGradientStrength +
      0.15 * fillScore) *
    borderPenalty *
    weight;

  return { score: rawScore, edgeGradientStrength };
}

function computeGradientMagnitude(cv: CvModule, gray: CvMat, scope: MatScope): CvMat {
  const gx = scope.track(new cv.Mat());
  const gy = scope.track(new cv.Mat());
  cv.Sobel(gray, gx, cv.CV_32F, 1, 0, 3);
  cv.Sobel(gray, gy, cv.CV_32F, 0, 1, 3);
  const mag = scope.track(new cv.Mat());
  cv.magnitude(gx, gy, mag);
  return mag;
}

function computeRobustGradScale(data: Float32Array): number {
  const step = Math.max(1, Math.floor(data.length / 2000));
  const samples: number[] = [];
  for (let i = 0; i < data.length; i += step) {
    const v = data[i];
    if (v > 8) samples.push(v);
  }
  if (samples.length < 10) return 80;
  samples.sort((a, b) => a - b);
  const p92 = samples[Math.floor(samples.length * 0.92)] ?? 80;
  return Math.max(45, p92);
}

/**
 * Samples Sobel edge gradient magnitude along all 4 sides of the candidate quad.
 * Uses a 3x3 local maximum around each sample point to remain accurate to +/-1px.
 */
function computeBorderGradientStrength(
  quad: QuadPoints,
  gradMag: CvMat,
  gradScale: number
): number {
  const W = gradMag.cols;
  const H = gradMag.rows;
  const data = gradMag.data32F;
  const samplesPerSide = 20;
  const sideMeans: number[] = [];

  for (let side = 0; side < 4; side++) {
    const a = quad[side];
    const b = quad[(side + 1) % 4];
    let sum = 0;
    for (let s = 1; s <= samplesPerSide; s++) {
      const t = s / (samplesPerSide + 1);
      const cx = Math.max(1, Math.min(W - 2, Math.round((a.x + (b.x - a.x) * t) * (W - 1))));
      const cy = Math.max(1, Math.min(H - 2, Math.round((a.y + (b.y - a.y) * t) * (H - 1))));

      let localMax = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const rowOff = (cy + dy) * W;
        for (let dx = -1; dx <= 1; dx++) {
          const v = data[rowOff + cx + dx];
          if (v > localMax) localMax = v;
        }
      }
      sum += Math.min(1, localMax / gradScale);
    }
    sideMeans.push(sum / samplesPerSide);
  }

  const meanAll = sideMeans.reduce((acc, v) => acc + v, 0) / 4;
  const minSide = Math.min(...sideMeans);
  // Reward quads where ALL 4 sides lie on genuine gradient edges
  return Math.max(0, Math.min(1, 0.65 * meanAll + 0.35 * minSide));
}

function matToPixelPoints(mat: CvMat): Point2D[] {
  const pts: Point2D[] = [];
  const data = mat.data32S;
  for (let i = 0; i < mat.rows; i++) {
    pts.push({ x: data[i * 2], y: data[i * 2 + 1] });
  }
  return pts;
}

function matToNormalizedPoints(mat: CvMat, W: number, H: number): Point2D[] {
  const pts: Point2D[] = [];
  const data = mat.data32S;
  for (let i = 0; i < mat.rows; i++) {
    pts.push({ x: data[i * 2] / W, y: data[i * 2 + 1] / H });
  }
  return pts;
}

export function rotatedRectToQuad(
  rect: CvRotatedRect,
  W: number,
  H: number
): QuadPoints {
  const hw = rect.size.width / 2;
  const hh = rect.size.height / 2;
  const rad = (rect.angle * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const pts = [
    [-hw, -hh],
    [hw, -hh],
    [hw, hh],
    [-hw, hh],
  ].map(([lx, ly]) => ({
    x: (rect.center.x + lx * cos - ly * sin) / W,
    y: (rect.center.y + lx * sin + ly * cos) / H,
  }));
  return clampQuad(orderQuadPoints(pts));
}

function computeMedian(data: Uint8Array): number {
  const hist = new Uint32Array(256);
  for (let i = 0; i < data.length; i++) hist[data[i]]++;
  const half = data.length / 2;
  let acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= half) return v;
  }
  return 127;
}

function dedupePasses(passes: CannyPass[]): CannyPass[] {
  const out: CannyPass[] = [];
  for (const p of passes) {
    if (
      !out.some(
        (o) => Math.abs(o.low - p.low) < 6 && Math.abs(o.high - p.high) < 12
      )
    ) {
      out.push(p);
    }
  }
  return out;
}
