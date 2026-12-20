import type { Point2D, QuadPoints } from '../../types/scanner';
import {
  clampQuad,
  cornerAnglesDeg,
  orderQuadPoints,
  quadArea,
} from '../../utils/geometry.ts';
import { MatScope, resizeToLongEdge, type CvMat, type CvModule, type CvRotatedRect } from './cvTypes.ts';

export interface QuadCandidate {
  corners: QuadPoints;
  /** Raw ranking score (area x right-angle x fill x border) */
  score: number;
  /** Normalized confidence in [0..0.95] */
  confidence: number;
  strategy: string;
}

export interface OpenCvDetectOptions {
  /** Long edge (px) used for analysis. ~360 for live (fast), ~720 for stills (precise). */
  workLongEdge: number;
  /** Minimum quad area as fraction of the frame (ID cards can be small). */
  minAreaFraction?: number;
}

interface CannyPass {
  low: number;
  high: number;
  label: string;
}

/**
 * Advanced classical document quadrilateral detector (OpenCV.js):
 *   1. Bilateral filter (edge-preserving denoise, removes paper texture & print)
 *   2. Multi-threshold Canny (median-adaptive, Otsu-derived, wide & strong passes)
 *      + Otsu foreground masks (bright paper on dark desk and the inverse)
 *   3. Contour -> convex hull -> approxPolyDP / minAreaRect quad candidates
 *   4. Scoring by area (bigger is better), right-angle quality (interior angles
 *      measured in pixel space close to 90°), contour fill ratio, and a penalty for
 *      quads that are just the frame border.
 */
export class OpenCvDocDetector {
  private readonly cv: CvModule;

  constructor(cv: CvModule) {
    this.cv = cv;
  }

  detect(rgba: CvMat, options: OpenCvDetectOptions): QuadCandidate | null {
    const cv = this.cv;
    const minAreaFraction = options.minAreaFraction ?? 0.045;
    const scope = new MatScope();

    try {
      const work = resizeToLongEdge(cv, rgba, options.workLongEdge, scope);
      const W = work.cols;
      const H = work.rows;

      const gray = scope.track(new cv.Mat());
      const code = work.channels() === 4 ? cv.COLOR_RGBA2GRAY : cv.COLOR_RGB2GRAY;
      if (work.channels() === 1) {
        work.copyTo(gray);
      } else {
        cv.cvtColor(work, gray, code);
      }

      // 1) Edge-preserving denoise: smooths paper grain & printed text, keeps paper borders
      const filtered = scope.track(new cv.Mat());
      const d = W * H > 300_000 ? 9 : 7;
      cv.bilateralFilter(gray, filtered, d, 60, 60, cv.BORDER_DEFAULT);

      // Close small dark structures (text lines) so they do not produce inner contours
      const closeKernel = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5)));
      const smooth = scope.track(new cv.Mat());
      cv.morphologyEx(filtered, smooth, cv.MORPH_CLOSE, closeKernel);

      // 2) Multi-threshold Canny passes
      const median = computeMedian(smooth.data);
      const otsuBin = scope.track(new cv.Mat());
      const otsu = cv.threshold(smooth, otsuBin, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);

      const passes = dedupePasses([
        { low: Math.max(8, 0.66 * median), high: Math.min(255, Math.max(30, 1.33 * median)), label: 'canny-median' },
        { low: Math.max(8, otsu * 0.5), high: Math.max(24, otsu), label: 'canny-otsu' },
        { low: 20, high: 60, label: 'canny-wide' },
        { low: 60, high: 160, label: 'canny-strong' },
      ]);

      const dilateKernel = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3)));
      const candidates: QuadCandidate[] = [];

      for (const pass of passes) {
        const edges = scope.track(new cv.Mat());
        cv.Canny(smooth, edges, pass.low, pass.high, 3, true);
        const closedEdges = scope.track(new cv.Mat());
        cv.morphologyEx(edges, closedEdges, cv.MORPH_CLOSE, closeKernel);
        const dilated = scope.track(new cv.Mat());
        cv.dilate(closedEdges, dilated, dilateKernel);
        this.collectCandidates(dilated, W, H, minAreaFraction, pass.label, 1.0, candidates);
      }

      // 3) Otsu foreground masks (paper brighter than desk, and the inverse)
      const openKernel = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5)));
      const maskClean = scope.track(new cv.Mat());
      cv.morphologyEx(otsuBin, maskClean, cv.MORPH_OPEN, openKernel);
      this.collectCandidates(maskClean, W, H, minAreaFraction, 'otsu-mask', 0.97, candidates);

      const otsuInv = scope.track(new cv.Mat());
      cv.threshold(smooth, otsuInv, otsu, 255, cv.THRESH_BINARY_INV);
      const invClean = scope.track(new cv.Mat());
      cv.morphologyEx(otsuInv, invClean, cv.MORPH_OPEN, openKernel);
      this.collectCandidates(invClean, W, H, minAreaFraction, 'otsu-mask-inv', 0.9, candidates);

      if (candidates.length === 0) return null;

      // Consensus bonus: candidates confirmed by several independent passes are more reliable
      for (const c of candidates) {
        let support = 0;
        for (const o of candidates) {
          if (o === c || o.strategy === c.strategy) continue;
          let maxD = 0;
          for (let i = 0; i < 4; i++) {
            maxD = Math.max(maxD, Math.abs(o.corners[i].x - c.corners[i].x), Math.abs(o.corners[i].y - c.corners[i].y));
          }
          if (maxD < 0.025) support++;
        }
        c.score *= 1 + Math.min(3, support) * 0.06;
      }

      candidates.sort((a, b) => b.score - a.score);
      const best = candidates[0];
      best.confidence = Math.max(0.2, Math.min(0.95, best.score));
      return best;
    } finally {
      scope.dispose();
    }
  }

  private collectCandidates(
    binary: CvMat,
    W: number,
    H: number,
    minAreaFraction: number,
    strategy: string,
    strategyWeight: number,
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
        if (area >= imgArea * minAreaFraction && area <= imgArea * 0.995) {
          ranked.push({ idx: i, area });
        }
      }
      ranked.sort((a, b) => b.area - a.area);

      for (const cand of ranked.slice(0, 8)) {
        const cnt = scope.track(contours.get(cand.idx));
        const hull = scope.track(new cv.Mat());
        cv.convexHull(cnt, hull, false, true);
        const hullArea = Math.max(1, cv.contourArea(hull));
        const peri = cv.arcLength(hull, true);
        if (peri < 40) continue;

        let quad: QuadPoints | null = null;
        let viaRect = false;
        for (const eps of [0.012, 0.02, 0.03, 0.045, 0.06, 0.08]) {
          const approx = scope.track(new cv.Mat());
          cv.approxPolyDP(hull, approx, eps * peri, true);
          if (approx.rows === 4) {
            quad = clampQuad(orderQuadPoints(matToNormalizedPoints(approx, W, H)));
            break;
          }
          if (approx.rows < 4) break;
        }

        if (!quad) {
          const rect = cv.minAreaRect(hull);
          const rectArea = rect.size.width * rect.size.height;
          if (rectArea > 0 && hullArea / rectArea >= 0.82) {
            quad = rotatedRectToQuad(rect, W, H);
            viaRect = true;
          }
        }
        if (!quad) continue;

        const score = scoreQuad(quad, W, H, hullArea, strategyWeight * (viaRect ? 0.85 : 1));
        if (score > 0) {
          out.push({ corners: quad, score, confidence: 0, strategy });
        }
      }
    } finally {
      scope.dispose();
    }
  }
}

/** Scores a quad by area, right-angle quality, fill, and frame-border penalty. Returns 0 if invalid. */
export function scoreQuad(
  quad: QuadPoints,
  W: number,
  H: number,
  contourAreaPx: number,
  weight: number
): number {
  const areaFrac = quadArea(quad);
  if (areaFrac < 0.03) return 0;

  const angles = cornerAnglesDeg(quad, W, H);
  if (angles.some((a) => a < 45 || a > 135)) return 0;

  // Convexity check (pixel space)
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = quad[i];
    const p1 = quad[(i + 1) % 4];
    const p2 = quad[(i + 2) % 4];
    const cross = (p1.x - p0.x) * W * ((p2.y - p1.y) * H) - (p1.y - p0.y) * H * ((p2.x - p1.x) * W);
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (s !== sign) return 0;
  }

  const meanDev = angles.reduce((acc, a) => acc + Math.abs(a - 90), 0) / 4;
  const rightAngleScore = Math.max(0, Math.min(1, 1 - meanDev / 35));
  const areaScore = Math.min(1, areaFrac / 0.5);
  const fill = Math.min(1, contourAreaPx / Math.max(1, areaFrac * W * H));

  const border = 0.012;
  const cornersOnBorder = quad.filter(
    (p) => p.x <= border || p.x >= 1 - border || p.y <= border || p.y >= 1 - border
  ).length;
  const borderPenalty = cornersOnBorder >= 3 ? 0.55 : cornersOnBorder === 2 ? 0.85 : 1;

  return (0.45 * areaScore + 0.4 * rightAngleScore + 0.15 * fill) * borderPenalty * weight;
}

function matToNormalizedPoints(mat: CvMat, W: number, H: number): Point2D[] {
  const pts: Point2D[] = [];
  const data = mat.data32S;
  for (let i = 0; i < mat.rows; i++) {
    pts.push({ x: data[i * 2] / W, y: data[i * 2 + 1] / H });
  }
  return pts;
}

export function rotatedRectToQuad(rect: CvRotatedRect, W: number, H: number): QuadPoints {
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
    if (!out.some((o) => Math.abs(o.low - p.low) < 6 && Math.abs(o.high - p.high) < 12)) {
      out.push(p);
    }
  }
  return out;
}

