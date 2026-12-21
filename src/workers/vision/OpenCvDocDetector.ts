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

export type FeatureChannel = 'lab-L' | 'hsv-S' | 'delta-E' | 'hough-lines';

export interface QuadCandidate {
  corners: QuadPoints;
  /** Composite weighted ranking score */
  score: number;
  /** Normalized confidence in [0..0.97] */
  confidence: number;
  /** Feature channel + strategy label */
  strategy: string;
  /** Feature channel source */
  channel: FeatureChannel;
  /** Measured border edge gradient support [0..1] */
  edgeGradientStrength: number;
  /** True when reconstructed from a 5–8 vertex occluded hull or 4-line intersection */
  recoveredFromOcclusion: boolean;
}

export interface OpenCvDetectOptions {
  /** Long edge (px) used for analysis (~320 for live, ~520 for stills). */
  workLongEdge: number;
  /** Minimum quad area fraction (defaults to 0.08; ideal scoring zone is 0.15–0.94) */
  minAreaFraction?: number;
}

interface CannyPass {
  low: number;
  high: number;
  label: string;
}

interface FittedBoundaryLine {
  /** Unit normal form: a*x + b*y + c = 0 */
  a: number;
  b: number;
  c: number;
  /** Midpoint in work pixels */
  mx: number;
  my: number;
  /** Total supporting segment length + exterior contrast score */
  strength: number;
  angleRad: number;
}

/**
 * Flatbed Vision Engine v4 — Multi-Strategy 4-Corner Document Detector (OpenCV.js WASM):
 *
 *  1. Triple Feature-Map Extraction:
 *     (a) Lab L-channel + CLAHE + 5x5x3 MORPH_CLOSE (shadow-invariant luminance).
 *     (b) HSV Saturation (S) channel (isolates neutral paper from colored/wooden desks).
 *     (c) Border-Referenced CIE Lab Delta-E Color Distance Map (samples the outer 5%
 *         perimeter as desk reference color and computes chroma-weighted Delta-E across
 *         the frame — cleanly separates white/ivory paper from cream, beige, or light-wood
 *         desks where luminance alone is nearly identical!).
 *
 *  2. Directional Sobel Gradients (|Sobel_X| & |Sobel_Y|) + Outer Hough 4-Line Intersection:
 *     Extracts long near-horizontal and near-vertical perimeter segments (ignoring short
 *     interior table lines via paper-vs-desk contrast across each segment) and forms
 *     exact 4-line intersection quadrilateral candidates.
 *
 *  3. Text-Safe Boundary Guard:
 *     Measures high-frequency printed text / QR code stroke density along and immediately
 *     outside all 4 candidate sides. Penalizes candidates that slice through titles/QR
 *     codes and automatically expands any text-clipping edge outward onto the true paper border.
 */
export class OpenCvDocDetector {
  private readonly cv: CvModule;

  constructor(cv: CvModule) {
    this.cv = cv;
  }

  detect(rgba: CvMat, options: OpenCvDetectOptions): QuadCandidate | null {
    const cv = this.cv;
    const minAreaFraction = options.minAreaFraction ?? 0.08;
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

      const kernel5 = scope.track(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5)));
      const anchor = new cv.Point(-1, -1);

      // ===== CHANNEL A: Lab L-channel + CLAHE + Text-Energy Map =====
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

      // High-frequency Text/QR Stroke Energy Map (difference between closed paper and raw text!)
      const textEnergy = buildTextStrokeEnergyMap(lClosed, lClahe, W, H, scope, cv);

      const bilD = W * H > 260_000 ? 7 : 5;
      const lSmooth = scope.track(new cv.Mat());
      cv.bilateralFilter(lClosed, lSmooth, bilD, 55, 55, cv.BORDER_DEFAULT);

      // ===== CHANNEL B: HSV Saturation (S) Channel =====
      const hsv = scope.track(new cv.Mat());
      cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
      const hsvPlanes = scope.track(new cv.MatVector());
      cv.split(hsv, hsvPlanes);
      const sRaw = scope.track(hsvPlanes.get(1));

      const sClosed = scope.track(new cv.Mat());
      cv.morphologyEx(sRaw, sClosed, cv.MORPH_CLOSE, kernel5, anchor, 3);
      const sClean = scope.track(new cv.Mat());
      cv.morphologyEx(sClosed, sClean, cv.MORPH_OPEN, kernel5, anchor, 2);

      const sSmooth = scope.track(new cv.Mat());
      cv.bilateralFilter(sClean, sSmooth, bilD, 50, 50, cv.BORDER_DEFAULT);

      // ===== CHANNEL C: Border-Referenced CIE Lab Delta-E Color Distance Map =====
      const deltaERaw = buildBorderDeltaEMap(cv, lab, W, H, scope);
      const deClosed = scope.track(new cv.Mat());
      cv.morphologyEx(deltaERaw, deClosed, cv.MORPH_CLOSE, kernel5, anchor, 3);
      const deSmooth = scope.track(new cv.Mat());
      cv.bilateralFilter(deClosed, deSmooth, bilD, 50, 50, cv.BORDER_DEFAULT);

      // ===== DIRECTIONAL SOBEL X / Y & COMBINED GRADIENT MAPS =====
      const dirL = computeDirectionalGradients(cv, lSmooth, scope);
      const dirS = computeDirectionalGradients(cv, sSmooth, scope);
      const dirDE = computeDirectionalGradients(cv, deSmooth, scope);

      const combinedGx = scope.track(new cv.Mat());
      const tmpGx = scope.track(new cv.Mat());
      cv.max(dirL.absGx, dirS.absGx, tmpGx);
      cv.max(tmpGx, dirDE.absGx, combinedGx);

      const combinedGy = scope.track(new cv.Mat());
      const tmpGy = scope.track(new cv.Mat());
      cv.max(dirL.absGy, dirS.absGy, tmpGy);
      cv.max(tmpGy, dirDE.absGy, combinedGy);

      const combinedGrad = scope.track(new cv.Mat());
      const tmpMag = scope.track(new cv.Mat());
      cv.max(dirL.mag, dirS.mag, tmpMag);
      cv.max(tmpMag, dirDE.mag, combinedGrad);
      const gradScale = computeRobustGradScale(combinedGrad.data32F);

      // ===== EXTRACT CANDIDATES ACROSS ALL 3 FEATURE MAPS + HOUGH 4-LINE INTERSECTION =====
      const candidates: QuadCandidate[] = [];

      this.scanFeatureMap(
        lSmooth,
        'lab-L',
        W,
        H,
        minAreaFraction,
        combinedGrad,
        gradScale,
        textEnergy,
        candidates
      );

      const sMean = scope.track(new cv.Mat());
      const sStd = scope.track(new cv.Mat());
      cv.meanStdDev(sSmooth, sMean, sStd);
      if ((sStd.data64F?.[0] ?? 0) >= 5) {
        this.scanFeatureMap(
          sSmooth,
          'hsv-S',
          W,
          H,
          minAreaFraction,
          combinedGrad,
          gradScale,
          textEnergy,
          candidates
        );
      }

      const deMean = scope.track(new cv.Mat());
      const deStd = scope.track(new cv.Mat());
      cv.meanStdDev(deSmooth, deMean, deStd);
      if ((deStd.data64F?.[0] ?? 0) >= 7) {
        this.scanFeatureMap(
          deSmooth,
          'delta-E',
          W,
          H,
          minAreaFraction,
          combinedGrad,
          gradScale,
          textEnergy,
          candidates
        );
      }

      // Strategy 4: Outer-Perimeter Directional Hough 4-Line Intersection Quads
      this.extractHoughLineQuadCandidates(
        combinedGx,
        combinedGy,
        deSmooth,
        lSmooth,
        W,
        H,
        minAreaFraction,
        combinedGrad,
        gradScale,
        textEnergy,
        candidates
      );

      if (candidates.length === 0) return null;

      // Cross-strategy & multi-channel consensus bonus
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
          Math.min(2, sameChannelSupport) * 0.04 +
          Math.min(3, crossChannelSupport) * 0.075;
        c.score *= bonus;
      }

      candidates.sort((a, b) => b.score - a.score);
      const best = candidates[0];

      // Final Text-Safe Boundary Guard: if any edge of the winning quad still slices
      // through printed text/QR strokes near the margin, push that edge outward onto the true paper edge!
      const guardedCorners = expandTextClippingEdges(
        best.corners,
        textEnergy,
        combinedGrad,
        gradScale,
        W,
        H
      );

      best.corners = guardedCorners;
      best.confidence = Math.max(0.25, Math.min(0.97, best.score));
      return best;
    } finally {
      scope.dispose();
    }
  }

  private scanFeatureMap(
    channelMat: CvMat,
    channel: FeatureChannel,
    W: number,
    H: number,
    minAreaFraction: number,
    combinedGrad: CvMat,
    gradScale: number,
    textEnergy: CvMat,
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

      // Include ultra-sensitive low-contrast Canny pass (12, 36) for white paper on cream/wood desks!
      const passes = dedupePasses([
        {
          low: Math.max(8, 0.66 * median),
          high: Math.min(255, Math.max(26, 1.33 * median)),
          label: 'canny-median',
        },
        {
          low: Math.max(8, otsu * 0.42),
          high: Math.max(22, otsu),
          label: 'canny-otsu',
        },
        { low: 12, high: 38, label: 'canny-lowcontrast' },
        { low: 24, high: 72, label: 'canny-wide' },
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
          channel === 'delta-E' ? 1.03 : 1.0,
          W,
          H,
          minAreaFraction,
          combinedGrad,
          gradScale,
          textEnergy,
          out
        );
      }

      // Otsu foreground mask (high L or high Delta-E paper vs desk)
      const maskOpen = scope.track(new cv.Mat());
      cv.morphologyEx(otsuBin, maskOpen, cv.MORPH_OPEN, kClose, anchor, 1);
      this.extractCandidatesFromBinary(
        maskOpen,
        channel,
        `${channel}:otsu`,
        channel === 'delta-E' ? 1.04 : channel === 'lab-L' ? 0.98 : 0.9,
        W,
        H,
        minAreaFraction,
        combinedGrad,
        gradScale,
        textEnergy,
        out
      );

      if (channel !== 'delta-E') {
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
          textEnergy,
          out
        );
      }
    } finally {
      scope.dispose();
    }
  }

  /**
   * Extracts long near-horizontal and near-vertical boundary segments via HoughLinesP on
   * directional Sobel maps, filters out interior table lines using exterior-vs-interior
   * Delta-E / luminance contrast, and forms 4-line intersection quadrilateral candidates.
   */
  private extractHoughLineQuadCandidates(
    absGx: CvMat,
    absGy: CvMat,
    deSmooth: CvMat,
    lSmooth: CvMat,
    W: number,
    H: number,
    minAreaFraction: number,
    combinedGrad: CvMat,
    gradScale: number,
    textEnergy: CvMat,
    out: QuadCandidate[]
  ): void {
    const cv = this.cv;
    const scope = new MatScope();
    try {
      const minDim = Math.min(W, H);
      const minSegLen = Math.max(24, Math.round(minDim * 0.17));
      const maxGap = Math.max(8, Math.round(minDim * 0.04));

      const toEdgeBin = (gradF32: CvMat): CvMat => {
        const scale = computeRobustGradScale(gradF32.data32F) * 0.42;
        const bin = scope.track(new cv.Mat(H, W, cv.CV_8UC1));
        const src = gradF32.data32F;
        const dst = bin.data;
        for (let i = 0; i < src.length; i++) {
          dst[i] = src[i] >= scale ? 255 : 0;
        }
        return bin;
      };

      const binV = toEdgeBin(absGx); // vertical lines
      const binH = toEdgeBin(absGy); // horizontal lines

      const rawLinesH = scope.track(new cv.Mat());
      const rawLinesV = scope.track(new cv.Mat());
      const houghThr = Math.max(22, Math.round(minDim * 0.075));
      cv.HoughLinesP(binH, rawLinesH, 1, Math.PI / 180, houghThr, minSegLen, maxGap);
      cv.HoughLinesP(binV, rawLinesV, 1, Math.PI / 180, houghThr, minSegLen, maxGap);

      const deData = deSmooth.data;
      const lData = lSmooth.data;

      // Measures contrast across a line segment (±6px normal offset) to reject interior table rules
      const boundaryTransitionBonus = (
        mx: number,
        my: number,
        nx: number,
        ny: number
      ): number => {
        const step = 6;
        const xA = Math.max(0, Math.min(W - 1, Math.round(mx + nx * step)));
        const yA = Math.max(0, Math.min(H - 1, Math.round(my + ny * step)));
        const xB = Math.max(0, Math.min(W - 1, Math.round(mx - nx * step)));
        const yB = Math.max(0, Math.min(H - 1, Math.round(my - ny * step)));
        const deDiff = Math.abs(deData[yA * W + xA] - deData[yB * W + xB]);
        const lDiff = Math.abs(lData[yA * W + xA] - lData[yB * W + xB]);
        return 1 + Math.min(1.0, (deDiff * 1.4 + lDiff * 0.8) / 90);
      };

      const collectClusteredLines = (
        mat: CvMat,
        expectHorizontal: boolean
      ): FittedBoundaryLine[] => {
        const segs: FittedBoundaryLine[] = [];
        const d = mat.data32S;
        for (let i = 0; i < mat.rows; i++) {
          const x1 = d[i * 4];
          const y1 = d[i * 4 + 1];
          const x2 = d[i * 4 + 2];
          const y2 = d[i * 4 + 3];
          const dx = x2 - x1;
          const dy = y2 - y1;
          const len = Math.hypot(dx, dy);
          if (len < minSegLen) continue;

          // Filter orientation within ±34° of horizontal or vertical
          if (expectHorizontal && Math.abs(dy) > Math.abs(dx) * 0.68) continue;
          if (!expectHorizontal && Math.abs(dx) > Math.abs(dy) * 0.68) continue;

          // Ignore lines hugging 1% outer frame boundary
          const mx = (x1 + x2) * 0.5;
          const my = (y1 + y2) * 0.5;
          if (mx < W * 0.01 || mx > W * 0.99 || my < H * 0.01 || my > H * 0.99) continue;

          const ux = dx / len;
          const uy = dy / len;
          const a = -uy;
          const b = ux;
          const c = -(a * mx + b * my);
          let angleRad = Math.atan2(dy, dx);
          if (angleRad < 0) angleRad += Math.PI;

          const transBonus = boundaryTransitionBonus(mx, my, a, b);
          segs.push({
            a,
            b,
            c,
            mx,
            my,
            strength: len * transBonus,
            angleRad,
          });
        }

        segs.sort((p, q) => q.strength - p.strength);

        // Merge collinear segments
        const merged: FittedBoundaryLine[] = [];
        const angleTol = (10 * Math.PI) / 180;
        const distTol = minDim * 0.035;

        for (const seg of segs) {
          const existing = merged.find((m) => {
            const ad = Math.min(
              Math.abs(seg.angleRad - m.angleRad),
              Math.PI - Math.abs(seg.angleRad - m.angleRad)
            );
            const pd = Math.abs(m.a * seg.mx + m.b * seg.my + m.c);
            return ad <= angleTol && pd <= distTol;
          });
          if (existing) {
            existing.strength += seg.strength * 0.5;
          } else {
            merged.push({ ...seg });
            if (merged.length >= 10) break;
          }
        }
        return merged;
      };

      const horizLines = collectClusteredLines(rawLinesH, true);
      const vertLines = collectClusteredLines(rawLinesV, false);
      if (horizLines.length < 2 || vertLines.length < 2) return;

      const topPool = horizLines.filter((l) => l.my < H * 0.56).slice(0, 4);
      const botPool = horizLines.filter((l) => l.my > H * 0.44).slice(0, 4);
      const leftPool = vertLines.filter((l) => l.mx < W * 0.56).slice(0, 4);
      const rightPool = vertLines.filter((l) => l.mx > W * 0.44).slice(0, 4);
      if (!topPool.length || !botPool.length || !leftPool.length || !rightPool.length) return;

      const intersect = (l1: FittedBoundaryLine, l2: FittedBoundaryLine): Point2D | null => {
        const det = l1.a * l2.b - l2.a * l1.b;
        if (Math.abs(det) < 0.25) return null;
        const x = (l1.b * l2.c - l2.b * l1.c) / det;
        const y = (l2.a * l1.c - l1.a * l2.c) / det;
        if (x < -W * 0.08 || x > W * 1.08 || y < -H * 0.08 || y > H * 1.08) return null;
        return { x: x / W, y: y / H };
      };

      for (const top of topPool) {
        for (const bot of botPool) {
          if (bot.my - top.my < H * 0.18) continue;
          for (const left of leftPool) {
            for (const right of rightPool) {
              if (right.mx - left.mx < W * 0.18) continue;
              const tl = intersect(top, left);
              const tr = intersect(top, right);
              const br = intersect(bot, right);
              const bl = intersect(bot, left);
              if (!tl || !tr || !br || !bl) continue;

              const quad = clampQuad(orderQuadPoints([tl, tr, br, bl]));
              const estAreaPx = quadArea(quad) * W * H;
              const scored = scoreQuadSmart(
                cv,
                quad,
                W,
                H,
                estAreaPx,
                minAreaFraction,
                combinedGrad,
                gradScale,
                textEnergy,
                1.04
              );
              if (scored) {
                out.push({
                  corners: quad,
                  score: scored.score,
                  confidence: 0,
                  strategy: 'hough-lines:4-side-intersection',
                  channel: 'hough-lines',
                  edgeGradientStrength: scored.edgeGradientStrength,
                  recoveredFromOcclusion: true,
                });
              }
            }
          }
        }
      }
    } finally {
      scope.dispose();
    }
  }

  private extractCandidatesFromBinary(
    binary: CvMat,
    channel: FeatureChannel,
    strategyBase: string,
    strategyWeight: number,
    W: number,
    H: number,
    minAreaFraction: number,
    combinedGrad: CvMat,
    gradScale: number,
    textEnergy: CvMat,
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
            const polyPx = matToPixelPoints(approx);
            recoveredQuad = recoverQuadFromPolygon(polyPx, W, H);
          }

          if (directQuad && recoveredQuad) break;
          if (vCount < 4) break;
        }

        if (!recoveredQuad && hull.rows >= 5) {
          const fineApprox = scope.track(new cv.Mat());
          cv.approxPolyDP(hull, fineApprox, 0.008 * peri, true);
          if (fineApprox.rows >= 5 && fineApprox.rows <= 12) {
            recoveredQuad = recoverQuadFromPolygon(matToPixelPoints(fineApprox), W, H);
          }
        }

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
              textEnergy,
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
            textEnergy,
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
            textEnergy,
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
 * Builds a CIE76 Lab Delta-E color distance map against the outer 5% frame border
 * (assumed desk background). Gives 2.2x leverage to subtle chroma differences (a, b)
 * so white paper on light cream, beige, or wooden desks stands out sharply!
 */
function buildBorderDeltaEMap(
  cv: CvModule,
  labMat: CvMat,
  W: number,
  H: number,
  scope: MatScope
): CvMat {
  const data = labMat.data;
  const padX = Math.max(2, Math.round(W * 0.05));
  const padY = Math.max(2, Math.round(H * 0.05));

  const histL = new Uint32Array(256);
  const histA = new Uint32Array(256);
  const histB = new Uint32Array(256);
  let borderSamples = 0;

  for (let y = 0; y < H; y++) {
    const inTB = y < padY || y >= H - padY;
    for (let x = 0; x < W; x++) {
      if (!inTB && x >= padX && x < W - padX) continue;
      const p = (y * W + x) * 3;
      histL[data[p]]++;
      histA[data[p + 1]]++;
      histB[data[p + 2]]++;
      borderSamples++;
    }
  }

  const medianFromHist = (hist: Uint32Array, total: number): number => {
    const half = total >> 1;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc >= half) return v;
    }
    return 128;
  };

  const deskL = borderSamples > 0 ? medianFromHist(histL, borderSamples) : 128;
  const deskA = borderSamples > 0 ? medianFromHist(histA, borderSamples) : 128;
  const deskB = borderSamples > 0 ? medianFromHist(histB, borderSamples) : 128;

  const rawDist = new Float32Array(W * H);
  let maxDist = 1;
  for (let i = 0, p = 0; i < W * H; i++, p += 3) {
    const dL = data[p] - deskL;
    const dA = data[p + 1] - deskA;
    const dB = data[p + 2] - deskB;
    const dist = Math.sqrt(dL * dL + 2.2 * (dA * dA + dB * dB));
    rawDist[i] = dist;
    if (dist > maxDist) maxDist = dist;
  }

  const out = scope.track(new cv.Mat(H, W, cv.CV_8UC1));
  const outData = out.data;
  const normScale = 255 / Math.max(24, maxDist * 0.88);
  for (let i = 0; i < rawDist.length; i++) {
    const v = Math.round(rawDist[i] * normScale);
    outData[i] = v > 255 ? 255 : v;
  }
  return out;
}

/**
 * Builds a binary high-frequency printed text / QR code stroke energy map.
 * Used by the Text-Safe Boundary Guard to detect and prevent edges slicing through content.
 */
function buildTextStrokeEnergyMap(
  lClosed: CvMat,
  lClahe: CvMat,
  W: number,
  H: number,
  scope: MatScope,
  cv: CvModule
): CvMat {
  const out = scope.track(new cv.Mat(H, W, cv.CV_8UC1));
  const closed = lClosed.data;
  const raw = lClahe.data;
  const dst = out.data;

  // Mask outer 2% frame edge so camera border artifacts never count as text
  const mx = Math.max(2, Math.round(W * 0.02));
  const my = Math.max(2, Math.round(H * 0.02));

  for (let y = 0; y < H; y++) {
    const rowOff = y * W;
    if (y < my || y >= H - my) {
      dst.fill(0, rowOff, rowOff + W);
      continue;
    }
    for (let x = 0; x < W; x++) {
      if (x < mx || x >= W - mx) {
        dst[rowOff + x] = 0;
        continue;
      }
      // Dark printed stroke suppressed by 5x5x3 MORPH_CLOSE -> sharp positive difference
      const diff = closed[rowOff + x] - raw[rowOff + x];
      dst[rowOff + x] = diff >= 26 ? 255 : 0;
    }
  }
  return out;
}

/**
 * Evaluates whether any of the 4 sides of `quad` cuts directly across dense printed
 * text or a QR code (high stroke density both ON the edge AND immediately OUTSIDE it).
 * Returns a multiplier in [0.42 .. 1.0].
 */
function computeTextSafeMultiplier(
  quad: QuadPoints,
  textEnergy: CvMat | null
): number {
  if (!textEnergy) return 1.0;
  const W = textEnergy.cols;
  const H = textEnergy.rows;
  const tData = textEnergy.data;
  const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) * 0.25 * W;
  const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) * 0.25 * H;

  let multiplier = 1.0;

  for (let side = 0; side < 4; side++) {
    const a = { x: quad[side].x * W, y: quad[side].y * H };
    const b = { x: quad[(side + 1) % 4].x * W, y: quad[(side + 1) % 4].y * H };
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    if (len < 16) continue;

    // Outward unit normal pointing away from quad centroid
    let nx = -dy / len;
    let ny = dx / len;
    const midX = (a.x + b.x) * 0.5;
    const midY = (a.y + b.y) * 0.5;
    if (nx * (midX - cx) + ny * (midY - cy) < 0) {
      nx = -nx;
      ny = -ny;
    }

    const samples = 24;
    let onEdgeHits = 0;
    let outsideHits = 0;
    for (let s = 2; s <= samples - 2; s++) {
      const t = s / samples;
      const px = a.x + dx * t;
      const py = a.y + dy * t;

      // Check ±1.5px right on the cut line
      let hitOn = false;
      for (const off of [-1.5, 0, 1.5]) {
        const sx = Math.round(px + nx * off);
        const sy = Math.round(py + ny * off);
        if (sx >= 0 && sx < W && sy >= 0 && sy < H && tData[sy * W + sx] > 0) {
          hitOn = true;
          break;
        }
      }
      if (hitOn) onEdgeHits++;

      // Check 4..10px immediately OUTSIDE the cut line
      let hitOut = false;
      for (const off of [4, 7, 10]) {
        const sx = Math.round(px + nx * off);
        const sy = Math.round(py + ny * off);
        if (sx >= 0 && sx < W && sy >= 0 && sy < H && tData[sy * W + sx] > 0) {
          hitOut = true;
          break;
        }
      }
      if (hitOut) outsideHits++;
    }

    const count = samples - 3;
    const onDensity = onEdgeHits / count;
    const outDensity = outsideHits / count;

    // Edge slices right across a text block / header / QR code!
    if (onDensity >= 0.16 && outDensity >= 0.12) {
      multiplier *= 0.68;
    } else if (onDensity >= 0.22) {
      multiplier *= 0.82;
    }
  }

  return Math.max(0.38, multiplier);
}

/**
 * Text-Safe Boundary Expansion:
 * If any side of the winning quadrilateral still clips printed text or a QR code near
 * the margin, translates that side outward step-by-step (up to 10% of frame size) until
 * it clears the text strokes and locks onto the next outer paper-to-desk gradient edge.
 */
function expandTextClippingEdges(
  quad: QuadPoints,
  textEnergy: CvMat,
  gradMag: CvMat,
  gradScale: number,
  W: number,
  H: number
): QuadPoints {
  const tData = textEnergy.data;
  const gData = gradMag.data32F;
  const pts = quad.map((p) => ({ x: p.x * W, y: p.y * H }));
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) * 0.25;

  // Build line representation for each of the 4 sides
  interface SideLine {
    a: number;
    b: number;
    c: number;
    nx: number;
    ny: number;
    p1: Point2D;
    p2: Point2D;
  }

  const lines: SideLine[] = [];
  for (let i = 0; i < 4; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % 4];
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const len = Math.max(1e-4, Math.hypot(dx, dy));
    let nx = -dy / len;
    let ny = dx / len;
    const mx = (p1.x + p2.x) * 0.5;
    const my = (p1.y + p2.y) * 0.5;
    if (nx * (mx - cx) + ny * (my - cy) < 0) {
      nx = -nx;
      ny = -ny;
    }
    const c = -(nx * p1.x + ny * p1.y);
    lines.push({ a: nx, b: ny, c, nx, ny, p1, p2 });
  }

  const sampleSideAtOffset = (line: SideLine, offsetPx: number) => {
    const samples = 22;
    let textHits = 0;
    let gradSum = 0;
    let valid = 0;
    for (let s = 2; s <= samples - 2; s++) {
      const t = s / samples;
      const sx = Math.round(line.p1.x + (line.p2.x - line.p1.x) * t + line.nx * offsetPx);
      const sy = Math.round(line.p1.y + (line.p2.y - line.p1.y) * t + line.ny * offsetPx);
      if (sx < 1 || sx >= W - 1 || sy < 1 || sy >= H - 1) continue;
      valid++;
      if (tData[sy * W + sx] > 0) textHits++;
      gradSum += Math.min(1, gData[sy * W + sx] / gradScale);
    }
    if (valid < 6) return null;
    return {
      textDensity: textHits / valid,
      gradMean: gradSum / valid,
    };
  };

  const maxStepPx = Math.round(Math.min(W, H) * 0.1);
  let anyAdjusted = false;

  for (let i = 0; i < 4; i++) {
    const line = lines[i];
    const curr = sampleSideAtOffset(line, 0);
    const justOutside = sampleSideAtOffset(line, 5);
    if (!curr || !justOutside) continue;

    // Only expand if the edge currently cuts across or leaves text immediately outside
    if (curr.textDensity < 0.14 && justOutside.textDensity < 0.12) continue;

    let bestOffset = 0;
    let bestScore = -1;
    for (let step = 3; step <= maxStepPx; step += 2) {
      const stats = sampleSideAtOffset(line, step);
      if (!stats) break;
      // Reward low text density (clean paper margin) + high outer border gradient
      if (stats.textDensity <= 0.04) {
        const sc = stats.gradMean - stats.textDensity * 2;
        if (sc > bestScore) {
          bestScore = sc;
          bestOffset = step;
        }
        // Stop once we pass a strong clean outer paper edge
        if (stats.gradMean >= 0.38) break;
      }
    }

    if (bestOffset > 0) {
      // Shift line outward by bestOffset: n*(x + nx*d) + c' = 0 => c' = c - bestOffset
      line.c -= bestOffset;
      anyAdjusted = true;
    }
  }

  if (!anyAdjusted) return quad;

  // Re-intersect adjacent shifted lines
  const nextCorners: Point2D[] = [];
  for (let i = 0; i < 4; i++) {
    const lPrev = lines[(i + 3) % 4];
    const lCurr = lines[i];
    const det = lPrev.a * lCurr.b - lCurr.a * lPrev.b;
    if (Math.abs(det) < 1e-4) return quad;
    const x = (lPrev.b * lCurr.c - lCurr.b * lPrev.c) / det;
    const y = (lCurr.a * lPrev.c - lPrev.a * lCurr.c) / det;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return quad;
    nextCorners.push({ x: x / W, y: y / H });
  }

  const candidate = clampQuad(orderQuadPoints(nextCorners));
  const angles = cornerAnglesDeg(candidate, W, H);
  if (angles.some((a) => a < 48 || a > 132)) return quad;
  return candidate;
}

/**
 * Smart Weighted Quadrilateral Scoring Function (Vision v4):
 *  - OpenCV `isContourConvex`
 *  - Valid area sweet spot (15%–94%)
 *  - Right-angle quality (65°–115°)
 *  - Sobel border gradient strength along all 4 sides
 *  - Text-Safe Boundary Guard multiplier (penalizes edges slicing across text/QR)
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
  textEnergyOrWeight?: CvMat | number | null,
  maybeWeight?: number
): { score: number; edgeGradientStrength: number } | null {
  const textEnergy =
    typeof textEnergyOrWeight === 'number' ? null : (textEnergyOrWeight ?? null);
  const weight =
    typeof textEnergyOrWeight === 'number' ? textEnergyOrWeight : (maybeWeight ?? 1.0);

  const areaFrac = quadArea(quad);
  if (areaFrac < Math.max(0.03, minAreaFraction * 0.85) || areaFrac > 0.985) {
    return null;
  }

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

  const angles = cornerAnglesDeg(quad, W, H);
  if (angles.some((a) => a < 50 || a > 130)) return null;

  const devs = angles.map((a) => Math.abs(a - 90));
  const meanDev = devs.reduce((a, b) => a + b, 0) / 4;
  const maxDev = Math.max(...devs);
  const inIdealAngleBand = maxDev <= 25;
  const angleScore =
    Math.max(0, Math.min(1, 1 - meanDev / 32)) * (inIdealAngleBand ? 1.0 : 0.78);

  let areaScore: number;
  if (areaFrac >= 0.15 && areaFrac <= 0.94) {
    areaScore = 0.78 + 0.22 * Math.min(1, (areaFrac - 0.15) / 0.55);
  } else if (areaFrac < 0.15) {
    areaScore = 0.55 * Math.pow(areaFrac / 0.15, 1.4);
  } else {
    areaScore = Math.max(0.15, 0.78 * (1 - (areaFrac - 0.94) / 0.05));
  }

  const edgeGradientStrength = gradMag
    ? computeBorderGradientStrength(quad, gradMag, gradScale)
    : 0.5;

  const quadPxArea = Math.max(1, areaFrac * W * H);
  const fillRatio = Math.min(1, contourAreaPx / quadPxArea);
  const fillScore = Math.max(0, Math.min(1, fillRatio));

  const border = 0.012;
  const cornersOnBorder = quad.filter(
    (p) => p.x <= border || p.x >= 1 - border || p.y <= border || p.y >= 1 - border
  ).length;
  const borderPenalty =
    cornersOnBorder >= 4 ? 0.45 : cornersOnBorder === 3 ? 0.65 : cornersOnBorder === 2 ? 0.88 : 1.0;

  const textSafeMult = computeTextSafeMultiplier(quad, textEnergy);

  const rawScore =
    (0.24 * areaScore +
      0.29 * angleScore +
      0.33 * edgeGradientStrength +
      0.14 * fillScore) *
    borderPenalty *
    textSafeMult *
    weight;

  return { score: rawScore, edgeGradientStrength };
}

function computeDirectionalGradients(
  cv: CvModule,
  gray: CvMat,
  scope: MatScope
): { absGx: CvMat; absGy: CvMat; mag: CvMat } {
  const gx = scope.track(new cv.Mat());
  const gy = scope.track(new cv.Mat());
  cv.Sobel(gray, gx, cv.CV_32F, 1, 0, 3);
  cv.Sobel(gray, gy, cv.CV_32F, 0, 1, 3);

  const n = gray.rows * gray.cols;
  const absGx = scope.track(new cv.Mat(gray.rows, gray.cols, cv.CV_32FC1));
  const absGy = scope.track(new cv.Mat(gray.rows, gray.cols, cv.CV_32FC1));
  const gxd = gx.data32F;
  const gyd = gy.data32F;
  const axd = absGx.data32F;
  const ayd = absGy.data32F;
  for (let i = 0; i < n; i++) {
    axd[i] = Math.abs(gxd[i]);
    ayd[i] = Math.abs(gyd[i]);
  }

  const mag = scope.track(new cv.Mat());
  cv.magnitude(gx, gy, mag);
  return { absGx, absGy, mag };
}

function computeRobustGradScale(data: Float32Array): number {
  const step = Math.max(1, Math.floor(data.length / 2000));
  const samples: number[] = [];
  for (let i = 0; i < data.length; i += step) {
    const v = data[i];
    if (v > 6) samples.push(v);
  }
  if (samples.length < 10) return 65;
  samples.sort((a, b) => a - b);
  const p92 = samples[Math.floor(samples.length * 0.92)] ?? 65;
  return Math.max(32, p92);
}

function computeBorderGradientStrength(
  quad: QuadPoints,
  gradMag: CvMat,
  gradScale: number
): number {
  const W = gradMag.cols;
  const H = gradMag.rows;
  const data = gradMag.data32F;
  const samplesPerSide = 22;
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
        (o) => Math.abs(o.low - p.low) < 5 && Math.abs(o.high - p.high) < 10
      )
    ) {
      out.push(p);
    }
  }
  return out;
}
