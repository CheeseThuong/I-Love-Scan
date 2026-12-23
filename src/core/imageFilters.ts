import type { FilterMode, SceneType } from '../types/scanner';
import {
  MatScope,
  resizeToLongEdge,
  type CvMat,
  type CvModule,
} from '../workers/vision/cvTypes.ts';

export interface SceneClassification {
  sceneType: SceneType;
  /** Fraction of pixels matching uniform paper background chroma (S < 78 & near paper tint) */
  lowSatRatio: number;
  /** 80th percentile of CIE Lab L channel [0..255] */
  lP80: number;
  /** Fraction of specular glare pixels (L > 235 && S < 20) */
  glarePixelFraction: number;
  /** Dominant paper tint CIE Lab a, b offsets from neutral 128 */
  meanAOffset: number;
  meanBOffset: number;
}

export interface ImageFilterOptions {
  filter: FilterMode;
  brightness: number; // -50..50
  contrast: number; // -50..50
  /** Anti-glare strength 0..100 (default 50) */
  antiGlare: number;
}

export interface ImageFilterResult {
  /** Output RGBA cv.Mat tracked inside callerScope */
  mat: CvMat;
  illuminationFlattened: boolean;
  sceneType: SceneType;
  antiGlareApplied: boolean;
  glarePixelFraction: number;
}

function percentileFromHist(hist: Uint32Array, total: number, q: number): number {
  const target = Math.max(0, Math.min(total - 1, Math.floor(total * q)));
  let acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc > target) return v;
  }
  return 255;
}

/**
 * Reinhard-style Soft Highlight Roll-off:
 * Smoothly compresses bright values asymptotically toward `ceiling` so highlights
 * never blow out into hard-clipped 255 plateaus.
 */
export function softHighlightCompress(
  value: number,
  kneeStart = 220,
  ceiling = 252
): number {
  if (value <= 0) return 0;
  if (value <= kneeStart) return value;
  const headroom = Math.max(4, ceiling - kneeStart);
  const excess = value - kneeStart;
  return kneeStart + headroom * (excess / (excess + headroom));
}

/**
 * Precomputed 320-entry Flatbed Document S-Curve LUT (0..319 normalized luminance
 * where 250 = estimated clean white paper surface):
 *  - Pushes normalized paper tones (236..319) cleanly into crisp flatbed white 248..252
 *    (zero hard 255 clipping!).
 *  - Deepens dark ink strokes (0..130) smoothly toward rich laser-black without binary jaggedness.
 *  - Keeps midtones & faint gray stamps legible.
 */
const FLATBED_SCURVE_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(320);
  for (let i = 0; i < 320; i++) {
    let out: number;
    if (i >= 238) {
      // Paper background plateau -> crisp uniform flatbed white [248..252]
      const excess = i - 238;
      out = 248 + 4 * (excess / (excess + 14));
    } else if (i <= 42) {
      // Deep ink core -> rich dark black [6..24]
      out = 6 + (i / 42) * 18;
    } else {
      // Smooth Hermite S-curve across [42..238] -> [24..248]
      const t = (i - 42) / (238 - 42); // 0..1
      // Gentle S-curve blending linear + smoothstep (3t^2 - 2t^3)
      const s = t * t * (3 - 2 * t);
      const curved = 0.34 * t + 0.66 * s;
      out = 24 + curved * (248 - 24);
    }
    lut[i] = Math.max(0, Math.min(252, Math.round(out)));
  }
  return lut;
})();

/**
 * Softer LUT for protected vivid colored ink / red stamps / blue signatures (0..319):
 * Preserves midtone luminance body so red stamps & blue ballpoint ink stay saturated
 * and never darken to muddy brown/black or bleach to pale pink.
 */
const VIVID_INK_L_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(320);
  for (let i = 0; i < 320; i++) {
    const soft = softHighlightCompress(i, 214, 248);
    lut[i] = Math.max(0, Math.min(248, Math.round(soft)));
  }
  return lut;
})();

/**
 * Auto Scene Classifier on 256px proxy (CIE Lab + HSV):
 * Distinguishes `document_text` (white/cream paper docs, contracts, receipts)
 * from `color_glossy` (menus, colorful boxes, book covers, photo cards).
 */
export function classifyPageScene(cv: CvModule, rgbMat: CvMat): SceneClassification {
  const scope = new MatScope();
  try {
    const small = resizeToLongEdge(cv, rgbMat, 256, scope);
    const lab = scope.track(new cv.Mat());
    const hsv = scope.track(new cv.Mat());
    cv.cvtColor(small, lab, cv.COLOR_RGB2Lab);
    cv.cvtColor(small, hsv, cv.COLOR_RGB2HSV);

    const labData = lab.data;
    const hsvData = hsv.data;
    const n = small.rows * small.cols;

    const lHist = new Uint32Array(256);
    const aHist = new Uint32Array(256);
    const bHist = new Uint32Array(256);
    let brightCount = 0;
    let glareCount = 0;

    for (let i = 0, p = 0; i < n; i++, p += 3) {
      const L = labData[p];
      const A = labData[p + 1];
      const B = labData[p + 2];
      const S = hsvData[p + 1];

      lHist[L]++;
      if (L >= 115 && S < 90) {
        aHist[A]++;
        bHist[B]++;
        brightCount++;
      }
      if (L > 235 && S < 20) glareCount++;
    }

    const lP80 = percentileFromHist(lHist, n, 0.8);
    const medPaperA =
      brightCount > 20 ? percentileFromHist(aHist, brightCount, 0.5) : 128;
    const medPaperB =
      brightCount > 20 ? percentileFromHist(bHist, brightCount, 0.5) : 128;

    // Second pass: count pixels belonging to paper + neutral ink (even under warm tungsten yellow cast!)
    // vs vivid multi-color regions (menus, colorful packaging, photos).
    let paperOrBlackInkCount = 0;
    let vividColorCount = 0;
    for (let i = 0, p = 0; i < n; i++, p += 3) {
      const A = labData[p + 1];
      const B = labData[p + 2];
      const S = hsvData[p + 1];
      const dPaper = Math.abs(A - medPaperA) + Math.abs(B - medPaperB);
      if (S < 78 && dPaper <= 22) {
        paperOrBlackInkCount++;
      }
      if (S >= 82) {
        vividColorCount++;
      }
    }

    const lowSatRatio = paperOrBlackInkCount / Math.max(1, n);
    const vividRatio = vividColorCount / Math.max(1, n);
    const glarePixelFraction = glareCount / Math.max(1, n);
    const sceneType: SceneType =
      lowSatRatio > 0.68 && vividRatio < 0.25 && lP80 >= 138
        ? 'document_text'
        : 'color_glossy';

    return {
      sceneType,
      lowSatRatio: Number(lowSatRatio.toFixed(3)),
      lP80,
      glarePixelFraction: Number(glarePixelFraction.toFixed(4)),
      meanAOffset: medPaperA - 128,
      meanBOffset: medPaperB - 128,
    };
  } finally {
    scope.dispose();
  }
}

/**
 * Multi-Scale Wide-Shadow Background Illumination Estimator BG(x, y):
 * Runs on a 256px downscaled CIE Lab L channel combining TWO morphological closing
 * scales (~7–9% of image edge) with wide Gaussian + edge-preserving smoothing so both
 * narrow text/table lines AND wide hand/phone cast shadows covering half a page are
 * cleanly modeled without creating halos or clipping highlights.
 */
export function estimateSmoothIlluminationMap(
  cv: CvModule,
  lChannel: CvMat,
  callerScope: MatScope
): CvMat {
  const h = lChannel.rows;
  const w = lChannel.cols;

  const localScope = new MatScope();
  try {
    const small = resizeToLongEdge(cv, lChannel, 256, localScope);
    const sW = small.cols;
    const sH = small.rows;
    const longS = Math.max(sW, sH);
    const minS = Math.min(sW, sH);

    // Scale 1 (~4% dilate + ~7% MORPH_CLOSE): completely erases dark text lines, prices & table borders
    // while accurately hugging the true luminance of wide shadowed paper regions.
    const dilK = Math.max(5, Math.min(11, Math.round(longS * 0.035) | 1));
    const dilKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(dilK, dilK))
    );
    const dilated = localScope.track(new cv.Mat());
    cv.dilate(small, dilated, dilKernel);

    const closeSmallK = Math.max(11, Math.min(21, Math.round(longS * 0.072) | 1));
    const closeSmallKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(closeSmallK, closeSmallK))
    );
    const closedFine = localScope.track(new cv.Mat());
    cv.morphologyEx(
      dilated,
      closedFine,
      cv.MORPH_CLOSE,
      closeSmallKernel,
      new cv.Point(-1, -1),
      1
    );

    // Scale 2 (Wide multi-scale smoothing): combine fine & wide Gaussian envelopes without
    // over-dilating the bright side into a dark cast shadow (guided min-clamp on shadow drops)
    const blurFineK = Math.max(15, Math.min(31, Math.round(minS * 0.13) | 1));
    const blurredFine = localScope.track(new cv.Mat());
    cv.GaussianBlur(closedFine, blurredFine, new cv.Size(blurFineK, blurFineK), 0);

    const blurWideK = Math.max(25, Math.min(51, Math.round(minS * 0.21) | 1));
    const blurredWide = localScope.track(new cv.Mat());
    cv.GaussianBlur(closedFine, blurredWide, new cv.Size(blurWideK, blurWideK), 0);

    const blendedBg = localScope.track(new cv.Mat(sH, sW, cv.CV_8UC1));
    const fData = blurredFine.data;
    const wData = blurredWide.data;
    const bData = blendedBg.data;
    for (let i = 0; i < bData.length; i++) {
      // Prevent bright regions from bleeding across a sharp shadow boundary and inflating shadow bgL
      const avg = (fData[i] * 6 + wData[i] * 4) / 10;
      bData[i] = fData[i] < wData[i] - 8 ? Math.round((fData[i] * 8 + wData[i] * 2) / 10) : Math.round(avg);
    }

    const bgFull = callerScope.track(new cv.Mat());
    cv.resize(blendedBg, bgFull, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
    return bgFull;
  } finally {
    localScope.dispose();
  }
}

/** Measures shadow dynamic range (p95 - p15) on background illumination map to detect wide shadows. */
function measureShadowDynamicRange(bgMap: CvMat): number {
  const data = bgMap.data;
  const hist = new Uint32Array(256);
  const step = Math.max(1, Math.floor(data.length / 8192));
  let total = 0;
  for (let i = 0; i < data.length; i += step) {
    hist[data[i]]++;
    total++;
  }
  const p15 = percentileFromHist(hist, total, 0.15);
  const p95 = percentileFromHist(hist, total, 0.95);
  return Math.max(0, p95 - p15);
}

/**
 * Builds a smooth feathered specular glare weight map (0..255) on a 256px proxy
 * (Lab L > 228 && HSV S < 26), bilinearly upscaled to full resolution.
 */
function buildSmoothGlareMask(
  cv: CvModule,
  rgbMat: CvMat,
  callerScope: MatScope
): CvMat {
  const h = rgbMat.rows;
  const w = rgbMat.cols;
  const localScope = new MatScope();
  try {
    const small = resizeToLongEdge(cv, rgbMat, 256, localScope);
    const lab = localScope.track(new cv.Mat());
    const hsv = localScope.track(new cv.Mat());
    cv.cvtColor(small, lab, cv.COLOR_RGB2Lab);
    cv.cvtColor(small, hsv, cv.COLOR_RGB2HSV);

    const sW = small.cols;
    const sH = small.rows;
    const rawMask = localScope.track(new cv.Mat(sH, sW, cv.CV_8UC1));
    const ld = lab.data;
    const hd = hsv.data;
    const md = rawMask.data;

    for (let i = 0, p = 0; i < sW * sH; i++, p += 3) {
      const L = ld[p];
      const S = hd[p + 1];
      if (L > 228 && S < 26) {
        const lFactor = Math.min(1, (L - 228) / 22);
        const sFactor = Math.min(1, (26 - S) / 18);
        md[i] = Math.round(255 * lFactor * sFactor);
      } else {
        md[i] = 0;
      }
    }

    const blurred = localScope.track(new cv.Mat());
    cv.GaussianBlur(rawMask, blurred, new cv.Size(15, 15), 0);

    const fullMask = callerScope.track(new cv.Mat());
    cv.resize(blurred, fullMask, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
    return fullMask;
  } finally {
    localScope.dispose();
  }
}

/**
 * Single-channel Soft-Knee Illumination helper (exported for standalone illumination tests
 * and grayscale/B&W preprocessing).
 */
export function applySoftKneeIllumination(
  cv: CvModule,
  lChan: CvMat,
  callerScope: MatScope,
  options: {
    blend: number;
    targetPaper: number;
    kneeStart?: number;
    ceiling?: number;
    glareMask?: CvMat | null;
    antiGlareStrength?: number;
  }
): CvMat {
  const h = lChan.rows;
  const w = lChan.cols;
  const n = h * w;
  const blend256 = Math.round(Math.max(0, Math.min(1, options.blend)) * 256);
  const invBlend256 = 256 - blend256;
  const targetPaper = options.targetPaper;
  const kneeStart = options.kneeStart ?? 218;
  const ceiling = options.ceiling ?? 250;
  const glareStrength = Math.max(0, Math.min(1, options.antiGlareStrength ?? 0));

  // Precompute 320-entry knee LUT for zero float divisions inside pixel loop
  const kneeLut = new Uint8Array(320);
  for (let v = 0; v < 320; v++) {
    const c = softHighlightCompress(v, kneeStart, ceiling);
    kneeLut[v] = Math.max(0, Math.min(ceiling, Math.round(c)));
  }

  const localScope = new MatScope();
  try {
    const bg = estimateSmoothIlluminationMap(cv, lChan, localScope);

    let localSmoothData: Uint8Array | null = null;
    if (options.glareMask && glareStrength > 0.02) {
      const localBlur = localScope.track(new cv.Mat());
      cv.GaussianBlur(lChan, localBlur, new cv.Size(0, 0), 3.0);
      localSmoothData = localBlur.data;
    }

    const out = callerScope.track(new cv.Mat(h, w, cv.CV_8UC1));
    const lData = lChan.data;
    const bgData = bg.data;
    const gData = options.glareMask ? options.glareMask.data : null;
    const oData = out.data;
    const glareScale = Math.round(glareStrength * 256);

    for (let i = 0; i < n; i++) {
      const L = lData[i];
      const B = bgData[i] < 28 ? 28 : bgData[i];
      const divided = ((L * targetPaper) / B) | 0;
      const mixed = (blend256 * divided + invBlend256 * L) >> 8;
      let val = kneeLut[mixed > 319 ? 319 : mixed < 0 ? 0 : mixed];

      if (gData && localSmoothData && glareScale > 4) {
        const gRaw = gData[i];
        if (gRaw > 2) {
          const gw = (gRaw * glareScale) >> 8; // 0..255
          const highPass = L - localSmoothData[i];
          const inkDelta = highPass < 0 ? ((highPass * 190 * gw) >> 16) : ((highPass * 38 * gw) >> 16);
          val = val - ((16 * gw) >> 8) + inkDelta;
          if (val < 0) val = 0;
          else if (val > ceiling) val = ceiling;
        }
      }

      oData[i] = val;
    }

    return out;
  } finally {
    localScope.dispose();
  }
}

/**
 * Adaptive Edge-Aware Sharpening on CIE Lab L channel:
 *Sharpens ONLY genuine text/stamp stroke edges (`|L - blurL| >= 5` and `L < 242`),
 * applying ZERO sharpening on smooth white paper so background stays grain-free!
 */
function applyEdgeAwareSharpenOnLab(
  cv: CvModule,
  labMat: CvMat,
  amount256: number, // fixed-point (e.g. 92 ≈ 0.36)
  ceiling: number
): void {
  const localScope = new MatScope();
  try {
    const channels = localScope.track(new cv.MatVector());
    cv.split(labMat, channels);
    const lChan = localScope.track(channels.get(0));
    const aChan = localScope.track(channels.get(1));
    const bChan = localScope.track(channels.get(2));

    const blurred = localScope.track(new cv.Mat());
    cv.GaussianBlur(lChan, blurred, new cv.Size(0, 0), 1.05);

    const ld = lChan.data;
    const bd = blurred.data;
    const n = ld.length;

    for (let i = 0; i < n; i++) {
      const v = ld[i];
      // Do not sharpen bright white paper plateau -> zero paper grain!
      if (v >= 242) continue;
      const diff = v - bd[i];
      if (diff > -5 && diff < 5) continue;
      let sharp = v + ((diff * amount256) >> 8);
      if (sharp < 0) sharp = 0;
      else if (sharp > ceiling) sharp = ceiling;
      ld[i] = sharp;
    }

    const merged = localScope.track(new cv.MatVector());
    merged.push_back(lChan);
    merged.push_back(aChan);
    merged.push_back(bChan);
    cv.merge(merged, labMat);
  } finally {
    localScope.dispose();
  }
}

/**
 * Sauvola Local Adaptive Thresholding (`T = mean * (1 + k * (std / R - 1))`)
 * for razor-sharp monochrome B&W laser scans.
 */
function applySauvolaThreshold(
  cv: CvModule,
  grayChan: CvMat,
  callerScope: MatScope,
  k = 0.22,
  R = 128
): CvMat {
  const h = grayChan.rows;
  const w = grayChan.cols;
  const win = Math.max(17, Math.min(45, Math.round(Math.min(w, h) * 0.024) | 1));

  const localScope = new MatScope();
  try {
    const f32 = localScope.track(new cv.Mat());
    grayChan.convertTo(f32, cv.CV_32F);

    const sq = localScope.track(new cv.Mat());
    cv.multiply(f32, f32, sq);

    const mean = localScope.track(new cv.Mat());
    const meanSq = localScope.track(new cv.Mat());
    const ksize = new cv.Size(win, win);
    cv.boxFilter(f32, mean, cv.CV_32F, ksize, new cv.Point(-1, -1), true, cv.BORDER_REPLICATE);
    cv.boxFilter(sq, meanSq, cv.CV_32F, ksize, new cv.Point(-1, -1), true, cv.BORDER_REPLICATE);

    const out = callerScope.track(new cv.Mat(h, w, cv.CV_8UC1));
    const gData = grayChan.data;
    const mData = mean.data32F;
    const msData = meanSq.data32F;
    const oData = out.data;
    const invR = 1 / R;

    for (let i = 0; i < gData.length; i++) {
      const m = mData[i];
      const variance = Math.max(0, msData[i] - m * m);
      const std = Math.sqrt(variance);
      if (m > 215 && std < 9) {
        oData[i] = 255;
      } else {
        const thresh = m * (1 + k * (std * invR - 1));
        oData[i] = gData[i] >= thresh ? 255 : 0;
      }
    }
    return out;
  } finally {
    localScope.dispose();
  }
}

/**
 * Flatbed Vision Engine v4 — True Flatbed White Paper + Vivid Stamp/Ink Protection Pipeline:
 *
 *  - Local Paper Background Normalization (`targetWhite = 250` on 256px dilated/blurred proxy).
 *  - Ink & Chroma Protection Mask in CIE Lab:
 *      * High-chroma regions (red official stamps, blue signatures, color logos) keep 100%
 *        vivid natural hue (+6% subtle richness) and midtone density without bleaching.
 *      * Low-chroma paper & black ink have yellow/warm indoor cast neutralized cleanly to
 *        `a=128, b=128`, pushing paper background to uniform crisp white `248–252` and
 *        deepening black text smoothly via `FLATBED_SCURVE_LUT` (zero jaggedness, zero 255 blowout).
 *  - Vectorized integer/LUT execution (< 80ms on 2400–2800px images) + Edge-Aware Sharpening.
 */
export function applyImageFilterV3(
  cv: CvModule,
  srcRgba: CvMat,
  options: ImageFilterOptions,
  callerScope: MatScope
): ImageFilterResult {
  const localScope = new MatScope();
  try {
    const rgb = localScope.track(new cv.Mat());
    cv.cvtColor(srcRgba, rgb, cv.COLOR_RGBA2RGB);

    const scene = classifyPageScene(cv, rgb);
    const antiGlareNorm = Math.max(0, Math.min(1, (options.antiGlare ?? 50) / 100));
    const shouldRunGlare =
      antiGlareNorm > 0.02 &&
      (scene.glarePixelFraction >= 0.004 || options.antiGlare > 55);

    let illuminationFlattened = false;
    let antiGlareApplied = false;
    let processedRgb: CvMat;

    if (options.filter === 'auto-pro' || options.filter === 'magic-color') {
      const isMagicV2 = options.filter === 'magic-color';
      const treatAsFlatbedDoc = isMagicV2 || scene.sceneType === 'document_text';

      const lab = localScope.track(new cv.Mat());
      cv.cvtColor(rgb, lab, cv.COLOR_RGB2Lab);

      // Extract L channel for 256px background illumination estimation
      const splitCh = localScope.track(new cv.MatVector());
      cv.split(lab, splitCh);
      const lOrig = localScope.track(splitCh.get(0));

      const bgL = estimateSmoothIlluminationMap(cv, lOrig, localScope);
      const glareMask = shouldRunGlare
        ? buildSmoothGlareMask(cv, rgb, localScope)
        : null;
      if (glareMask) antiGlareApplied = true;
      illuminationFlattened = true;

      const labData = lab.data;
      const bgData = bgL.data;
      const gData = glareMask ? glareMask.data : null;
      const glareScale = Math.round(antiGlareNorm * 256);
      const n = lab.rows * lab.cols;

      if (treatAsFlatbedDoc) {
        // Dominant warm/yellow paper tint offset (up to ±26 Lab units for strong indoor tungsten light)
        const paperTintA = Math.round(Math.max(-18, Math.min(18, scene.meanAOffset)));
        const paperTintB = Math.round(Math.max(-26, Math.min(26, scene.meanBOffset)));

        // Optional local blur only when glare hotspot recovery is active
        let smoothLData: Uint8Array | null = null;
        if (gData && glareScale > 4) {
          const lBlur = localScope.track(new cv.Mat());
          cv.GaussianBlur(lOrig, lBlur, new cv.Size(0, 0), 2.8);
          smoothLData = lBlur.data;
        }

        // Single-pass vectorized integer + LUT Flatbed Scanner transform over labData in-place!
        for (let i = 0, p = 0; i < n; i++, p += 3) {
          const L = labData[p];
          const A = labData[p + 1];
          const B = labData[p + 2];
          const bg = bgData[i] < 32 ? 32 : bgData[i];

          // Measure chroma relative to neutral 128 AND relative to paper tint
          const daRaw = A - 128;
          const dbRaw = B - 128;
          const daRel = daRaw - paperTintA;
          const dbRel = dbRaw - paperTintB;
          const absA = daRel < 0 ? -daRel : daRel;
          const absB = dbRel < 0 ? -dbRel : dbRel;
          const chroma = absA > absB ? absA + (absB >> 1) : absB + (absA >> 1);

          // Ink & Chroma Protection Weight wInk (0..256):
          // chroma <= 13 -> 0 (paper / black ink); chroma >= 29 -> 256 (red stamp / blue ink / color)
          const wInk =
            chroma <= 13 ? 0 : chroma >= 29 ? 256 : ((chroma - 13) << 4);
          const wPaper = 256 - wInk;

          // Normalized paper luminance (targetWhite = 250)
          const lNorm = ((L * 250) / bg) | 0;
          const clampedNorm = lNorm > 319 ? 319 : lNorm < 0 ? 0 : lNorm;

          // Paper + Black Ink path: Flatbed S-Curve pushes paper to 248–252 & black text deep
          let lPaper = FLATBED_SCURVE_LUT[clampedNorm];

          // Glare hotspot detail recovery
          if (gData && smoothLData && glareScale > 4) {
            const gRaw = gData[i];
            if (gRaw > 2) {
              const gw = (gRaw * glareScale) >> 8;
              const hp = L - smoothLData[i];
              const delta = hp < 0 ? ((hp * 190 * gw) >> 16) : ((hp * 32 * gw) >> 16);
              lPaper = lPaper - ((14 * gw) >> 8) + delta;
              if (lPaper < 0) lPaper = 0;
              else if (lPaper > 252) lPaper = 252;
            }
          }

          if (wInk === 0) {
            // Fast path (>90% of document pixels): de-yellow paper completely to pure white!
            labData[p] = lPaper;
            // Neutralize warm/yellow cast strongly on paper, keep neutral gray on black text
            labData[p + 1] = 128 + ((daRel * 36) >> 8);
            labData[p + 2] = 128 + ((dbRel * 36) >> 8);
          } else {
            // Vivid Stamp / Blue Signature / Color Logo path: protect hue & midtone body!
            const lInkNorm = ((L * 242) / bg) | 0;
            const lInk =
              VIVID_INK_L_LUT[lInkNorm > 319 ? 319 : lInkNorm < 0 ? 0 : lInkNorm];

            // Subtle +7% vibrancy boost on true colored stamps/signatures (relative to neutral 128)
            let aInk = 128 + ((daRaw * 274) >> 8);
            let bInk = 128 + ((dbRaw * 274) >> 8);
            if (aInk < 4) aInk = 4;
            else if (aInk > 251) aInk = 251;
            if (bInk < 4) bInk = 4;
            else if (bInk > 251) bInk = 251;

            const aPaper = 128 + ((daRel * 36) >> 8);
            const bPaper = 128 + ((dbRel * 36) >> 8);

            labData[p] = (lPaper * wPaper + lInk * wInk) >> 8;
            labData[p + 1] = (aPaper * wPaper + aInk * wInk) >> 8;
            labData[p + 2] = (bPaper * wPaper + bInk * wInk) >> 8;
          }
        }

        // Adaptive Edge-Aware Sharpening (sharpens text/stamp strokes ONLY, zero paper grain)
        applyEdgeAwareSharpenOnLab(cv, lab, isMagicV2 ? 102 : 88, 252);
      } else {
        // `color_glossy` scene (colorful menus, product boxes, photo IDs):
        // Adaptive wide-shadow removal: lifts asymmetric hand/phone cast shadows cleanly
        // (up to 76% division blend when strong side-shadow detected) while protecting
        // vivid menu colors in CIE Lab a/b channels and preventing center highlight blowout!
        const shadowRange = measureShadowDynamicRange(bgL);
        const adaptiveBlend =
          shadowRange >= 26
            ? Math.min(0.78, 0.44 + ((shadowRange - 26) / 60) * 0.34)
            : 0.42;

        const lFlat = applySoftKneeIllumination(cv, lOrig, localScope, {
          blend: adaptiveBlend,
          targetPaper: 242,
          kneeStart: 212,
          ceiling: 248,
          glareMask,
          antiGlareStrength: shouldRunGlare ? antiGlareNorm : 0,
        });

        const clahe = localScope.track(
          cv.createCLAHE
            ? cv.createCLAHE(1.3, new cv.Size(8, 8))
            : new cv.CLAHE(1.3, new cv.Size(8, 8))
        );
        const lClahe = localScope.track(new cv.Mat());
        clahe.apply(lFlat, lClahe);

        const lBlended = localScope.track(new cv.Mat());
        cv.addWeighted(lFlat, 0.66, lClahe, 0.34, 0, lBlended);

        const aChan = localScope.track(splitCh.get(1));
        const bChan = localScope.track(splitCh.get(2));
        const shiftA = Math.max(-9, Math.min(9, -scene.meanAOffset * 0.42));
        const shiftB = Math.max(-9, Math.min(9, -scene.meanBOffset * 0.42));

        let aOut = aChan;
        let bOut = bChan;
        if (Math.abs(shiftA) >= 0.8 || Math.abs(shiftB) >= 0.8) {
          aOut = localScope.track(new cv.Mat());
          bOut = localScope.track(new cv.Mat());
          aChan.convertTo(aOut, -1, 1.0, shiftA);
          bChan.convertTo(bOut, -1, 1.0, shiftB);
        }

        const merged = localScope.track(new cv.MatVector());
        merged.push_back(lBlended);
        merged.push_back(aOut);
        merged.push_back(bOut);
        cv.merge(merged, lab);

        applyEdgeAwareSharpenOnLab(cv, lab, 62, 250);
      }

      processedRgb = localScope.track(new cv.Mat());
      cv.cvtColor(lab, processedRgb, cv.COLOR_Lab2RGB);
    } else if (options.filter === 'document-bw') {
      const gray = localScope.track(new cv.Mat());
      cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);

      const lFlat = applySoftKneeIllumination(cv, gray, localScope, {
        blend: 0.92,
        targetPaper: 249,
        kneeStart: 224,
        ceiling: 252,
      });
      illuminationFlattened = true;

      const denoised = localScope.track(new cv.Mat());
      cv.GaussianBlur(lFlat, denoised, new cv.Size(3, 3), 0);

      const bw = applySauvolaThreshold(cv, denoised, localScope, 0.22, 128);
      const bwRgba = localScope.track(new cv.Mat());
      cv.cvtColor(bw, bwRgba, cv.COLOR_GRAY2RGBA);
      processedRgb = localScope.track(new cv.Mat());
      cv.cvtColor(bwRgba, processedRgb, cv.COLOR_RGBA2RGB);
    } else if (options.filter === 'grayscale') {
      const gray = localScope.track(new cv.Mat());
      cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);

      const bg = estimateSmoothIlluminationMap(cv, gray, localScope);
      illuminationFlattened = true;
      const gData = gray.data;
      const bData = bg.data;
      for (let i = 0; i < gData.length; i++) {
        const bgVal = bData[i] < 32 ? 32 : bData[i];
        const lNorm = ((gData[i] * 250) / bgVal) | 0;
        gData[i] = FLATBED_SCURVE_LUT[lNorm > 319 ? 319 : lNorm < 0 ? 0 : lNorm];
      }

      const grayRgba = localScope.track(new cv.Mat());
      cv.cvtColor(gray, grayRgba, cv.COLOR_GRAY2RGBA);
      processedRgb = localScope.track(new cv.Mat());
      cv.cvtColor(grayRgba, processedRgb, cv.COLOR_RGBA2RGB);
    } else if (options.filter === 'sharpen') {
      const lab = localScope.track(new cv.Mat());
      cv.cvtColor(rgb, lab, cv.COLOR_RGB2Lab);
      applyEdgeAwareSharpenOnLab(cv, lab, 115, 251);
      processedRgb = localScope.track(new cv.Mat());
      cv.cvtColor(lab, processedRgb, cv.COLOR_Lab2RGB);
    } else {
      // 'original' — preserves original color after rectification
      processedRgb = rgb;
    }

    // Fast LUT-based Manual Brightness / Contrast adjustment on Lab L channel
    let finalRgb = processedRgb;
    if (options.brightness !== 0 || options.contrast !== 0) {
      const lab = localScope.track(new cv.Mat());
      cv.cvtColor(processedRgb, lab, cv.COLOR_RGB2Lab);

      const alpha = Math.max(0.35, 1 + options.contrast / 100);
      const beta = options.brightness * 1.45;
      const lut = new Uint8Array(256);
      for (let v = 0; v < 256; v++) {
        const adj = (v - 128) * alpha + 128 + beta;
        const soft = softHighlightCompress(adj, 226, 252);
        lut[v] = soft <= 0 ? 0 : soft >= 252 ? 252 : Math.round(soft);
      }

      const ld = lab.data;
      const total = lab.rows * lab.cols * 3;
      for (let p = 0; p < total; p += 3) {
        ld[p] = lut[ld[p]];
      }

      finalRgb = localScope.track(new cv.Mat());
      cv.cvtColor(lab, finalRgb, cv.COLOR_Lab2RGB);
    }

    const outRgba = callerScope.track(new cv.Mat());
    cv.cvtColor(finalRgb, outRgba, cv.COLOR_RGB2RGBA);

    return {
      mat: outRgba,
      illuminationFlattened,
      sceneType: scene.sceneType,
      antiGlareApplied,
      glarePixelFraction: scene.glarePixelFraction,
    };
  } finally {
    localScope.dispose();
  }
}
