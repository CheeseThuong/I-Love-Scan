import {
  applySoftKneeIllumination,
} from '../../core/imageFilters.ts';
import { MatScope, type CvMat, type CvModule } from './cvTypes.ts';

export interface FormPreprocessStats {
  redPixelsRemoved: number;
  formLinePixelsRemoved: number;
  blueInkPixels: number;
  blueInkRatio: number;
}

export interface ColorFormPreprocessResult {
  /** Cleaned BGR CV_8UC3 Mat (tracked in callerScope) */
  bgrMat: CvMat;
  /** Cleaned RGBA CV_8UC4 Mat (tracked in callerScope) */
  rgbaMat: CvMat;
  /** 1-channel binary mask of blue ballpoint pen pixels (tracked in callerScope) */
  blueInkMask: CvMat;
  stats: FormPreprocessStats;
}

/**
 * Shared Form Ink Preprocessor (`src/workers/vision/ocrPreprocess.ts`) used by BOTH
 * Basic Offline (Tesseract) and Pro ONNX (PaddleOCR + VietOCR):
 *
 *  1. Red Stamp Eraser: HSV (`(H <= 16 || H >= 164) && S >= 45 && V >= 50`) combined with
 *     `R - max(G, B) > 22` + 1px halo dilation, replacing red stamps with local paper background
 *     while strictly protecting black printed ink and blue ballpoint pen handwriting.
 *  2. Dotted-Line & Underline Remover: Morphological horizontal line/dot extraction (`h <= 4px`)
 *     subtracting vertical stroke intersections so letters & handwritten descenders stay 100% intact.
 *  3. Blue Ink Booster: Detects blue ballpoint pen pixels (`B - R > 12`, medium/low luminance)
 *     and boosts luminance contrast for crisp recognition of Vietnamese handwriting.
 */
export function preprocessFormForColorOcr(
  cv: CvModule,
  srcRgba: CvMat,
  callerScope: MatScope
): ColorFormPreprocessResult {
  const h = srcRgba.rows;
  const w = srcRgba.cols;
  const n = w * h;

  const localScope = new MatScope();
  try {
    const rgb = localScope.track(new cv.Mat());
    cv.cvtColor(srcRgba, rgb, cv.COLOR_RGBA2RGB);
    const hsv = localScope.track(new cv.Mat());
    cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);

    // Smooth coarse background estimate for realistic local paper color inpainting
    const bgSmall = localScope.track(new cv.Mat());
    const sW = Math.max(32, Math.min(180, Math.round(w * 0.2)));
    const sH = Math.max(32, Math.min(180, Math.round(h * 0.2)));
    cv.resize(rgb, bgSmall, new cv.Size(sW, sH), 0, 0, cv.INTER_AREA);
    const bgDilK = localScope.track(
      cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(9, 9))
    );
    const bgDil = localScope.track(new cv.Mat());
    cv.dilate(bgSmall, bgDil, bgDilK);
    const bgBlur = localScope.track(new cv.Mat());
    cv.GaussianBlur(bgDil, bgBlur, new cv.Size(15, 15), 0);
    const localPaperRgb = localScope.track(new cv.Mat());
    cv.resize(bgBlur, localPaperRgb, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);

    const rgbData = rgb.data;
    const hsvData = hsv.data;
    const paperData = localPaperRgb.data;

    const redCoreMask = localScope.track(new cv.Mat(h, w, cv.CV_8UC1));
    const blueInkMask = callerScope.track(new cv.Mat(h, w, cv.CV_8UC1));
    const redCoreData = redCoreMask.data;
    const blueMaskData = blueInkMask.data;

    let redCoreHits = 0;
    let blueInkPixels = 0;

    // Step 1A: Detect Red Stamp pixels (HSV + RGB dominance) & Blue Ballpoint Ink
    for (let i = 0, p = 0; i < n; i++, p += 3) {
      const r = rgbData[p];
      const g = rgbData[p + 1];
      const b = rgbData[p + 2];
      const H = hsvData[p]; // OpenCV 0..179
      const S = hsvData[p + 1]; // 0..255
      const V = hsvData[p + 2]; // 0..255

      const maxGb = g > b ? g : b;
      const redDom = r - maxGb;
      const isHsvRed = (H <= 16 || H >= 164) && S >= 45 && V >= 50;
      const isRgbRed = redDom > 22 && r > 95 && g < 225 && b < 225;

      // Protect dark black ink & blue pen strokes
      const isDarkBlackInk = r < 82 && g < 82 && b < 98 && redDom < 36;
      const luma = (r * 77 + g * 150 + b * 29) >> 8;
      const isBluePen = b - r > 12 && b >= g - 4 && luma < 222 && b > 52;

      if (isBluePen) {
        blueMaskData[i] = 255;
        blueInkPixels++;
      } else {
        blueMaskData[i] = 0;
      }

      if ((isHsvRed && redDom > 16) || (isRgbRed && !isDarkBlackInk && !isBluePen)) {
        redCoreData[i] = 255;
        redCoreHits++;
      } else {
        redCoreData[i] = 0;
      }
    }

    // Step 1B: Dilate red mask by 1px to remove pink anti-aliased halos while preserving black/blue ink
    let redPixelsRemoved = 0;
    if (redCoreHits > 8) {
      const k3 = localScope.track(
        cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3))
      );
      const redDilated = localScope.track(new cv.Mat());
      cv.dilate(redCoreMask, redDilated, k3);
      const dilData = redDilated.data;

      for (let i = 0, p = 0; i < n; i++, p += 3) {
        if (dilData[i] === 0 || blueMaskData[i] !== 0) continue;
        const r = rgbData[p];
        const g = rgbData[p + 1];
        const b = rgbData[p + 2];
        const redDom = r - (g > b ? g : b);
        const isDarkText = r < 80 && g < 80 && b < 95 && redDom < 30;
        if (isDarkText) continue;

        // Replace with clean local paper background (boosted slightly toward paper white)
        rgbData[p] = Math.max(236, paperData[p]);
        rgbData[p + 1] = Math.max(238, paperData[p + 1]);
        rgbData[p + 2] = Math.max(238, paperData[p + 2]);
        redPixelsRemoved++;
      }
    }

    // Step 2: Dotted-Line & Underline Remover (protects strokes crossing the lines!)
    const gray = localScope.track(new cv.Mat());
    cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);

    const invBin = localScope.track(new cv.Mat());
    cv.adaptiveThreshold(
      gray,
      invBin,
      255,
      cv.ADAPTIVE_THRESH_GAUSSIAN_C,
      cv.THRESH_BINARY_INV,
      Math.max(15, Math.min(31, (Math.round(Math.min(w, h) * 0.025) | 1))),
      12
    );

    // 2a. Continuous horizontal underlines (thin width >= 38px)
    const solidLineLen = Math.max(36, Math.min(95, Math.round(w * 0.045)));
    const hLineKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(solidLineLen, 1))
    );
    const solidLines = localScope.track(new cv.Mat());
    cv.morphologyEx(invBin, solidLines, cv.MORPH_OPEN, hLineKernel);

    // 2b. Dotted form lines (`.......` or `_ _ _`):
    // Isolate tiny thin dots (height <= 4px, not part of tall vertical strokes),
    // bridge small horizontal dot gaps, then open with a wide horizontal rule kernel.
    const vertStrokeLen = Math.max(6, Math.min(11, Math.round(h * 0.008)));
    const vStrokeKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(1, vertStrokeLen))
    );
    const vertStrokes = localScope.track(new cv.Mat());
    cv.morphologyEx(invBin, vertStrokes, cv.MORPH_OPEN, vStrokeKernel);

    // Protect stroke intersections & character cores by dilating vertical strokes
    const protectKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 5))
    );
    const protectedText = localScope.track(new cv.Mat());
    cv.dilate(vertStrokes, protectedText, protectKernel);

    // Candidate dot pixels: dark ink that is NOT part of tall vertical character strokes
    const thinOnly = localScope.track(new cv.Mat(h, w, cv.CV_8UC1));
    const invData = invBin.data;
    const protData = protectedText.data;
    const thinData = thinOnly.data;
    for (let i = 0; i < n; i++) {
      thinData[i] = invData[i] > 0 && protData[i] === 0 ? 255 : 0;
    }

    const dotGapBridge = Math.max(9, Math.min(19, Math.round(w * 0.012)));
    const bridgeKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(dotGapBridge, 1))
    );
    const bridged = localScope.track(new cv.Mat());
    cv.morphologyEx(thinOnly, bridged, cv.MORPH_CLOSE, bridgeKernel);

    const dotLineLen = Math.max(46, Math.min(115, Math.round(w * 0.055)));
    const dotOpenKernel = localScope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(dotLineLen, 1))
    );
    const dotLines = localScope.track(new cv.Mat());
    cv.morphologyEx(bridged, dotLines, cv.MORPH_OPEN, dotOpenKernel);

    // Only remove pixels that belong to actual thin form underlines or dotted rules (height <= 4px)
    // and DO NOT overlap protected character strokes or blue pen handwriting!
    const solidData = solidLines.data;
    const dotData = dotLines.data;
    let formLinePixelsRemoved = 0;

    // Check vertical thickness around candidate line pixels to ensure height <= 4px
    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const idx = rowOff + x;
        if (protData[idx] > 0 || blueMaskData[idx] > 0) continue;
        const isLine = solidData[idx] > 0 || (dotData[idx] > 0 && invData[idx] > 0);
        if (!isLine) continue;

        // Measure local vertical dark run height in invBin (must be thin <= 4px)
        let runH = 1;
        for (let dy = 1; dy <= 4 && y - dy >= 0; dy++) {
          if (invData[(y - dy) * w + x] > 0) runH++;
          else break;
        }
        for (let dy = 1; dy <= 4 && y + dy < h; dy++) {
          if (invData[(y + dy) * w + x] > 0) runH++;
          else break;
        }
        if (runH > 4) continue;

        const p = idx * 3;
        rgbData[p] = Math.max(242, paperData[p]);
        rgbData[p + 1] = Math.max(244, paperData[p + 1]);
        rgbData[p + 2] = Math.max(244, paperData[p + 2]);
        formLinePixelsRemoved++;
      }
    }

    // Step 3: Blue Ink Booster — darken & sharpen faint blue ballpoint pen handwriting
    if (blueInkPixels > 16) {
      for (let i = 0, p = 0; i < n; i++, p += 3) {
        if (blueMaskData[i] === 0) continue;
        // Boost blue ink contrast cleanly while keeping distinguishable blue hue
        rgbData[p] = Math.max(8, Math.round(rgbData[p] * 0.52));
        rgbData[p + 1] = Math.max(18, Math.round(rgbData[p + 1] * 0.62));
        rgbData[p + 2] = Math.max(45, Math.round(rgbData[p + 2] * 0.86));
      }
    }

    // Output BGR (for PaddleOCR / VietOCR ONNX) & RGBA (for canvas/Tesseract)
    const bgrMat = callerScope.track(new cv.Mat(h, w, cv.CV_8UC3));
    const rgbaMat = callerScope.track(new cv.Mat(h, w, cv.CV_8UC4));
    const bgrData = bgrMat.data;
    const rgbaData = rgbaMat.data;

    for (let i = 0, p3 = 0, p4 = 0; i < n; i++, p3 += 3, p4 += 4) {
      const r = rgbData[p3];
      const g = rgbData[p3 + 1];
      const b = rgbData[p3 + 2];
      bgrData[p3] = b;
      bgrData[p3 + 1] = g;
      bgrData[p3 + 2] = r;

      rgbaData[p4] = r;
      rgbaData[p4 + 1] = g;
      rgbaData[p4 + 2] = b;
      rgbaData[p4 + 3] = 255;
    }

    return {
      bgrMat,
      rgbaMat,
      blueInkMask,
      stats: {
        redPixelsRemoved,
        formLinePixelsRemoved,
        blueInkPixels,
        blueInkRatio: Number((blueInkPixels / Math.max(1, n)).toFixed(5)),
      },
    };
  } finally {
    localScope.dispose();
  }
}

/**
 * Computes blue-ink handwriting density inside a cropped line bounding box (`[x0,y0,x1,y1]`)
 * using the `blueInkMask` returned by `preprocessFormForColorOcr`.
 */
export function measureBoxBlueInkRatio(
  blueInkMask: CvMat,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): number {
  const w = blueInkMask.cols;
  const h = blueInkMask.rows;
  const rx0 = Math.max(0, Math.floor(x0));
  const ry0 = Math.max(0, Math.floor(y0));
  const rx1 = Math.min(w - 1, Math.ceil(x1));
  const ry1 = Math.min(h - 1, Math.ceil(y1));
  if (rx1 <= rx0 || ry1 <= ry0) return 0;

  const data = blueInkMask.data;
  let blue = 0;
  let total = 0;
  for (let y = ry0; y <= ry1; y++) {
    const off = y * w;
    for (let x = rx0; x <= rx1; x++) {
      if (data[off + x] > 0) blue++;
      total++;
    }
  }
  return blue / Math.max(1, total);
}

/**
 * Full Form Preprocessor for Basic Offline (Tesseract.js):
 *  Red Stamp Eraser -> Dotted/Underline Removal -> Blue Ink Booster ->
 *  Soft-Knee Illumination Flattening -> Clean Sauvola Binarization (RGBA output).
 */
export function preprocessFormForTesseract(
  cv: CvModule,
  srcRgba: CvMat,
  callerScope: MatScope
): { rgbaMat: CvMat; stats: FormPreprocessStats } {
  const localScope = new MatScope();
  try {
    const cleaned = preprocessFormForColorOcr(cv, srcRgba, localScope);

    const gray = localScope.track(new cv.Mat());
    cv.cvtColor(cleaned.rgbaMat, gray, cv.COLOR_RGBA2GRAY);

    const flat = applySoftKneeIllumination(cv, gray, localScope, {
      blend: 0.9,
      targetPaper: 248,
      kneeStart: 222,
      ceiling: 252,
    });

    // Clean Sauvola local adaptive thresholding (`T = mean * (1 + k * (std / R - 1))`)
    const h = flat.rows;
    const w = flat.cols;
    const win = Math.max(17, Math.min(41, Math.round(Math.min(w, h) * 0.024) | 1));
    const f32 = localScope.track(new cv.Mat());
    flat.convertTo(f32, cv.CV_32F);
    const sq = localScope.track(new cv.Mat());
    cv.multiply(f32, f32, sq);
    const mean = localScope.track(new cv.Mat());
    const meanSq = localScope.track(new cv.Mat());
    const ksize = new cv.Size(win, win);
    cv.boxFilter(f32, mean, cv.CV_32F, ksize, new cv.Point(-1, -1), true, cv.BORDER_REPLICATE);
    cv.boxFilter(sq, meanSq, cv.CV_32F, ksize, new cv.Point(-1, -1), true, cv.BORDER_REPLICATE);

    const bw = localScope.track(new cv.Mat(h, w, cv.CV_8UC1));
    const gData = flat.data;
    const mData = mean.data32F;
    const msData = meanSq.data32F;
    const oData = bw.data;
    const k = 0.2;
    const invR = 1 / 128;

    for (let i = 0; i < gData.length; i++) {
      const m = mData[i];
      const std = Math.sqrt(Math.max(0, msData[i] - m * m));
      if (m > 218 && std < 9) {
        oData[i] = 255;
      } else {
        const thresh = m * (1 + k * (std * invR - 1));
        oData[i] = gData[i] >= thresh ? 255 : 0;
      }
    }

    const outRgba = callerScope.track(new cv.Mat());
    cv.cvtColor(bw, outRgba, cv.COLOR_GRAY2RGBA);
    return { rgbaMat: outRgba, stats: cleaned.stats };
  } finally {
    localScope.dispose();
  }
}

