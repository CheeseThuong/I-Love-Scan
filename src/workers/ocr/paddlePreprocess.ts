import type { BoundingBox, OcrLine, OcrWord } from '../../types/scanner';
import type { CvMat, CvModule, CvRotatedRect, MatScope } from '../vision/cvTypes';

export const DET_MEAN = [0.485, 0.456, 0.406] as const;
export const DET_STD = [0.229, 0.224, 0.225] as const;
export const REC_MEAN = [0.5, 0.5, 0.5] as const;
export const REC_STD = [0.5, 0.5, 0.5] as const;
export const REC_HEIGHT = 48;

/** Ordered [TL, TR, BR, BL] quadrilateral in pixel coordinates */
export type TextQuadPx = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

export interface DetectedTextBox {
  quad: TextQuadPx;
  score: number;
  rowIndex: number;
}

export interface DecodedLineResult {
  text: string;
  confidence: number;
}

/**
 * Red-Stamp Removal & Ink Preservation preprocessor for Vietnamese OCR (`preprocessForOcr`).
 *
 * - Keeps crisp black printed characters and blue ballpoint pen handwriting (`b - r > 22 && b > 70`)
 * - Removes red circular stamps & red seal overlays (including 1px anti-aliased pink halos)
 *   so red stamps overlapping text do not corrupt detection boxes or CTC decoding.
 * - Returns an OpenCV `CV_8UC3` Mat in BGR channel order (tracked inside `scope`).
 */
export function preprocessForOcr(
  cv: CvModule,
  rgbaMat: CvMat,
  scope: MatScope
): CvMat {
  const h = rgbaMat.rows;
  const w = rgbaMat.cols;
  const pixelCount = w * h;
  const rgba = rgbaMat.data;

  // Build 1-channel core red-stamp mask and convert RGBA -> BGR simultaneously
  const redMask = scope.track(new cv.Mat(h, w, cv.CV_8UC1));
  const bgrMat = scope.track(new cv.Mat(h, w, cv.CV_8UC3));
  const maskData = redMask.data;
  const bgrData = bgrMat.data;

  let redHits = 0;
  for (let i = 0, p4 = 0, p3 = 0; i < pixelCount; i++, p4 += 4, p3 += 3) {
    const r = rgba[p4];
    const g = rgba[p4 + 1];
    const b = rgba[p4 + 2];

    bgrData[p3] = b;
    bgrData[p3 + 1] = g;
    bgrData[p3 + 2] = r;

    const maxGb = g > b ? g : b;
    const redDom = r - maxGb;
    if (redDom > 28 && r > 115 && g < 215 && b < 215) {
      maskData[i] = 255;
      redHits++;
    } else {
      maskData[i] = 0;
    }
  }

  // Only pay the 3x3 dilation cost when red stamp pixels are actually present
  if (redHits > 12) {
    const kernel = scope.track(
      cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3))
    );
    const dilated = scope.track(new cv.Mat());
    cv.dilate(redMask, dilated, kernel);
    const dilData = dilated.data;

    for (let i = 0, p3 = 0; i < pixelCount; i++, p3 += 3) {
      if (dilData[i] === 0) continue;
      const b = bgrData[p3];
      const g = bgrData[p3 + 1];
      const r = bgrData[p3 + 2];

      // Strictly preserve dark printed ink and blue ballpoint pen strokes
      const isDarkInk = r < 95 && g < 95 && b < 110;
      const isBluePen = b - r > 22 && b > 70;
      if (!isDarkInk && !isBluePen) {
        bgrData[p3] = 248;
        bgrData[p3 + 1] = 250;
        bgrData[p3 + 2] = 250;
      }
    }
  }

  return bgrMat;
}

/**
 * Builds Stage-1 DBNet detection tensor `[1, 3, rh, rw]` (BGR, ImageNet mean/std,
 * dimensions rounded to multiples of 32, capped at `maxSide`).
 */
export function buildDetInputTensor(
  cv: CvModule,
  bgrMat: CvMat,
  maxSide: number,
  scope: MatScope
): {
  data: Float32Array;
  dims: [number, number, number, number];
  resizedW: number;
  resizedH: number;
} {
  const origW = bgrMat.cols;
  const origH = bgrMat.rows;
  const scale = Math.min(1, maxSide / Math.max(1, origW, origH));
  const resizedW = Math.max(32, Math.round((origW * scale) / 32) * 32);
  const resizedH = Math.max(32, Math.round((origH * scale) / 32) * 32);

  const resized = scope.track(new cv.Mat());
  cv.resize(
    bgrMat,
    resized,
    new cv.Size(resizedW, resizedH),
    0,
    0,
    scale < 1 ? cv.INTER_AREA : cv.INTER_LINEAR
  );

  const hw = resizedW * resizedH;
  const tensorData = new Float32Array(3 * hw);
  const src = resized.data;

  const inv255 = 1 / 255;
  const m0 = DET_MEAN[0];
  const m1 = DET_MEAN[1];
  const m2 = DET_MEAN[2];
  const invS0 = 1 / DET_STD[0];
  const invS1 = 1 / DET_STD[1];
  const invS2 = 1 / DET_STD[2];

  const off1 = hw;
  const off2 = hw * 2;
  for (let i = 0, p = 0; i < hw; i++, p += 3) {
    tensorData[i] = (src[p] * inv255 - m0) * invS0;
    tensorData[off1 + i] = (src[p + 1] * inv255 - m1) * invS1;
    tensorData[off2 + i] = (src[p + 2] * inv255 - m2) * invS2;
  }

  return {
    data: tensorData,
    dims: [1, 3, resizedH, resizedW],
    resizedW,
    resizedH,
  };
}

function rotatedRectVertices(rect: CvRotatedRect): Array<[number, number]> {
  const rad = (rect.angle * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const hw = rect.size.width / 2;
  const hh = rect.size.height / 2;
  const cx = rect.center.x;
  const cy = rect.center.y;
  return [
    [cx - hw * cos + hh * sin, cy - hw * sin - hh * cos],
    [cx + hw * cos + hh * sin, cy + hw * sin - hh * cos],
    [cx + hw * cos - hh * sin, cy + hw * sin + hh * cos],
    [cx - hw * cos - hh * sin, cy - hw * sin + hh * cos],
  ];
}

function orderQuadTLTRBRBL(pts: Array<[number, number]>): TextQuadPx {
  const byX = [...pts].sort((a, b) => a[0] - b[0]);
  const left = byX.slice(0, 2).sort((a, b) => a[1] - b[1]);
  const right = byX.slice(2, 4).sort((a, b) => a[1] - b[1]);
  return [left[0], right[0], right[1], left[1]];
}

function pointInConvexQuad(
  px: number,
  py: number,
  q: TextQuadPx
): boolean {
  let inside = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const xi = q[i][0];
    const yi = q[i][1];
    const xj = q[j][0];
    const yj = q[j][1];
    if (
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi
    ) {
      inside = !inside;
    }
  }
  return inside;
}

function scoreBoxOnProbMap(
  probData: Float32Array,
  probW: number,
  probH: number,
  quad: TextQuadPx
): number {
  let minX = probW - 1;
  let maxX = 0;
  let minY = probH - 1;
  let maxY = 0;
  for (const [x, y] of quad) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const x0 = Math.max(0, Math.floor(minX));
  const x1 = Math.min(probW - 1, Math.ceil(maxX));
  const y0 = Math.max(0, Math.floor(minY));
  const y1 = Math.min(probH - 1, Math.ceil(maxY));
  if (x1 <= x0 || y1 <= y0) return 0;

  let sum = 0;
  let count = 0;
  for (let y = y0; y <= y1; y++) {
    const rowOff = y * probW;
    for (let x = x0; x <= x1; x++) {
      if (pointInConvexQuad(x + 0.5, y + 0.5, quad)) {
        sum += probData[rowOff + x];
        count++;
      }
    }
  }
  return count > 0 ? sum / count : 0;
}

/**
 * Decodes Stage-1 DBNet probability map `[probH x probW]` into reading-order text line quads
 * mapped to original high-resolution pixel coordinates (`origW x origH`).
 *
 * Uses OpenCV `findContours` + `minAreaRect` + geometric unclip expansion + Y-row clustering
 * followed by left-to-right X sorting.
 */
export function decodeDbNetBoxes(
  cv: CvModule,
  probData: Float32Array,
  probW: number,
  probH: number,
  origW: number,
  origH: number,
  scope: MatScope,
  options?: {
    dbThresh?: number;
    boxThresh?: number;
    unclipRatio?: number;
    /** Extra vertical padding fraction (e.g. 0.14) to avoid clipping Vietnamese handwriting diacritics */
    verticalPadRatio?: number;
    maxCandidates?: number;
  }
): DetectedTextBox[] {
  const dbThresh = options?.dbThresh ?? 0.3;
  const boxThresh = options?.boxThresh ?? 0.5;
  const unclipRatio = options?.unclipRatio ?? 1.55;
  const verticalPadRatio = options?.verticalPadRatio ?? 0;
  const maxCandidates = options?.maxCandidates ?? 300;

  const binMat = scope.track(new cv.Mat(probH, probW, cv.CV_8UC1));
  const binData = binMat.data;
  const total = probW * probH;
  for (let i = 0; i < total; i++) {
    binData[i] = probData[i] > dbThresh ? 255 : 0;
  }

  const contours = scope.track(new cv.MatVector());
  const hierarchy = scope.track(new cv.Mat());
  cv.findContours(binMat, contours, hierarchy, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);

  const sx = origW / Math.max(1, probW);
  const sy = origH / Math.max(1, probH);
  const rawBoxes: Array<{ quad: TextQuadPx; score: number; cy: number; bh: number; minX: number }> =
    [];

  const count = Math.min(contours.size(), maxCandidates);
  for (let i = 0; i < count; i++) {
    const cnt = contours.get(i);
    try {
      if (cnt.rows < 4) continue;
      const rect = cv.minAreaRect(cnt);
      const bw = rect.size.width;
      const bh = rect.size.height;
      if (Math.min(bw, bh) < 3) continue;

      const tightQuad = orderQuadTLTRBRBL(rotatedRectVertices(rect));
      const score = scoreBoxOnProbMap(probData, probW, probH, tightQuad);
      if (score < boxThresh) continue;

      // DBNet unclip growth: expand rotated rectangle outward by (area * unclipRatio / perimeter)
      // Plus optional extra vertical padding so cursive Vietnamese diacritics (hat/horn/dot below) aren't clipped
      const area = bw * bh;
      const perimeter = 2 * (bw + bh);
      const expand = (area * unclipRatio) / Math.max(1e-6, perimeter);
      const extraShort = verticalPadRatio > 0 ? Math.min(bw, bh) * verticalPadRatio : 0;
      const expandedW = bw + 2 * expand + (bw < bh ? 2 * extraShort : 0);
      const expandedH = bh + 2 * expand + (bh <= bw ? 2 * extraShort : 0);
      const expandedRect: CvRotatedRect = {
        center: rect.center,
        size: { width: expandedW, height: expandedH },
        angle: rect.angle,
      };
      const expQuad = orderQuadTLTRBRBL(rotatedRectVertices(expandedRect));

      // Map back to high-resolution original image pixels & clamp
      const scaledQuad = expQuad.map(([x, y]) => [
        Math.max(0, Math.min(origW - 1, x * sx)),
        Math.max(0, Math.min(origH - 1, y * sy)),
      ]) as TextQuadPx;

      const quadW = Math.hypot(
        scaledQuad[1][0] - scaledQuad[0][0],
        scaledQuad[1][1] - scaledQuad[0][1]
      );
      const quadH = Math.hypot(
        scaledQuad[3][0] - scaledQuad[0][0],
        scaledQuad[3][1] - scaledQuad[0][1]
      );
      if (quadW < 8 || quadH < 6) continue;

      const cy =
        (scaledQuad[0][1] + scaledQuad[1][1] + scaledQuad[2][1] + scaledQuad[3][1]) / 4;
      const minY = Math.min(
        scaledQuad[0][1],
        scaledQuad[1][1],
        scaledQuad[2][1],
        scaledQuad[3][1]
      );
      const maxY = Math.max(
        scaledQuad[0][1],
        scaledQuad[1][1],
        scaledQuad[2][1],
        scaledQuad[3][1]
      );
      const minX = Math.min(
        scaledQuad[0][0],
        scaledQuad[1][0],
        scaledQuad[2][0],
        scaledQuad[3][0]
      );
      rawBoxes.push({
        quad: scaledQuad,
        score,
        cy,
        bh: Math.max(8, maxY - minY),
        minX,
      });
    } finally {
      cnt.delete();
    }
  }

  // Row-clustering reading-order sort: Y-cluster -> X-sort left-to-right
  rawBoxes.sort((a, b) => a.cy - b.cy);
  const rows: Array<typeof rawBoxes> = [];
  for (const box of rawBoxes) {
    if (rows.length === 0) {
      rows.push([box]);
      continue;
    }
    const lastRow = rows[rows.length - 1];
    let avgCy = 0;
    let avgH = 0;
    for (const r of lastRow) {
      avgCy += r.cy;
      avgH += r.bh;
    }
    avgCy /= lastRow.length;
    avgH /= lastRow.length;
    if (Math.abs(box.cy - avgCy) <= Math.max(box.bh, avgH) * 0.55) {
      lastRow.push(box);
    } else {
      rows.push([box]);
    }
  }

  const ordered: DetectedTextBox[] = [];
  for (let rowIdx = 0; rowIdx < rows.length; rowIdx++) {
    const row = rows[rowIdx];
    row.sort((a, b) => a.minX - b.minX);
    for (const item of row) {
      ordered.push({
        quad: item.quad,
        score: item.score,
        rowIndex: rowIdx,
      });
    }
  }
  return ordered;
}

/**
 * Perspective-crops a single detected text line directly from the high-resolution BGR image.
 * Rotates 90° CCW automatically if the cropped line is taller than 1.5x its width.
 */
export function cropRotatedTextLine(
  cv: CvModule,
  bgrMat: CvMat,
  quad: TextQuadPx,
  scope: MatScope
): CvMat {
  const topW = Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]);
  const botW = Math.hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1]);
  const leftH = Math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]);
  const rightH = Math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]);

  const w = Math.max(8, Math.round(Math.max(topW, botW)));
  const h = Math.max(8, Math.round(Math.max(leftH, rightH)));

  const srcTri = scope.track(
    cv.matFromArray(4, 1, cv.CV_32FC2, [
      quad[0][0],
      quad[0][1],
      quad[1][0],
      quad[1][1],
      quad[2][0],
      quad[2][1],
      quad[3][0],
      quad[3][1],
    ])
  );
  const dstTri = scope.track(
    cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, w - 1, 0, w - 1, h - 1, 0, h - 1])
  );
  const M = scope.track(cv.getPerspectiveTransform(srcTri, dstTri));
  const warped = scope.track(new cv.Mat());
  cv.warpPerspective(
    bgrMat,
    warped,
    M,
    new cv.Size(w, h),
    cv.INTER_CUBIC,
    cv.BORDER_REPLICATE
  );

  if (warped.rows > warped.cols * 1.5) {
    const rotated = scope.track(new cv.Mat());
    cv.rotate(warped, rotated, cv.ROTATE_90_COUNTERCLOCKWISE);
    return rotated;
  }
  return warped;
}

/**
 * Prepares a batch of high-res line crops into Stage-2 Recognition tensor `[B, 3, 48, padW]`
 * (height fixed to 48px, aspect ratio preserved, right-padded with 0.0 to multiple of 8).
 */
export function prepareRecBatchTensor(
  cv: CvModule,
  crops: CvMat[],
  scope: MatScope,
  recHeight = REC_HEIGHT,
  maxWidth = 1280
): {
  data: Float32Array;
  dims: [number, number, number, number];
} {
  const batch = crops.length;
  const targetWidths = crops.map((c) => {
    const ratio = c.cols / Math.max(1, c.rows);
    return Math.max(16, Math.min(maxWidth, Math.ceil(recHeight * ratio)));
  });

  const maxTargetW = Math.max(32, ...targetWidths);
  const padW = Math.ceil(maxTargetW / 8) * 8;
  const planeSize = recHeight * padW;
  const sampleStride = 3 * planeSize;
  const tensorData = new Float32Array(batch * sampleStride); // zero-initialized right padding

  const inv255 = 1 / 255;
  const m0 = REC_MEAN[0];
  const m1 = REC_MEAN[1];
  const m2 = REC_MEAN[2];
  const invS0 = 1 / REC_STD[0];
  const invS1 = 1 / REC_STD[1];
  const invS2 = 1 / REC_STD[2];

  for (let b = 0; b < batch; b++) {
    const crop = crops[b];
    const tw = targetWidths[b];
    const resized = scope.track(new cv.Mat());
    cv.resize(
      crop,
      resized,
      new cv.Size(tw, recHeight),
      0,
      0,
      crop.rows > recHeight ? cv.INTER_AREA : cv.INTER_LINEAR
    );

    const src = resized.data;
    const base = b * sampleStride;
    for (let y = 0; y < recHeight; y++) {
      const dstRow = y * padW;
      const srcRow = y * tw * 3;
      for (let x = 0; x < tw; x++) {
        const sp = srcRow + x * 3;
        const dp = dstRow + x;
        tensorData[base + dp] = (src[sp] * inv255 - m0) * invS0;
        tensorData[base + planeSize + dp] = (src[sp + 1] * inv255 - m1) * invS1;
        tensorData[base + planeSize * 2 + dp] = (src[sp + 2] * inv255 - m2) * invS2;
      }
    }
  }

  return {
    data: tensorData,
    dims: [batch, 3, recHeight, padW],
  };
}

/**
 * Builds the CTC index->character lookup table matching PaddleOCR `vi_dict.txt`:
 *   index 0            -> CTC blank ("")
 *   index 1..N         -> dictionary lines
 *   index N+1 (if < C) -> space (" ")
 */
export function buildCtcCharTable(dictText: string, numClasses: number): string[] {
  const lines = dictText.replace(/\r\n/g, '\n').split('\n');
  // Drop a single trailing empty line if file ended with newline
  if (lines.length > 0 && lines[lines.length - 1] === '') {
    lines.pop();
  }
  const table: string[] = [''];
  for (const ch of lines) {
    table.push(ch);
  }
  if (table.length < numClasses) {
    table.push(' ');
  }
  while (table.length < numClasses) {
    table.push('');
  }
  return table;
}

/**
 * Decodes a single CTC recognition sequence `[T x C]` via greedy argmax with duplicate collapse.
 * Automatically handles both already-softmaxed probability outputs and raw logits.
 */
export function decodeCtcGreedy(
  seqData: Float32Array,
  offset: number,
  timeSteps: number,
  numClasses: number,
  charTable: string[],
  blankIndex = 0
): DecodedLineResult {
  // Detect whether values are already probabilities (~sum to 1, in [0, 1]) on first timestep
  let sum0 = 0;
  let inUnitRange = true;
  for (let c = 0; c < numClasses; c++) {
    const v = seqData[offset + c];
    if (v < -1e-3 || v > 1.001) {
      inUnitRange = false;
      break;
    }
    sum0 += v;
  }
  const isProb = inUnitRange && Math.abs(sum0 - 1) < 0.05;

  const chars: string[] = [];
  let confSum = 0;
  let confCount = 0;
  let prevIdx = -1;

  for (let t = 0; t < timeSteps; t++) {
    const rowOff = offset + t * numClasses;
    let bestIdx = 0;
    let bestVal = seqData[rowOff];
    for (let c = 1; c < numClasses; c++) {
      const v = seqData[rowOff + c];
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }

    if (bestIdx !== blankIndex && bestIdx !== prevIdx && bestIdx < charTable.length) {
      let prob = bestVal;
      if (!isProb) {
        let expSum = 0;
        for (let c = 0; c < numClasses; c++) {
          expSum += Math.exp(seqData[rowOff + c] - bestVal);
        }
        prob = 1 / Math.max(1e-12, expSum);
      }
      chars.push(charTable[bestIdx]);
      confSum += Math.max(0, Math.min(1, prob));
      confCount++;
    }
    prevIdx = bestIdx;
  }

  return {
    text: chars.join('').trim(),
    confidence: confCount > 0 ? Number(((confSum / confCount) * 100).toFixed(1)) : 0,
  };
}

/**
 * Converts recognized boxes into structured `OcrLine[]` (with both pixel `bbox` &
 * normalized `[0..1]` `normBbox`), word-level `OcrWord[]` (for Searchable PDF & overlay),
 * and properly joined `fullText`.
 */
export function buildOcrLinesAndWords(
  boxes: DetectedTextBox[],
  decoded: DecodedLineResult[],
  imgW: number,
  imgH: number
): {
  fullText: string;
  confidence: number;
  lines: OcrLine[];
  words: OcrWord[];
} {
  const safeW = Math.max(1, imgW);
  const safeH = Math.max(1, imgH);
  const lines: OcrLine[] = [];
  const words: OcrWord[] = [];
  const rowTextMap = new Map<number, string[]>();
  let confSum = 0;

  for (let i = 0; i < boxes.length; i++) {
    const box = boxes[i];
    const dec = decoded[i];
    if (!dec || !dec.text) continue;

    const xs = [box.quad[0][0], box.quad[1][0], box.quad[2][0], box.quad[3][0]];
    const ys = [box.quad[0][1], box.quad[1][1], box.quad[2][1], box.quad[3][1]];
    const x0 = Math.max(0, Math.min(...xs));
    const y0 = Math.max(0, Math.min(...ys));
    const x1 = Math.min(safeW, Math.max(...xs));
    const y1 = Math.min(safeH, Math.max(...ys));

    const pixelBbox: BoundingBox = {
      x0: Number(x0.toFixed(1)),
      y0: Number(y0.toFixed(1)),
      x1: Number(x1.toFixed(1)),
      y1: Number(y1.toFixed(1)),
    };
    const normBbox: BoundingBox = {
      x0: Number((x0 / safeW).toFixed(5)),
      y0: Number((y0 / safeH).toFixed(5)),
      x1: Number((x1 / safeW).toFixed(5)),
      y1: Number((y1 / safeH).toFixed(5)),
    };

    // Proportionally distribute word boxes along the line span for Searchable PDF & UI highlight
    const tokens = dec.text.split(/\s+/).filter(Boolean);
    const totalChars = Math.max(
      1,
      tokens.reduce((acc, tok) => acc + tok.length, 0) + Math.max(0, tokens.length - 1)
    );
    const spanW = Math.max(1, x1 - x0);
    const lineWords: OcrWord[] = [];
    let charCursor = 0;
    for (const tok of tokens) {
      const wx0 = x0 + (charCursor / totalChars) * spanW;
      const wx1 = x0 + ((charCursor + tok.length) / totalChars) * spanW;
      const wObj: OcrWord = {
        text: tok,
        confidence: dec.confidence,
        bbox: {
          x0: Number(wx0.toFixed(1)),
          y0: pixelBbox.y0,
          x1: Number(wx1.toFixed(1)),
          y1: pixelBbox.y1,
        },
      };
      lineWords.push(wObj);
      words.push(wObj);
      charCursor += tok.length + 1;
    }

    lines.push({
      text: dec.text,
      confidence: dec.confidence,
      bbox: pixelBbox,
      normBbox,
      words: lineWords,
    });
    confSum += dec.confidence;

    const rowBucket = rowTextMap.get(box.rowIndex) ?? [];
    rowBucket.push(dec.text);
    rowTextMap.set(box.rowIndex, rowBucket);
  }

  const orderedRowKeys = [...rowTextMap.keys()].sort((a, b) => a - b);
  const fullText = orderedRowKeys
    .map((rk) => (rowTextMap.get(rk) ?? []).join(' '))
    .join('\n')
    .trim();

  return {
    fullText,
    confidence:
      lines.length > 0 ? Number((confSum / lines.length).toFixed(1)) : 0,
    lines,
    words,
  };
}

