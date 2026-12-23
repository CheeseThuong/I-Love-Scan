import type {
  OcrLine,
  OcrResult,
  OcrWord,
  PageAnnotation,
  RedactionRect,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';
import { releaseCanvas } from './canvasMemory';
import { THUMBNAIL_LONG_EDGE } from './geometry';

/**
 * Pure 2-pass separable box blur over an RGBA ImageData region (cross-browser safe,
 * including Safari/WebKit without ctx.filter support). Repeated twice approximates
 * a strong Gaussian blur that irreversibly obliterates text pixels.
 */
export function applyIrreversibleBoxBlur(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  radius: number
): void {
  const r = Math.max(4, Math.min(36, Math.round(radius)));
  const temp = new Uint8ClampedArray(data.length);

  for (let pass = 0; pass < 3; pass++) {
    // Horizontal pass: data -> temp
    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const x0 = Math.max(0, x - r);
        const x1 = Math.min(w - 1, x + r);
        let sr = 0;
        let sg = 0;
        let sb = 0;
        const cnt = x1 - x0 + 1;
        for (let k = x0; k <= x1; k++) {
          const idx = (rowOff + k) * 4;
          sr += data[idx];
          sg += data[idx + 1];
          sb += data[idx + 2];
        }
        const outIdx = (rowOff + x) * 4;
        temp[outIdx] = Math.round(sr / cnt);
        temp[outIdx + 1] = Math.round(sg / cnt);
        temp[outIdx + 2] = Math.round(sb / cnt);
        temp[outIdx + 3] = 255;
      }
    }

    // Vertical pass: temp -> data
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - r);
      const y1 = Math.min(h - 1, y + r);
      const cnt = y1 - y0 + 1;
      for (let x = 0; x < w; x++) {
        let sr = 0;
        let sg = 0;
        let sb = 0;
        for (let k = y0; k <= y1; k++) {
          const idx = (k * w + x) * 4;
          sr += temp[idx];
          sg += temp[idx + 1];
          sb += temp[idx + 2];
        }
        const outIdx = (y * w + x) * 4;
        data[outIdx] = Math.round(sr / cnt);
        data[outIdx + 1] = Math.round(sg / cnt);
        data[outIdx + 2] = Math.round(sb / cnt);
        data[outIdx + 3] = 255;
      }
    }
  }
}

/**
 * Applies irreversible pixel redaction (blackout, mosaic pixelate, or 3-pass box blur)
 * directly to a 2D canvas rendering context.
 */
export function drawRedactionRectsOnCanvas(
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  redactions: RedactionRect[],
  outW: number,
  outH: number
): void {
  for (const rect of redactions) {
    const rx = Math.max(0, Math.floor(rect.x * outW));
    const ry = Math.max(0, Math.floor(rect.y * outH));
    const rw = Math.max(1, Math.min(outW - rx, Math.ceil(rect.width * outW)));
    const rh = Math.max(1, Math.min(outH - ry, Math.ceil(rect.height * outH)));

    if (rect.mode === 'pixelate') {
      const imgData = ctx.getImageData(rx, ry, rw, rh);
      const d = imgData.data;
      const block = Math.max(12, Math.round(Math.min(rw, rh) * 0.24));
      for (let by = 0; by < rh; by += block) {
        for (let bx = 0; bx < rw; bx += block) {
          let sr = 0;
          let sg = 0;
          let sb = 0;
          let cnt = 0;
          const yEnd = Math.min(rh, by + block);
          const xEnd = Math.min(rw, bx + block);
          for (let py = by; py < yEnd; py++) {
            for (let px = bx; px < xEnd; px++) {
              const idx = (py * rw + px) * 4;
              sr += d[idx];
              sg += d[idx + 1];
              sb += d[idx + 2];
              cnt++;
            }
          }
          const ar = Math.round(sr / Math.max(1, cnt));
          const ag = Math.round(sg / Math.max(1, cnt));
          const ab = Math.round(sb / Math.max(1, cnt));
          for (let py = by; py < yEnd; py++) {
            for (let px = bx; px < xEnd; px++) {
              const idx = (py * rw + px) * 4;
              d[idx] = ar;
              d[idx + 1] = ag;
              d[idx + 2] = ab;
              d[idx + 3] = 255;
            }
          }
        }
      }
      ctx.putImageData(imgData, rx, ry);
    } else if (rect.mode === 'blur') {
      const imgData = ctx.getImageData(rx, ry, rw, rh);
      const radius = Math.max(8, Math.round(Math.min(rw, rh) * 0.16));
      applyIrreversibleBoxBlur(imgData.data, rw, rh, radius);
      ctx.putImageData(imgData, rx, ry);
    } else {
      ctx.fillStyle = '#000000';
      ctx.fillRect(rx, ry, rw, rh);
    }
  }
}

function wordIntersectsRedactions(
  word: OcrWord,
  redactions: RedactionRect[],
  srcW: number,
  srcH: number
): boolean {
  const wx0 = word.bbox.x0 / Math.max(1, srcW);
  const wy0 = word.bbox.y0 / Math.max(1, srcH);
  const wx1 = word.bbox.x1 / Math.max(1, srcW);
  const wy1 = word.bbox.y1 / Math.max(1, srcH);

  for (const r of redactions) {
    if (wx0 < r.x + r.width && wx1 > r.x && wy0 < r.y + r.height && wy1 > r.y) {
      return true;
    }
  }
  return false;
}

/**
 * Permanently strips any OCR words overlapping redacted regions from `ocrResult`
 * so redacted sensitive data cannot be copied or found via Ctrl+F.
 */
export function scrubRedactedOcrResult(
  ocrResult: OcrResult | undefined,
  redactions: RedactionRect[]
): OcrResult | undefined {
  if (!ocrResult || redactions.length === 0) return ocrResult;
  const srcW = Math.max(1, ocrResult.imageWidth);
  const srcH = Math.max(1, ocrResult.imageHeight);

  const nextLines: OcrLine[] = [];
  const nextWords: OcrWord[] = [];

  for (const line of ocrResult.lines) {
    const keptWords = (line.words ?? []).filter(
      (w) => !wordIntersectsRedactions(w, redactions, srcW, srcH)
    );
    if (keptWords.length > 0) {
      nextLines.push({
        ...line,
        text: keptWords.map((w) => w.text).join(' '),
        words: keptWords,
      });
      nextWords.push(...keptWords);
    } else if (line.words.length === 0) {
      const fakeWord: OcrWord = {
        text: line.text,
        confidence: line.confidence,
        bbox: line.bbox,
      };
      if (!wordIntersectsRedactions(fakeWord, redactions, srcW, srcH)) {
        nextLines.push(line);
      }
    }
  }

  const finalWords =
    nextWords.length > 0
      ? nextWords
      : ocrResult.words.filter((w) => !wordIntersectsRedactions(w, redactions, srcW, srcH));

  const nextFullText =
    nextLines.length > 0
      ? nextLines.map((l) => l.text).join('\n').trim()
      : finalWords.map((w) => w.text).join(' ').trim();

  return {
    ...ocrResult,
    lines: nextLines,
    words: finalWords,
    fullText: nextFullText,
  };
}

async function loadImageFromBlob(blob: Blob): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(blob);
  try {
    return await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Không thể giải mã ảnh để làm phẳng che mờ/chữ ký.'));
      img.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Permanently flattens unbaked RedactionRects (blackout / mosaic / blur) and placed
 * transparent PNG Signatures/Stamps onto the full-resolution page image, regenerates
 * the 360px JPEG thumbnail, and scrubs OCR text inside redacted zones.
 */
export async function flattenPageRedactionsAndSignatures(params: {
  page: ScannerPage;
  redactions: RedactionRect[];
  annotations: PageAnnotation[];
  signatures: SignatureAsset[];
}): Promise<{
  processedBlob: Blob;
  thumbnailBlob: Blob;
  width: number;
  height: number;
  redactions: RedactionRect[];
  annotations: PageAnnotation[];
  ocrResult?: OcrResult;
  editedText?: string;
}> {
  const { page, redactions, annotations, signatures } = params;
  const unbakedRedactions = redactions.filter((r) => !r.baked);
  const unbakedAnnotations = annotations.filter((a) => !a.baked);

  if (unbakedRedactions.length === 0 && unbakedAnnotations.length === 0) {
    return {
      processedBlob: page.processedBlob,
      thumbnailBlob: page.thumbnailBlob,
      width: page.width,
      height: page.height,
      redactions,
      annotations,
      ocrResult: page.ocrResult,
      editedText: page.editedText,
    };
  }

  const baseBlob = page.processedBlob ?? page.originalBlob;
  const img = await loadImageFromBlob(baseBlob);
  const outW = img.naturalWidth || page.width || 1200;
  const outH = img.naturalHeight || page.height || 1600;

  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const thumbCanvas = document.createElement('canvas');

  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: unbakedRedactions.length > 0 });
    if (!ctx) {
      throw new Error('Canvas 2D không khả dụng để làm phẳng vùng che mờ.');
    }

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, outW, outH);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, outW, outH);

    // 1. Permanently obliterate pixels in every unbaked redaction box
    if (unbakedRedactions.length > 0) {
      drawRedactionRectsOnCanvas(ctx, unbakedRedactions, outW, outH);
    }

    // 2. Composite every unbaked signature/stamp PNG at exact full-res coordinates
    if (unbakedAnnotations.length > 0) {
      const sigMap = new Map(signatures.map((s) => [s.id, s]));
      for (const ann of unbakedAnnotations) {
        const sig = sigMap.get(ann.signatureId);
        if (!sig) continue;
        const sigImg = await loadImageFromBlob(sig.blob);
        const cx = (ann.x + ann.width / 2) * outW;
        const cy = (ann.y + ann.height / 2) * outH;
        const w = ann.width * outW;
        const h = ann.height * outH;
        ctx.save();
        ctx.globalAlpha = Math.max(0.1, Math.min(1, ann.opacity));
        ctx.translate(cx, cy);
        ctx.rotate((ann.rotation * Math.PI) / 180);
        ctx.drawImage(sigImg, -w / 2, -h / 2, w, h);
        ctx.restore();
      }
    }

    const processedBlob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Không thể xuất ảnh đã làm phẳng.'))),
        'image/jpeg',
        0.94
      );
    });

    const longEdge = Math.max(outW, outH);
    const thumbScale = longEdge > THUMBNAIL_LONG_EDGE ? THUMBNAIL_LONG_EDGE / longEdge : 1;
    const thumbW = Math.max(16, Math.round(outW * thumbScale));
    const thumbH = Math.max(16, Math.round(outH * thumbScale));
    thumbCanvas.width = thumbW;
    thumbCanvas.height = thumbH;
    const tCtx = thumbCanvas.getContext('2d');
    if (!tCtx) {
      throw new Error('Không thể tạo ảnh thu nhỏ sau khi làm phẳng.');
    }
    tCtx.imageSmoothingEnabled = true;
    tCtx.imageSmoothingQuality = 'high';
    tCtx.drawImage(canvas, 0, 0, thumbW, thumbH);

    const thumbnailBlob = await new Promise<Blob>((resolve, reject) => {
      thumbCanvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Không thể nén thumbnail sau khi làm phẳng.'))),
        'image/jpeg',
        0.75
      );
    });

    const scrubbedOcr = scrubRedactedOcrResult(page.ocrResult, unbakedRedactions);
    const nextEditedText =
      unbakedRedactions.length > 0 && scrubbedOcr
        ? scrubbedOcr.fullText
        : page.editedText;

    return {
      processedBlob,
      thumbnailBlob,
      width: outW,
      height: outH,
      redactions: redactions.map((r) => ({ ...r, baked: true })),
      annotations: annotations.map((a) => ({ ...a, baked: true })),
      ocrResult: scrubbedOcr,
      editedText: nextEditedText,
    };
  } finally {
    releaseCanvas(canvas);
    releaseCanvas(thumbCanvas);
  }
}

