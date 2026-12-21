/// <reference lib="webworker" />

import type { PDFFont, PDFImage } from '@cantoo/pdf-lib';
import { releaseCanvas } from '../utils/canvasMemory';
import type {
  DocxExportOptions,
  ImageBatchExportOptions,
  OcrWord,
  PageNumberFormat,
  PdfExportOptions,
  PdfMarginPreset,
  PdfOrientationMode,
  PdfSplitOptions,
  RedactionRect,
} from '../types/scanner';
import type {
  ExportMessage,
  ExportPageInput,
  ExportRequest,
  ExportSignatureAssetInput,
} from '../types/workers';
import { sanitizeFileName } from '../utils/format';
import { buildSplitPlan } from '../utils/pageRanges';

declare const self: DedicatedWorkerGlobalScope;

let cachedRobotoBytes: Uint8Array | null = null;

/**
 * Engineering Rule 4 (Vietnamese Unicode in PDF):
 * Always fetch and embed local public/fonts/Roboto-Regular.ttf with @pdf-lib/fontkit
 * before writing any text (Watermark, page numbers, headers/footers, Searchable PDF layer).
 */
async function loadVietnameseFontBytes(): Promise<Uint8Array> {
  if (cachedRobotoBytes) return cachedRobotoBytes;
  const fontUrl = `${self.location.origin}/fonts/Roboto-Regular.ttf`;
  const res = await fetch(fontUrl);
  if (!res.ok) {
    throw new Error(`Không thể nạp font tiếng Việt Roboto-Regular.ttf (${res.status})`);
  }
  const buf = await res.arrayBuffer();
  cachedRobotoBytes = new Uint8Array(buf);
  return cachedRobotoBytes;
}

function hexToPdfRgb(hex: string, rgbFn: (r: number, g: number, b: number) => ReturnType<typeof import('@cantoo/pdf-lib').rgb>) {
  const cleaned = hex.replace('#', '').trim();
  const full =
    cleaned.length === 3
      ? cleaned
          .split('')
          .map((c) => c + c)
          .join('')
      : cleaned;
  if (!/^[0-9a-fA-F]{6}$/.test(full)) {
    return rgbFn(0.28, 0.32, 0.4);
  }
  const r = parseInt(full.slice(0, 2), 16) / 255;
  const g = parseInt(full.slice(2, 4), 16) / 255;
  const b = parseInt(full.slice(4, 6), 16) / 255;
  return rgbFn(r, g, b);
}

function sanitizePdfText(font: PDFFont, rawText: string): string {
  const cleaned = rawText
    .normalize('NFC')
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\uFFFD]/g, '')
    .trim();
  if (!cleaned) return '';

  try {
    font.encodeText(cleaned);
    return cleaned;
  } catch {
    let safe = '';
    for (const ch of cleaned) {
      try {
        font.encodeText(ch);
        safe += ch;
      } catch {
        // skip unsupported exotic glyph
      }
    }
    return safe.trim();
  }
}

function getMarginPt(margin: PdfMarginPreset, pageSize: PdfExportOptions['pageSize']): number {
  if (pageSize === 'fit') {
    return margin === 'none' ? 0 : margin === 'small' ? 14 : 32;
  }
  if (margin === 'none') return 0;
  if (margin === 'small') return 18;
  return 40;
}

function getPageDimensionsPt(
  pageSize: PdfExportOptions['pageSize'],
  orientation: PdfOrientationMode,
  imgW: number,
  imgH: number
): { pageW: number; pageH: number } {
  const isLandscape =
    orientation === 'landscape'
      ? true
      : orientation === 'portrait'
        ? false
        : imgW > imgH * 1.05;

  if (pageSize === 'a4') {
    return isLandscape ? { pageW: 841.89, pageH: 595.28 } : { pageW: 595.28, pageH: 841.89 };
  }
  if (pageSize === 'letter') {
    return isLandscape ? { pageW: 792, pageH: 612 } : { pageW: 612, pageH: 792 };
  }
  const scale = 72 / 150;
  return {
    pageW: Math.max(200, imgW * scale),
    pageH: Math.max(200, imgH * scale),
  };
}

function formatPageNumberLabel(
  format: PageNumberFormat,
  prefix: string,
  pageIndex1: number,
  totalPages: number
): string {
  const p = prefix.trim() || 'Trang';
  switch (format) {
    case 'trang-slash':
      return `${p} ${pageIndex1}/${totalPages}`;
    case 'slash':
      return `${pageIndex1} / ${totalPages}`;
    case 'dash':
      return `${pageIndex1} - ${totalPages}`;
    case 'trang-only':
      return `${p} ${pageIndex1}`;
  }
}

function emitProgress(id: string, status: string, progress: number): void {
  const msg: ExportMessage = { id, kind: 'progress', status, progress };
  self.postMessage(msg);
}

/**
 * Checks whether an OCR word's bounding box intersects any True Pixel Redaction rect.
 * Overlapping words are stripped from Searchable PDF text layers so redacted data
 * cannot be recovered via Ctrl+F or text selection.
 */
function wordOverlapsRedaction(
  word: OcrWord,
  redactions: RedactionRect[] | undefined,
  srcW: number,
  srcH: number
): boolean {
  if (!redactions || redactions.length === 0) return false;
  const wx0 = word.bbox.x0 / srcW;
  const wy0 = word.bbox.y0 / srcH;
  const wx1 = word.bbox.x1 / srcW;
  const wy1 = word.bbox.y1 / srcH;

  for (const r of redactions) {
    const rx0 = r.x;
    const ry0 = r.y;
    const rx1 = r.x + r.width;
    const ry1 = r.y + r.height;
    if (wx0 < rx1 && wx1 > rx0 && wy0 < ry1 && wy1 > ry0) {
      return true;
    }
  }
  return false;
}

/**
 * Permanently destroys pixels inside each RedactionRect (blackout or irreversible coarse
 * block mosaic), optionally composites placed signatures/stamps, and resizes/recompresses
 * according to target DPI maxLongEdge & JPEG/PNG quality.
 */
async function renderFlattenedPage(params: {
  page: ExportPageInput;
  signatureMap: Map<string, Blob>;
  maxLongEdge: number;
  mimeType: 'image/jpeg' | 'image/png';
  quality: number;
  bakeSignatures: boolean;
}): Promise<{
  bytes: Uint8Array<ArrayBuffer>;
  mimeType: 'image/jpeg' | 'image/png';
  width: number;
  height: number;
}> {
  const { page, signatureMap, maxLongEdge, mimeType, quality, bakeSignatures } = params;
  const hasRedactions = Boolean(page.redactions && page.redactions.length > 0);
  const hasAnnotations = Boolean(bakeSignatures && page.annotations && page.annotations.length > 0);

  const bitmap = await createImageBitmap(page.processedBlob);
  try {
    const srcW = bitmap.width;
    const srcH = bitmap.height;
    const longEdge = Math.max(srcW, srcH);
    const needsResize = longEdge > maxLongEdge;
    const needsReencode =
      hasRedactions ||
      hasAnnotations ||
      needsResize ||
      quality < 0.9 ||
      (mimeType === 'image/png' && !page.processedBlob.type.includes('png')) ||
      (mimeType === 'image/jpeg' && !page.processedBlob.type.includes('jpeg'));

    if (!needsReencode || typeof OffscreenCanvas === 'undefined') {
      const bytes = new Uint8Array(await page.processedBlob.arrayBuffer());
      return {
        bytes,
        mimeType: page.processedBlob.type.includes('png') ? 'image/png' : 'image/jpeg',
        width: srcW,
        height: srcH,
      };
    }

    const scale = needsResize ? maxLongEdge / longEdge : 1;
    const outW = Math.max(32, Math.round(srcW * scale));
    const outH = Math.max(32, Math.round(srcH * scale));

    const canvas = new OffscreenCanvas(outW, outH);
    try {
      const ctx = canvas.getContext('2d', { willReadFrequently: hasRedactions });
      if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');

      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, outW, outH);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bitmap, 0, 0, outW, outH);

      // 1. TRUE PIXEL REDACTION — irreversibly erases underlying pixels
      if (page.redactions && page.redactions.length > 0) {
        for (const rect of page.redactions) {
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
          } else {
            ctx.fillStyle = '#000000';
            ctx.fillRect(rx, ry, rw, rh);
          }
        }
      }

      // 2. Bake signatures/stamps when exporting raster JPG/PNG or DOCX
      if (bakeSignatures && page.annotations && page.annotations.length > 0) {
        for (const ann of page.annotations) {
          const sigBlob = signatureMap.get(ann.signatureId);
          if (!sigBlob) continue;
          const sigBmp = await createImageBitmap(sigBlob);
          try {
            const ax = ann.x * outW;
            const ay = ann.y * outH;
            const aw = ann.width * outW;
            const ah = ann.height * outH;
            ctx.save();
            ctx.globalAlpha = Math.max(0.1, Math.min(1, ann.opacity));
            ctx.translate(ax + aw / 2, ay + ah / 2);
            ctx.rotate((ann.rotation * Math.PI) / 180);
            ctx.drawImage(sigBmp, -aw / 2, -ah / 2, aw, ah);
            ctx.restore();
          } finally {
            sigBmp.close();
          }
        }
      }

      const blob =
        mimeType === 'image/png'
          ? await canvas.convertToBlob({ type: 'image/png' })
          : await canvas.convertToBlob({ type: 'image/jpeg', quality });

      return {
        bytes: new Uint8Array(await blob.arrayBuffer()),
        mimeType,
        width: outW,
        height: outH,
      };
    } finally {
      releaseCanvas(canvas);
    }
  } finally {
    bitmap.close();
  }
}

interface BuildPdfResult {
  pdfBytes: Uint8Array<ArrayBuffer>;
  appliedMaxEdge: number;
  appliedQuality: number;
}

async function buildSinglePdfBytes(params: {
  pages: ExportPageInput[];
  signatureMap: Map<string, Blob>;
  options: PdfExportOptions;
  maxLongEdge: number;
  jpegQuality: number;
  onPageProgress?: (idx: number, total: number) => void;
}): Promise<BuildPdfResult> {
  const { pages, signatureMap, options, maxLongEdge, jpegQuality, onPageProgress } = params;
  const [{ PDFDocument, rgb, degrees }, { default: fontkit }, fontBytes] = await Promise.all([
    import('@cantoo/pdf-lib'),
    import('@pdf-lib/fontkit'),
    loadVietnameseFontBytes(),
  ]);

  const pdfDoc = await PDFDocument.create();
  // Engineering Rule 4: Register @pdf-lib/fontkit & embed Vietnamese Roboto-Regular.ttf
  // Note: subset: false ensures full compatibility with @cantoo/pdf-lib AES-256 encryption.
  pdfDoc.registerFontkit(fontkit);
  const viFont = await pdfDoc.embedFont(fontBytes, { subset: false });

  if (options.stripMetadata) {
    pdfDoc.setTitle('');
    pdfDoc.setAuthor('');
    pdfDoc.setSubject('');
    pdfDoc.setKeywords([]);
    pdfDoc.setCreator('');
    pdfDoc.setProducer('');
  } else {
    pdfDoc.setTitle(options.title || 'Tài liệu quét I Love Scan');
    pdfDoc.setCreator('I Love Scan — Document Studio');
    pdfDoc.setProducer('@cantoo/pdf-lib + @pdf-lib/fontkit');
  }

  // Pre-embed each unique referenced signature PNG once into this PDFDocument
  const embeddedSigCache = new Map<string, PDFImage>();
  for (const p of pages) {
    for (const ann of p.annotations ?? []) {
      if (embeddedSigCache.has(ann.signatureId)) continue;
      const sigBlob = signatureMap.get(ann.signatureId);
      if (!sigBlob) continue;
      const sigBytes = new Uint8Array(await sigBlob.arrayBuffer());
      const img = sigBlob.type.includes('jpeg')
        ? await pdfDoc.embedJpg(sigBytes)
        : await pdfDoc.embedPng(sigBytes);
      embeddedSigCache.set(ann.signatureId, img);
    }
  }

  const safeWatermark = options.watermarkText.trim()
    ? sanitizePdfText(viFont, options.watermarkText.trim())
    : '';
  const watermarkRgb = hexToPdfRgb(options.watermarkColor || '#4f46e5', rgb);
  const pageNumRgb = hexToPdfRgb(options.pageNumberColor || '#475569', rgb);
  const safeHeader = options.headerText.trim()
    ? sanitizePdfText(viFont, options.headerText.trim())
    : '';
  const safeFooter = options.footerText.trim()
    ? sanitizePdfText(viFont, options.footerText.trim())
    : '';

  const needsTopBar =
    Boolean(safeHeader) ||
    (options.showPageNumbers && options.pageNumberPosition.startsWith('top'));
  const needsBottomBar =
    Boolean(safeFooter) ||
    (options.showPageNumbers && options.pageNumberPosition.startsWith('bottom'));

  for (let i = 0; i < pages.length; i++) {
    onPageProgress?.(i, pages.length);
    const pageItem = pages[i];

    // Flatten true pixel redactions & apply target DPI / JPEG compression
    const flattened = await renderFlattenedPage({
      page: pageItem,
      signatureMap,
      maxLongEdge,
      mimeType: 'image/jpeg',
      quality: jpegQuality,
      bakeSignatures: false, // signatures drawn crisp over PDF layer below
    });

    const embeddedImg =
      flattened.mimeType === 'image/png'
        ? await pdfDoc.embedPng(flattened.bytes)
        : await pdfDoc.embedJpg(flattened.bytes);

    const imgW = embeddedImg.width || flattened.width || pageItem.width || 1200;
    const imgH = embeddedImg.height || flattened.height || pageItem.height || 1600;
    const { pageW, pageH } = getPageDimensionsPt(
      options.pageSize,
      options.orientation,
      imgW,
      imgH
    );

    const pdfPage = pdfDoc.addPage([pageW, pageH]);

    const margin = getMarginPt(options.margin, options.pageSize);
    const topReserve = needsTopBar ? Math.max(margin, 26) : margin;
    const bottomReserve = needsBottomBar ? Math.max(margin, 26) : margin;
    const availW = Math.max(50, pageW - margin * 2);
    const availH = Math.max(50, pageH - topReserve - bottomReserve);

    const fitScale = Math.min(availW / imgW, availH / imgH);
    const drawW = imgW * fitScale;
    const drawH = imgH * fitScale;
    const offsetX = (pageW - drawW) / 2;
    const offsetY = bottomReserve + (pageH - topReserve - bottomReserve - drawH) / 2;

    // 1. Draw flattened scanned page (with any True Pixel Redactions already permanently baked!)
    pdfPage.drawImage(embeddedImg, {
      x: offsetX,
      y: offsetY,
      width: drawW,
      height: drawH,
    });

    // 2. Searchable PDF: invisible Unicode OCR layer (strictly stripping redacted words!)
    if (options.searchable) {
      const ocr = pageItem.ocrResult;
      if (ocr && (ocr.lines.length > 0 || ocr.words.length > 0)) {
        const srcW = Math.max(1, ocr.imageWidth || pageItem.width || imgW);
        const srcH = Math.max(1, ocr.imageHeight || pageItem.height || imgH);

        const drawOcrWord = (word: OcrWord, trailingSpace: boolean) => {
          if (wordOverlapsRedaction(word, pageItem.redactions, srcW, srcH)) {
            return;
          }
          const cleaned = sanitizePdfText(viFont, word.text);
          if (!cleaned) return;

          const boxW = ((word.bbox.x1 - word.bbox.x0) / srcW) * drawW;
          const boxH = ((word.bbox.y1 - word.bbox.y0) / srcH) * drawH;
          if (boxW <= 1 || boxH <= 1) return;

          const pdfX = offsetX + (word.bbox.x0 / srcW) * drawW;
          const pdfY = offsetY + drawH - (word.bbox.y1 / srcH) * drawH;

          let fontSize = Math.max(4, Math.min(72, boxH * 0.88));
          const naturalWidth = viFont.widthOfTextAtSize(cleaned, fontSize);
          if (naturalWidth > boxW * 1.15 && naturalWidth > 0) {
            fontSize = Math.max(3, fontSize * (boxW / naturalWidth));
          }

          try {
            pdfPage.drawText(trailingSpace ? `${cleaned} ` : cleaned, {
              x: pdfX,
              y: pdfY + boxH * 0.12,
              size: fontSize,
              font: viFont,
              color: rgb(0, 0, 0),
              opacity: 0,
            });
          } catch {
            // Skip malformed glyph
          }
        };

        if (ocr.lines.length > 0) {
          for (const line of ocr.lines) {
            const lineWords = line.words ?? [];
            for (let wi = 0; wi < lineWords.length; wi++) {
              drawOcrWord(lineWords[wi], wi < lineWords.length - 1);
            }
          }
        } else {
          for (let wi = 0; wi < ocr.words.length; wi++) {
            drawOcrWord(ocr.words[wi], wi < ocr.words.length - 1);
          }
        }
      } else if (
        pageItem.editedText?.trim() &&
        (!pageItem.redactions || pageItem.redactions.length === 0)
      ) {
        const lines = pageItem.editedText.trim().split(/\r?\n/);
        let cursorY = offsetY + drawH - 18;
        for (const rawLine of lines) {
          const safeLine = sanitizePdfText(viFont, rawLine);
          if (safeLine && cursorY > offsetY + 10) {
            pdfPage.drawText(safeLine, {
              x: offsetX + 12,
              y: cursorY,
              size: 10,
              font: viFont,
              color: rgb(0, 0, 0),
              opacity: 0,
            });
          }
          cursorY -= 14;
        }
      }
    }

    // 3. Draw placed Transparent PNG Signatures / Stamps at exact page coordinates
    if (pageItem.annotations && pageItem.annotations.length > 0) {
      for (const ann of pageItem.annotations) {
        const sigImg = embeddedSigCache.get(ann.signatureId);
        if (!sigImg) continue;
        const wPt = ann.width * drawW;
        const hPt = ann.height * drawH;
        const cx = offsetX + (ann.x + ann.width / 2) * drawW;
        const cy = offsetY + drawH - (ann.y + ann.height / 2) * drawH;
        const angleRad = (-ann.rotation * Math.PI) / 180;
        const cos = Math.cos(angleRad);
        const sin = Math.sin(angleRad);
        // Bottom-left anchor rotated around center (cx, cy)
        const blX = cx - (wPt / 2) * cos + (hPt / 2) * sin;
        const blY = cy - (wPt / 2) * sin - (hPt / 2) * cos;

        pdfPage.drawImage(sigImg, {
          x: blX,
          y: blY,
          width: wPt,
          height: hPt,
          rotate: degrees(-ann.rotation),
          opacity: Math.max(0.1, Math.min(1, ann.opacity)),
        });
      }
    }

    // 4. Watermark (Single Center Diagonal OR Full-Page Repeating Diagonal Grid)
    if (safeWatermark) {
      const op = Math.max(0.05, Math.min(0.65, options.watermarkOpacity));
      if (options.watermarkTiled) {
        const wmSize = Math.max(12, Math.min(22, pageW * 0.03));
        const wmW = viFont.widthOfTextAtSize(safeWatermark, wmSize);
        const stepX = Math.max(wmW + 52, pageW * 0.36);
        const stepY = Math.max(96, pageH * 0.19);
        for (let row = -1; row * stepY < pageH + stepY; row++) {
          const stagger = row % 2 === 0 ? 0 : stepX * 0.45;
          for (let col = -1; col * stepX < pageW + stepX; col++) {
            pdfPage.drawText(safeWatermark, {
              x: col * stepX + stagger,
              y: row * stepY,
              size: wmSize,
              font: viFont,
              color: watermarkRgb,
              opacity: op,
              rotate: degrees(34),
            });
          }
        }
      } else {
        const wmSize = Math.max(18, Math.min(54, pageW * 0.068));
        const wmWidth = viFont.widthOfTextAtSize(safeWatermark, wmSize);
        const rad = (38 * Math.PI) / 180;
        const cx = pageW / 2 - (wmWidth / 2) * Math.cos(rad);
        const cy = pageH / 2 - (wmWidth / 2) * Math.sin(rad);
        pdfPage.drawText(safeWatermark, {
          x: cx,
          y: cy,
          size: wmSize,
          font: viFont,
          color: watermarkRgb,
          opacity: op,
          rotate: degrees(38),
        });
      }
    }

    // 5. Vietnamese Header / Footer & 6-Position Page Numbers (respecting skipCoverPage)
    const isCoverSkipped = options.skipCoverPage && i === 0;
    const headerFooterSize = Math.max(8, Math.min(14, options.pageNumberFontSize - 0.5));
    const edgePadX = Math.max(20, margin);

    if (!isCoverSkipped && safeHeader) {
      const hw = viFont.widthOfTextAtSize(safeHeader, headerFooterSize);
      const hx =
        options.showPageNumbers && options.pageNumberPosition === 'top-left'
          ? pageW - edgePadX - hw
          : options.showPageNumbers && options.pageNumberPosition === 'top-center'
            ? edgePadX
            : (pageW - hw) / 2;
      pdfPage.drawText(safeHeader, {
        x: Math.max(edgePadX, hx),
        y: pageH - 17,
        size: headerFooterSize,
        font: viFont,
        color: pageNumRgb,
      });
    }

    if (!isCoverSkipped && safeFooter) {
      const fw = viFont.widthOfTextAtSize(safeFooter, headerFooterSize);
      const fx =
        options.showPageNumbers && options.pageNumberPosition === 'bottom-center'
          ? edgePadX
          : (pageW - fw) / 2;
      pdfPage.drawText(safeFooter, {
        x: Math.max(edgePadX, fx),
        y: 10,
        size: headerFooterSize,
        font: viFont,
        color: pageNumRgb,
      });
    }

    if (!isCoverSkipped && options.showPageNumbers) {
      const effectiveTotal = options.skipCoverPage ? Math.max(1, pages.length - 1) : pages.length;
      const effectiveNum = options.skipCoverPage ? i : i + 1;
      const rawLabel = formatPageNumberLabel(
        options.pageNumberFormat,
        options.pageNumberPrefix,
        effectiveNum,
        effectiveTotal
      );
      const label = sanitizePdfText(viFont, rawLabel);
      if (label) {
        const fontSize = Math.max(8, Math.min(20, options.pageNumberFontSize || 10));
        const labelW = viFont.widthOfTextAtSize(label, fontSize);
        const pos = options.pageNumberPosition || 'bottom-center';
        const isTop = pos.startsWith('top');
        const y = isTop ? pageH - 18 : 10;
        let x: number;
        if (pos.endsWith('left')) x = edgePadX;
        else if (pos.endsWith('right')) x = pageW - edgePadX - labelW;
        else x = (pageW - labelW) / 2;

        pdfPage.drawText(label, {
          x: Math.max(10, x),
          y,
          size: fontSize,
          font: viFont,
          color: pageNumRgb,
        });
      }
    }
  }

  // 6. Real AES-256 PDF Encryption via @cantoo/pdf-lib (only when password/restrictions requested)
  const hasUserPwd = options.userPassword.trim().length > 0;
  const hasOwnerPwd = options.ownerPassword.trim().length > 0;
  const hasRestrictions =
    options.blockPrinting || options.blockCopying || options.blockModifying;

  if (hasUserPwd || hasOwnerPwd || hasRestrictions) {
    const ownerSecret =
      options.ownerPassword.trim() ||
      options.userPassword.trim() ||
      `ils_${crypto.randomUUID().slice(0, 12)}`;

    pdfDoc.encrypt({
      userPassword: options.userPassword.trim(),
      ownerPassword: ownerSecret,
      permissions: {
        printing: options.blockPrinting ? false : 'highResolution',
        copying: !options.blockCopying,
        modifying: !options.blockModifying,
        annotating: !options.blockModifying,
        fillingForms: !options.blockModifying,
        documentAssembly: !options.blockModifying,
        contentAccessibility: !options.blockCopying,
      },
    });
  }

  const rawBytes = await pdfDoc.save();
  const cleanBytes = new Uint8Array(rawBytes.byteLength);
  cleanBytes.set(rawBytes);
  return {
    pdfBytes: cleanBytes,
    appliedMaxEdge: maxLongEdge,
    appliedQuality: jpegQuality,
  };
}

function resolveCompressionParams(preset: PdfExportOptions['compression']): {
  maxLongEdge: number;
  jpegQuality: number;
} {
  switch (preset) {
    case 'email':
      return { maxLongEdge: 1100, jpegQuality: 0.62 };
    case 'balanced':
      return { maxLongEdge: 1550, jpegQuality: 0.78 };
    case 'print':
    default:
      return { maxLongEdge: 2400, jpegQuality: 0.92 };
  }
}

async function generatePdfWithSmartCompression(
  reqId: string,
  pages: ExportPageInput[],
  signatures: ExportSignatureAssetInput[],
  options: PdfExportOptions
): Promise<{
  blob: Blob;
  fileName: string;
  durationMs: number;
  originalBytes: number;
  finalBytes: number;
  appliedMaxEdge: number;
  appliedQuality: number;
}> {
  const start = performance.now();
  if (pages.length === 0) {
    throw new Error('Không có trang nào để xuất PDF.');
  }

  const signatureMap = new Map(signatures.map((s) => [s.id, s.blob]));
  // Baseline uncompressed size estimate: raw processed blobs + embedded Unicode font
  const originalBytes =
    pages.reduce((sum, p) => sum + p.processedBlob.size, 0) + 290_000;

  emitProgress(reqId, 'Đang nạp font tiếng Việt Roboto-Regular.ttf...', 0.06);

  let built: BuildPdfResult;

  if (options.compression === 'target-size') {
    const targetMb = Math.max(0.25, options.targetMaxMb ?? 2);
    const targetBytes = Math.round(targetMb * 1024 * 1024);

    const ladder = [
      { maxLongEdge: 1900, jpegQuality: 0.84 },
      { maxLongEdge: 1500, jpegQuality: 0.74 },
      { maxLongEdge: 1180, jpegQuality: 0.62 },
      { maxLongEdge: 920, jpegQuality: 0.5 },
      { maxLongEdge: 740, jpegQuality: 0.38 },
    ];

    // Pick smart starting rung based on compression ratio needed
    const ratio = originalBytes / targetBytes;
    let startIdx = ratio <= 1.2 ? 0 : ratio <= 2.2 ? 1 : ratio <= 4 ? 2 : 3;
    built = await buildSinglePdfBytes({
      pages,
      signatureMap,
      options,
      maxLongEdge: ladder[startIdx].maxLongEdge,
      jpegQuality: ladder[startIdx].jpegQuality,
      onPageProgress: (i, total) =>
        emitProgress(
          reqId,
          `Đang tối ưu dung lượng ≤ ${targetMb} MB (lượt 1 · trang ${i + 1}/${total})...`,
          0.1 + ((i + 1) / total) * 0.45
        ),
    });

    let attempt = 1;
    while (built.pdfBytes.byteLength > targetBytes && startIdx < ladder.length - 1) {
      startIdx += 1;
      attempt += 1;
      const rung = ladder[startIdx];
      built = await buildSinglePdfBytes({
        pages,
        signatureMap,
        options,
        maxLongEdge: rung.maxLongEdge,
        jpegQuality: rung.jpegQuality,
        onPageProgress: (i, total) =>
          emitProgress(
            reqId,
            `Đang nén sâu hơn về ≤ ${targetMb} MB (lượt ${attempt} · trang ${i + 1}/${total})...`,
            0.55 + ((i + 1) / total) * 0.38
          ),
      });
    }
  } else {
    const { maxLongEdge, jpegQuality } = resolveCompressionParams(options.compression);
    built = await buildSinglePdfBytes({
      pages,
      signatureMap,
      options,
      maxLongEdge,
      jpegQuality,
      onPageProgress: (i, total) =>
        emitProgress(
          reqId,
          `Đang đóng gói trang ${i + 1} / ${total}${options.searchable ? ' (Searchable PDF)' : ''}...`,
          0.1 + ((i + 1) / total) * 0.82
        ),
    });
  }

  emitProgress(reqId, 'Đang hoàn tất tệp PDF...', 0.96);
  const blob = new Blob([built.pdfBytes], { type: 'application/pdf' });
  const baseName = sanitizeFileName(options.title, 'tai-lieu-quet');
  const suffix = options.searchable ? '-searchable' : '';

  return {
    blob,
    fileName: `${baseName}${suffix}.pdf`,
    durationMs: Math.round(performance.now() - start),
    originalBytes,
    finalBytes: blob.size,
    appliedMaxEdge: built.appliedMaxEdge,
    appliedQuality: built.appliedQuality,
  };
}

async function splitPdfDocument(
  reqId: string,
  pages: ExportPageInput[],
  signatures: ExportSignatureAssetInput[],
  splitOptions: PdfSplitOptions
): Promise<{
  blob: Blob;
  fileName: string;
  durationMs: number;
  partCount: number;
}> {
  const start = performance.now();
  const plan = buildSplitPlan(splitOptions.mode, pages.length, {
    rangesText: splitOptions.rangesText,
    everyN: splitOptions.everyN,
  });
  if (plan.error || plan.parts.length === 0) {
    throw new Error(plan.error || 'Không có khoảng trang hợp lệ để tách.');
  }

  const signatureMap = new Map(signatures.map((s) => [s.id, s.blob]));
  const { maxLongEdge, jpegQuality } = resolveCompressionParams(
    splitOptions.pdfOptions.compression
  );
  const baseName = sanitizeFileName(splitOptions.pdfOptions.title, 'tai-lieu-tach');

  if (plan.parts.length === 1) {
    const part = plan.parts[0];
    const slicePages = part.indices.map((idx) => pages[idx]);
    const built = await buildSinglePdfBytes({
      pages: slicePages,
      signatureMap,
      options: splitOptions.pdfOptions,
      maxLongEdge,
      jpegQuality,
      onPageProgress: (i, total) =>
        emitProgress(reqId, `Đang cắt trang ${i + 1}/${total}...`, 0.1 + ((i + 1) / total) * 0.82),
    });
    return {
      blob: new Blob([built.pdfBytes], { type: 'application/pdf' }),
      fileName: `${baseName}-${part.fileSuffix}.pdf`,
      durationMs: Math.round(performance.now() - start),
      partCount: 1,
    };
  }

  const { default: JSZip } = await import('jszip');
  const zip = new JSZip();
  for (let pIdx = 0; pIdx < plan.parts.length; pIdx++) {
    const part = plan.parts[pIdx];
    const slicePages = part.indices.map((idx) => pages[idx]);
    emitProgress(
      reqId,
      `Đang tách tệp ${pIdx + 1} / ${plan.parts.length} (${part.label})...`,
      0.08 + (pIdx / plan.parts.length) * 0.8
    );

    const built = await buildSinglePdfBytes({
      pages: slicePages,
      signatureMap,
      options: splitOptions.pdfOptions,
      maxLongEdge,
      jpegQuality,
    });
    zip.file(`${baseName}-${part.fileSuffix}.pdf`, built.pdfBytes);
  }

  emitProgress(reqId, 'Đang nén gói ZIP các tệp PDF đã tách...', 0.92);
  const zipBlob = await zip.generateAsync({
    type: 'blob',
    compression: 'DEFLATE',
    compressionOptions: { level: 6 },
  });

  return {
    blob: zipBlob,
    fileName: `${baseName}-tach-${plan.parts.length}-tep.zip`,
    durationMs: Math.round(performance.now() - start),
    partCount: plan.parts.length,
  };
}

async function exportPagesToImages(
  reqId: string,
  pages: ExportPageInput[],
  signatures: ExportSignatureAssetInput[],
  options: ImageBatchExportOptions
): Promise<{
  blob: Blob;
  fileName: string;
  durationMs: number;
  partCount: number;
}> {
  const start = performance.now();
  if (pages.length === 0) {
    throw new Error('Không có trang nào để xuất ảnh.');
  }

  const signatureMap = new Map(signatures.map((s) => [s.id, s.blob]));
  const mimeType: 'image/jpeg' | 'image/png' =
    options.format === 'png' ? 'image/png' : 'image/jpeg';
  const ext = options.format === 'png' ? 'png' : 'jpg';
  const baseName = sanitizeFileName(options.title, 'trang-quet');

  if (pages.length === 1 && !options.asZip) {
    emitProgress(reqId, `Đang kết xuất ảnh ${ext.toUpperCase()} chất lượng cao...`, 0.4);
    const flat = await renderFlattenedPage({
      page: pages[0],
      signatureMap,
      maxLongEdge: 2400,
      mimeType,
      quality: options.quality,
      bakeSignatures: true,
    });
    return {
      blob: new Blob([flat.bytes], { type: flat.mimeType }),
      fileName: `${baseName}-trang-01.${ext}`,
      durationMs: Math.round(performance.now() - start),
      partCount: 1,
    };
  }

  const { default: JSZip } = await import('jszip');
  const zip = new JSZip();
  for (let i = 0; i < pages.length; i++) {
    emitProgress(
      reqId,
      `Đang xuất ảnh ${i + 1} / ${pages.length} (${ext.toUpperCase()})...`,
      0.08 + ((i + 1) / pages.length) * 0.8
    );
    const flat = await renderFlattenedPage({
      page: pages[i],
      signatureMap,
      maxLongEdge: 2400,
      mimeType,
      quality: options.quality,
      bakeSignatures: true,
    });
    zip.file(`${baseName}-trang-${String(i + 1).padStart(2, '0')}.${ext}`, flat.bytes);
  }

  emitProgress(reqId, 'Đang đóng gói bộ ảnh ZIP...', 0.92);
  const zipBlob = await zip.generateAsync({
    type: 'blob',
    compression: 'DEFLATE',
    compressionOptions: { level: 5 },
  });

  return {
    blob: zipBlob,
    fileName: `${baseName}-${pages.length}-anh-${ext}.zip`,
    durationMs: Math.round(performance.now() - start),
    partCount: pages.length,
  };
}

/**
 * Groups raw OCR lines into clean document paragraphs for Word (.docx) export:
 * preserves blank-line breaks, list bullets/numbering, and standalone headings while
 * keeping multi-line sentences flowing neatly.
 */
function groupOcrTextIntoParagraphs(rawText: string): Array<{ text: string; isHeading: boolean }> {
  const lines = rawText.split(/\r?\n/);
  const paragraphs: Array<{ text: string; isHeading: boolean }> = [];
  let buffer: string[] = [];

  const flush = () => {
    if (buffer.length === 0) return;
    const joined = buffer.join(' ').replace(/\s+/g, ' ').trim();
    if (joined) {
      const letters = joined.replace(/[^a-zA-Z\u00C0-\u1EF9]/g, '');
      const isUpperHeading =
        buffer.length === 1 &&
        joined.length >= 4 &&
        joined.length <= 72 &&
        letters.length >= 4 &&
        letters === letters.toUpperCase();
      paragraphs.push({ text: joined, isHeading: isUpperHeading });
    }
    buffer = [];
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flush();
      continue;
    }

    const isListStart = /^([-•*+]|(\d+|[a-zA-Z])[.)])\s+/.test(trimmed);
    if (isListStart) {
      flush();
      buffer.push(trimmed);
      continue;
    }

    const letters = trimmed.replace(/[^a-zA-Z\u00C0-\u1EF9]/g, '');
    const isStandaloneUpper =
      trimmed.length <= 72 && letters.length >= 4 && letters === letters.toUpperCase();
    if (isStandaloneUpper) {
      flush();
      paragraphs.push({ text: trimmed, isHeading: true });
      continue;
    }

    buffer.push(trimmed);
    // Split paragraph naturally after terminal punctuation on a short line
    if (/[.!?:;]$/.test(trimmed) && trimmed.length < 62) {
      flush();
    }
  }
  flush();
  return paragraphs;
}

async function generateDocx(
  reqId: string,
  pages: ExportPageInput[],
  signatures: ExportSignatureAssetInput[],
  options: DocxExportOptions
): Promise<{ blob: Blob; fileName: string; durationMs: number }> {
  const start = performance.now();
  if (pages.length === 0) {
    throw new Error('Không có trang nào để xuất Word (.docx).');
  }

  emitProgress(reqId, 'Đang nạp bộ xuất Microsoft Word (.docx)...', 0.06);
  const {
    AlignmentType,
    Document,
    Footer,
    Header,
    HeadingLevel,
    ImageRun,
    Packer,
    PageBreak,
    PageNumber,
    Paragraph,
    TextRun,
  } = await import('docx');

  const signatureMap = new Map(signatures.map((s) => [s.id, s.blob]));
  emitProgress(reqId, 'Đang dựng cấu trúc tài liệu Word (.docx)...', 0.12);

  const children: InstanceType<typeof Paragraph>[] = [];

  for (let i = 0; i < pages.length; i++) {
    const page = pages[i];
    emitProgress(
      reqId,
      `Đang thêm trang ${i + 1} / ${pages.length} vào tệp Word...`,
      0.15 + ((i + 0.5) / pages.length) * 0.72
    );

    if (i > 0) {
      children.push(new Paragraph({ children: [new PageBreak()] }));
    }

    if (i === 0 && options.title.trim()) {
      children.push(
        new Paragraph({
          heading: HeadingLevel.HEADING_1,
          spacing: { after: 180 },
          children: [
            new TextRun({
              text: options.title.trim(),
              bold: true,
              font: 'Roboto',
              size: 28,
            }),
          ],
        })
      );
    }

    if (options.mode === 'text-and-images' || options.mode === 'images-only') {
      const flat = await renderFlattenedPage({
        page,
        signatureMap,
        maxLongEdge: 1800,
        mimeType: 'image/jpeg',
        quality: 0.9,
        bakeSignatures: true,
      });

      const maxW = 580;
      const maxH = options.mode === 'text-and-images' ? 520 : 760;
      const srcW = Math.max(1, flat.width || page.width || 1200);
      const srcH = Math.max(1, flat.height || page.height || 1600);
      const scale = Math.min(maxW / srcW, maxH / srcH, 1);

      children.push(
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 200 },
          children: [
            new ImageRun({
              type: flat.mimeType === 'image/png' ? 'png' : 'jpg',
              data: flat.bytes,
              transformation: {
                width: Math.max(40, Math.round(srcW * scale)),
                height: Math.max(40, Math.round(srcH * scale)),
              },
            }),
          ],
        })
      );
    }

    if (options.mode === 'text-and-images' || options.mode === 'text-only') {
      const textContent = (page.editedText ?? page.ocrResult?.fullText ?? '').trim();
      if (textContent) {
        const grouped = groupOcrTextIntoParagraphs(textContent);
        for (const para of grouped) {
          children.push(
            new Paragraph({
              spacing: { before: para.isHeading ? 120 : 0, after: 120, line: 276 },
              children: [
                new TextRun({
                  text: para.text,
                  bold: para.isHeading,
                  font: 'Roboto',
                  size: para.isHeading ? 24 : 22,
                }),
              ],
            })
          );
        }
      } else {
        children.push(
          new Paragraph({
            spacing: { after: 120 },
            children: [
              new TextRun({
                text: '(Chưa có dữ liệu văn bản OCR cho trang này)',
                italics: true,
                color: '64748B',
                font: 'Roboto',
                size: 20,
              }),
            ],
          })
        );
      }
    }
  }

  emitProgress(reqId, 'Đang nén tệp Word (.docx)...', 0.92);

  const doc = new Document({
    creator: 'I Love Scan',
    title: options.title || 'Tài liệu quét I Love Scan',
    sections: [
      {
        headers: options.includeHeaderFooter
          ? {
              default: new Header({
                children: [
                  new Paragraph({
                    alignment: AlignmentType.RIGHT,
                    children: [
                      new TextRun({
                        text: options.title || 'I Love Scan',
                        size: 18,
                        color: '64748B',
                        font: 'Roboto',
                      }),
                    ],
                  }),
                ],
              }),
            }
          : undefined,
        footers: options.includeHeaderFooter
          ? {
              default: new Footer({
                children: [
                  new Paragraph({
                    alignment: AlignmentType.CENTER,
                    children: [
                      new TextRun({ text: 'Trang ', size: 18, color: '64748B', font: 'Roboto' }),
                      new TextRun({
                        children: [PageNumber.CURRENT],
                        size: 18,
                        color: '64748B',
                        font: 'Roboto',
                      }),
                      new TextRun({ text: ' / ', size: 18, color: '64748B', font: 'Roboto' }),
                      new TextRun({
                        children: [PageNumber.TOTAL_PAGES],
                        size: 18,
                        color: '64748B',
                        font: 'Roboto',
                      }),
                    ],
                  }),
                ],
              }),
            }
          : undefined,
        children,
      },
    ],
  });

  const blob = await Packer.toBlob(doc);
  const baseName = sanitizeFileName(options.title, 'tai-lieu-quet');
  return {
    blob,
    fileName: `${baseName}.docx`,
    durationMs: Math.round(performance.now() - start),
  };
}

self.onmessage = async (event: MessageEvent<ExportRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'export-pdf') {
      const result = await generatePdfWithSmartCompression(
        req.id,
        req.payload.pages,
        req.payload.signatures,
        req.payload.options
      );
      const msg: ExportMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        blob: result.blob,
        fileName: result.fileName,
        durationMs: result.durationMs,
        originalBytes: result.originalBytes,
        finalBytes: result.finalBytes,
        appliedMaxEdge: result.appliedMaxEdge,
        appliedQuality: result.appliedQuality,
      };
      self.postMessage(msg);
    } else if (req.type === 'split-pdf') {
      const result = await splitPdfDocument(
        req.id,
        req.payload.pages,
        req.payload.signatures,
        req.payload.options
      );
      const msg: ExportMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        blob: result.blob,
        fileName: result.fileName,
        durationMs: result.durationMs,
        partCount: result.partCount,
      };
      self.postMessage(msg);
    } else if (req.type === 'export-images') {
      const result = await exportPagesToImages(
        req.id,
        req.payload.pages,
        req.payload.signatures,
        req.payload.options
      );
      const msg: ExportMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        blob: result.blob,
        fileName: result.fileName,
        durationMs: result.durationMs,
        partCount: result.partCount,
      };
      self.postMessage(msg);
    } else if (req.type === 'export-docx') {
      const result = await generateDocx(
        req.id,
        req.payload.pages,
        req.payload.signatures,
        req.payload.options
      );
      const msg: ExportMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        blob: result.blob,
        fileName: result.fileName,
        durationMs: result.durationMs,
      };
      self.postMessage(msg);
    }
  } catch (err) {
    const msg: ExportMessage = {
      id: req.id,
      kind: 'result',
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
};
