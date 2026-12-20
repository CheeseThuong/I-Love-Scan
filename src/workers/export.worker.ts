/// <reference lib="webworker" />

import { PDFDocument, rgb, degrees, type PDFFont } from 'pdf-lib';
import fontkit from '@pdf-lib/fontkit';
import {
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
} from 'docx';
import type { DocxExportOptions, PdfExportOptions } from '../types/scanner';
import type { ExportMessage, ExportPageInput, ExportRequest } from '../types/workers';
import { sanitizeFileName } from '../utils/format';

declare const self: DedicatedWorkerGlobalScope;

let cachedRobotoBytes: Uint8Array | null = null;

/**
 * Engineering Rule 4 (Vietnamese Unicode in PDF):
 * Always fetch and embed local public/fonts/Roboto-Regular.ttf with @pdf-lib/fontkit
 * before writing any text (Watermark, page numbers, Searchable PDF hidden text layer).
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

function sanitizePdfText(font: PDFFont, rawText: string): string {
  const cleaned = rawText
    .normalize('NFC')
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\uFFFD]/g, '')
    .trim();
  if (!cleaned) return '';

  // Fast path: full string encodable by Roboto-Regular.ttf
  try {
    font.encodeText(cleaned);
    return cleaned;
  } catch {
    // Filter out only exotic symbols unsupported by the font, preserving all Vietnamese/Latin text
    let safe = '';
    for (const ch of cleaned) {
      try {
        font.encodeText(ch);
        safe += ch;
      } catch {
        // skip unencodable glyph
      }
    }
    return safe.trim();
  }
}

function getPageDimensionsPt(
  pageSize: PdfExportOptions['pageSize'],
  imgW: number,
  imgH: number
): { pageW: number; pageH: number } {
  const isLandscape = imgW > imgH * 1.05;
  if (pageSize === 'a4') {
    return isLandscape ? { pageW: 841.89, pageH: 595.28 } : { pageW: 595.28, pageH: 841.89 };
  }
  if (pageSize === 'letter') {
    return isLandscape ? { pageW: 792, pageH: 612 } : { pageW: 612, pageH: 792 };
  }
  // 'fit': map image cleanly around ~150 DPI into PDF points (72 pt/in)
  const scale = 72 / 150;
  return {
    pageW: Math.max(200, imgW * scale),
    pageH: Math.max(200, imgH * scale),
  };
}

function emitProgress(id: string, status: string, progress: number): void {
  const msg: ExportMessage = { id, kind: 'progress', status, progress };
  self.postMessage(msg);
}

async function generatePdf(
  reqId: string,
  pages: ExportPageInput[],
  options: PdfExportOptions
): Promise<{ blob: Blob; fileName: string; durationMs: number }> {
  const start = performance.now();
  if (pages.length === 0) {
    throw new Error('Không có trang nào để xuất PDF.');
  }

  emitProgress(reqId, 'Đang nạp font tiếng Việt Roboto-Regular.ttf...', 0.08);
  const fontBytes = await loadVietnameseFontBytes();

  const pdfDoc = await PDFDocument.create();
  // Engineering Rule 4: ALWAYS register @pdf-lib/fontkit & embed Vietnamese TTF font
  pdfDoc.registerFontkit(fontkit);
  const viFont = await pdfDoc.embedFont(fontBytes, { subset: true });

  pdfDoc.setTitle(options.title || 'Tài liệu quét I Love Scan');
  pdfDoc.setCreator('I Love Scan (Offline-First PWA)');
  pdfDoc.setProducer('pdf-lib + @pdf-lib/fontkit');

  const safeWatermark = options.watermarkText.trim()
    ? sanitizePdfText(viFont, options.watermarkText.trim())
    : '';

  for (let i = 0; i < pages.length; i++) {
    const pageItem = pages[i];
    emitProgress(
      reqId,
      `Đang đóng gói trang ${i + 1} / ${pages.length}${options.searchable ? ' (Searchable PDF)' : ''}...`,
      0.12 + ((i + 0.5) / pages.length) * 0.78
    );

    const imgBytes = new Uint8Array(await pageItem.processedBlob.arrayBuffer());
    const mime = pageItem.processedBlob.type.toLowerCase();
    const embeddedImg =
      mime.includes('png')
        ? await pdfDoc.embedPng(imgBytes)
        : await pdfDoc.embedJpg(imgBytes);

    const imgW = embeddedImg.width || pageItem.width || 1200;
    const imgH = embeddedImg.height || pageItem.height || 1600;
    const { pageW, pageH } = getPageDimensionsPt(options.pageSize, imgW, imgH);

    const pdfPage = pdfDoc.addPage([pageW, pageH]);

    const bottomReserve = options.showPageNumbers ? 26 : 0;
    const margin = options.pageSize === 'fit' ? 0 : 18;
    const availW = Math.max(50, pageW - margin * 2);
    const availH = Math.max(50, pageH - margin * 2 - bottomReserve);

    const fitScale = Math.min(availW / imgW, availH / imgH);
    const drawW = imgW * fitScale;
    const drawH = imgH * fitScale;
    const offsetX = (pageW - drawW) / 2;
    const offsetY = bottomReserve + (pageH - bottomReserve - drawH) / 2;

    // 1. Draw scanned document image first
    pdfPage.drawImage(embeddedImg, {
      x: offsetX,
      y: offsetY,
      width: drawW,
      height: drawH,
    });

    // 2. Searchable PDF: draw invisible (opacity: 0) Vietnamese Unicode text layer aligned over exact OCR word boxes
    if (options.searchable) {
      const ocr = pageItem.ocrResult;
      if (ocr && ocr.words.length > 0) {
        const srcW = Math.max(1, ocr.imageWidth || imgW);
        const srcH = Math.max(1, ocr.imageHeight || imgH);

        for (const word of ocr.words) {
          const text = sanitizePdfText(viFont, word.text);
          if (!text) continue;

          const boxW = ((word.bbox.x1 - word.bbox.x0) / srcW) * drawW;
          const boxH = ((word.bbox.y1 - word.bbox.y0) / srcH) * drawH;
          if (boxW <= 1 || boxH <= 1) continue;

          const pdfX = offsetX + (word.bbox.x0 / srcW) * drawW;
          const pdfY = offsetY + drawH - (word.bbox.y1 / srcH) * drawH;

          // Compute exact font size that fits inside OCR bounding box height & width
          let fontSize = Math.max(4, Math.min(72, boxH * 0.88));
          const naturalWidth = viFont.widthOfTextAtSize(text, fontSize);
          if (naturalWidth > boxW * 1.15 && naturalWidth > 0) {
            fontSize = Math.max(3, fontSize * (boxW / naturalWidth));
          }

          try {
            pdfPage.drawText(text, {
              x: pdfX,
              y: pdfY + boxH * 0.12,
              size: fontSize,
              font: viFont,
              color: rgb(0, 0, 0),
              opacity: 0,
            });
          } catch {
            // Skip anomalous word without interrupting PDF export
          }
        }
      } else if (pageItem.editedText?.trim()) {
        // Fallback when user supplied/edited plain text without word bounding boxes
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

    // 3. Vietnamese Unicode Diagonal Watermark
    if (safeWatermark) {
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
        color: rgb(0.35, 0.39, 0.52),
        opacity: Math.max(0.05, Math.min(0.6, options.watermarkOpacity)),
        rotate: degrees(38),
      });
    }

    // 4. Vietnamese Unicode Page Numbers (e.g., "Trang 1 / 5")
    if (options.showPageNumbers) {
      const prefix = options.pageNumberPrefix.trim() || 'Trang';
      const label = sanitizePdfText(viFont, `${prefix} ${i + 1} / ${pages.length}`);
      if (label) {
        const fontSize = 9.5;
        const labelW = viFont.widthOfTextAtSize(label, fontSize);
        pdfPage.drawText(label, {
          x: (pageW - labelW) / 2,
          y: 10,
          size: fontSize,
          font: viFont,
          color: rgb(0.35, 0.4, 0.48),
        });
      }
    }
  }

  emitProgress(reqId, 'Đang hoàn tất tệp PDF...', 0.94);
  const pdfBytes = await pdfDoc.save();
  // Create a clean ArrayBuffer-backed Uint8Array for strict Blob compatibility
  const cleanBytes = new Uint8Array(pdfBytes.byteLength);
  cleanBytes.set(pdfBytes);
  const blob = new Blob([cleanBytes], { type: 'application/pdf' });

  const baseName = sanitizeFileName(options.title, 'tai-lieu-quet');
  const suffix = options.searchable ? '-searchable' : '';
  return {
    blob,
    fileName: `${baseName}${suffix}.pdf`,
    durationMs: Math.round(performance.now() - start),
  };
}

async function generateDocx(
  reqId: string,
  pages: ExportPageInput[],
  options: DocxExportOptions
): Promise<{ blob: Blob; fileName: string; durationMs: number }> {
  const start = performance.now();
  if (pages.length === 0) {
    throw new Error('Không có trang nào để xuất Word (.docx).');
  }

  emitProgress(reqId, 'Đang dựng cấu trúc tài liệu Word (.docx)...', 0.1);

  const children: Paragraph[] = [
    new Paragraph({
      text: options.title || 'Tài liệu quét I Love Scan',
      heading: HeadingLevel.HEADING_1,
      spacing: { after: 240 },
    }),
  ];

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

    children.push(
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        spacing: { before: 120, after: 140 },
        children: [
          new TextRun({
            text: `Trang ${i + 1}`,
            bold: true,
            font: 'Roboto',
          }),
        ],
      })
    );

    if (options.mode === 'text-and-images' || options.mode === 'images-only') {
      const imgBuffer = await page.processedBlob.arrayBuffer();
      const mime = page.processedBlob.type.toLowerCase();
      const imgType: 'jpg' | 'png' = mime.includes('png') ? 'png' : 'jpg';

      // Fit scanned page nicely inside A4 printable width (~580px at 96 DPI)
      const maxW = 580;
      const maxH = 760;
      const srcW = Math.max(1, page.width || 1200);
      const srcH = Math.max(1, page.height || 1600);
      const scale = Math.min(maxW / srcW, maxH / srcH, 1);

      children.push(
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 200 },
          children: [
            new ImageRun({
              type: imgType,
              data: new Uint8Array(imgBuffer),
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
        const textLines = textContent.split(/\r?\n/);
        for (const line of textLines) {
          children.push(
            new Paragraph({
              spacing: { after: 100 },
              children: [
                new TextRun({
                  text: line,
                  font: 'Roboto',
                  size: 22, // 11pt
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
                      new TextRun({ children: [PageNumber.CURRENT], size: 18, color: '64748B', font: 'Roboto' }),
                      new TextRun({ text: ' / ', size: 18, color: '64748B', font: 'Roboto' }),
                      new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 18, color: '64748B', font: 'Roboto' }),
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
      const result = await generatePdf(req.id, req.payload.pages, req.payload.options);
      const msg: ExportMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        blob: result.blob,
        fileName: result.fileName,
        durationMs: result.durationMs,
      };
      self.postMessage(msg);
    } else if (req.type === 'export-docx') {
      const result = await generateDocx(req.id, req.payload.pages, req.payload.options);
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
