import { getDeviceProfile } from '../../core/deviceProfile';
import type {
  DocxExportOptions,
  ImageBatchExportOptions,
  PdfExportOptions,
  PdfSplitOptions,
} from '../../types/scanner';
import type {
  ExportMessage,
  ExportPageInput,
  ExportRequest,
  ExportSignatureAssetInput,
} from '../../types/workers';
import { releaseCanvas } from '../../utils/canvasMemory';
import { formatVietnameseError } from '../../utils/errorMessages';
import { drawRedactionRectsOnCanvas } from '../../utils/flattenAnnotations';
import {
  cloneToDetachedBlob,
  decodeBlobToHtmlImage,
  supportsReliableWorkerOffscreenCanvas,
} from '../../utils/imageDecode';
import { TaskQueue } from '../../utils/serialQueue';

/**
 * Fallback main-thread True Pixel Redaction & resize flattener for WebKit/Safari
 * environments where Worker OffscreenCanvas / createImageBitmap is unreliable.
 * Heavy PDF/DOCX/ZIP assembly still executes 100% inside `export.worker.ts`.
 */
async function preFlattenPagesForWebKit(
  pages: ExportPageInput[],
  signatures: ExportSignatureAssetInput[],
  options: { maxLongEdge: number; mimeType: 'image/jpeg' | 'image/png'; quality: number; bakeSignatures: boolean }
): Promise<ExportPageInput[]> {
  if (supportsReliableWorkerOffscreenCanvas() || typeof document === 'undefined') {
    return pages;
  }
  const sigMap = new Map(signatures.map((s) => [s.id, s.blob]));
  const result: ExportPageInput[] = [];

  for (const page of pages) {
    const { blob: detachedBlob } = await cloneToDetachedBlob(
      page.processedBlob,
      page.processedBlob.type || 'image/jpeg'
    );
    const unbakedRedactions = (page.redactions ?? []).filter((r) => !r.baked);
    const unbakedAnnotations = (page.annotations ?? []).filter((a) => !a.baked);
    const hasRedactions = unbakedRedactions.length > 0;
    const hasAnnotations = Boolean(options.bakeSignatures && unbakedAnnotations.length > 0);
    const longEdge = Math.max(page.width || 1, page.height || 1);
    const needsWork =
      hasRedactions ||
      hasAnnotations ||
      longEdge > options.maxLongEdge ||
      (options.mimeType === 'image/png' && !detachedBlob.type.includes('png')) ||
      (options.mimeType === 'image/jpeg' && !detachedBlob.type.includes('jpeg'));

    if (!needsWork) {
      result.push({ ...page, processedBlob: detachedBlob });
      continue;
    }

    const img = await decodeBlobToHtmlImage(detachedBlob);
    const canvas = document.createElement('canvas');
    try {
      const natW = img.naturalWidth || page.width || 1200;
      const natH = img.naturalHeight || page.height || 1600;
      const scale =
        Math.max(natW, natH) > options.maxLongEdge
          ? options.maxLongEdge / Math.max(natW, natH)
          : 1;
      const outW = Math.max(32, Math.round(natW * scale));
      const outH = Math.max(32, Math.round(natH * scale));
      canvas.width = outW;
      canvas.height = outH;
      const ctx = canvas.getContext('2d', { willReadFrequently: hasRedactions });
      if (!ctx) {
        result.push({ ...page, processedBlob: detachedBlob });
        continue;
      }
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, outW, outH);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, outW, outH);

      if (unbakedRedactions.length > 0) {
        drawRedactionRectsOnCanvas(ctx, unbakedRedactions, outW, outH);
      }

      if (options.bakeSignatures && unbakedAnnotations.length > 0) {
        for (const ann of unbakedAnnotations) {
          const sigBlob = sigMap.get(ann.signatureId);
          if (!sigBlob) continue;
          const sigImg = await decodeBlobToHtmlImage(sigBlob);
          const ax = ann.x * outW;
          const ay = ann.y * outH;
          const aw = ann.width * outW;
          const ah = ann.height * outH;
          ctx.save();
          ctx.globalAlpha = Math.max(0.05, Math.min(1, ann.opacity));
          ctx.translate(ax + aw / 2, ay + ah / 2);
          ctx.rotate((ann.rotation * Math.PI) / 180);
          ctx.drawImage(sigImg, -aw / 2, -ah / 2, aw, ah);
          ctx.restore();
        }
      }

      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), options.mimeType, options.quality)
      );
      if (blob) {
        const { blob: detachedOut } = await cloneToDetachedBlob(blob, options.mimeType);
        result.push({
          ...page,
          processedBlob: detachedOut,
          width: outW,
          height: outH,
          redactions: (page.redactions ?? []).map((r) => ({ ...r, baked: true })),
          annotations: options.bakeSignatures
            ? (page.annotations ?? []).map((a) => ({ ...a, baked: true }))
            : page.annotations,
        });
      } else {
        result.push({ ...page, processedBlob: detachedBlob });
      }
    } finally {
      releaseCanvas(canvas);
    }
  }
  return result;
}

export interface ExportProgressCallback {
  (progress: { status: string; progress: number }): void;
}

export interface ExportOutput {
  blob: Blob;
  fileName: string;
  durationMs: number;
  originalBytes?: number;
  finalBytes?: number;
  partCount?: number;
  appliedMaxEdge?: number;
  appliedQuality?: number;
}

interface PendingExport {
  resolve: (result: ExportOutput) => void;
  reject: (err: Error) => void;
  onProgress?: ExportProgressCallback;
}

class ExportWorkerClient {
  private worker: Worker | null = null;
  private seq = 0;
  private readonly pending = new Map<string, PendingExport>();
  private readonly queue = new TaskQueue(1);
  private idleTimer: ReturnType<typeof setTimeout> | null = null;

  get isWorkerAlive(): boolean {
    return this.worker !== null;
  }

  private clearIdleTimer(): void {
    if (this.idleTimer !== null) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
  }

  private scheduleIdleTerminate(): void {
    this.clearIdleTimer();
    const { workerIdleTerminateMs } = getDeviceProfile();
    if (workerIdleTerminateMs <= 0 || this.pending.size > 0) return;

    // Auto-terminate heavy PDF/DOCX/ZIP Export worker after 20s idle on Mobile to reclaim RAM
    this.idleTimer = setTimeout(() => {
      if (this.pending.size === 0 && this.worker) {
        this.terminate();
      }
    }, workerIdleTerminateMs);
  }

  private getWorker(): Worker {
    this.clearIdleTimer();
    if (!this.worker) {
      this.worker = new Worker(
        new URL('../../workers/export.worker.ts', import.meta.url),
        { type: 'module' }
      );
      this.worker.onmessage = (event: MessageEvent<ExportMessage>) => {
        const msg = event.data;
        const entry = this.pending.get(msg.id);
        if (!entry) return;

        if (msg.kind === 'progress') {
          entry.onProgress?.({ status: msg.status, progress: msg.progress });
          return;
        }

        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve({
            blob: msg.blob,
            fileName: msg.fileName,
            durationMs: msg.durationMs,
            originalBytes: msg.originalBytes,
            finalBytes: msg.finalBytes,
            partCount: msg.partCount,
            appliedMaxEdge: msg.appliedMaxEdge,
            appliedQuality: msg.appliedQuality,
          });
        } else {
          entry.reject(new Error(formatVietnameseError(msg.error)));
        }
        this.scheduleIdleTerminate();
      };
      this.worker.onerror = (err) => {
        const error = new Error(formatVietnameseError(err.message || 'Export worker error'));
        for (const [, entry] of this.pending) {
          entry.reject(error);
        }
        this.pending.clear();
        this.scheduleIdleTerminate();
      };
    }
    return this.worker;
  }

  private dispatch(
    req: ExportRequest,
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    return this.queue.enqueue(() => {
      const worker = this.getWorker();
      return new Promise<ExportOutput>((resolve, reject) => {
        this.pending.set(req.id, { resolve, reject, onProgress });
        worker.postMessage(req);
      });
    });
  }

  async exportPdf(
    pages: ExportPageInput[],
    options: PdfExportOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    const maxLongEdge =
      options.compression === 'email' ? 1200 : options.compression === 'balanced' ? 1650 : 2400;
    const quality =
      options.compression === 'email' ? 0.68 : options.compression === 'balanced' ? 0.82 : 0.92;
    const prepared = await preFlattenPagesForWebKit(pages, signatures, {
      maxLongEdge,
      mimeType: 'image/jpeg',
      quality,
      bakeSignatures: false,
    });
    return this.dispatch(
      {
        id: `exp_pdf_${++this.seq}`,
        type: 'export-pdf',
        payload: { pages: prepared, signatures, options },
      },
      onProgress
    );
  }

  async splitPdf(
    pages: ExportPageInput[],
    options: PdfSplitOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    const prepared = await preFlattenPagesForWebKit(pages, signatures, {
      maxLongEdge: 1800,
      mimeType: 'image/jpeg',
      quality: 0.85,
      bakeSignatures: false,
    });
    return this.dispatch(
      {
        id: `exp_split_${++this.seq}`,
        type: 'split-pdf',
        payload: { pages: prepared, signatures, options },
      },
      onProgress
    );
  }

  async exportImages(
    pages: ExportPageInput[],
    options: ImageBatchExportOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    const prepared = await preFlattenPagesForWebKit(pages, signatures, {
      maxLongEdge: 2400,
      mimeType: options.format === 'png' ? 'image/png' : 'image/jpeg',
      quality: options.quality,
      bakeSignatures: true,
    });
    return this.dispatch(
      {
        id: `exp_img_${++this.seq}`,
        type: 'export-images',
        payload: { pages: prepared, signatures, options },
      },
      onProgress
    );
  }

  async exportDocx(
    pages: ExportPageInput[],
    options: DocxExportOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    const prepared = await preFlattenPagesForWebKit(pages, signatures, {
      maxLongEdge: 1600,
      mimeType: 'image/jpeg',
      quality: 0.86,
      bakeSignatures: true,
    });
    return this.dispatch(
      {
        id: `exp_docx_${++this.seq}`,
        type: 'export-docx',
        payload: { pages: prepared, signatures, options },
      },
      onProgress
    );
  }

  terminate(): void {
    this.clearIdleTimer();
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
      for (const [, entry] of this.pending) {
        entry.reject(new Error('Export Worker đã được giải phóng RAM tạm.'));
      }
      this.pending.clear();
    }
  }
}

export const exportClient = new ExportWorkerClient();
