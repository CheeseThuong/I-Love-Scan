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
import { TaskQueue } from '../../utils/serialQueue';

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
          entry.reject(new Error(msg.error));
        }
        this.scheduleIdleTerminate();
      };
      this.worker.onerror = (err) => {
        const error = new Error(err.message || 'Export worker error');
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

  exportPdf(
    pages: ExportPageInput[],
    options: PdfExportOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    return this.dispatch(
      {
        id: `exp_pdf_${++this.seq}`,
        type: 'export-pdf',
        payload: { pages, signatures, options },
      },
      onProgress
    );
  }

  splitPdf(
    pages: ExportPageInput[],
    options: PdfSplitOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    return this.dispatch(
      {
        id: `exp_split_${++this.seq}`,
        type: 'split-pdf',
        payload: { pages, signatures, options },
      },
      onProgress
    );
  }

  exportImages(
    pages: ExportPageInput[],
    options: ImageBatchExportOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    return this.dispatch(
      {
        id: `exp_img_${++this.seq}`,
        type: 'export-images',
        payload: { pages, signatures, options },
      },
      onProgress
    );
  }

  exportDocx(
    pages: ExportPageInput[],
    options: DocxExportOptions,
    signatures: ExportSignatureAssetInput[] = [],
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    return this.dispatch(
      {
        id: `exp_docx_${++this.seq}`,
        type: 'export-docx',
        payload: { pages, signatures, options },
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
