import type { DocxExportOptions, PdfExportOptions } from '../../types/scanner';
import type { ExportMessage, ExportPageInput, ExportRequest } from '../../types/workers';

export interface ExportProgressCallback {
  (progress: { status: string; progress: number }): void;
}

export interface ExportOutput {
  blob: Blob;
  fileName: string;
  durationMs: number;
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

  private getWorker(): Worker {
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
          });
        } else {
          entry.reject(new Error(msg.error));
        }
      };
      this.worker.onerror = (err) => {
        const error = new Error(err.message || 'Export worker error');
        for (const [, entry] of this.pending) {
          entry.reject(error);
        }
        this.pending.clear();
      };
    }
    return this.worker;
  }

  exportPdf(
    pages: ExportPageInput[],
    options: PdfExportOptions,
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    const id = `exp_pdf_${++this.seq}`;
    const worker = this.getWorker();
    return new Promise<ExportOutput>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      const req: ExportRequest = {
        id,
        type: 'export-pdf',
        payload: { pages, options },
      };
      worker.postMessage(req);
    });
  }

  exportDocx(
    pages: ExportPageInput[],
    options: DocxExportOptions,
    onProgress?: ExportProgressCallback
  ): Promise<ExportOutput> {
    const id = `exp_docx_${++this.seq}`;
    const worker = this.getWorker();
    return new Promise<ExportOutput>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      const req: ExportRequest = {
        id,
        type: 'export-docx',
        payload: { pages, options },
      };
      worker.postMessage(req);
    });
  }
}

export const exportClient = new ExportWorkerClient();

