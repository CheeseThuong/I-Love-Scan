import type { OcrLanguage, OcrResult } from '../../types/scanner';
import type { OcrMessage, OcrRequest } from '../../types/workers';

export interface OcrProgressCallback {
  (progress: { status: string; progress: number }): void;
}

interface PendingOcr {
  resolve: (result: OcrResult) => void;
  reject: (err: Error) => void;
  onProgress?: OcrProgressCallback;
}

class OcrWorkerClient {
  private worker: Worker | null = null;
  private seq = 0;
  private readonly pending = new Map<string, PendingOcr>();

  private getWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(
        new URL('../../workers/ocr.worker.ts', import.meta.url),
        { type: 'module' }
      );
      this.worker.onmessage = (event: MessageEvent<OcrMessage>) => {
        const msg = event.data;
        const entry = this.pending.get(msg.id);
        if (!entry) return;

        if (msg.kind === 'progress') {
          entry.onProgress?.({ status: msg.status, progress: msg.progress });
          return;
        }

        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.data);
        } else {
          entry.reject(new Error(msg.error));
        }
      };
      this.worker.onerror = (err) => {
        const error = new Error(err.message || 'OCR worker error');
        for (const [, entry] of this.pending) {
          entry.reject(error);
        }
        this.pending.clear();
      };
    }
    return this.worker;
  }

  recognize(
    blob: Blob,
    language: OcrLanguage,
    onProgress?: OcrProgressCallback,
    engine: 'tesseract' | 'paddle-onnx' = 'tesseract'
  ): Promise<OcrResult> {
    const id = `ocr_${++this.seq}`;
    const worker = this.getWorker();

    return new Promise<OcrResult>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      const req: OcrRequest = {
        id,
        type: 'recognize',
        payload: { blob, language, engine },
      };
      worker.postMessage(req);
    });
  }

  terminate(): void {
    if (this.worker) {
      this.worker.postMessage({ id: 'term', type: 'terminate' } satisfies OcrRequest);
      this.worker.terminate();
      this.worker = null;
      this.pending.clear();
    }
  }
}

export const ocrClient = new OcrWorkerClient();

