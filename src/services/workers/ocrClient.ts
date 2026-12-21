import type { OcrLanguage } from '../../types/scanner';
import type { OcrMessage, OcrRequest, OcrStage } from '../../types/workers';
import type { OcrRecognizeOutput } from '../ocr/IOcrEngine';

export interface OcrProgressUpdate {
  stage: OcrStage;
  status: string;
  progress: number;
  fromCache?: boolean;
  loadedBytes?: number;
  totalBytes?: number;
}

export interface OcrProgressCallback {
  (progress: OcrProgressUpdate): void;
}

export interface OcrClientRecognizeOptions {
  autoOrient?: boolean;
  engine?: 'tesseract' | 'paddle-onnx';
  onProgress?: OcrProgressCallback;
}

interface PendingOcr {
  resolve: (output: OcrRecognizeOutput) => void;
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
          entry.onProgress?.({
            stage: msg.stage,
            status: msg.status,
            progress: msg.progress,
            fromCache: msg.fromCache,
            loadedBytes: msg.loadedBytes,
            totalBytes: msg.totalBytes,
          });
          return;
        }

        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve({
            result: msg.data,
            rotatedBlob: msg.rotatedBlob,
            rotatedThumbnailBlob: msg.rotatedThumbnailBlob,
          });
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
    options?: OcrClientRecognizeOptions
  ): Promise<OcrRecognizeOutput> {
    const id = `ocr_${++this.seq}`;
    const worker = this.getWorker();

    return new Promise<OcrRecognizeOutput>((resolve, reject) => {
      this.pending.set(id, {
        resolve,
        reject,
        onProgress: options?.onProgress,
      });
      const req: OcrRequest = {
        id,
        type: 'recognize',
        payload: {
          blob,
          language,
          autoOrient: options?.autoOrient ?? true,
          engine: options?.engine ?? 'tesseract',
        },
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
