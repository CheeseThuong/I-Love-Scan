import { getDeviceProfile } from '../../core/deviceProfile';
import type { OcrLanguage } from '../../types/scanner';
import type {
  OcrMessage,
  OcrRequest,
  OcrStage,
  TransferableImage,
} from '../../types/workers';
import { releaseCanvas } from '../../utils/canvasMemory';
import { TaskQueue } from '../../utils/serialQueue';
import type { OcrRecognizeOutput } from '../ocr/IOcrEngine';

function supportsWorkerOffscreenCanvas(): boolean {
  return typeof OffscreenCanvas !== 'undefined';
}

async function decodeBlobToRawRgba(blob: Blob): Promise<TransferableImage> {
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Không thể giải mã ảnh cho OCR trên WebKit.'));
      el.src = url;
    });
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    try {
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('Không thể khởi tạo Canvas 2D cho OCR.');
      ctx.drawImage(img, 0, 0, w, h);
      const imageData = ctx.getImageData(0, 0, w, h);
      const copy = new Uint8ClampedArray(imageData.data.byteLength);
      copy.set(imageData.data);
      return {
        buffer: copy.buffer,
        mimeType: 'application/octet-stream',
        rawWidth: w,
        rawHeight: h,
      };
    } finally {
      releaseCanvas(canvas);
    }
  } finally {
    URL.revokeObjectURL(url);
  }
}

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
  enableHandwritingVietOcr?: boolean;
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

    // Auto-terminate heavy Tesseract WASM worker after 20s idle on Mobile to free 100–250MB RAM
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
        this.scheduleIdleTerminate();
      };
      this.worker.onerror = (err) => {
        const error = new Error(err.message || 'OCR worker error');
        for (const [, entry] of this.pending) {
          entry.reject(error);
        }
        this.pending.clear();
        this.scheduleIdleTerminate();
      };
    }
    return this.worker;
  }

  recognize(
    blob: Blob,
    language: OcrLanguage,
    options?: OcrClientRecognizeOptions
  ): Promise<OcrRecognizeOutput> {
    return this.queue.enqueue(async () => {
      const id = `ocr_${++this.seq}`;
      const profile = getDeviceProfile();
      const engine = options?.engine ?? 'tesseract';
      const rawImage =
        engine === 'paddle-onnx' && !supportsWorkerOffscreenCanvas()
          ? await decodeBlobToRawRgba(blob)
          : undefined;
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
            enableHandwritingVietOcr: options?.enableHandwritingVietOcr ?? true,
            engine,
            isMobile: profile.isMobile,
            wasmThreads: profile.wasmThreads,
            rawImage,
          },
        };
        if (rawImage) {
          worker.postMessage(req, [rawImage.buffer]);
        } else {
          worker.postMessage(req);
        }
      });
    });
  }

  terminate(): void {
    this.clearIdleTimer();
    if (this.worker) {
      try {
        this.worker.postMessage({ id: 'term', type: 'terminate' } satisfies OcrRequest);
      } catch {
        // ignore
      }
      this.worker.terminate();
      this.worker = null;
      for (const [, entry] of this.pending) {
        entry.reject(new Error('OCR Worker đã được giải phóng RAM tạm.'));
      }
      this.pending.clear();
    }
  }
}

export const ocrClient = new OcrWorkerClient();
