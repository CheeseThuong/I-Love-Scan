import { getDeviceProfile } from '../../core/deviceProfile';
import type {
  CornerDetectionResult,
  FilterMode,
  LiveFrameAnalysis,
  ProcessedOutputFormat,
  QuadPoints,
  RotationAngle,
  VisionEngineStatus,
} from '../../types/scanner';
import type {
  ComposeCccdOutput,
  ComposeCccdWire,
  IngestAndDetectOutput,
  IngestAndDetectWire,
  TransferableImage,
  VisionRequest,
  VisionResponse,
  WarpAndEnhanceOutput,
  WarpAndEnhanceWire,
} from '../../types/workers';
import { releaseCanvas } from '../../utils/canvasMemory';
import { TaskQueue } from '../../utils/serialQueue';

export const OUTPUT_FORMAT_STORAGE_KEY = 'ils_output_format_v4';

export function getOutputFormatPreference(): ProcessedOutputFormat {
  try {
    if (typeof localStorage !== 'undefined') {
      const val = localStorage.getItem(OUTPUT_FORMAT_STORAGE_KEY);
      if (val === 'webp') return 'webp';
    }
  } catch {
    // ignore storage restriction
  }
  return 'jpeg';
}

export function setOutputFormatPreference(fmt: ProcessedOutputFormat): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(OUTPUT_FORMAT_STORAGE_KEY, fmt);
    }
  } catch {
    // ignore
  }
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
type VisionRequestBody = DistributiveOmit<VisionRequest, 'id'>;

interface PendingCall<T> {
  resolve: (value: T) => void;
  reject: (reason: Error) => void;
}

function supportsWorkerOffscreenCanvas(): boolean {
  return (
    typeof OffscreenCanvas !== 'undefined' &&
    typeof OffscreenCanvas.prototype?.convertToBlob === 'function'
  );
}

async function decodeBlobToRawRgba(blob: Blob): Promise<TransferableImage> {
  const bitmap = await createImageBitmap(blob);
  const canvas = document.createElement('canvas');
  try {
    const srcLong = Math.max(bitmap.width, bitmap.height);
    const scale = srcLong > 3200 ? 3200 / srcLong : 1;
    const w = Math.max(16, Math.round(bitmap.width * scale));
    const h = Math.max(16, Math.round(bitmap.height * scale));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D context không khả dụng.');
    ctx.drawImage(bitmap, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    const rgbaCopy = new Uint8ClampedArray(imgData.data);
    return {
      buffer: rgbaCopy.buffer,
      mimeType: 'raw/rgba',
      rawWidth: w,
      rawHeight: h,
    };
  } finally {
    bitmap.close();
    releaseCanvas(canvas);
  }
}

async function blobToTransferable(blob: Blob): Promise<TransferableImage> {
  if (!supportsWorkerOffscreenCanvas() && typeof document !== 'undefined') {
    return decodeBlobToRawRgba(blob);
  }
  const buffer = await blob.arrayBuffer();
  return {
    buffer,
    mimeType: blob.type || 'image/jpeg',
  };
}

async function transferableToBlob(image: TransferableImage): Promise<Blob> {
  if (image.mimeType === 'raw/rgba' && image.rawWidth && image.rawHeight && typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    try {
      canvas.width = image.rawWidth;
      canvas.height = image.rawHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('Canvas 2D context không khả dụng.');
      const pixels = new Uint8ClampedArray(image.buffer);
      ctx.putImageData(new ImageData(pixels, image.rawWidth, image.rawHeight), 0, 0);
      const targetMime = image.encodeFormat === 'webp' ? 'image/webp' : 'image/jpeg';
      const targetQ = image.encodeQuality ?? 0.94;
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), targetMime, targetQ)
      );
      if (blob) return blob;
      const fallback = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.94)
      );
      if (fallback) return fallback;
      throw new Error('Không thể mã hóa Blob từ Canvas.');
    } finally {
      releaseCanvas(canvas);
    }
  }
  return new Blob([image.buffer], { type: image.mimeType || 'image/jpeg' });
}

class VisionWorkerClient {
  private worker: Worker | null = null;
  private seq = 0;
  private readonly pending = new Map<string, PendingCall<unknown>>();
  /**
   * Strict device-aware concurrency queue:
   *  - Mobile (iOS/Android): concurrency = 1 (Strict Serial Queue, anti-OOM)
   *  - Desktop: concurrency = 2
   */
  private readonly heavyQueue = new TaskQueue(getDeviceProfile().batchConcurrency);

  get isWorkerAlive(): boolean {
    return this.worker !== null;
  }

  get activeHeavyJobs(): number {
    return this.heavyQueue.activeCount;
  }

  private getWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(
        new URL('../../workers/vision.worker.ts', import.meta.url),
        { type: 'module' }
      );
      this.worker.onmessage = (event: MessageEvent<VisionResponse>) => {
        const res = event.data;
        const entry = this.pending.get(res.id);
        if (!entry) return;
        this.pending.delete(res.id);
        if (res.ok) {
          entry.resolve(res.data);
        } else {
          entry.reject(new Error(res.error));
        }
      };
      this.worker.onerror = (err) => {
        const error = new Error(err.message || 'Vision worker error');
        for (const [, entry] of this.pending) {
          entry.reject(error);
        }
        this.pending.clear();
      };
    }
    return this.worker;
  }

  private call<T>(request: VisionRequestBody, transfer?: Transferable[]): Promise<T> {
    const id = `vis_${++this.seq}`;
    const worker = this.getWorker();
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      const message = { ...request, id } as VisionRequest;
      if (transfer && transfer.length > 0) {
        worker.postMessage(message, transfer);
      } else {
        worker.postMessage(message);
      }
    });
  }

  init(): Promise<VisionEngineStatus> {
    const profile = getDeviceProfile();
    return this.call<VisionEngineStatus>({
      type: 'init',
      payload: { wasmThreads: profile.wasmThreads },
    });
  }

  getStatus(): Promise<VisionEngineStatus> {
    return this.call<VisionEngineStatus>({ type: 'get-status' });
  }

  ingestAndDetect(params: {
    blob: Blob;
    useOnnx?: boolean;
    autoWarp?: boolean;
    autoRectify?: boolean;
    filter?: FilterMode;
    maxLongEdge?: number;
    outputFormat?: ProcessedOutputFormat;
    outputQuality?: number;
  }): Promise<IngestAndDetectOutput> {
    const profile = getDeviceProfile();
    return this.heavyQueue.enqueue(async () => {
      const image = await blobToTransferable(params.blob);
      const fmt = params.outputFormat ?? getOutputFormatPreference();
      const wire = await this.call<IngestAndDetectWire>(
        {
          type: 'ingest-and-detect',
          payload: {
            image,
            useOnnx: params.useOnnx ?? true,
            autoWarp: params.autoWarp ?? true,
            autoRectify: params.autoRectify ?? true,
            filter: params.filter ?? 'auto-pro',
            maxLongEdge: params.maxLongEdge ?? profile.maxOutputSide,
            outputFormat: fmt,
            outputQuality: params.outputQuality ?? (fmt === 'webp' ? 0.95 : 0.94),
          },
        },
        [image.buffer]
      );

      const [processedBlob, thumbnailBlob] = await Promise.all([
        transferableToBlob(wire.processedImage),
        transferableToBlob(wire.thumbnailImage),
      ]);

      return {
        originalBlob: params.blob,
        processedBlob,
        thumbnailBlob,
        originalWidth: wire.originalWidth,
        originalHeight: wire.originalHeight,
        width: wire.width,
        height: wire.height,
        detection: wire.detection,
        rectification: wire.rectification,
      };
    });
  }

  detectCorners(blob: Blob, useOnnx = true): Promise<CornerDetectionResult> {
    return this.heavyQueue.enqueue(async () => {
      const image = await blobToTransferable(blob);
      return this.call<CornerDetectionResult>(
        {
          type: 'detect-corners',
          payload: { image, useOnnx },
        },
        [image.buffer]
      );
    });
  }

  detectLiveFrame(
    bitmap: ImageBitmap,
    useOnnx = true,
    options?: { sharpnessThreshold?: number; minAreaFraction?: number }
  ): Promise<LiveFrameAnalysis> {
    return this.call<LiveFrameAnalysis>(
      {
        type: 'detect-live-frame',
        payload: {
          bitmap,
          useOnnx,
          sharpnessThreshold: options?.sharpnessThreshold,
          minAreaFraction: options?.minAreaFraction,
        },
      },
      [bitmap]
    );
  }

  warpAndEnhance(params: {
    originalBlob: Blob;
    corners: QuadPoints;
    autoRectify?: boolean;
    filter: FilterMode;
    brightness: number;
    contrast: number;
    antiGlare?: number;
    rotation: RotationAngle;
    maxLongEdge?: number;
    outputFormat?: ProcessedOutputFormat;
    outputQuality?: number;
  }): Promise<WarpAndEnhanceOutput> {
    const profile = getDeviceProfile();
    return this.heavyQueue.enqueue(async () => {
      const originalImage = await blobToTransferable(params.originalBlob);
      const fmt = params.outputFormat ?? getOutputFormatPreference();
      const wire = await this.call<WarpAndEnhanceWire>(
        {
          type: 'warp-and-enhance',
          payload: {
            originalImage,
            corners: params.corners,
            autoRectify: params.autoRectify ?? true,
            filter: params.filter,
            brightness: params.brightness,
            contrast: params.contrast,
            antiGlare: params.antiGlare ?? 50,
            rotation: params.rotation,
            maxLongEdge: params.maxLongEdge ?? profile.maxOutputSide,
            outputFormat: fmt,
            outputQuality: params.outputQuality ?? (fmt === 'webp' ? 0.95 : 0.94),
          },
        },
        [originalImage.buffer]
      );

      const [processedBlob, thumbnailBlob] = await Promise.all([
        transferableToBlob(wire.processedImage),
        transferableToBlob(wire.thumbnailImage),
      ]);

      return {
        processedBlob,
        thumbnailBlob,
        width: wire.width,
        height: wire.height,
        durationMs: wire.durationMs,
        rectification: wire.rectification,
      };
    });
  }

  composeCccd(params: {
    frontBlob: Blob;
    frontCorners?: QuadPoints;
    backBlob: Blob;
    backCorners?: QuadPoints;
    useOnnx?: boolean;
    filter?: FilterMode;
  }): Promise<ComposeCccdOutput> {
    return this.heavyQueue.enqueue(async () => {
      const [frontImage, backImage] = await Promise.all([
        blobToTransferable(params.frontBlob),
        blobToTransferable(params.backBlob),
      ]);

      const wire = await this.call<ComposeCccdWire>(
        {
          type: 'compose-cccd',
          payload: {
            frontImage,
            frontCorners: params.frontCorners,
            backImage,
            backCorners: params.backCorners,
            useOnnx: params.useOnnx ?? true,
            filter: params.filter ?? 'auto-pro',
          },
        },
        [frontImage.buffer, backImage.buffer]
      );

      const [processedBlob, thumbnailBlob] = await Promise.all([
        transferableToBlob(wire.processedImage),
        transferableToBlob(wire.thumbnailImage),
      ]);
      return {
        originalBlob: processedBlob,
        processedBlob,
        thumbnailBlob,
        width: wire.width,
        height: wire.height,
        durationMs: wire.durationMs,
      };
    });
  }

  terminate(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
      for (const [, entry] of this.pending) {
        entry.reject(new Error('Vision Worker đã được giải phóng RAM tạm.'));
      }
      this.pending.clear();
    }
  }
}

export const visionClient = new VisionWorkerClient();
