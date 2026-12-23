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
  CccdSideClientInput,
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
import {
  cloneToDetachedBlob,
  decodeBlobToRgba,
  encodeRgbaToBlob,
  supportsReliableWorkerOffscreenCanvas,
} from '../../utils/imageDecode';
import { formatVietnameseError } from '../../utils/errorMessages';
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

async function blobToTransferable(
  detachedBlob: Blob,
  maxDecodeEdge?: number
): Promise<TransferableImage> {
  const useMainThreadDecode =
    !supportsReliableWorkerOffscreenCanvas() && typeof document !== 'undefined';

  if (useMainThreadDecode) {
    const profile = getDeviceProfile();
    const cap = maxDecodeEdge ?? (profile.isMobile ? 2400 : 3200);
    const decoded = await decodeBlobToRgba(detachedBlob, cap);
    return {
      buffer: decoded.bytes.buffer as ArrayBuffer,
      mimeType: 'raw/rgba',
      rawWidth: decoded.width,
      rawHeight: decoded.height,
      trueOriginalWidth: decoded.originalWidth,
      trueOriginalHeight: decoded.originalHeight,
    };
  }

  const buffer = await detachedBlob.arrayBuffer();
  return {
    buffer,
    mimeType: detachedBlob.type || 'image/jpeg',
  };
}

async function transferableToBlob(image: TransferableImage): Promise<Blob> {
  if (
    image.mimeType === 'raw/rgba' &&
    image.rawWidth &&
    image.rawHeight &&
    typeof document !== 'undefined'
  ) {
    return encodeRgbaToBlob(
      image.buffer,
      image.rawWidth,
      image.rawHeight,
      image.encodeFormat ?? 'jpeg',
      image.encodeQuality ?? 0.94
    );
  }
  const bytes = new Uint8Array(image.buffer);
  const owned = new Uint8Array(bytes.byteLength);
  owned.set(bytes);
  return new Blob([owned], { type: image.mimeType || 'image/jpeg' });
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
          entry.reject(new Error(formatVietnameseError(res.error)));
        }
      };
      this.worker.onerror = (err) => {
        const error = new Error(formatVietnameseError(err.message || 'Vision worker error'));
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
    const preferRawOutput = !supportsReliableWorkerOffscreenCanvas();

    return this.heavyQueue.enqueue(async () => {
      // Immediately copy bytes into an independent detached Blob so iOS File handles never expire
      const { blob: detachedOriginal } = await cloneToDetachedBlob(params.blob);
      const image = await blobToTransferable(detachedOriginal);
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
            preferRawOutput,
          },
        },
        [image.buffer]
      );

      const [processedBlob, thumbnailBlob] = await Promise.all([
        transferableToBlob(wire.processedImage),
        transferableToBlob(wire.thumbnailImage),
      ]);

      return {
        originalBlob: detachedOriginal,
        processedBlob,
        thumbnailBlob,
        originalWidth: image.trueOriginalWidth ?? wire.originalWidth,
        originalHeight: image.trueOriginalHeight ?? wire.originalHeight,
        width: wire.width,
        height: wire.height,
        detection: wire.detection,
        rectification: wire.rectification,
      };
    });
  }

  detectCorners(
    blob: Blob,
    useOnnx = true,
    options?: { minAreaFraction?: number }
  ): Promise<CornerDetectionResult> {
    return this.heavyQueue.enqueue(async () => {
      const { blob: detached } = await cloneToDetachedBlob(blob);
      const image = await blobToTransferable(detached, 1200);
      return this.call<CornerDetectionResult>(
        {
          type: 'detect-corners',
          payload: { image, useOnnx, minAreaFraction: options?.minAreaFraction },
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
    const preferRawOutput = !supportsReliableWorkerOffscreenCanvas();

    return this.heavyQueue.enqueue(async () => {
      const { blob: detachedSource } = await cloneToDetachedBlob(params.originalBlob);
      const originalImage = await blobToTransferable(detachedSource);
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
            preferRawOutput,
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
    front?: CccdSideClientInput;
    back?: CccdSideClientInput;
    /** Legacy convenience aliases */
    frontBlob?: Blob;
    frontCorners?: QuadPoints;
    backBlob?: Blob;
    backCorners?: QuadPoints;
    useOnnx?: boolean;
    filter?: FilterMode;
    pageRotation?: RotationAngle;
    pageWidth?: number;
    pageHeight?: number;
  }): Promise<ComposeCccdOutput> {
    const preferRawOutput = !supportsReliableWorkerOffscreenCanvas();

    return this.heavyQueue.enqueue(async () => {
      const frontRawBlob = params.front?.blob ?? params.frontBlob;
      const backRawBlob = params.back?.blob ?? params.backBlob;
      if (!frontRawBlob || !backRawBlob) {
        throw new Error('Cần đủ ảnh Mặt trước và Mặt sau để ghép trang CCCD A4.');
      }

      const [{ blob: detachedFront }, { blob: detachedBack }] = await Promise.all([
        cloneToDetachedBlob(frontRawBlob),
        cloneToDetachedBlob(backRawBlob),
      ]);

      // Decode serially on constrained devices to minimize peak Canvas RAM
      const frontImage = await blobToTransferable(detachedFront, 2200);
      const backImage = await blobToTransferable(detachedBack, 2200);

      const defaultFilter = params.filter ?? 'auto-pro';
      const wire = await this.call<ComposeCccdWire>(
        {
          type: 'compose-cccd',
          payload: {
            front: {
              image: frontImage,
              corners: params.front?.corners ?? params.frontCorners,
              rotation: params.front?.rotation ?? 0,
              filter: params.front?.filter ?? defaultFilter,
              brightness: params.front?.brightness ?? 0,
              contrast: params.front?.contrast ?? 0,
              antiGlare: params.front?.antiGlare ?? 50,
              autoRectify: params.front?.autoRectify ?? true,
            },
            back: {
              image: backImage,
              corners: params.back?.corners ?? params.backCorners,
              rotation: params.back?.rotation ?? 0,
              filter: params.back?.filter ?? defaultFilter,
              brightness: params.back?.brightness ?? 0,
              contrast: params.back?.contrast ?? 0,
              antiGlare: params.back?.antiGlare ?? 50,
              autoRectify: params.back?.autoRectify ?? true,
            },
            useOnnx: params.useOnnx ?? true,
            defaultFilter,
            pageRotation: params.pageRotation ?? 0,
            pageWidth: params.pageWidth ?? 1556,
            pageHeight: params.pageHeight ?? 2200,
            preferRawOutput,
          },
        },
        [frontImage.buffer, backImage.buffer]
      );

      // Encode sequentially to keep iOS Safari Canvas peak RAM minimal
      const processedBlob = await transferableToBlob(wire.processedImage);
      const thumbnailBlob = await transferableToBlob(wire.thumbnailImage);
      const frontProcessedBlob = await transferableToBlob(wire.frontProcessedImage);
      const backProcessedBlob = await transferableToBlob(wire.backProcessedImage);

      // Create an independent detached copy for originalBlob (NEVER alias processedBlob!)
      const { blob: originalSheetCopy } = await cloneToDetachedBlob(processedBlob);

      return {
        originalBlob: originalSheetCopy,
        processedBlob,
        thumbnailBlob,
        frontOriginalBlob: detachedFront,
        backOriginalBlob: detachedBack,
        frontProcessedBlob,
        backProcessedBlob,
        frontMeta: {
          ...wire.frontMeta,
          originalWidth: frontImage.trueOriginalWidth ?? wire.frontMeta.originalWidth,
          originalHeight: frontImage.trueOriginalHeight ?? wire.frontMeta.originalHeight,
        },
        backMeta: {
          ...wire.backMeta,
          originalWidth: backImage.trueOriginalWidth ?? wire.backMeta.originalWidth,
          originalHeight: backImage.trueOriginalHeight ?? wire.backMeta.originalHeight,
        },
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
