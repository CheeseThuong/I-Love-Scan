import type {
  CornerDetectionResult,
  FilterMode,
  LiveFrameAnalysis,
  QuadPoints,
  RotationAngle,
  VisionEngineStatus,
} from '../../types/scanner';
import type {
  ComposeCccdOutput,
  IngestAndDetectOutput,
  VisionRequest,
  VisionResponse,
  WarpAndEnhanceOutput,
} from '../../types/workers';
import { MAX_STORAGE_LONG_EDGE } from '../../utils/geometry';

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
type VisionRequestBody = DistributiveOmit<VisionRequest, 'id'>;

interface PendingCall<T> {
  resolve: (value: T) => void;
  reject: (reason: Error) => void;
}

class VisionWorkerClient {
  private worker: Worker | null = null;
  private seq = 0;
  private readonly pending = new Map<string, PendingCall<unknown>>();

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
    return this.call<VisionEngineStatus>({ type: 'init' });
  }

  getStatus(): Promise<VisionEngineStatus> {
    return this.call<VisionEngineStatus>({ type: 'get-status' });
  }

  ingestAndDetect(params: {
    blob: Blob;
    useOnnx?: boolean;
    autoWarp?: boolean;
    filter?: FilterMode;
    maxLongEdge?: number;
  }): Promise<IngestAndDetectOutput> {
    return this.call<IngestAndDetectOutput>({
      type: 'ingest-and-detect',
      payload: {
        blob: params.blob,
        useOnnx: params.useOnnx ?? true,
        autoWarp: params.autoWarp ?? true,
        filter: params.filter ?? 'magic-color',
        maxLongEdge: params.maxLongEdge ?? MAX_STORAGE_LONG_EDGE,
      },
    });
  }

  detectCorners(blob: Blob, useOnnx = true): Promise<CornerDetectionResult> {
    return this.call<CornerDetectionResult>({
      type: 'detect-corners',
      payload: { blob, useOnnx },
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
    filter: FilterMode;
    brightness: number;
    contrast: number;
    rotation: RotationAngle;
    maxLongEdge?: number;
  }): Promise<WarpAndEnhanceOutput> {
    return this.call<WarpAndEnhanceOutput>({
      type: 'warp-and-enhance',
      payload: {
        originalBlob: params.originalBlob,
        corners: params.corners,
        filter: params.filter,
        brightness: params.brightness,
        contrast: params.contrast,
        rotation: params.rotation,
        maxLongEdge: params.maxLongEdge ?? MAX_STORAGE_LONG_EDGE,
      },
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
    return this.call<ComposeCccdOutput>({
      type: 'compose-cccd',
      payload: {
        frontBlob: params.frontBlob,
        frontCorners: params.frontCorners,
        backBlob: params.backBlob,
        backCorners: params.backCorners,
        useOnnx: params.useOnnx ?? true,
        filter: params.filter ?? 'magic-color',
      },
    });
  }
}

export const visionClient = new VisionWorkerClient();
