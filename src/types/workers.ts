import type {
  CornerDetectionResult,
  DocxExportOptions,
  FilterMode,
  ImageBatchExportOptions,
  LiveFrameAnalysis,
  OcrLanguage,
  OcrResult,
  PageAnnotation,
  PdfExportOptions,
  PdfSplitOptions,
  ProcessedOutputFormat,
  QuadPoints,
  RectificationReport,
  RedactionRect,
  RotationAngle,
  VisionEngineStatus,
} from './scanner';

/** Zero-copy Transferable image payload sent across Main Thread <-> Web Worker boundaries */
export interface TransferableImage {
  buffer: ArrayBuffer;
  mimeType: string;
  /** Set when transferring raw RGBA pixels for WebKit/Safari builds lacking Worker OffscreenCanvas */
  rawWidth?: number;
  rawHeight?: number;
  encodeFormat?: ProcessedOutputFormat;
  encodeQuality?: number;
}

// ==================== VISION WORKER PROTOCOL ====================

export type VisionRequest =
  | { id: string; type: 'init'; payload?: { wasmThreads?: number } }
  | { id: string; type: 'get-status' }
  | {
      id: string;
      type: 'ingest-and-detect';
      payload: {
        image: TransferableImage;
        useOnnx: boolean;
        autoWarp: boolean;
        autoRectify: boolean;
        filter: FilterMode;
        maxLongEdge: number;
        outputFormat?: ProcessedOutputFormat;
        outputQuality?: number;
      };
    }
  | {
      id: string;
      type: 'detect-corners';
      payload: {
        image: TransferableImage;
        useOnnx: boolean;
      };
    }
  | {
      id: string;
      type: 'detect-live-frame';
      payload: {
        /** Zero-copy Transferable ImageBitmap */
        bitmap: ImageBitmap;
        useOnnx: boolean;
        sharpnessThreshold?: number;
        minAreaFraction?: number;
      };
    }
  | {
      id: string;
      type: 'warp-and-enhance';
      payload: {
        originalImage: TransferableImage;
        corners: QuadPoints;
        autoRectify: boolean;
        filter: FilterMode;
        brightness: number;
        contrast: number;
        antiGlare: number;
        rotation: RotationAngle;
        maxLongEdge: number;
        outputFormat?: ProcessedOutputFormat;
        outputQuality?: number;
      };
    }
  | {
      id: string;
      type: 'compose-cccd';
      payload: {
        frontImage: TransferableImage;
        frontCorners?: QuadPoints;
        backImage: TransferableImage;
        backCorners?: QuadPoints;
        useOnnx: boolean;
        filter: FilterMode;
      };
    };

/** Wire transfer shapes returned by vision.worker.ts (zero-copy Transferable ArrayBuffers) */
export interface IngestAndDetectWire {
  originalImage: TransferableImage;
  processedImage: TransferableImage;
  thumbnailImage: TransferableImage;
  originalWidth: number;
  originalHeight: number;
  width: number;
  height: number;
  detection: CornerDetectionResult;
  rectification: RectificationReport;
}

export interface WarpAndEnhanceWire {
  processedImage: TransferableImage;
  thumbnailImage: TransferableImage;
  width: number;
  height: number;
  durationMs: number;
  rectification: RectificationReport;
}

export interface ComposeCccdWire {
  processedImage: TransferableImage;
  thumbnailImage: TransferableImage;
  width: number;
  height: number;
  durationMs: number;
}

/** High-level Blob shapes exposed to the UI / Dexie layer by visionClient.ts */
export interface IngestAndDetectOutput {
  originalBlob: Blob;
  processedBlob: Blob;
  thumbnailBlob: Blob;
  originalWidth: number;
  originalHeight: number;
  width: number;
  height: number;
  detection: CornerDetectionResult;
  rectification: RectificationReport;
}

export interface WarpAndEnhanceOutput {
  processedBlob: Blob;
  thumbnailBlob: Blob;
  width: number;
  height: number;
  durationMs: number;
  rectification: RectificationReport;
}

export interface ComposeCccdOutput {
  originalBlob: Blob;
  processedBlob: Blob;
  thumbnailBlob: Blob;
  width: number;
  height: number;
  durationMs: number;
}

export type VisionResponse =
  | { id: string; ok: true; type: 'init'; data: VisionEngineStatus }
  | { id: string; ok: true; type: 'get-status'; data: VisionEngineStatus }
  | { id: string; ok: true; type: 'ingest-and-detect'; data: IngestAndDetectWire }
  | { id: string; ok: true; type: 'detect-corners'; data: CornerDetectionResult }
  | { id: string; ok: true; type: 'detect-live-frame'; data: LiveFrameAnalysis }
  | { id: string; ok: true; type: 'warp-and-enhance'; data: WarpAndEnhanceWire }
  | { id: string; ok: true; type: 'compose-cccd'; data: ComposeCccdWire }
  | { id: string; ok: false; error: string };

// ==================== OCR WORKER PROTOCOL ====================

export type OcrStage =
  | 'downloading-model'
  | 'loading-cache'
  | 'initializing'
  | 'auto-orienting'
  | 'recognizing';

export type OcrRequest =
  | {
      id: string;
      type: 'recognize';
      payload: {
        blob: Blob;
        language: OcrLanguage;
        autoOrient?: boolean;
        enableHandwritingVietOcr?: boolean;
        engine?: 'tesseract' | 'paddle-onnx';
        isMobile?: boolean;
        wasmThreads?: number;
        rawImage?: TransferableImage;
      };
    }
  | { id: string; type: 'terminate' };

export type OcrMessage =
  | {
      id: string;
      kind: 'progress';
      stage: OcrStage;
      status: string;
      progress: number;
      fromCache?: boolean;
      loadedBytes?: number;
      totalBytes?: number;
    }
  | {
      id: string;
      kind: 'result';
      ok: true;
      data: OcrResult;
      rotatedBlob?: Blob;
      rotatedThumbnailBlob?: Blob;
    }
  | {
      id: string;
      kind: 'result';
      ok: false;
      error: string;
    };

// ==================== EXPORT WORKER PROTOCOL ====================

export interface ExportSignatureAssetInput {
  id: string;
  blob: Blob;
}

export interface ExportPageInput {
  id: string;
  processedBlob: Blob;
  width: number;
  height: number;
  ocrResult?: OcrResult;
  editedText?: string;
  redactions?: RedactionRect[];
  annotations?: PageAnnotation[];
}

export type ExportRequest =
  | {
      id: string;
      type: 'export-pdf';
      payload: {
        pages: ExportPageInput[];
        signatures: ExportSignatureAssetInput[];
        options: PdfExportOptions;
      };
    }
  | {
      id: string;
      type: 'split-pdf';
      payload: {
        pages: ExportPageInput[];
        signatures: ExportSignatureAssetInput[];
        options: PdfSplitOptions;
      };
    }
  | {
      id: string;
      type: 'export-images';
      payload: {
        pages: ExportPageInput[];
        signatures: ExportSignatureAssetInput[];
        options: ImageBatchExportOptions;
      };
    }
  | {
      id: string;
      type: 'export-docx';
      payload: {
        pages: ExportPageInput[];
        signatures: ExportSignatureAssetInput[];
        options: DocxExportOptions;
      };
    };

export type ExportMessage =
  | {
      id: string;
      kind: 'progress';
      status: string;
      progress: number;
    }
  | {
      id: string;
      kind: 'result';
      ok: true;
      blob: Blob;
      fileName: string;
      durationMs: number;
      originalBytes?: number;
      finalBytes?: number;
      partCount?: number;
      appliedMaxEdge?: number;
      appliedQuality?: number;
    }
  | {
      id: string;
      kind: 'result';
      ok: false;
      error: string;
    };
