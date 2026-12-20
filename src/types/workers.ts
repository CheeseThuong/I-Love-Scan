import type {
  CornerDetectionResult,
  DocxExportOptions,
  FilterMode,
  LiveFrameAnalysis,
  OcrLanguage,
  OcrResult,
  PdfExportOptions,
  QuadPoints,
  RotationAngle,
  VisionEngineStatus,
} from './scanner';

// ==================== VISION WORKER PROTOCOL ====================

export type VisionRequest =
  | { id: string; type: 'init' }
  | { id: string; type: 'get-status' }
  | {
      id: string;
      type: 'ingest-and-detect';
      payload: {
        blob: Blob;
        useOnnx: boolean;
        autoWarp: boolean;
        filter: FilterMode;
        maxLongEdge: number;
      };
    }
  | {
      id: string;
      type: 'detect-corners';
      payload: {
        blob: Blob;
        useOnnx: boolean;
      };
    }
  | {
      id: string;
      type: 'detect-live-frame';
      payload: {
        bitmap: ImageBitmap;
        useOnnx: boolean;
        sharpnessThreshold?: number;
        minAreaFraction?: number;
      };
    }
  | {
      id: string;
      type: 'compose-cccd';
      payload: {
        frontBlob: Blob;
        frontCorners?: QuadPoints;
        backBlob: Blob;
        backCorners?: QuadPoints;
        useOnnx: boolean;
        filter: FilterMode;
      };
    }
  | {
      id: string;
      type: 'warp-and-enhance';
      payload: {
        originalBlob: Blob;
        corners: QuadPoints;
        filter: FilterMode;
        brightness: number;
        contrast: number;
        rotation: RotationAngle;
        maxLongEdge: number;
      };
    };

export interface IngestAndDetectOutput {
  originalBlob: Blob;
  processedBlob: Blob;
  thumbnailBlob: Blob;
  originalWidth: number;
  originalHeight: number;
  width: number;
  height: number;
  detection: CornerDetectionResult;
}

export interface WarpAndEnhanceOutput {
  processedBlob: Blob;
  thumbnailBlob: Blob;
  width: number;
  height: number;
  durationMs: number;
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
  | { id: string; ok: true; type: 'ingest-and-detect'; data: IngestAndDetectOutput }
  | { id: string; ok: true; type: 'detect-corners'; data: CornerDetectionResult }
  | { id: string; ok: true; type: 'detect-live-frame'; data: LiveFrameAnalysis }
  | { id: string; ok: true; type: 'warp-and-enhance'; data: WarpAndEnhanceOutput }
  | { id: string; ok: true; type: 'compose-cccd'; data: ComposeCccdOutput }
  | { id: string; ok: false; error: string };

// ==================== OCR WORKER PROTOCOL ====================

export type OcrRequest =
  | {
      id: string;
      type: 'recognize';
      payload: {
        blob: Blob;
        language: OcrLanguage;
        engine?: 'tesseract' | 'paddle-onnx';
      };
    }
  | { id: string; type: 'terminate' };

export type OcrMessage =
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
      data: OcrResult;
    }
  | {
      id: string;
      kind: 'result';
      ok: false;
      error: string;
    };

// ==================== EXPORT WORKER PROTOCOL ====================

export interface ExportPageInput {
  id: string;
  processedBlob: Blob;
  width: number;
  height: number;
  ocrResult?: OcrResult;
  editedText?: string;
}

export type ExportRequest =
  | {
      id: string;
      type: 'export-pdf';
      payload: {
        pages: ExportPageInput[];
        options: PdfExportOptions;
      };
    }
  | {
      id: string;
      type: 'export-docx';
      payload: {
        pages: ExportPageInput[];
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
    }
  | {
      id: string;
      kind: 'result';
      ok: false;
      error: string;
    };

