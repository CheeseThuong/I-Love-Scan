import type { OcrLanguage, OcrResult } from '../../types/scanner';

export type OcrProgressStage =
  | 'downloading-model'
  | 'loading-cache'
  | 'initializing'
  | 'auto-orienting'
  | 'recognizing';

export interface OcrProgressEvent {
  stage: OcrProgressStage;
  status: string;
  progress: number; // 0..1
  fromCache?: boolean;
  loadedBytes?: number;
  totalBytes?: number;
}

export interface OcrRecognizeOptions {
  language: OcrLanguage;
  /** Automatically detect & rotate sideways/upside-down text (0°/90°/180°/270°) before OCR */
  autoOrient?: boolean;
  /** Enable Hybrid VietOCR ONNX routing for blue-pen / handwritten / low-confidence lines in Pro ONNX */
  enableHandwritingVietOcr?: boolean;
  /** Device-aware tuning for Mobile RAM safety (e.g. detMaxSide=640, batchSize=1 on Mobile) */
  isMobile?: boolean;
  wasmThreads?: number;
  /** Optional pre-decoded RGBA image for WebKit/Safari builds without Worker OffscreenCanvas */
  rawRgba?: {
    data: Uint8ClampedArray;
    width: number;
    height: number;
  };
  onProgress?: (event: OcrProgressEvent) => void;
}

export interface OcrRecognizeOutput {
  result: OcrResult;
  /** Present when auto-orientation rotated the input image to upright reading direction */
  rotatedBlob?: Blob;
  /** Matching 360px JPEG thumbnail for the rotated image */
  rotatedThumbnailBlob?: Blob;
}

/**
 * Pluggable OCR Engine contract (IOcrEngine).
 * Currently implemented by TesseractOcrEngine (vie + eng offline WASM)
 * and architected for drop-in replacement with PaddleOnnxOcrEngine
 * (PP-OCRv4 det/cls/rec ONNX Runtime Web).
 */
export interface IOcrEngine {
  readonly engineId: string;
  readonly displayName: string;
  readonly supportedLanguages: readonly OcrLanguage[];

  init(language: OcrLanguage, onProgress?: (event: OcrProgressEvent) => void): Promise<void>;
  recognize(imageBlob: Blob, options: OcrRecognizeOptions): Promise<OcrRecognizeOutput>;
  terminate(): Promise<void>;
}

