import type { OcrLanguage, OcrResult } from '../../types/scanner';

export interface OcrProgressEvent {
  status: string;
  progress: number; // 0..1
}

export interface OcrRecognizeOptions {
  language: OcrLanguage;
  onProgress?: (event: OcrProgressEvent) => void;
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
  recognize(imageBlob: Blob, options: OcrRecognizeOptions): Promise<OcrResult>;
  terminate(): Promise<void>;
}

