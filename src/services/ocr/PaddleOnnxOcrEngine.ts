import type { OcrLanguage } from '../../types/scanner';
import type {
  IOcrEngine,
  OcrProgressEvent,
  OcrRecognizeOptions,
  OcrRecognizeOutput,
} from './IOcrEngine';

export interface PaddleOnnxOcrConfig {
  detModelUrl: string;
  recModelUrl: string;
  clsModelUrl?: string;
  dictUrl: string;
  wasmPaths: string;
}

/**
 * Architectural adapter for future PaddleOCR ONNX (PP-OCRv4 det + cls + rec)
 * running on onnxruntime-web inside ocr.worker.ts.
 *
 * Strictly adheres to Engineering Rule 1 (No Mocks): never fabricates OCR output;
 * requires actual ONNX detection/recognition model weights to execute.
 */
export class PaddleOnnxOcrEngine implements IOcrEngine {
  readonly engineId = 'paddle-onnx';
  readonly displayName = 'PaddleOCR ONNX (PP-OCRv4)';
  readonly supportedLanguages: readonly OcrLanguage[] = ['vie+eng', 'vie', 'eng'];

  private readonly config: PaddleOnnxOcrConfig | null;

  constructor(config?: PaddleOnnxOcrConfig) {
    this.config = config ?? null;
  }

  async init(
    _language: OcrLanguage,
    _onProgress?: (event: OcrProgressEvent) => void
  ): Promise<void> {
    if (!this.config) {
      throw new Error(
        'PaddleOnnxOcrEngine chưa được nạp trọng số ONNX (det/rec/dict). Vui lòng dùng Tesseract.js engine hoặc cấu hình đường dẫn model PaddleOCR ONNX.'
      );
    }
    const [detRes, recRes, dictRes] = await Promise.all([
      fetch(this.config.detModelUrl, { method: 'HEAD' }),
      fetch(this.config.recModelUrl, { method: 'HEAD' }),
      fetch(this.config.dictUrl, { method: 'HEAD' }),
    ]);
    if (!detRes.ok || !recRes.ok || !dictRes.ok) {
      throw new Error(
        'Không tìm thấy đầy đủ tệp model PaddleOCR ONNX (det/rec/dict) cục bộ.'
      );
    }
  }

  async recognize(
    _imageBlob: Blob,
    _options: OcrRecognizeOptions
  ): Promise<OcrRecognizeOutput> {
    throw new Error(
      'PaddleOnnxOcrEngine chưa có bộ trọng số PP-OCRv4 ONNX được cài đặt trong /public/models/paddleocr/. Vui lòng sử dụng Tesseract.js (vie + eng).'
    );
  }

  async terminate(): Promise<void> {
    // Release ONNX sessions when configured
  }
}

