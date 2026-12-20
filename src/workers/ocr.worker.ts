/// <reference lib="webworker" />

import { createWorker, OEM, type Worker as TesseractWorker } from 'tesseract.js';
import type { IOcrEngine, OcrProgressEvent, OcrRecognizeOptions } from '../services/ocr/IOcrEngine';
import { PaddleOnnxOcrEngine } from '../services/ocr/PaddleOnnxOcrEngine';
import type { OcrLanguage, OcrLine, OcrResult, OcrWord } from '../types/scanner';
import type { OcrMessage, OcrRequest } from '../types/workers';

declare const self: DedicatedWorkerGlobalScope;

function translateTesseractStatus(status: string): string {
  switch (status) {
    case 'loading tesseract core':
      return 'Đang nạp lõi Tesseract WASM...';
    case 'initializing tesseract':
      return 'Đang khởi tạo bộ máy OCR...';
    case 'loading language traineddata':
      return 'Đang nạp mô hình ngôn ngữ (vie/eng)...';
    case 'initializing api':
      return 'Đang chuẩn bị nhận diện văn bản...';
    case 'recognizing text':
      return 'Đang nhận diện ký tự OCR...';
    default:
      return status || 'Đang xử lý OCR...';
  }
}

/**
 * Real Offline-First Tesseract.js OCR Engine implementing IOcrEngine.
 * Loads WASM core, worker script, and vie/eng traineddata strictly from local same-origin assets.
 */
class TesseractOcrEngine implements IOcrEngine {
  readonly engineId = 'tesseract-wasm';
  readonly displayName = 'Tesseract.js WASM (LSTM)';
  readonly supportedLanguages: readonly OcrLanguage[] = ['vie+eng', 'vie', 'eng'];

  private worker: TesseractWorker | null = null;
  private activeLanguage: OcrLanguage | null = null;
  private currentProgressCb: ((event: OcrProgressEvent) => void) | null = null;

  async init(
    language: OcrLanguage,
    onProgress?: (event: OcrProgressEvent) => void
  ): Promise<void> {
    this.currentProgressCb = onProgress ?? null;

    if (this.worker && this.activeLanguage === language) {
      return;
    }

    if (this.worker) {
      await this.worker.terminate();
      this.worker = null;
      this.activeLanguage = null;
    }

    const origin = self.location.origin;
    const worker = await createWorker(language, OEM.LSTM_ONLY, {
      workerPath: `${origin}/wasm/tesseract/worker.min.js`,
      corePath: `${origin}/wasm/tesseract`,
      langPath: `${origin}/tessdata`,
      workerBlobURL: false,
      gzip: true,
      cacheMethod: 'none',
      logger: (msg) => {
        this.currentProgressCb?.({
          status: translateTesseractStatus(msg.status),
          progress: typeof msg.progress === 'number' ? msg.progress : 0,
        });
      },
    });

    await worker.setParameters({
      preserve_interword_spaces: '1',
    });

    this.worker = worker;
    this.activeLanguage = language;
  }

  async recognize(imageBlob: Blob, options: OcrRecognizeOptions): Promise<OcrResult> {
    const start = performance.now();
    this.currentProgressCb = options.onProgress ?? null;

    await this.init(options.language, options.onProgress);
    if (!this.worker) {
      throw new Error('Không thể khởi tạo Tesseract Worker.');
    }

    // Read exact image dimensions for Searchable PDF coordinate mapping
    const bitmap = await createImageBitmap(imageBlob);
    const imageWidth = bitmap.width;
    const imageHeight = bitmap.height;
    bitmap.close();

    const { data } = await this.worker.recognize(
      imageBlob,
      {},
      { text: true, blocks: true }
    );

    const words: OcrWord[] = [];
    const lines: OcrLine[] = [];

    if (Array.isArray(data.lines)) {
      for (const rawLine of data.lines) {
        const lineWords: OcrWord[] = [];
        if (Array.isArray(rawLine.words)) {
          for (const w of rawLine.words) {
            const text = (w.text || '').trim();
            if (!text) continue;
            const wordObj: OcrWord = {
              text,
              confidence: Number((w.confidence ?? 0).toFixed(1)),
              bbox: {
                x0: w.bbox.x0,
                y0: w.bbox.y0,
                x1: w.bbox.x1,
                y1: w.bbox.y1,
              },
            };
            lineWords.push(wordObj);
            words.push(wordObj);
          }
        }
        const lineText = (rawLine.text || '').trim();
        if (lineText) {
          lines.push({
            text: lineText,
            confidence: Number((rawLine.confidence ?? 0).toFixed(1)),
            bbox: {
              x0: rawLine.bbox.x0,
              y0: rawLine.bbox.y0,
              x1: rawLine.bbox.x1,
              y1: rawLine.bbox.y1,
            },
            words: lineWords,
          });
        }
      }
    } else if (Array.isArray(data.words)) {
      for (const w of data.words) {
        const text = (w.text || '').trim();
        if (!text) continue;
        words.push({
          text,
          confidence: Number((w.confidence ?? 0).toFixed(1)),
          bbox: {
            x0: w.bbox.x0,
            y0: w.bbox.y0,
            x1: w.bbox.x1,
            y1: w.bbox.y1,
          },
        });
      }
    }

    return {
      fullText: (data.text || '').trim(),
      confidence: Number((data.confidence ?? 0).toFixed(1)),
      language: options.language,
      engineName: this.displayName,
      durationMs: Math.round(performance.now() - start),
      imageWidth,
      imageHeight,
      lines,
      words,
      recognizedAt: Date.now(),
    };
  }

  async terminate(): Promise<void> {
    if (this.worker) {
      await this.worker.terminate();
      this.worker = null;
      this.activeLanguage = null;
    }
  }
}

const tesseractEngine: IOcrEngine = new TesseractOcrEngine();
const paddleEngine: IOcrEngine = new PaddleOnnxOcrEngine();

function resolveEngine(requested?: 'tesseract' | 'paddle-onnx'): IOcrEngine {
  return requested === 'paddle-onnx' ? paddleEngine : tesseractEngine;
}

self.onmessage = async (event: MessageEvent<OcrRequest>) => {
  const req = event.data;

  try {
    if (req.type === 'terminate') {
      await tesseractEngine.terminate();
      await paddleEngine.terminate();
      return;
    }

    if (req.type === 'recognize') {
      const engine = resolveEngine(req.payload.engine);
      const result = await engine.recognize(req.payload.blob, {
        language: req.payload.language,
        onProgress: (ev) => {
          const progressMsg: OcrMessage = {
            id: req.id,
            kind: 'progress',
            status: ev.status,
            progress: ev.progress,
          };
          self.postMessage(progressMsg);
        },
      });

      const doneMsg: OcrMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        data: result,
      };
      self.postMessage(doneMsg);
    }
  } catch (err) {
    const errorMsg: OcrMessage = {
      id: req.id,
      kind: 'result',
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(errorMsg);
  }
};

