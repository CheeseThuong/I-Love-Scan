/// <reference lib="webworker" />

import type { RecognizeResult, Worker as TesseractWorker } from 'tesseract.js';
import type {
  IOcrEngine,
  OcrProgressEvent,
  OcrRecognizeOptions,
  OcrRecognizeOutput,
} from '../services/ocr/IOcrEngine';
import { PaddleOnnxOcrEngine } from '../services/ocr/PaddleOnnxOcrEngine';
import type {
  OcrLanguage,
  OcrLine,
  OcrResult,
  OcrWord,
  RotationAngle,
} from '../types/scanner';
import type { OcrMessage, OcrRequest } from '../types/workers';
import {
  analyzeBitmapSideways,
  rotateBitmapToBlobs,
  scoreOcrPass,
} from './ocr/autoOrient';

declare const self: DedicatedWorkerGlobalScope;

export const OCR_TESSDATA_CACHE_NAME = 'scanner-ocr-tessdata-v1';

const LANG_DISPLAY: Record<string, string> = {
  vie: 'Tiếng Việt (vie)',
  eng: 'English (eng)',
};

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function translateTesseractStatus(status: string): string {
  switch (status) {
    case 'loading tesseract core':
      return 'Đang nạp lõi Tesseract WASM...';
    case 'initializing tesseract':
      return 'Đang khởi tạo bộ máy OCR...';
    case 'loading language traineddata':
      return 'Đang nạp mô hình ngôn ngữ (vie/eng)...';
    case 'initializing api':
      return 'Đang chuẩn bị bộ nhận diện...';
    case 'recognizing text':
      return 'Đang nhận diện ký tự OCR...';
    default:
      return status || 'Đang xử lý OCR...';
  }
}

/**
 * Lazy-Loads & permanently caches requested traineddata packs (`vie`, `eng`)
 * in the Cache API (`scanner-ocr-tessdata-v1`), shared with Workbox Runtime Caching.
 * Reports streaming download progress on first activation and instant offline cache hit thereafter.
 */
async function ensureLanguagePacksCached(
  language: OcrLanguage,
  origin: string,
  onProgress?: (ev: OcrProgressEvent) => void
): Promise<{ allFromCache: boolean }> {
  const langs = language.split('+').filter(Boolean);
  if (typeof caches === 'undefined') {
    return { allFromCache: false };
  }

  let allFromCache = true;
  const cache = await caches.open(OCR_TESSDATA_CACHE_NAME);

  for (let i = 0; i < langs.length; i++) {
    const code = langs[i];
    const url = `${origin}/tessdata/${code}.traineddata.gz`;
    const label = LANG_DISPLAY[code] ?? code;

    const existing = await cache.match(url);
    if (existing) {
      onProgress?.({
        stage: 'loading-cache',
        status: `Đã nạp gói ${label} từ bộ nhớ Offline`,
        progress: ((i + 1) / langs.length) * 0.25,
        fromCache: true,
      });
      continue;
    }

    allFromCache = false;
    onProgress?.({
      stage: 'downloading-model',
      status: `Đang tải lần đầu gói ngôn ngữ ${label}...`,
      progress: (i / langs.length) * 0.25,
      fromCache: false,
    });

    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(
        `Không thể tải gói ngôn ngữ OCR "${code}" (HTTP ${response.status}). Cần kết nối mạng lần đầu để lưu Offline.`
      );
    }

    const totalHeader = Number(response.headers.get('content-length') || 0);
    let fullBytes: Uint8Array<ArrayBuffer>;

    if (response.body) {
      const reader = response.body.getReader();
      const chunks: Uint8Array[] = [];
      let received = 0;

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          received += value.byteLength;
          const frac =
            totalHeader > 0 ? Math.min(1, received / totalHeader) : 0.5;
          const statusDetail =
            totalHeader > 0
              ? `Đang tải & lưu Offline ${label} (${formatMb(received)} / ${formatMb(totalHeader)})`
              : `Đang tải & lưu Offline ${label} (${formatMb(received)})`;

          onProgress?.({
            stage: 'downloading-model',
            status: statusDetail,
            progress: ((i + frac) / langs.length) * 0.25,
            fromCache: false,
            loadedBytes: received,
            totalBytes: totalHeader || undefined,
          });
        }
      }

      fullBytes = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) {
        fullBytes.set(chunk, offset);
        offset += chunk.byteLength;
      }
    } else {
      const ab = await response.arrayBuffer();
      fullBytes = new Uint8Array(ab);
    }

    // Store cleanly into Cache Storage for permanent offline reuse by Workbox CacheFirst
    const cacheResponse = new Response(fullBytes, {
      status: 200,
      statusText: 'OK',
      headers: {
        'Content-Type': response.headers.get('content-type') || 'application/gzip',
        'Content-Length': String(fullBytes.byteLength),
      },
    });
    await cache.put(url, cacheResponse);
  }

  return { allFromCache };
}

function extractLinesAndWords(data: RecognizeResult['data']): {
  fullText: string;
  confidence: number;
  lines: OcrLine[];
  words: OcrWord[];
} {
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
    lines,
    words,
  };
}

/**
 * Real Offline-First Tesseract.js OCR Engine implementing IOcrEngine.
 * Features:
 * - Lazy-Load + permanent Cache Storage persistence (`scanner-ocr-tessdata-v1`)
 * - Automatic 0° / 90° / 180° / 270° Auto-Orientation before recognition
 * - Local same-origin WASM core & traineddata (100% client-side, zero cloud)
 */
class TesseractOcrEngine implements IOcrEngine {
  readonly engineId = 'tesseract-wasm';
  readonly displayName = 'Tesseract.js WASM (LSTM)';
  readonly supportedLanguages: readonly OcrLanguage[] = ['vie+eng', 'vie', 'eng'];

  private worker: TesseractWorker | null = null;
  private activeLanguage: OcrLanguage | null = null;
  private lastLoadedFromCache = false;
  private currentProgressCb: ((event: OcrProgressEvent) => void) | null = null;
  private progressRange: [number, number] = [0.25, 0.5];
  private progressStage: OcrProgressEvent['stage'] = 'initializing';

  async init(
    language: OcrLanguage,
    onProgress?: (event: OcrProgressEvent) => void
  ): Promise<void> {
    this.currentProgressCb = onProgress ?? null;
    const origin = self.location.origin;

    // 1. Lazy-load & ensure language packs are cached in Cache Storage
    const { allFromCache } = await ensureLanguagePacksCached(
      language,
      origin,
      onProgress
    );
    this.lastLoadedFromCache = allFromCache;

    if (this.worker && this.activeLanguage === language) {
      onProgress?.({
        stage: 'loading-cache',
        status: 'Bộ máy OCR đã sẵn sàng trong bộ nhớ',
        progress: 0.3,
        fromCache: true,
      });
      return;
    }

    if (this.worker) {
      await this.worker.terminate();
      this.worker = null;
      this.activeLanguage = null;
    }

    this.progressStage = 'initializing';
    this.progressRange = [0.25, 0.45];

    const { createWorker, OEM } = await import('tesseract.js');
    const worker = await createWorker(language, OEM.LSTM_ONLY, {
      workerPath: `${origin}/wasm/tesseract/worker.min.js`,
      corePath: `${origin}/wasm/tesseract`,
      langPath: `${origin}/tessdata`,
      workerBlobURL: false,
      gzip: true,
      cacheMethod: 'none',
      logger: (msg) => {
        const raw = typeof msg.progress === 'number' ? msg.progress : 0;
        const [minP, maxP] = this.progressRange;
        this.currentProgressCb?.({
          stage: this.progressStage,
          status: translateTesseractStatus(msg.status),
          progress: minP + raw * (maxP - minP),
          fromCache: this.lastLoadedFromCache,
        });
      },
    });

    await worker.setParameters({
      preserve_interword_spaces: '1',
    });

    this.worker = worker;
    this.activeLanguage = language;
  }

  async recognize(
    imageBlob: Blob,
    options: OcrRecognizeOptions
  ): Promise<OcrRecognizeOutput> {
    const start = performance.now();
    const autoOrient = options.autoOrient !== false;
    this.currentProgressCb = options.onProgress ?? null;

    await this.init(options.language, options.onProgress);
    if (!this.worker) {
      throw new Error('Không thể khởi tạo Tesseract Worker.');
    }

    const bitmap = await createImageBitmap(imageBlob);
    try {
      let primaryAngle: RotationAngle = 0;
      let primaryBlob: Blob = imageBlob;
      let primaryThumb: Blob | undefined;
      let primaryW = bitmap.width;
      let primaryH = bitmap.height;
      let inkRatio = 0.05;

      // 2. Auto-Orientation Step A: Fast projection-profile check for 90°/270° sideways pages
      if (autoOrient) {
        options.onProgress?.({
          stage: 'auto-orienting',
          status: 'Đang kiểm tra chiều dòng chữ (Auto-Orientation)...',
          progress: 0.48,
          fromCache: this.lastLoadedFromCache,
        });

        const metrics = analyzeBitmapSideways(bitmap);
        inkRatio = metrics.inkRatio;

        if (metrics.isSideways) {
          primaryAngle = 90;
          options.onProgress?.({
            stage: 'auto-orienting',
            status: 'Phát hiện văn bản xoay ngang — đang tự động xoay +90°...',
            progress: 0.52,
            fromCache: this.lastLoadedFromCache,
          });
          const rotated = await rotateBitmapToBlobs(bitmap, 90);
          primaryBlob = rotated.blob;
          primaryThumb = rotated.thumbnailBlob;
          primaryW = rotated.width;
          primaryH = rotated.height;
        }
      }

      // 3. Primary Recognition Pass
      this.progressStage = 'recognizing';
      this.progressRange = [0.52, 0.88];
      const primaryRec = await this.worker.recognize(
        primaryBlob,
        {},
        { text: true, blocks: true }
      );
      let chosen = extractLinesAndWords(primaryRec.data);
      let chosenAngle: RotationAngle = primaryAngle;
      let chosenBlob: Blob | undefined = primaryAngle !== 0 ? primaryBlob : undefined;
      let chosenThumb: Blob | undefined = primaryThumb;
      let chosenW = primaryW;
      let chosenH = primaryH;

      // 4. Auto-Orientation Step B: Upside-down (180° / 270°) verification when page is
      // sideways or confidence is unexpectedly low despite visible text ink
      const primaryScore = scoreOcrPass(chosen.confidence, chosen.words);
      const shouldCheckFlip180 =
        autoOrient &&
        inkRatio >= 0.01 &&
        (primaryAngle === 90 || chosen.confidence < 54 || chosen.words.length < 4);

      if (shouldCheckFlip180) {
        const flipAngle = ((primaryAngle + 180) % 360) as RotationAngle;
        options.onProgress?.({
          stage: 'auto-orienting',
          status: `Đang kiểm chứng hướng ngược (${flipAngle}°) để chọn chiều chữ chuẩn...`,
          progress: 0.89,
          fromCache: this.lastLoadedFromCache,
        });

        const flipped = await rotateBitmapToBlobs(bitmap, flipAngle);
        this.progressStage = 'recognizing';
        this.progressRange = [0.9, 0.99];
        const flipRec = await this.worker.recognize(
          flipped.blob,
          {},
          { text: true, blocks: true }
        );
        const flipExtracted = extractLinesAndWords(flipRec.data);
        const flipScore = scoreOcrPass(flipExtracted.confidence, flipExtracted.words);

        // Adopt the 180°-flipped orientation when it clearly outperforms the first pass
        if (
          flipScore > primaryScore * 1.15 &&
          flipExtracted.confidence >= chosen.confidence + 5
        ) {
          chosen = flipExtracted;
          chosenAngle = flipAngle;
          chosenBlob = flipped.blob;
          chosenThumb = flipped.thumbnailBlob;
          chosenW = flipped.width;
          chosenH = flipped.height;
        }
      }

      const result: OcrResult = {
        fullText: chosen.fullText,
        confidence: chosen.confidence,
        language: options.language,
        engineName: this.displayName,
        durationMs: Math.round(performance.now() - start),
        imageWidth: chosenW,
        imageHeight: chosenH,
        lines: chosen.lines,
        words: chosen.words,
        recognizedAt: Date.now(),
        appliedRotationDeg: chosenAngle,
        loadedFromOfflineCache: this.lastLoadedFromCache,
      };

      return {
        result,
        rotatedBlob: chosenAngle !== 0 ? chosenBlob : undefined,
        rotatedThumbnailBlob: chosenAngle !== 0 ? chosenThumb : undefined,
      };
    } finally {
      bitmap.close();
    }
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
      const output = await engine.recognize(req.payload.blob, {
        language: req.payload.language,
        autoOrient: req.payload.autoOrient ?? true,
        onProgress: (ev) => {
          const progressMsg: OcrMessage = {
            id: req.id,
            kind: 'progress',
            stage: ev.stage,
            status: ev.status,
            progress: ev.progress,
            fromCache: ev.fromCache,
            loadedBytes: ev.loadedBytes,
            totalBytes: ev.totalBytes,
          };
          self.postMessage(progressMsg);
        },
      });

      const doneMsg: OcrMessage = {
        id: req.id,
        kind: 'result',
        ok: true,
        data: output.result,
        rotatedBlob: output.rotatedBlob,
        rotatedThumbnailBlob: output.rotatedThumbnailBlob,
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
