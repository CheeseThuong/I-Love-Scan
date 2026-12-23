import type * as OrtNamespace from 'onnxruntime-web/wasm';
import { postProcessVietnameseOcr } from '../../core/ocr/viPostProcessor';
import type {
  IOcrEngine,
  OcrProgressEvent,
  OcrRecognizeOptions,
  OcrRecognizeOutput,
} from '../../services/ocr/IOcrEngine';
import type {
  OcrLanguage,
  OcrResult,
  RotationAngle,
} from '../../types/scanner';
import { releaseCanvas } from '../../utils/canvasMemory';
import { MatScope, type CvMat, type CvModule } from '../vision/cvTypes';
import {
  measureBoxBlueInkRatio,
  preprocessFormForColorOcr,
} from '../vision/ocrPreprocess';
import { analyzeBitmapSideways, rotateBitmapToBlobs } from './autoOrient';
import {
  REC_HEIGHT,
  buildCtcCharTable,
  buildDetInputTensor,
  buildOcrLinesAndWords,
  cropRotatedTextLine,
  decodeCtcGreedy,
  decodeDbNetBoxes,
  prepareRecBatchTensor,
  type DecodedLineResult,
} from './paddlePreprocess';
import { VietOcrOnnxEngine } from './VietOcrOnnxEngine';

export const OCR_ONNX_CACHE_NAME = 'scanner-ocr-onnx-v1';

export const PADDLE_OCR_ASSET_PATHS = {
  manifest: '/models/ocr/ocr_manifest.json',
  det: '/models/ocr/ppocr_det_int8.onnx',
  rec: '/models/ocr/ppocr_rec_vi_int8.onnx',
  dict: '/models/ocr/vi_dict.txt',
} as const;

interface OcrManifest {
  version: string;
  totalModelBytes: number;
  totalModelMb: number;
  det: {
    inputName: string;
    outputName: string;
    dbThresh: number;
    boxThresh: number;
    unclipRatio: number;
    maxSideDesktop: number;
    maxSideMobile: number;
    sizeBytes: number;
  };
  rec: {
    inputName: string;
    outputName: string;
    recHeight: number;
    maxRecWidth: number;
    ctcBlankIndex: number;
    numClasses: number;
    sizeBytes: number;
  };
  dict: {
    numEntries: number;
    sizeBytes: number;
  };
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Checks whether all Pro ONNX OCR offline assets are already persisted in CacheStorage.
 * Safe to call from both Main Thread UI and Web Workers.
 */
export async function isPaddleOnnxModelCached(origin?: string): Promise<boolean> {
  if (typeof caches === 'undefined') return false;
  try {
    const base =
      origin ?? (typeof self !== 'undefined' && self.location ? self.location.origin : '');
    const cache = await caches.open(OCR_ONNX_CACHE_NAME);
    const urls = [
      `${base}${PADDLE_OCR_ASSET_PATHS.det}`,
      `${base}${PADDLE_OCR_ASSET_PATHS.rec}`,
      `${base}${PADDLE_OCR_ASSET_PATHS.dict}`,
    ];
    const matches = await Promise.all(urls.map((u) => cache.match(u)));
    return matches.every((m) => Boolean(m));
  } catch {
    return false;
  }
}

async function fetchAndCacheAsset(
  url: string,
  label: string,
  contentTypeFallback: string,
  progressStart: number,
  progressEnd: number,
  onProgress?: (ev: OcrProgressEvent) => void
): Promise<{ bytes: Uint8Array; fromCache: boolean }> {
  const hasCaches = typeof caches !== 'undefined';
  const cache = hasCaches ? await caches.open(OCR_ONNX_CACHE_NAME) : null;

  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const ab = await cached.arrayBuffer();
      onProgress?.({
        stage: 'loading-cache',
        status: `Đã nạp ${label} từ bộ nhớ Offline`,
        progress: progressEnd,
        fromCache: true,
      });
      return { bytes: new Uint8Array(ab), fromCache: true };
    }
  }

  onProgress?.({
    stage: 'downloading-model',
    status: `Đang tải ${label}...`,
    progress: progressStart,
    fromCache: false,
  });

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(
      `Không thể tải ${label} (HTTP ${response.status}). Hãy chạy "python ml/ocr/export_paddle_vi_onnx.py" hoặc kết nối mạng lần đầu.`
    );
  }

  const contentType = response.headers.get('content-type') || contentTypeFallback;
  // Guard against SPA HTML fallback masking missing .onnx file
  if (contentType.includes('text/html')) {
    throw new Error(
      `Không tìm thấy tệp model ${label} (server trả về HTML). Hãy kiểm tra public/models/ocr/.`
    );
  }

  const totalHeader = Number(response.headers.get('content-length') || 0);
  let fullBytes: Uint8Array;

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
        const frac = totalHeader > 0 ? Math.min(1, received / totalHeader) : 0.5;
        onProgress?.({
          stage: 'downloading-model',
          status:
            totalHeader > 0
              ? `Đang tải & lưu Offline ${label} (${formatMb(received)} / ${formatMb(totalHeader)})`
              : `Đang tải & lưu Offline ${label} (${formatMb(received)})`,
          progress: progressStart + frac * (progressEnd - progressStart),
          fromCache: false,
          loadedBytes: received,
          totalBytes: totalHeader || undefined,
        });
      }
    }

    fullBytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      fullBytes.set(c, offset);
      offset += c.byteLength;
    }
  } else {
    fullBytes = new Uint8Array(await response.arrayBuffer());
  }

  if (cache) {
    const cacheResp = new Response(fullBytes as unknown as BodyInit, {
      status: 200,
      statusText: 'OK',
      headers: {
        'Content-Type': contentType,
        'Content-Length': String(fullBytes.byteLength),
      },
    });
    await cache.put(url, cacheResp);
  }

  return { bytes: fullBytes, fromCache: false };
}

/**
 * 100% Offline 2-Stage Vietnamese PaddleOCR ONNX Engine (`OnnxPaddleOcrEngine`).
 *
 * Implements `IOcrEngine` inside `src/workers/ocr.worker.ts`:
 *  - Lazy-loads `ppocr_det_int8.onnx` (~1.28 MB) + `ppocr_rec_vi_int8.onnx` (~2.05 MB) + `vi_dict.txt`
 *    into permanent CacheStorage (`scanner-ocr-onnx-v1`) synced with Workbox PWA.
 *  - Preprocessing: Red-stamp suppression preserving black print & blue pen ink.
 *  - Stage 1 (DBNet Detection): `maxSide = 640px` (Mobile) / `960px` (Desktop).
 *  - Stage 2 (Vietnamese CTC Recognition): `height = 48px`, `batch = 1` (Mobile) / `batch = 4` (Desktop).
 *  - Strict memory hygiene: `.dispose()` for every ONNX Tensor, `MatScope.dispose()` for every `cv.Mat`,
 *    `.close()` for every `ImageBitmap`, and `releaseCanvas()` for every OffscreenCanvas.
 */
export class OnnxPaddleOcrEngine implements IOcrEngine {
  readonly engineId = 'paddle-onnx';
  readonly displayName = 'PaddleOCR ONNX (Tiếng Việt INT8)';
  readonly supportedLanguages: readonly OcrLanguage[] = ['vie+eng', 'vie', 'eng'];

  private ortMod: typeof OrtNamespace | null = null;
  private cvMod: CvModule | null = null;
  private detSession: OrtNamespace.InferenceSession | null = null;
  private recSession: OrtNamespace.InferenceSession | null = null;
  private readonly vietOcr = new VietOcrOnnxEngine();
  private charTable: string[] = [];
  private manifest: OcrManifest | null = null;
  private lastLoadedFromCache = false;
  private configuredThreads = 1;

  async getOpenCv(): Promise<CvModule> {
    return this.loadOpenCvInWorker(self.location.origin);
  }

  private async loadOpenCvInWorker(origin: string): Promise<CvModule> {
    if (this.cvMod) return this.cvMod;
    const response = await fetch(`${origin}/wasm/opencv.js`);
    if (!response.ok) {
      throw new Error(`Không thể nạp OpenCV.js WASM cho PaddleOCR (${response.status}).`);
    }
    const scriptText = await response.text();
    const factory = new Function(
      'workerGlobal',
      `
        var Module = {};
        var exports = undefined;
        var module = undefined;
        var define = undefined;
        (function() {
          ${scriptText}
        }).call(workerGlobal);
        return workerGlobal.cv;
      `
    ) as (workerGlobal: typeof globalThis) => unknown;

    const rawCv = factory(self) as
      | (CvModule & {
          then?: (cb: (mod: CvModule & { then?: unknown }) => void) => void;
          onRuntimeInitialized?: () => void;
        })
      | undefined;

    if (!rawCv) {
      throw new Error('OpenCV.js không khởi tạo được trong OCR Worker.');
    }

    const resolved = await new Promise<CvModule>((resolve, reject) => {
      try {
        if (typeof rawCv.Mat === 'function') {
          delete rawCv.then;
          resolve(rawCv);
        } else if (typeof rawCv.then === 'function') {
          rawCv.then((mod) => {
            delete mod.then;
            resolve(mod);
          });
        } else {
          rawCv.onRuntimeInitialized = () => {
            delete rawCv.then;
            resolve(rawCv);
          };
        }
      } catch (err) {
        reject(err);
      }
    });

    this.cvMod = resolved;
    return resolved;
  }

  async init(
    _language: OcrLanguage,
    onProgress?: (event: OcrProgressEvent) => void,
    wasmThreads?: number
  ): Promise<void> {
    if (this.detSession && this.recSession && this.cvMod && this.charTable.length > 0) {
      onProgress?.({
        stage: 'loading-cache',
        status: 'Mô hình Pro ONNX Tiếng Việt đã sẵn sàng trong bộ nhớ',
        progress: 0.3,
        fromCache: true,
      });
      return;
    }

    const origin = self.location.origin;

    // 1. Lazy-load manifest, det INT8, rec INT8, and vi_dict.txt into permanent CacheStorage
    const manifestRes = await fetchAndCacheAsset(
      `${origin}${PADDLE_OCR_ASSET_PATHS.manifest}`,
      'ocr_manifest.json',
      'application/json',
      0.01,
      0.04,
      onProgress
    );
    const parsedManifest = JSON.parse(
      new TextDecoder('utf-8').decode(manifestRes.bytes)
    ) as OcrManifest;
    this.manifest = parsedManifest;

    const detRes = await fetchAndCacheAsset(
      `${origin}${PADDLE_OCR_ASSET_PATHS.det}`,
      'PP-OCRv4 Det INT8 (~1.3 MB)',
      'application/octet-stream',
      0.04,
      0.16,
      onProgress
    );

    const recRes = await fetchAndCacheAsset(
      `${origin}${PADDLE_OCR_ASSET_PATHS.rec}`,
      'PP-OCRv5 Tiếng Việt Rec INT8 (~2.1 MB)',
      'application/octet-stream',
      0.16,
      0.32,
      onProgress
    );

    const dictRes = await fetchAndCacheAsset(
      `${origin}${PADDLE_OCR_ASSET_PATHS.dict}`,
      'Từ điển Tiếng Việt (vi_dict.txt)',
      'text/plain; charset=utf-8',
      0.32,
      0.35,
      onProgress
    );

    this.lastLoadedFromCache =
      manifestRes.fromCache && detRes.fromCache && recRes.fromCache && dictRes.fromCache;

    // 2. Dynamically load onnxruntime-web & OpenCV.js WASM ONLY on demand
    onProgress?.({
      stage: 'initializing',
      status: 'Đang khởi tạo ONNX Runtime Web & OpenCV WASM...',
      progress: 0.38,
      fromCache: this.lastLoadedFromCache,
    });

    const [ort, cv] = await Promise.all([
      import('onnxruntime-web/wasm'),
      this.loadOpenCvInWorker(origin),
    ]);
    this.ortMod = ort;
    this.cvMod = cv;

    const maxRequested = wasmThreads ?? 2;
    this.configuredThreads = self.crossOriginIsolated
      ? Math.min(maxRequested, Math.max(1, self.navigator?.hardwareConcurrency || 2))
      : 1;
    ort.env.wasm.wasmPaths = `${origin}/wasm/ort/`;
    ort.env.wasm.numThreads = this.configuredThreads;
    ort.env.wasm.simd = true;

    const sessionOpts: OrtNamespace.InferenceSession.SessionOptions = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    };

    onProgress?.({
      stage: 'initializing',
      status: 'Đang biên dịch phiên suy luận Detection & Recognition...',
      progress: 0.44,
      fromCache: this.lastLoadedFromCache,
    });

    this.detSession = await ort.InferenceSession.create(detRes.bytes, sessionOpts);
    this.recSession = await ort.InferenceSession.create(recRes.bytes, sessionOpts);

    const dictText = new TextDecoder('utf-8').decode(dictRes.bytes);
    const numClasses = parsedManifest.rec?.numClasses || 928;
    this.charTable = buildCtcCharTable(dictText, numClasses);
  }

  private async decodeBlobToRgba(
    blob: Blob,
    options: OcrRecognizeOptions
  ): Promise<{
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    appliedRotationDeg: RotationAngle;
    rotatedBlob?: Blob;
    rotatedThumbnailBlob?: Blob;
  }> {
    // WebKit/Safari fallback when Worker OffscreenCanvas is unavailable
    if (options.rawRgba && typeof OffscreenCanvas === 'undefined') {
      return {
        rgba: options.rawRgba.data,
        width: options.rawRgba.width,
        height: options.rawRgba.height,
        appliedRotationDeg: 0,
      };
    }

    const bitmap = await createImageBitmap(blob);
    try {
      let appliedRotationDeg: RotationAngle = 0;
      let rotatedBlob: Blob | undefined;
      let rotatedThumbnailBlob: Blob | undefined;
      let activeBitmap: ImageBitmap = bitmap;
      let ownedRotatedBitmap: ImageBitmap | null = null;

      if (options.autoOrient !== false && typeof OffscreenCanvas !== 'undefined') {
        options.onProgress?.({
          stage: 'auto-orienting',
          status: 'Đang kiểm tra chiều dòng chữ (Auto-Orientation)...',
          progress: 0.48,
          fromCache: this.lastLoadedFromCache,
        });
        const metrics = analyzeBitmapSideways(bitmap);
        if (metrics.isSideways) {
          appliedRotationDeg = 90;
          const rotated = await rotateBitmapToBlobs(bitmap, 90);
          rotatedBlob = rotated.blob;
          rotatedThumbnailBlob = rotated.thumbnailBlob;
          ownedRotatedBitmap = await createImageBitmap(rotated.blob);
          activeBitmap = ownedRotatedBitmap;
        }
      }

      try {
        const w = activeBitmap.width;
        const h = activeBitmap.height;
        const canvas = new OffscreenCanvas(w, h);
        try {
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) {
            throw new Error('Không thể khởi tạo OffscreenCanvas 2D cho OCR.');
          }
          ctx.drawImage(activeBitmap, 0, 0, w, h);
          const imageData = ctx.getImageData(0, 0, w, h);
          return {
            rgba: imageData.data,
            width: w,
            height: h,
            appliedRotationDeg,
            rotatedBlob,
            rotatedThumbnailBlob,
          };
        } finally {
          releaseCanvas(canvas);
        }
      } finally {
        if (ownedRotatedBitmap) {
          ownedRotatedBitmap.close();
        }
      }
    } finally {
      bitmap.close();
    }
  }

  async recognize(
    imageBlob: Blob,
    options: OcrRecognizeOptions
  ): Promise<OcrRecognizeOutput> {
    const start = performance.now();
    await this.init(options.language, options.onProgress, options.wasmThreads);

    if (!this.ortMod || !this.cvMod || !this.detSession || !this.recSession) {
      throw new Error('OnnxPaddleOcrEngine chưa sẵn sàng.');
    }

    const ort = this.ortMod;
    const cv = this.cvMod;
    const isMobile = Boolean(options.isMobile);
    const detMaxSide = isMobile
      ? (this.manifest?.det.maxSideMobile ?? 640)
      : (this.manifest?.det.maxSideDesktop ?? 960);
    const recBatchSize = isMobile ? 1 : 4;
    const recHeight = this.manifest?.rec.recHeight ?? REC_HEIGHT;
    const maxRecWidth = this.manifest?.rec.maxRecWidth ?? 1280;
    const blankIdx = this.manifest?.rec.ctcBlankIndex ?? 0;

    const decodedInput = await this.decodeBlobToRgba(imageBlob, options);
    const { rgba, width, height, appliedRotationDeg, rotatedBlob, rotatedThumbnailBlob } =
      decodedInput;

    const scope = new MatScope();
    try {
      const wantHandwritingVietOcr = options.enableHandwritingVietOcr !== false;

      // 1. Shared Form Ink Preprocessor: Red-stamp eraser + Dotted/Underline remover + Blue ink booster
      options.onProgress?.({
        stage: 'recognizing',
        status: 'Khử mộc đỏ, xóa dòng kẻ chấm & dò dòng chữ (Stage 1: DBNet)...',
        progress: 0.52,
        fromCache: this.lastLoadedFromCache,
      });

      const rgbaMat = scope.track(new cv.Mat(height, width, cv.CV_8UC4));
      rgbaMat.data.set(rgba);
      const preRes = preprocessFormForColorOcr(cv, rgbaMat, scope);
      const cleanBgr = preRes.bgrMat;
      const blueInkMask = preRes.blueInkMask;

      // 2. Stage 1 — DBNet Detection (with extra vertical padding for handwriting diacritics)
      const detPrep = buildDetInputTensor(cv, cleanBgr, detMaxSide, scope);
      const detInputName = this.detSession.inputNames[0];
      const detOutputName = this.detSession.outputNames[0];

      const detTensor = new ort.Tensor('float32', detPrep.data, detPrep.dims);
      let detOutputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;
      let probData: Float32Array;
      let probH: number;
      let probW: number;

      try {
        detOutputs = await this.detSession.run({ [detInputName]: detTensor });
        const outTensor = detOutputs[detOutputName];
        probH = outTensor.dims[2] ?? detPrep.resizedH;
        probW = outTensor.dims[3] ?? detPrep.resizedW;
        // Copy out before disposing ONNX output tensor immediately to keep peak RAM low on Safari iOS
        probData = new Float32Array(outTensor.data as Float32Array);
      } finally {
        detTensor.dispose();
        if (detOutputs) {
          for (const key of Object.keys(detOutputs)) {
            detOutputs[key]?.dispose();
          }
        }
      }

      const boxes = decodeDbNetBoxes(cv, probData, probW, probH, width, height, scope, {
        dbThresh: this.manifest?.det.dbThresh ?? 0.3,
        boxThresh: this.manifest?.det.boxThresh ?? 0.5,
        unclipRatio: this.manifest?.det.unclipRatio ?? 1.55,
        verticalPadRatio: wantHandwritingVietOcr ? 0.14 : 0.04,
      });

      if (boxes.length === 0) {
        const emptyResult: OcrResult = {
          fullText: '',
          confidence: 0,
          language: options.language,
          engineName: this.displayName,
          engineMode: 'paddle-onnx',
          durationMs: Math.round(performance.now() - start),
          imageWidth: width,
          imageHeight: height,
          lines: [],
          words: [],
          recognizedAt: Date.now(),
          appliedRotationDeg,
          loadedFromOfflineCache: this.lastLoadedFromCache,
          preprocessed: true,
          vietOcrLinesCount: 0,
        };
        return {
          result: emptyResult,
          rotatedBlob,
          rotatedThumbnailBlob,
        };
      }

      // 3. Stage 2 — High-Res Line Cropping + Sequential CTC Recognition
      // Mobile runs strictly batch = 1 to stay safely below Safari iOS WASM memory ceiling;
      // Desktop uses batch = 4 for maximum throughput.
      const recInputName = this.recSession.inputNames[0];
      const recOutputName = this.recSession.outputNames[0];
      const decodedLines: DecodedLineResult[] = [];
      const lineBlueRatios: number[] = [];

      for (let startIdx = 0; startIdx < boxes.length; startIdx += recBatchSize) {
        const endIdx = Math.min(boxes.length, startIdx + recBatchSize);
        const progressFrac = 0.56 + (endIdx / boxes.length) * 0.28;
        options.onProgress?.({
          stage: 'recognizing',
          status: `Đang đọc dòng chữ Tiếng Việt ${endIdx} / ${boxes.length} (Stage 2: CTC)...`,
          progress: Math.min(0.84, progressFrac),
          fromCache: this.lastLoadedFromCache,
        });

        const batchScope = new MatScope();
        try {
          const crops: CvMat[] = [];
          for (let i = startIdx; i < endIdx; i++) {
            const q = boxes[i].quad;
            const bx0 = Math.min(q[0][0], q[1][0], q[2][0], q[3][0]);
            const by0 = Math.min(q[0][1], q[1][1], q[2][1], q[3][1]);
            const bx1 = Math.max(q[0][0], q[1][0], q[2][0], q[3][0]);
            const by1 = Math.max(q[0][1], q[1][1], q[2][1], q[3][1]);
            lineBlueRatios.push(measureBoxBlueInkRatio(blueInkMask, bx0, by0, bx1, by1));
            crops.push(cropRotatedTextLine(cv, cleanBgr, q, batchScope));
          }

          const recPrep = prepareRecBatchTensor(
            cv,
            crops,
            batchScope,
            recHeight,
            maxRecWidth
          );
          const recTensor = new ort.Tensor('float32', recPrep.data, recPrep.dims);
          let recOutputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;
          try {
            recOutputs = await this.recSession.run({ [recInputName]: recTensor });
            const out = recOutputs[recOutputName];
            const outData = out.data as Float32Array;
            const outBatch = out.dims[0] ?? crops.length;
            const timeSteps = out.dims[1] ?? 1;
            const numClasses = out.dims[2] ?? this.charTable.length;
            const sampleStride = timeSteps * numClasses;

            for (let b = 0; b < outBatch; b++) {
              decodedLines.push(
                decodeCtcGreedy(
                  outData,
                  b * sampleStride,
                  timeSteps,
                  numClasses,
                  this.charTable,
                  blankIdx
                )
              );
            }
          } finally {
            recTensor.dispose();
            if (recOutputs) {
              for (const key of Object.keys(recOutputs)) {
                recOutputs[key]?.dispose();
              }
            }
          }
        } finally {
          batchScope.dispose();
        }
      }

      // 4. Hybrid Intelligent Routing -> VietOCR ONNX for handwritten / blue-ink / low-confidence (< 84%) lines
      let vietOcrLinesCount = 0;
      if (wantHandwritingVietOcr) {
        const candidateIndices: number[] = [];
        for (let i = 0; i < decodedLines.length; i++) {
          const isBluePenLine = (lineBlueRatios[i] ?? 0) >= 0.012;
          const isLowConfLine = (decodedLines[i]?.confidence ?? 0) < 84;
          if (isBluePenLine || isLowConfLine) {
            candidateIndices.push(i);
          }
        }

        if (candidateIndices.length > 0) {
          const vietReady = await this.vietOcr.tryInit(
            ort,
            self.location.origin,
            options.onProgress
          );
          if (vietReady) {
            // Cap routed lines per page on constrained mobile so UX stays snappy
            const maxRouted = isMobile ? 16 : 48;
            const toRoute = candidateIndices.slice(0, maxRouted);
            for (let ri = 0; ri < toRoute.length; ri++) {
              const lineIdx = toRoute[ri];
              options.onProgress?.({
                stage: 'recognizing',
                status: `VietOCR đọc chữ viết tay dòng ${ri + 1} / ${toRoute.length}...`,
                progress: 0.85 + ((ri + 1) / toRoute.length) * 0.13,
                fromCache: this.lastLoadedFromCache,
              });
              const lineScope = new MatScope();
              try {
                const crop = cropRotatedTextLine(cv, cleanBgr, boxes[lineIdx].quad, lineScope);
                const vietRes = await this.vietOcr.recognizeBgrLine(cv, crop);
                if (
                  vietRes &&
                  vietRes.text.length >= 2 &&
                  (vietRes.confidence >= decodedLines[lineIdx].confidence - 4 ||
                    (lineBlueRatios[lineIdx] ?? 0) >= 0.012)
                ) {
                  decodedLines[lineIdx] = {
                    text: vietRes.text,
                    confidence: Math.max(vietRes.confidence, decodedLines[lineIdx].confidence),
                  };
                  vietOcrLinesCount++;
                }
              } finally {
                lineScope.dispose();
              }
            }
          }
        }
      }

      const rawBuilt = buildOcrLinesAndWords(boxes, decodedLines, width, height);
      const cleaned = postProcessVietnameseOcr({
        fullText: rawBuilt.fullText,
        lines: rawBuilt.lines,
        words: rawBuilt.words,
      });

      const engineLabel =
        vietOcrLinesCount > 0
          ? `Pro ONNX Hybrid (PaddleOCR + VietOCR ${vietOcrLinesCount} dòng viết tay)`
          : this.displayName;

      const result: OcrResult = {
        fullText: cleaned.fullText,
        confidence: rawBuilt.confidence,
        language: options.language,
        engineName: engineLabel,
        engineMode: 'paddle-onnx',
        durationMs: Math.round(performance.now() - start),
        imageWidth: width,
        imageHeight: height,
        lines: cleaned.lines,
        words: cleaned.words,
        recognizedAt: Date.now(),
        appliedRotationDeg,
        loadedFromOfflineCache: this.lastLoadedFromCache,
        preprocessed: true,
        vietOcrLinesCount,
      };

      return {
        result,
        rotatedBlob,
        rotatedThumbnailBlob,
      };
    } finally {
      scope.dispose();
    }
  }

  async terminate(): Promise<void> {
    await this.vietOcr.terminate();
    try {
      await this.detSession?.release();
    } catch {
      // ignore
    }
    try {
      await this.recSession?.release();
    } catch {
      // ignore
    }
    this.detSession = null;
    this.recSession = null;
    this.charTable = [];
  }
}

