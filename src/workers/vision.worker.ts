/// <reference lib="webworker" />

import type {
  CornerDetectionResult,
  DetectionMethod,
  FilterMode,
  LiveFrameAnalysis,
  QuadPoints,
  RotationAngle,
  VisionEngineStatus,
} from '../types/scanner';
import type {
  ComposeCccdWire,
  IngestAndDetectWire,
  TransferableImage,
  VisionRequest,
  VisionResponse,
  WarpAndEnhanceWire,
} from '../types/workers';
import {
  DEFAULT_FULL_FRAME_QUAD,
  MAX_STORAGE_LONG_EDGE,
  THUMBNAIL_LONG_EDGE,
  clampQuad,
  cloneQuad,
  computeWarpedDimensions,
  distance2D,
  orderQuadPoints,
} from '../utils/geometry';
import { MatScope, type CvMat, type CvModule } from './vision/cvTypes';
import { OpenCvDocDetector } from './vision/OpenCvDocDetector';
import { OnnxDocDetector, type OnnxModelSource } from './vision/OnnxDocDetector';
import {
  DEFAULT_SHARPNESS_THRESHOLD,
  computeLaplacianSharpness,
} from './vision/sharpness';

declare const self: DedicatedWorkerGlobalScope;

const THUMBNAIL_JPEG_QUALITY = 0.75;

let cvInstance: CvModule | null = null;
let cvDetector: OpenCvDocDetector | null = null;
let onnxDetector: OnnxDocDetector | null = null;
let ortThreads = 1;
let initPromise: Promise<VisionEngineStatus> | null = null;

async function loadOpenCV(): Promise<CvModule> {
  if (cvInstance) return cvInstance;

  const url = `${self.location.origin}/wasm/opencv.js`;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Không thể tải OpenCV.js WASM (${response.status})`);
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
  ) as (workerGlobal: DedicatedWorkerGlobalScope) => unknown;

  const rawCv = factory(self) as
    | (CvModule & {
        then?: (cb: (mod: CvModule & { then?: unknown }) => void) => void;
        onRuntimeInitialized?: () => void;
      })
    | undefined;

  if (!rawCv) {
    throw new Error('OpenCV.js không trả về đối tượng cv hợp lệ.');
  }

  // Delete Emscripten self-resolving .then before Promise resolution to avoid infinite loop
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

  cvInstance = resolved;
  cvDetector = new OpenCvDocDetector(resolved);
  return resolved;
}

async function initOnnxDetector(cv: CvModule): Promise<OnnxDocDetector> {
  if (onnxDetector) return onnxDetector;

  const origin = self.location.origin;
  ortThreads = self.crossOriginIsolated
    ? Math.min(4, Math.max(1, self.navigator?.hardwareConcurrency || 2))
    : 1;
  OnnxDocDetector.configureRuntime(`${origin}/wasm/ort/`, ortThreads);

  const detector = new OnnxDocDetector(cv);
  const sources: OnnxModelSource[] = [
    {
      id: 'doc-seg',
      url: `${origin}/models/doc-seg.onnx`,
      configUrl: `${origin}/models/doc-seg.json`,
      label: 'ONNX Segmentation (doc-seg.onnx)',
    },
    {
      id: 'docaligner-lcnet100',
      url: `${origin}/models/docaligner-lcnet100.onnx`,
      label: 'DocAligner PP-LCNet100 (ONNX)',
    },
  ];

  const loaded = await detector.loadFirstAvailable(sources);
  if (!loaded) {
    console.info(
      '[vision.worker] Không tìm thấy model ONNX hợp lệ trong /public/models/ — tự động dùng OpenCV Lab-CLAHE + HSV-S Multi-Strategy.',
      detector.loadErrors
    );
  }
  onnxDetector = detector;
  return detector;
}

function getStatus(): VisionEngineStatus {
  const ready = Boolean(onnxDetector?.ready);
  return {
    opencvReady: cvInstance !== null,
    onnxReady: ready,
    onnxModelName: ready ? (onnxDetector?.source?.label ?? 'ONNX Model') : null,
    onnxModelPath: ready ? (onnxDetector?.source?.url ?? null) : null,
    onnxOutputKind: ready ? (onnxDetector?.kind ?? null) : null,
    onnxThreads: ortThreads,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
  };
}

async function ensureInitialized(): Promise<VisionEngineStatus> {
  if (!initPromise) {
    initPromise = (async () => {
      const cv = await loadOpenCV();
      await initOnnxDetector(cv);
      return getStatus();
    })();
  }
  return initPromise;
}

// ==================== TRANSFERABLE & CANVAS HELPERS ====================

async function decodeTransferableImage(image: TransferableImage): Promise<ImageBitmap> {
  const blob = new Blob([image.buffer], { type: image.mimeType || 'image/jpeg' });
  return createImageBitmap(blob);
}

async function blobToTransferable(blob: Blob): Promise<TransferableImage> {
  const buffer = await blob.arrayBuffer();
  return {
    buffer,
    mimeType: blob.type || 'image/jpeg',
  };
}

async function bitmapToRgbaMat(
  cv: CvModule,
  bitmap: ImageBitmap,
  maxLongEdge: number | null,
  scope: MatScope
): Promise<CvMat> {
  const srcW = bitmap.width;
  const srcH = bitmap.height;
  const longEdge = Math.max(srcW, srcH);
  const scale = maxLongEdge && longEdge > maxLongEdge ? maxLongEdge / longEdge : 1;
  const targetW = Math.max(16, Math.round(srcW * scale));
  const targetH = Math.max(16, Math.round(srcH * scale));

  const canvas = new OffscreenCanvas(targetW, targetH);
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);
    const imageData = ctx.getImageData(0, 0, targetW, targetH);

    const mat = scope.track(new cv.Mat(targetH, targetW, cv.CV_8UC4));
    mat.data.set(imageData.data);
    return mat;
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

async function bitmapToNormalizedTransferable(
  bitmap: ImageBitmap,
  maxLongEdge: number,
  quality = 0.92
): Promise<{ image: TransferableImage; width: number; height: number }> {
  const srcW = bitmap.width;
  const srcH = bitmap.height;
  const longEdge = Math.max(srcW, srcH);
  const scale = longEdge > maxLongEdge ? maxLongEdge / longEdge : 1;
  const outW = Math.max(1, Math.round(srcW * scale));
  const outH = Math.max(1, Math.round(srcH * scale));

  const canvas = new OffscreenCanvas(outW, outH);
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, outW, outH);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, outW, outH);

    const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality });
    const image = await blobToTransferable(blob);
    return { image, width: outW, height: outH };
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

/**
 * Encodes a processed RGBA cv.Mat into:
 *  - High-res processed JPEG (quality 0.92) as a Transferable ArrayBuffer
 *  - Lightweight thumbnail JPEG (width/long edge <= 360px, quality 0.75) as a Transferable ArrayBuffer
 */
async function rgbaMatToTransferables(
  rgbaMat: CvMat,
  quality = 0.92
): Promise<{
  processedImage: TransferableImage;
  thumbnailImage: TransferableImage;
  width: number;
  height: number;
}> {
  const width = rgbaMat.cols;
  const height = rgbaMat.rows;

  // Copy bytes from WASM heap BEFORE Mat is deleted in finally
  const rgbaCopy = new Uint8ClampedArray(rgbaMat.data);
  const imageData = new ImageData(rgbaCopy, width, height);

  const canvas = new OffscreenCanvas(width, height);
  const thumbCanvas = new OffscreenCanvas(1, 1);
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    ctx.putImageData(imageData, 0, 0);
    const processedBlob = await canvas.convertToBlob({ type: 'image/jpeg', quality });

    // Pre-generate 360px JPEG 0.75 thumbnail for instant 60fps grid scrolling
    const longEdge = Math.max(width, height);
    const thumbScale = longEdge > THUMBNAIL_LONG_EDGE ? THUMBNAIL_LONG_EDGE / longEdge : 1;
    const thumbW = Math.max(1, Math.round(width * thumbScale));
    const thumbH = Math.max(1, Math.round(height * thumbScale));
    thumbCanvas.width = thumbW;
    thumbCanvas.height = thumbH;
    const thumbCtx = thumbCanvas.getContext('2d');
    if (!thumbCtx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    thumbCtx.imageSmoothingEnabled = true;
    thumbCtx.imageSmoothingQuality = 'high';
    thumbCtx.drawImage(canvas, 0, 0, thumbW, thumbH);
    const thumbnailBlob = await thumbCanvas.convertToBlob({
      type: 'image/jpeg',
      quality: THUMBNAIL_JPEG_QUALITY,
    });

    const [processedImage, thumbnailImage] = await Promise.all([
      blobToTransferable(processedBlob),
      blobToTransferable(thumbnailBlob),
    ]);

    return { processedImage, thumbnailImage, width, height };
  } finally {
    canvas.width = 0;
    canvas.height = 0;
    thumbCanvas.width = 0;
    thumbCanvas.height = 0;
  }
}

// ==================== HYBRID 4-CORNER DETECTOR ====================

async function detectCornersOnMat(
  rgba: CvMat,
  options: {
    useOnnx: boolean;
    liveMode: boolean;
    minAreaFraction?: number;
  }
): Promise<CornerDetectionResult> {
  const start = performance.now();
  await ensureInitialized();

  const { useOnnx, liveMode, minAreaFraction } = options;

  let onnxResult: Awaited<ReturnType<OnnxDocDetector['detect']>> = null;
  if (useOnnx && onnxDetector?.ready) {
    try {
      onnxResult = await onnxDetector.detect(rgba);
    } catch (err) {
      console.warn('[vision.worker] ONNX inference failed, falling back to OpenCV:', err);
    }
  }

  const onnxMethod: DetectionMethod =
    onnxResult?.kind === 'segmentation' ? 'onnx-seg' : 'onnx';

  // Fast path on live camera stream (15–30 FPS) when ONNX returns high-confidence corners
  if (liveMode && onnxResult && onnxResult.confidence >= 0.52) {
    return {
      corners: onnxResult.corners,
      confidence: Number(onnxResult.confidence.toFixed(3)),
      method: onnxMethod,
      durationMs: Math.round(performance.now() - start),
      onnxUsed: true,
    };
  }

  // Multi-strategy OpenCV detector (Lab-CLAHE + HSV-S, 5x5x3 MORPH_CLOSE, 4-line recovery, Sobel gradient scoring)
  const cvResult = cvDetector
    ? cvDetector.detect(rgba, {
        workLongEdge: liveMode ? 360 : 720,
        minAreaFraction: minAreaFraction ?? (liveMode ? 0.04 : 0.05),
      })
    : null;

  let chosenCorners: QuadPoints = cloneQuad(DEFAULT_FULL_FRAME_QUAD);
  let confidence = 0;
  let method: DetectionMethod = 'full-frame';

  if (onnxResult && cvResult) {
    const meanDelta =
      onnxResult.corners.reduce(
        (acc, pt, idx) => acc + distance2D(pt, cvResult.corners[idx]),
        0
      ) / 4;

    if (meanDelta <= 0.05) {
      // Strong agreement: fuse ONNX semantic localization + OpenCV sharp gradient edges
      const wCv = 0.58;
      const wOnnx = 0.42;
      const fused = [0, 1, 2, 3].map((i) => ({
        x: onnxResult!.corners[i].x * wOnnx + cvResult.corners[i].x * wCv,
        y: onnxResult!.corners[i].y * wOnnx + cvResult.corners[i].y * wCv,
      })) as QuadPoints;
      chosenCorners = clampQuad(orderQuadPoints(fused));
      confidence = Math.min(0.99, Math.max(onnxResult.confidence, cvResult.confidence) + 0.05);
      method = 'onnx+opencv';
    } else if (onnxResult.confidence >= 0.56) {
      chosenCorners = onnxResult.corners;
      confidence = onnxResult.confidence;
      method = onnxMethod;
    } else {
      chosenCorners = cvResult.corners;
      confidence = cvResult.confidence;
      method = 'opencv';
    }
  } else if (onnxResult) {
    chosenCorners = onnxResult.corners;
    confidence = onnxResult.confidence;
    method = onnxMethod;
  } else if (cvResult) {
    chosenCorners = cvResult.corners;
    confidence = cvResult.confidence;
    method = 'opencv';
  }

  return {
    corners: chosenCorners,
    confidence: Number(confidence.toFixed(3)),
    method,
    durationMs: Math.round(performance.now() - start),
    onnxUsed: Boolean(onnxResult),
  };
}

async function analyzeLiveFrame(
  bitmap: ImageBitmap,
  useOnnx: boolean,
  sharpnessThreshold = DEFAULT_SHARPNESS_THRESHOLD,
  minAreaFraction?: number
): Promise<LiveFrameAnalysis> {
  const start = performance.now();
  await ensureInitialized();
  const cv = await loadOpenCV();

  const scope = new MatScope();
  try {
    const workRgba = await bitmapToRgbaMat(cv, bitmap, 480, scope);

    const detection = await detectCornersOnMat(workRgba, {
      useOnnx,
      liveMode: true,
      minAreaFraction,
    });

    const validQuad = detection.method !== 'full-frame' ? detection.corners : null;
    const sharpnessMetrics = computeLaplacianSharpness(
      cv,
      workRgba,
      validQuad,
      sharpnessThreshold
    );

    return {
      detection,
      sharpness: sharpnessMetrics.laplacianVariance,
      isSharp: sharpnessMetrics.isSharp,
      sharpnessThreshold: sharpnessMetrics.threshold,
      totalMs: Math.round(performance.now() - start),
    };
  } finally {
    scope.dispose();
  }
}

async function detectCornersOnBitmap(
  bitmap: ImageBitmap,
  useOnnx: boolean,
  minAreaFraction?: number
): Promise<CornerDetectionResult> {
  await ensureInitialized();
  const cv = await loadOpenCV();
  const scope = new MatScope();
  try {
    const workRgba = await bitmapToRgbaMat(cv, bitmap, 768, scope);
    return await detectCornersOnMat(workRgba, {
      useOnnx,
      liveMode: false,
      minAreaFraction,
    });
  } finally {
    scope.dispose();
  }
}

// ==================== PERSPECTIVE WARP & DOCUMENT FILTERS ====================

function normalizeIlluminationChannel(
  cv: CvModule,
  singleChannel: CvMat,
  scope: MatScope,
  targetWhite = 246
): CvMat {
  const h = singleChannel.rows;
  const w = singleChannel.cols;

  const smallW = Math.max(16, Math.round(w / 4));
  const smallH = Math.max(16, Math.round(h / 4));
  const small = scope.track(new cv.Mat());
  cv.resize(singleChannel, small, new cv.Size(smallW, smallH), 0, 0, cv.INTER_AREA);

  const k = Math.max(15, Math.min(51, Math.round(Math.min(smallW, smallH) * 0.14) | 1));
  const smallBlur = scope.track(new cv.Mat());
  cv.GaussianBlur(small, smallBlur, new cv.Size(k, k), 0);

  const bg = scope.track(new cv.Mat());
  cv.resize(smallBlur, bg, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);

  const floorMat = scope.track(new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(22)));
  const safeBg = scope.track(new cv.Mat());
  cv.max(bg, floorMat, safeBg);

  const normalized = scope.track(new cv.Mat());
  cv.divide(singleChannel, safeBg, normalized, targetWhite, cv.CV_8UC1);
  return normalized;
}

function applyDocumentFilter(
  cv: CvModule,
  srcRgba: CvMat,
  filter: FilterMode,
  brightness: number,
  contrast: number,
  scope: MatScope
): CvMat {
  const rgb = scope.track(new cv.Mat());
  cv.cvtColor(srcRgba, rgb, cv.COLOR_RGBA2RGB);

  let processedRgb: CvMat;

  if (filter === 'magic-color') {
    const lab = scope.track(new cv.Mat());
    cv.cvtColor(rgb, lab, cv.COLOR_RGB2Lab);

    const channels = scope.track(new cv.MatVector());
    cv.split(lab, channels);
    const lChan = scope.track(channels.get(0));
    const aChan = scope.track(channels.get(1));
    const bChan = scope.track(channels.get(2));

    const lNorm = normalizeIlluminationChannel(cv, lChan, scope, 248);

    const clahe = scope.track(
      cv.createCLAHE
        ? cv.createCLAHE(2.0, new cv.Size(8, 8))
        : new cv.CLAHE(2.0, new cv.Size(8, 8))
    );
    const lClahe = scope.track(new cv.Mat());
    clahe.apply(lNorm, lClahe);

    const lBlend = scope.track(new cv.Mat());
    cv.addWeighted(lNorm, 0.55, lClahe, 0.45, 0, lBlend);

    const aBoost = scope.track(new cv.Mat());
    const bBoost = scope.track(new cv.Mat());
    aChan.convertTo(aBoost, -1, 1.12, -128 * 0.12);
    bChan.convertTo(bBoost, -1, 1.12, -128 * 0.12);

    const mergedVec = scope.track(new cv.MatVector());
    mergedVec.push_back(lBlend);
    mergedVec.push_back(aBoost);
    mergedVec.push_back(bBoost);

    const labEnhanced = scope.track(new cv.Mat());
    cv.merge(mergedVec, labEnhanced);

    const rgbTemp = scope.track(new cv.Mat());
    cv.cvtColor(labEnhanced, rgbTemp, cv.COLOR_Lab2RGB);

    const blur = scope.track(new cv.Mat());
    cv.GaussianBlur(rgbTemp, blur, new cv.Size(0, 0), 1.4);
    processedRgb = scope.track(new cv.Mat());
    cv.addWeighted(rgbTemp, 1.38, blur, -0.38, 0, processedRgb);
  } else if (filter === 'document-bw') {
    const gray = scope.track(new cv.Mat());
    cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);

    const lNorm = normalizeIlluminationChannel(cv, gray, scope, 250);
    const denoised = scope.track(new cv.Mat());
    cv.GaussianBlur(lNorm, denoised, new cv.Size(3, 3), 0);

    const blockSize = Math.max(
      15,
      Math.min(51, Math.round(Math.min(gray.cols, gray.rows) * 0.025) | 1)
    );
    const bw = scope.track(new cv.Mat());
    cv.adaptiveThreshold(
      denoised,
      bw,
      255,
      cv.ADAPTIVE_THRESH_GAUSSIAN_C,
      cv.THRESH_BINARY,
      blockSize,
      11
    );

    const bwRgba = scope.track(new cv.Mat());
    cv.cvtColor(bw, bwRgba, cv.COLOR_GRAY2RGBA);
    processedRgb = scope.track(new cv.Mat());
    cv.cvtColor(bwRgba, processedRgb, cv.COLOR_RGBA2RGB);
  } else if (filter === 'grayscale') {
    const gray = scope.track(new cv.Mat());
    cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);
    const lNorm = normalizeIlluminationChannel(cv, gray, scope, 246);

    const clahe = scope.track(
      cv.createCLAHE
        ? cv.createCLAHE(2.2, new cv.Size(8, 8))
        : new cv.CLAHE(2.2, new cv.Size(8, 8))
    );
    const enhanced = scope.track(new cv.Mat());
    clahe.apply(lNorm, enhanced);

    const grayRgba = scope.track(new cv.Mat());
    cv.cvtColor(enhanced, grayRgba, cv.COLOR_GRAY2RGBA);
    processedRgb = scope.track(new cv.Mat());
    cv.cvtColor(grayRgba, processedRgb, cv.COLOR_RGBA2RGB);
  } else if (filter === 'sharpen') {
    const blur = scope.track(new cv.Mat());
    cv.GaussianBlur(rgb, blur, new cv.Size(0, 0), 1.6);
    processedRgb = scope.track(new cv.Mat());
    cv.addWeighted(rgb, 1.65, blur, -0.65, 0, processedRgb);
  } else {
    processedRgb = rgb;
  }

  let finalRgb = processedRgb;
  if (brightness !== 0 || contrast !== 0) {
    const alpha = Math.max(0.3, 1 + contrast / 100);
    const beta = brightness * 1.6 + 128 * (1 - alpha);
    finalRgb = scope.track(new cv.Mat());
    processedRgb.convertTo(finalRgb, -1, alpha, beta);
  }

  const outRgba = scope.track(new cv.Mat());
  cv.cvtColor(finalRgb, outRgba, cv.COLOR_RGB2RGBA);
  return outRgba;
}

function warpMatByQuad(
  cv: CvModule,
  srcMat: CvMat,
  corners: QuadPoints,
  maxLongEdge: number,
  scope: MatScope
): CvMat {
  const srcW = srcMat.cols;
  const srcH = srcMat.rows;
  const ordered = clampQuad(orderQuadPoints(corners));
  const { width: outW, height: outH } = computeWarpedDimensions(
    ordered,
    srcW,
    srcH,
    Math.min(maxLongEdge, MAX_STORAGE_LONG_EDGE)
  );

  const srcTri = scope.track(
    cv.matFromArray(4, 1, cv.CV_32FC2, [
      ordered[0].x * srcW,
      ordered[0].y * srcH,
      ordered[1].x * srcW,
      ordered[1].y * srcH,
      ordered[2].x * srcW,
      ordered[2].y * srcH,
      ordered[3].x * srcW,
      ordered[3].y * srcH,
    ])
  );
  const dstTri = scope.track(
    cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, outW, 0, outW, outH, 0, outH])
  );

  const transformMatrix = scope.track(cv.getPerspectiveTransform(srcTri, dstTri));
  const warpedMat = scope.track(new cv.Mat());
  cv.warpPerspective(
    srcMat,
    warpedMat,
    transformMatrix,
    new cv.Size(outW, outH),
    cv.INTER_CUBIC,
    cv.BORDER_REPLICATE
  );
  return warpedMat;
}

async function warpAndEnhanceBitmap(
  bitmap: ImageBitmap,
  corners: QuadPoints,
  filter: FilterMode,
  brightness: number,
  contrast: number,
  rotation: RotationAngle,
  maxLongEdge: number
): Promise<WarpAndEnhanceWire> {
  const start = performance.now();
  const cv = await loadOpenCV();

  const scope = new MatScope();
  try {
    const srcMat = await bitmapToRgbaMat(cv, bitmap, null, scope);
    const warpedMat = warpMatByQuad(cv, srcMat, corners, maxLongEdge, scope);

    let orientedMat = warpedMat;
    if (rotation !== 0) {
      orientedMat = scope.track(new cv.Mat());
      const rotCode =
        rotation === 90
          ? cv.ROTATE_90_CLOCKWISE
          : rotation === 180
            ? cv.ROTATE_180
            : cv.ROTATE_90_COUNTERCLOCKWISE;
      cv.rotate(warpedMat, orientedMat, rotCode);
    }

    const filteredMat = applyDocumentFilter(
      cv,
      orientedMat,
      filter,
      brightness,
      contrast,
      scope
    );

    const { processedImage, thumbnailImage, width, height } =
      await rgbaMatToTransferables(filteredMat, 0.92);

    return {
      processedImage,
      thumbnailImage,
      width,
      height,
      durationMs: Math.round(performance.now() - start),
    };
  } finally {
    scope.dispose();
  }
}

// ==================== 2-SIDE CCCD A4 COMPOSITION ====================

async function composeCccdA4(params: {
  frontImage: TransferableImage;
  frontCorners?: QuadPoints;
  backImage: TransferableImage;
  backCorners?: QuadPoints;
  useOnnx: boolean;
  filter: FilterMode;
}): Promise<ComposeCccdWire> {
  const start = performance.now();
  await ensureInitialized();
  const cv = await loadOpenCV();

  const A4_W = 1654;
  const A4_H = 2339;
  const CARD_W = 1080;
  const CARD_H = Math.round(CARD_W / 1.5858);

  const frontBitmap = await decodeTransferableImage(params.frontImage);
  const backBitmap = await decodeTransferableImage(params.backImage);

  const scope = new MatScope();
  try {
    const prepareCard = async (
      bitmap: ImageBitmap,
      providedCorners?: QuadPoints
    ): Promise<CvMat> => {
      const srcMat = await bitmapToRgbaMat(cv, bitmap, MAX_STORAGE_LONG_EDGE, scope);
      let quad = providedCorners;
      if (!quad) {
        const det = await detectCornersOnMat(srcMat, {
          useOnnx: params.useOnnx,
          liveMode: false,
          minAreaFraction: 0.03,
        });
        quad = det.corners;
      }

      const warped = warpMatByQuad(cv, srcMat, quad, 1600, scope);

      let landscape = warped;
      if (warped.rows > warped.cols) {
        landscape = scope.track(new cv.Mat());
        cv.rotate(warped, landscape, cv.ROTATE_90_CLOCKWISE);
      }

      const enhanced = applyDocumentFilter(cv, landscape, params.filter, 0, 0, scope);
      const fitted = scope.track(new cv.Mat());
      cv.resize(enhanced, fitted, new cv.Size(CARD_W, CARD_H), 0, 0, cv.INTER_CUBIC);
      return fitted;
    };

    const frontCard = await prepareCard(frontBitmap, params.frontCorners);
    const backCard = await prepareCard(backBitmap, params.backCorners);

    const a4Canvas = scope.track(
      new cv.Mat(A4_H, A4_W, cv.CV_8UC4, new cv.Scalar(255, 255, 255, 255))
    );

    const marginX = Math.round((A4_W - CARD_W) / 2);
    const topY = Math.round(A4_H * 0.16);
    const bottomY = topY + CARD_H + Math.round(A4_H * 0.09);

    const frontRoi = scope.track(a4Canvas.roi(new cv.Rect(marginX, topY, CARD_W, CARD_H)));
    frontCard.copyTo(frontRoi);

    const backRoi = scope.track(a4Canvas.roi(new cv.Rect(marginX, bottomY, CARD_W, CARD_H)));
    backCard.copyTo(backRoi);

    const borderColor = new cv.Scalar(203, 213, 225, 255);
    cv.rectangle(
      a4Canvas,
      { x: marginX, y: topY },
      { x: marginX + CARD_W, y: topY + CARD_H },
      borderColor,
      2
    );
    cv.rectangle(
      a4Canvas,
      { x: marginX, y: bottomY },
      { x: marginX + CARD_W, y: bottomY + CARD_H },
      borderColor,
      2
    );

    const { processedImage, thumbnailImage, width, height } =
      await rgbaMatToTransferables(a4Canvas, 0.93);

    return {
      processedImage,
      thumbnailImage,
      width,
      height,
      durationMs: Math.round(performance.now() - start),
    };
  } finally {
    frontBitmap.close();
    backBitmap.close();
    scope.dispose();
  }
}

// ==================== WORKER MESSAGE DISPATCH (ZERO-COPY TRANSFERABLES) ====================

self.onmessage = async (event: MessageEvent<VisionRequest>) => {
  const req = event.data;

  try {
    switch (req.type) {
      case 'init': {
        const status = await ensureInitialized();
        const res: VisionResponse = { id: req.id, ok: true, type: 'init', data: status };
        self.postMessage(res);
        break;
      }

      case 'get-status': {
        const res: VisionResponse = {
          id: req.id,
          ok: true,
          type: 'get-status',
          data: getStatus(),
        };
        self.postMessage(res);
        break;
      }

      case 'detect-live-frame': {
        const { bitmap, useOnnx, sharpnessThreshold, minAreaFraction } = req.payload;
        try {
          const analysis = await analyzeLiveFrame(
            bitmap,
            useOnnx,
            sharpnessThreshold,
            minAreaFraction
          );
          const res: VisionResponse = {
            id: req.id,
            ok: true,
            type: 'detect-live-frame',
            data: analysis,
          };
          self.postMessage(res);
        } finally {
          bitmap.close();
        }
        break;
      }

      case 'detect-corners': {
        const bitmap = await decodeTransferableImage(req.payload.image);
        try {
          const detection = await detectCornersOnBitmap(bitmap, req.payload.useOnnx);
          const res: VisionResponse = {
            id: req.id,
            ok: true,
            type: 'detect-corners',
            data: detection,
          };
          self.postMessage(res);
        } finally {
          bitmap.close();
        }
        break;
      }

      case 'ingest-and-detect': {
        const { image, useOnnx, autoWarp, filter, maxLongEdge } = req.payload;
        const capEdge = Math.min(maxLongEdge, MAX_STORAGE_LONG_EDGE);
        const rawBitmap = await decodeTransferableImage(image);
        let originalImage: TransferableImage;
        let originalWidth: number;
        let originalHeight: number;

        try {
          const norm = await bitmapToNormalizedTransferable(rawBitmap, capEdge, 0.93);
          originalImage = norm.image;
          originalWidth = norm.width;
          originalHeight = norm.height;
        } finally {
          rawBitmap.close();
        }

        const normBitmap = await decodeTransferableImage(originalImage);
        try {
          const detection = await detectCornersOnBitmap(normBitmap, useOnnx);
          const cornersToUse = autoWarp ? detection.corners : DEFAULT_FULL_FRAME_QUAD;
          const warped = await warpAndEnhanceBitmap(
            normBitmap,
            cornersToUse,
            filter,
            0,
            0,
            0,
            capEdge
          );

          const data: IngestAndDetectWire = {
            originalImage,
            processedImage: warped.processedImage,
            thumbnailImage: warped.thumbnailImage,
            originalWidth,
            originalHeight,
            width: warped.width,
            height: warped.height,
            detection,
          };

          const res: VisionResponse = {
            id: req.id,
            ok: true,
            type: 'ingest-and-detect',
            data,
          };
          self.postMessage(res, [
            data.originalImage.buffer,
            data.processedImage.buffer,
            data.thumbnailImage.buffer,
          ]);
        } finally {
          normBitmap.close();
        }
        break;
      }

      case 'warp-and-enhance': {
        const {
          originalImage,
          corners,
          filter,
          brightness,
          contrast,
          rotation,
          maxLongEdge,
        } = req.payload;
        const bitmap = await decodeTransferableImage(originalImage);
        try {
          const output = await warpAndEnhanceBitmap(
            bitmap,
            corners,
            filter,
            brightness,
            contrast,
            rotation,
            maxLongEdge
          );
          const res: VisionResponse = {
            id: req.id,
            ok: true,
            type: 'warp-and-enhance',
            data: output,
          };
          self.postMessage(res, [
            output.processedImage.buffer,
            output.thumbnailImage.buffer,
          ]);
        } finally {
          bitmap.close();
        }
        break;
      }

      case 'compose-cccd': {
        const output = await composeCccdA4(req.payload);
        const res: VisionResponse = {
          id: req.id,
          ok: true,
          type: 'compose-cccd',
          data: output,
        };
        self.postMessage(res, [
          output.processedImage.buffer,
          output.thumbnailImage.buffer,
        ]);
        break;
      }
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const res: VisionResponse = { id: req.id, ok: false, error: message };
    self.postMessage(res);
  }
};
