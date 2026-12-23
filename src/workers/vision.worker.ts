/// <reference lib="webworker" />

import type {
  CornerDetectionResult,
  DetectionMethod,
  FilterMode,
  LiveFrameAnalysis,
  ProcessedOutputFormat,
  QuadPoints,
  RectificationReport,
  RotationAngle,
  VisionEngineStatus,
} from '../types/scanner';
import type {
  CccdSideComposeMeta,
  CccdSideWireInput,
  ComposeCccdWire,
  IngestAndDetectWire,
  TransferableImage,
  VisionRequest,
  VisionResponse,
  WarpAndEnhanceWire,
} from '../types/workers';
import { releaseCanvas } from '../utils/canvasMemory';
import {
  DEFAULT_FULL_FRAME_QUAD,
  MAX_OUTPUT_SIDE,
  THUMBNAIL_LONG_EDGE,
  clampQuad,
  cloneQuad,
  distance2D,
  orderQuadPoints,
  quadArea,
} from '../utils/geometry';
import { assertNormalizedQuad } from '../core/geometry';
import { applyImageFilterV3 } from '../core/imageFilters';
import { MatScope, type CvMat, type CvModule } from './vision/cvTypes';
import {
  CCCD_A4_HEIGHT,
  CCCD_A4_WIDTH,
  composeCccdA4FromMats,
} from './vision/cccdComposer';
import { OpenCvDocDetector } from './vision/OpenCvDocDetector';
import { OnnxDocDetector, type OnnxModelSource } from './vision/OnnxDocDetector';
import { executeSinglePassGeometry } from './vision/singlePassWarp';
import {
  DEFAULT_SHARPNESS_THRESHOLD,
  computeLaplacianSharpness,
} from './vision/sharpness';

declare const self: DedicatedWorkerGlobalScope;

const DEFAULT_PROCESSED_JPEG_QUALITY = 0.94;
const DEFAULT_PROCESSED_WEBP_QUALITY = 0.95;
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

async function initOnnxDetector(
  cv: CvModule,
  requestedThreads?: number
): Promise<OnnxDocDetector> {
  if (onnxDetector) return onnxDetector;

  const origin = self.location.origin;
  const maxAllowed = requestedThreads ?? 4;
  ortThreads = self.crossOriginIsolated
    ? Math.min(maxAllowed, Math.max(1, self.navigator?.hardwareConcurrency || 2))
    : 1;
  OnnxDocDetector.configureRuntime(`${origin}/wasm/ort/`, ortThreads);

  const detector = new OnnxDocDetector(cv);
  const sources: OnnxModelSource[] = [
    {
      id: 'doc-seg',
      url: `${origin}/models/doc-seg.onnx`,
      configUrl: `${origin}/models/doc-seg.meta.json`,
      label: 'MobileNetV3-UNet (doc-seg.onnx)',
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

async function ensureInitialized(requestedThreads?: number): Promise<VisionEngineStatus> {
  if (!initPromise) {
    initPromise = (async () => {
      const cv = await loadOpenCV();
      await initOnnxDetector(cv, requestedThreads);
      return getStatus();
    })();
  }
  return initPromise;
}

// ==================== TRANSFERABLE & CANVAS HELPERS ====================

type DecodedSource =
  | { kind: 'bitmap'; bitmap: ImageBitmap; width: number; height: number }
  | { kind: 'rgba'; bytes: Uint8Array; width: number; height: number };

function hasWorkerOffscreenCanvas(): boolean {
  return (
    typeof OffscreenCanvas !== 'undefined' &&
    typeof OffscreenCanvas.prototype?.convertToBlob === 'function'
  );
}

async function decodeTransferableSource(image: TransferableImage): Promise<DecodedSource> {
  if (image.mimeType === 'raw/rgba' && image.rawWidth && image.rawHeight) {
    return {
      kind: 'rgba',
      bytes: new Uint8Array(image.buffer),
      width: image.rawWidth,
      height: image.rawHeight,
    };
  }
  const blob = new Blob([image.buffer], { type: image.mimeType || 'image/jpeg' });
  const bitmap = await createImageBitmap(blob);
  return {
    kind: 'bitmap',
    bitmap,
    width: bitmap.width,
    height: bitmap.height,
  };
}

function closeDecodedSource(source: DecodedSource): void {
  if (source.kind === 'bitmap') {
    source.bitmap.close();
  }
}

async function blobToTransferable(blob: Blob): Promise<TransferableImage> {
  const buffer = await blob.arrayBuffer();
  return {
    buffer,
    mimeType: blob.type || 'image/jpeg',
  };
}

async function sourceToRgbaMat(
  cv: CvModule,
  source: DecodedSource,
  maxLongEdge: number | null,
  scope: MatScope
): Promise<CvMat> {
  const srcW = source.width;
  const srcH = source.height;
  const longEdge = Math.max(srcW, srcH);
  const scale = maxLongEdge && longEdge > maxLongEdge ? maxLongEdge / longEdge : 1;
  const targetW = Math.max(16, Math.round(srcW * scale));
  const targetH = Math.max(16, Math.round(srcH * scale));

  if (source.kind === 'rgba') {
    const fullMat = scope.track(new cv.Mat(srcH, srcW, cv.CV_8UC4));
    fullMat.data.set(source.bytes);
    if (targetW === srcW && targetH === srcH) {
      return fullMat;
    }
    const resized = scope.track(new cv.Mat());
    cv.resize(fullMat, resized, new cv.Size(targetW, targetH), 0, 0, cv.INTER_AREA);
    return resized;
  }

  const canvas = new OffscreenCanvas(targetW, targetH);
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source.bitmap, 0, 0, targetW, targetH);
    const imageData = ctx.getImageData(0, 0, targetW, targetH);

    const mat = scope.track(new cv.Mat(targetH, targetW, cv.CV_8UC4));
    mat.data.set(imageData.data);
    return mat;
  } finally {
    releaseCanvas(canvas);
  }
}

/**
 * Encodes a processed RGBA cv.Mat into:
 *  - High-res processed JPEG (quality 0.94) or WebP (quality 0.95) as a Transferable ArrayBuffer
 *  - Lightweight thumbnail JPEG (long edge <= 360px, quality 0.75) as a Transferable ArrayBuffer
 * Falls back cleanly to raw RGBA Transferable ArrayBuffers on WebKit/Safari builds without OffscreenCanvas.
 */
async function rgbaMatToSingleTransferable(
  rgbaMat: CvMat,
  format: ProcessedOutputFormat = 'jpeg',
  quality?: number,
  preferRawOutput = false
): Promise<TransferableImage> {
  const width = rgbaMat.cols;
  const height = rgbaMat.rows;
  const rgbaCopy = new Uint8ClampedArray(rgbaMat.data);
  const targetQ =
    quality ??
    (format === 'webp' ? DEFAULT_PROCESSED_WEBP_QUALITY : DEFAULT_PROCESSED_JPEG_QUALITY);

  if (preferRawOutput || !hasWorkerOffscreenCanvas()) {
    return {
      buffer: rgbaCopy.buffer,
      mimeType: 'raw/rgba',
      rawWidth: width,
      rawHeight: height,
      encodeFormat: format,
      encodeQuality: targetQ,
    };
  }

  const imageData = new ImageData(rgbaCopy, width, height);
  const canvas = new OffscreenCanvas(width, height);
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    ctx.putImageData(imageData, 0, 0);
    const blob =
      format === 'webp'
        ? await canvas.convertToBlob({ type: 'image/webp', quality: targetQ })
        : await canvas.convertToBlob({ type: 'image/jpeg', quality: targetQ });
    const finalBlob =
      format === 'webp' && blob.type !== 'image/webp'
        ? await canvas.convertToBlob({ type: 'image/jpeg', quality: DEFAULT_PROCESSED_JPEG_QUALITY })
        : blob;
    return blobToTransferable(finalBlob);
  } finally {
    releaseCanvas(canvas);
  }
}

async function rgbaMatToTransferables(
  cv: CvModule,
  rgbaMat: CvMat,
  format: ProcessedOutputFormat = 'jpeg',
  quality?: number,
  preferRawOutput = false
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

  const longEdge = Math.max(width, height);
  const thumbScale = longEdge > THUMBNAIL_LONG_EDGE ? THUMBNAIL_LONG_EDGE / longEdge : 1;
  const thumbW = Math.max(1, Math.round(width * thumbScale));
  const thumbH = Math.max(1, Math.round(height * thumbScale));

  if (preferRawOutput || !hasWorkerOffscreenCanvas()) {
    const thumbScope = new MatScope();
    try {
      const thumbMat = thumbScope.track(new cv.Mat());
      cv.resize(rgbaMat, thumbMat, new cv.Size(thumbW, thumbH), 0, 0, cv.INTER_AREA);
      const thumbCopy = new Uint8ClampedArray(thumbMat.data);
      const targetQ =
        quality ??
        (format === 'webp' ? DEFAULT_PROCESSED_WEBP_QUALITY : DEFAULT_PROCESSED_JPEG_QUALITY);

      return {
        processedImage: {
          buffer: rgbaCopy.buffer,
          mimeType: 'raw/rgba',
          rawWidth: width,
          rawHeight: height,
          encodeFormat: format,
          encodeQuality: targetQ,
        },
        thumbnailImage: {
          buffer: thumbCopy.buffer,
          mimeType: 'raw/rgba',
          rawWidth: thumbW,
          rawHeight: thumbH,
          encodeFormat: 'jpeg',
          encodeQuality: THUMBNAIL_JPEG_QUALITY,
        },
        width,
        height,
      };
    } finally {
      thumbScope.dispose();
    }
  }

  const imageData = new ImageData(rgbaCopy, width, height);
  const canvas = new OffscreenCanvas(width, height);
  const thumbCanvas = new OffscreenCanvas(1, 1);
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('OffscreenCanvas 2D context không khả dụng.');
    ctx.putImageData(imageData, 0, 0);

    let processedBlob: Blob;
    if (format === 'webp') {
      const q = quality ?? DEFAULT_PROCESSED_WEBP_QUALITY;
      const candidate = await canvas.convertToBlob({ type: 'image/webp', quality: q });
      // Fallback to JPEG 0.94 if browser lacks OffscreenCanvas WebP encoder
      processedBlob =
        candidate.type === 'image/webp'
          ? candidate
          : await canvas.convertToBlob({
              type: 'image/jpeg',
              quality: DEFAULT_PROCESSED_JPEG_QUALITY,
            });
    } else {
      const q = quality ?? DEFAULT_PROCESSED_JPEG_QUALITY;
      processedBlob = await canvas.convertToBlob({ type: 'image/jpeg', quality: q });
    }

    // Pre-generate 360px JPEG 0.75 thumbnail for instant 60fps grid scrolling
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
    releaseCanvas(canvas);
    releaseCanvas(thumbCanvas);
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

  // Multi-strategy OpenCV detector running strictly on downscaled Detection Canvas
  // (320px for live / 480px for still) returning normalized [0..1] coordinates.
  const stillMinArea = minAreaFraction ?? (liveMode ? 0.04 : 0.12);
  let cvResult = cvDetector
    ? cvDetector.detect(rgba, {
        workLongEdge: liveMode ? 320 : 480,
        minAreaFraction: stillMinArea,
      })
    : null;

  // Secondary gentler area fallback for smaller cards/receipts if no >= 12% sheet found
  if (!cvResult && !liveMode && stillMinArea > 0.06 && cvDetector) {
    cvResult = cvDetector.detect(rgba, {
      workLongEdge: 480,
      minAreaFraction: 0.06,
    });
  }

  // Reject tiny spurious ONNX clusters (< 8% area on normal document stills)
  if (!liveMode && onnxResult && quadArea(onnxResult.corners) < Math.min(0.08, stillMinArea)) {
    onnxResult = null;
  }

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
      chosenCorners = assertNormalizedQuad(clampQuad(orderQuadPoints(fused)), 'detectCornersOnMat:fused');
      confidence = Math.min(0.99, Math.max(onnxResult.confidence, cvResult.confidence) + 0.05);
      method = 'onnx+opencv';
    } else if (
      cvResult.confidence >= 0.72 &&
      quadArea(cvResult.corners) > quadArea(onnxResult.corners) * 1.45
    ) {
      // OpenCV detected a significantly larger, sharply-bounded full document (e.g. colored
      // box/menu where ONNX locked onto a smaller white inner label)
      chosenCorners = assertNormalizedQuad(cvResult.corners, 'detectCornersOnMat:opencv-full');
      confidence = cvResult.confidence;
      method = 'opencv';
    } else if (
      onnxResult.confidence + (quadArea(onnxResult.corners) >= 0.2 ? 0.04 : 0) >=
      cvResult.confidence
    ) {
      chosenCorners = assertNormalizedQuad(onnxResult.corners, 'detectCornersOnMat:onnx');
      confidence = onnxResult.confidence;
      method = onnxMethod;
    } else {
      chosenCorners = assertNormalizedQuad(cvResult.corners, 'detectCornersOnMat:opencv');
      confidence = cvResult.confidence;
      method = 'opencv';
    }
  } else if (onnxResult) {
    chosenCorners = assertNormalizedQuad(onnxResult.corners, 'detectCornersOnMat:onnx');
    confidence = onnxResult.confidence;
    method = onnxMethod;
  } else if (cvResult) {
    chosenCorners = assertNormalizedQuad(cvResult.corners, 'detectCornersOnMat:opencv');
    confidence = cvResult.confidence;
    method = 'opencv';
  }

  return {
    corners: assertNormalizedQuad(chosenCorners, 'detectCornersOnMat:out'),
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
    // Strictly isolated Detection Canvas (max side 320px for live speed)
    if (!hasWorkerOffscreenCanvas()) {
      return {
        detection: {
          corners: cloneQuad(DEFAULT_FULL_FRAME_QUAD),
          confidence: 0,
          method: 'full-frame',
          durationMs: 0,
          onnxUsed: false,
        },
        sharpness: 0,
        isSharp: false,
        sharpnessThreshold,
        totalMs: 0,
      };
    }
    const workRgba = await sourceToRgbaMat(
      cv,
      { kind: 'bitmap', bitmap, width: bitmap.width, height: bitmap.height },
      320,
      scope
    );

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

async function detectCornersOnSource(
  source: DecodedSource,
  useOnnx: boolean,
  minAreaFraction?: number
): Promise<CornerDetectionResult> {
  await ensureInitialized();
  const cv = await loadOpenCV();
  const scope = new MatScope();
  try {
    // Strictly isolated Detection Canvas (max side 480px; ONNX internally resizes to 256x256).
    // Output is ALWAYS normalized [0.0..1.0], never detection pixel coords.
    const workRgba = await sourceToRgbaMat(cv, source, 480, scope);
    return await detectCornersOnMat(workRgba, {
      useOnnx,
      liveMode: false,
      minAreaFraction,
    });
  } finally {
    scope.dispose();
  }
}

// ==================== SINGLE-PASS FLATBED VISION ENGINE v4 ====================

async function warpAndEnhanceSource(
  source: DecodedSource,
  corners: QuadPoints,
  filter: FilterMode,
  brightness: number,
  contrast: number,
  antiGlare: number,
  rotation: RotationAngle,
  maxLongEdge: number,
  autoRectify = true,
  outputFormat: ProcessedOutputFormat = 'jpeg',
  outputQuality?: number,
  detectMs = 0,
  preferRawOutput = false
): Promise<WarpAndEnhanceWire> {
  const start = performance.now();
  const cv = await loadOpenCV();

  const scope = new MatScope();
  try {
    // Decode Full-Res Processing Mat (cap input at 3600px solely to bound WASM heap on 48MP RAWs,
    // while output cap is strictly MAX_OUTPUT_SIDE = 2800px; <= 3600px images stay 100% native!)
    const srcLong = Math.max(source.width, source.height);
    const decodeCap = srcLong > 3600 ? 3600 : null;
    const srcMat = await sourceToRgbaMat(cv, source, decodeCap, scope);

    // 1. Single-Pass Combined Geometry (Sub-pixel refine + 800px proxy Auto-90°/Self-Verified
    //    [-15,+15] Deskew/Trim/Dewarp + ONE Lanczos4/Cubic resample directly from full-res srcMat!)
    const geoRes = executeSinglePassGeometry(
      cv,
      srcMat,
      corners,
      {
        maxLongEdge: Math.min(maxLongEdge, MAX_OUTPUT_SIDE),
        autoRectify,
        userRotation: rotation,
      },
      scope
    );

    // 2. Vectorized Flatbed White Paper + Vivid Ink/Stamp Protection Engine v4/v5
    const tFilterStart = performance.now();
    const filterRes = applyImageFilterV3(
      cv,
      geoRes.mat,
      { filter, brightness, contrast, antiGlare },
      scope
    );
    const filterMs = Math.round(performance.now() - tFilterStart);

    // 3. Smart Low-Res Preview Guard (< 500px): gentle 2x Lanczos upscale + soft anti-aliasing
    //    so tiny uploaded thumbnails are readable on large screens while preserving originalWidth/Height
    let finalMat = filterRes.mat;
    let lowResUpscaled = false;
    if (Math.max(finalMat.cols, finalMat.rows) < 500) {
      lowResUpscaled = true;
      const upW = Math.min(1000, finalMat.cols * 2);
      const upH = Math.min(1000, finalMat.rows * 2);
      const upscaled = scope.track(new cv.Mat());
      cv.resize(
        finalMat,
        upscaled,
        new cv.Size(upW, upH),
        0,
        0,
        cv.INTER_LANCZOS4 ?? cv.INTER_CUBIC
      );
      const soft = scope.track(new cv.Mat());
      cv.GaussianBlur(upscaled, soft, new cv.Size(3, 3), 0.55);
      const blended = scope.track(new cv.Mat());
      cv.addWeighted(upscaled, 0.78, soft, 0.22, 0, blended);
      finalMat = blended;
    }

    const { processedImage, thumbnailImage, width, height } =
      await rgbaMatToTransferables(cv, finalMat, outputFormat, outputQuality, preferRawOutput);

    const totalMs = Math.round(performance.now() - start);
    const rectification: RectificationReport = {
      autoRectified: autoRectify,
      trueAspectMethod: geoRes.trueAspectMethod,
      realAspectRatio: geoRes.realAspectRatio,
      snappedPaperLabel: geoRes.snappedPaperLabel,
      dewarped: geoRes.dewarped,
      dewarpMaxBowPx: geoRes.dewarpMaxBowPx,
      orientationRotated90: geoRes.orientationRotated90,
      deskewAngleDeg: geoRes.deskewAngleDeg,
      illuminationFlattened: filterRes.illuminationFlattened,
      sceneType: filterRes.sceneType,
      antiGlareApplied: filterRes.antiGlareApplied,
      glarePixelFraction: filterRes.glarePixelFraction,
      cornersSubpixelRefined: geoRes.cornersSubpixelRefined,
      borderTrimmed: geoRes.borderTrimmed,
      resolutionGuardTriggered: geoRes.resolutionGuardTriggered,
      singlePassRemap: true,
      lowResUpscaled,
      timings: {
        detectMs,
        deskewMs: geoRes.deskewMs,
        warpMs: geoRes.warpMs,
        filterMs,
        totalMs,
      },
    };

    return {
      processedImage,
      thumbnailImage,
      width,
      height,
      durationMs: totalMs,
      rectification,
    };
  } finally {
    scope.dispose();
  }
}

// ==================== 2-SIDE CCCD A4 COMPOSITION (INDEPENDENT FRONT & BACK) ====================

async function composeCccdA4(params: {
  front: CccdSideWireInput;
  back: CccdSideWireInput;
  useOnnx: boolean;
  defaultFilter: FilterMode;
  pageRotation?: RotationAngle;
  pageWidth?: number;
  pageHeight?: number;
  preferRawOutput?: boolean;
}): Promise<ComposeCccdWire> {
  const start = performance.now();
  await ensureInitialized();
  const cv = await loadOpenCV();

  const pageW = params.pageWidth ?? CCCD_A4_WIDTH;
  const pageH = params.pageHeight ?? CCCD_A4_HEIGHT;
  const preferRaw = Boolean(params.preferRawOutput);

  const frontSource = await decodeTransferableSource(params.front.image);
  const backSource = await decodeTransferableSource(params.back.image);

  const scope = new MatScope();
  try {
    const frontSrcMat = await sourceToRgbaMat(cv, frontSource, MAX_OUTPUT_SIDE, scope);
    const backSrcMat = await sourceToRgbaMat(cv, backSource, MAX_OUTPUT_SIDE, scope);

    const resolveSideDetection = async (
      srcMat: CvMat,
      sideInput: CccdSideWireInput
    ): Promise<{ corners: QuadPoints; method: DetectionMethod; confidence: number }> => {
      if (sideInput.corners) {
        return {
          corners: assertNormalizedQuad(
            clampQuad(orderQuadPoints(sideInput.corners)),
            'composeCccdA4:provided'
          ),
          method: 'opencv',
          confidence: 1,
        };
      }
      const det = await detectCornersOnMat(srcMat, {
        useOnnx: params.useOnnx,
        liveMode: false,
        minAreaFraction: 0.03,
      });
      return {
        corners: det.corners,
        method: det.method,
        confidence: det.confidence,
      };
    };

    const frontDet = await resolveSideDetection(frontSrcMat, params.front);
    const backDet = await resolveSideDetection(backSrcMat, params.back);

    const composed = composeCccdA4FromMats(
      cv,
      frontSrcMat,
      {
        corners: frontDet.corners,
        rotation: params.front.rotation ?? 0,
        filter: params.front.filter ?? params.defaultFilter,
        brightness: params.front.brightness ?? 0,
        contrast: params.front.contrast ?? 0,
        antiGlare: params.front.antiGlare ?? 50,
        autoRectify: params.front.autoRectify ?? true,
      },
      backSrcMat,
      {
        corners: backDet.corners,
        rotation: params.back.rotation ?? 0,
        filter: params.back.filter ?? params.defaultFilter,
        brightness: params.back.brightness ?? 0,
        contrast: params.back.contrast ?? 0,
        antiGlare: params.back.antiGlare ?? 50,
        autoRectify: params.back.autoRectify ?? true,
      },
      {
        pageWidth: pageW,
        pageHeight: pageH,
        pageRotation: params.pageRotation ?? 0,
      },
      scope
    );

    const { processedImage, thumbnailImage, width, height } =
      await rgbaMatToTransferables(cv, composed.a4Mat, 'jpeg', 0.94, preferRaw);
    const frontProcessedImage = await rgbaMatToSingleTransferable(
      composed.frontCardMat,
      'jpeg',
      0.92,
      preferRaw
    );
    const backProcessedImage = await rgbaMatToSingleTransferable(
      composed.backCardMat,
      'jpeg',
      0.92,
      preferRaw
    );

    const frontMeta: CccdSideComposeMeta = {
      corners: frontDet.corners,
      detectionMethod: frontDet.method,
      detectionConfidence: frontDet.confidence,
      originalWidth: frontSource.width,
      originalHeight: frontSource.height,
      width: composed.cardWidth,
      height: composed.cardHeight,
    };

    const backMeta: CccdSideComposeMeta = {
      corners: backDet.corners,
      detectionMethod: backDet.method,
      detectionConfidence: backDet.confidence,
      originalWidth: backSource.width,
      originalHeight: backSource.height,
      width: composed.cardWidth,
      height: composed.cardHeight,
    };

    return {
      processedImage,
      thumbnailImage,
      frontProcessedImage,
      backProcessedImage,
      frontMeta,
      backMeta,
      width,
      height,
      durationMs: Math.round(performance.now() - start),
    };
  } finally {
    closeDecodedSource(frontSource);
    closeDecodedSource(backSource);
    scope.dispose();
  }
}

// ==================== WORKER MESSAGE DISPATCH (ZERO-COPY TRANSFERABLES) ====================

self.onmessage = async (event: MessageEvent<VisionRequest>) => {
  const req = event.data;

  try {
    switch (req.type) {
      case 'init': {
        const status = await ensureInitialized(req.payload?.wasmThreads);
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
        const source = await decodeTransferableSource(req.payload.image);
        try {
          const detection = await detectCornersOnSource(
            source,
            req.payload.useOnnx,
            req.payload.minAreaFraction
          );
          const res: VisionResponse = {
            id: req.id,
            ok: true,
            type: 'detect-corners',
            data: detection,
          };
          self.postMessage(res);
        } finally {
          closeDecodedSource(source);
        }
        break;
      }

      case 'ingest-and-detect': {
        const {
          image,
          useOnnx,
          autoWarp,
          autoRectify,
          filter,
          maxLongEdge,
          outputFormat,
          outputQuality,
          preferRawOutput,
        } = req.payload;
        const capEdge = Math.min(maxLongEdge, MAX_OUTPUT_SIDE);

        // Engineering Rule v4: Keep originalImage 100% untouched at true native resolution!
        const rawSource = await decodeTransferableSource(image);
        try {
          const originalWidth = rawSource.width;
          const originalHeight = rawSource.height;
          const detection = await detectCornersOnSource(rawSource, useOnnx);
          const cornersToUse = autoWarp ? detection.corners : DEFAULT_FULL_FRAME_QUAD;
          const warped = await warpAndEnhanceSource(
            rawSource,
            cornersToUse,
            filter,
            0,
            0,
            50,
            0,
            capEdge,
            autoRectify,
            outputFormat ?? 'jpeg',
            outputQuality,
            detection.durationMs,
            Boolean(preferRawOutput)
          );

          const data: IngestAndDetectWire = {
            originalImage: image,
            processedImage: warped.processedImage,
            thumbnailImage: warped.thumbnailImage,
            originalWidth,
            originalHeight,
            width: warped.width,
            height: warped.height,
            detection,
            rectification: warped.rectification,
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
          closeDecodedSource(rawSource);
        }
        break;
      }

      case 'warp-and-enhance': {
        const {
          originalImage,
          corners,
          autoRectify,
          filter,
          brightness,
          contrast,
          antiGlare,
          rotation,
          maxLongEdge,
          outputFormat,
          outputQuality,
          preferRawOutput,
        } = req.payload;
        const source = await decodeTransferableSource(originalImage);
        try {
          const output = await warpAndEnhanceSource(
            source,
            corners,
            filter,
            brightness,
            contrast,
            antiGlare ?? 50,
            rotation,
            maxLongEdge,
            autoRectify,
            outputFormat ?? 'jpeg',
            outputQuality,
            0,
            Boolean(preferRawOutput)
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
          closeDecodedSource(source);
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
          output.frontProcessedImage.buffer,
          output.backProcessedImage.buffer,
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
