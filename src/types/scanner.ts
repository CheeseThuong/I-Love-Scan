export interface Point2D {
  x: number;
  y: number;
}

/**
 * Quadrilateral corners in normalized [0..1] image coordinates,
 * strictly ordered as [topLeft, topRight, bottomRight, bottomLeft].
 */
export type QuadPoints = [Point2D, Point2D, Point2D, Point2D];

export type FilterMode =
  | 'auto-pro'
  | 'magic-color'
  | 'original'
  | 'document-bw'
  | 'grayscale'
  | 'sharpen';

export type SceneType = 'document_text' | 'color_glossy';

export type OcrLanguage = 'vie+eng' | 'vie' | 'eng';

export type OcrEngineMode = 'tesseract' | 'paddle-onnx' | 'ai-vision';

export type DetectionMethod =
  | 'onnx+opencv'
  | 'onnx-seg'
  | 'onnx'
  | 'opencv'
  | 'full-frame';

export type CameraCaptureMode = 'single' | 'batch' | 'cccd';

export interface LiveFrameAnalysis {
  detection: CornerDetectionResult;
  /** OpenCV Laplacian Variance measured inside the document ROI */
  sharpness: number;
  isSharp: boolean;
  sharpnessThreshold: number;
  /** End-to-end worker analysis duration in milliseconds */
  totalMs: number;
}

export type RotationAngle = 0 | 90 | 180 | 270;

export interface BoundingBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface OcrWord {
  text: string;
  confidence: number;
  bbox: BoundingBox;
}

export interface OcrLine {
  text: string;
  confidence: number;
  /** Pixel coordinates relative to OcrResult.imageWidth x imageHeight */
  bbox: BoundingBox;
  /** Normalized [0..1] coordinates relative to page dimensions */
  normBbox?: BoundingBox;
  words: OcrWord[];
}

export interface OcrResult {
  fullText: string;
  confidence: number;
  language: OcrLanguage;
  engineName: string;
  engineMode?: OcrEngineMode;
  durationMs: number;
  imageWidth: number;
  imageHeight: number;
  lines: OcrLine[];
  words: OcrWord[];
  recognizedAt: number;
  /** Clockwise rotation automatically applied before OCR to make text upright (0/90/180/270) */
  appliedRotationDeg?: RotationAngle;
  /** Whether the OCR language model was served directly from Offline Cache Storage */
  loadedFromOfflineCache?: boolean;
  /** Clean title suggested directly by AI Vision VLM or OCR heuristics */
  suggestedTitle?: string;
  /** Whether fullText contains structured Markdown (headings, bold, tables) from AI Vision */
  isMarkdown?: boolean;
  /** True when the page went through Form Ink Preprocessor (red stamp + dotted line removal) */
  preprocessed?: boolean;
  /** Number of handwritten / low-confidence lines routed through VietOCR ONNX */
  vietOcrLinesCount?: number;
}

export interface CornerDetectionResult {
  corners: QuadPoints;
  confidence: number;
  method: DetectionMethod;
  durationMs: number;
  onnxUsed: boolean;
}

export type ProcessedOutputFormat = 'jpeg' | 'webp';

export interface PipelineStageTimings {
  detectMs: number;
  deskewMs: number;
  warpMs: number;
  filterMs: number;
  totalMs: number;
}

export interface RectificationReport {
  autoRectified: boolean;
  trueAspectMethod: 'zhang-he' | 'geometric-mean' | 'affine-fallback' | 'naive-2d';
  realAspectRatio: number;
  snappedPaperLabel: string | null;
  dewarped: boolean;
  dewarpMaxBowPx: number;
  orientationRotated90: boolean;
  deskewAngleDeg: number;
  illuminationFlattened: boolean;
  /** Vision v3/v4/v5 telemetry */
  sceneType?: SceneType;
  antiGlareApplied?: boolean;
  glarePixelFraction?: number;
  cornersSubpixelRefined?: boolean;
  borderTrimmed?: boolean;
  resolutionGuardTriggered?: boolean;
  singlePassRemap?: boolean;
  /** True when uploaded source was < 500px and soft 2x Lanczos preview upscale was applied */
  lowResUpscaled?: boolean;
  timings?: PipelineStageTimings;
}

/** Permanent pixel-level redaction rectangle in normalized [0..1] page coords */
export interface RedactionRect {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  mode: 'blackout' | 'pixelate' | 'blur';
  /** True once permanently flattened onto page.processedBlob */
  baked?: boolean;
}

/** Placed signature or stamp overlay in normalized [0..1] page coords */
export interface PageAnnotation {
  id: string;
  signatureId: string;
  x: number;
  y: number;
  width: number;
  height: number;
  /** Rotation in degrees (-45..45) */
  rotation: number;
  /** Opacity in (0.1..1] */
  opacity: number;
  /** True once permanently flattened onto page.processedBlob */
  baked?: boolean;
}

/** Reusable transparent PNG signature / stamp stored strictly as Blob in IndexedDB */
export interface SignatureAsset {
  id: string;
  name: string;
  kind: 'signature' | 'stamp';
  blob: Blob;
  width: number;
  height: number;
  createdAt: number;
}

export interface ScannerDocument {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
}

/** Independent editable state for one side (Front or Back) of a 2-side CCCD / ID Card */
export interface CccdSideState {
  originalBlobId: string;
  /** Hydrated detached Blob in memory (never a stale File or native WebKit IDB Blob) */
  originalBlob: Blob;
  processedBlobId?: string;
  processedBlob?: Blob;
  originalWidth: number;
  originalHeight: number;
  /** Normalized [0..1] corners ordered [TL, TR, BR, BL] */
  corners: QuadPoints;
  detectionMethod: DetectionMethod;
  detectionConfidence: number;
  rotation: RotationAngle;
  filter: FilterMode;
  brightness: number;
  contrast: number;
  antiGlare: number;
  autoRectify: boolean;
}

export interface CccdLayoutConfig {
  /** Standard portrait A4 output dimensions (1556 x 2200) */
  pageWidth: number;
  pageHeight: number;
  /** ISO/IEC 7810 ID-1 ratio: 85.6 / 53.98 ≈ 1.5858 */
  cardAspectRatio: number;
  /** Sync filter/tone adjustments across front & back sides */
  syncFilters?: boolean;
}

export interface CccdPageData {
  front: CccdSideState;
  back: CccdSideState;
  layout: CccdLayoutConfig;
}

export interface StoredBlobRecord {
  id: string;
  bytes: Uint8Array;
  type: string;
  size: number;
  createdAt: number;
}

export interface ScannerPage {
  id: string;
  documentId: string;
  order: number;
  /** Page kind: standard single scan or dual-side CCCD/ID card composed on A4 */
  pageKind?: 'standard' | 'cccd';
  /** Durable immutable blobId references stored in `blobs` IndexedDB table */
  originalBlobId?: string;
  processedBlobId?: string;
  thumbnailBlobId?: string;
  /** Independent Front & Back original sources + corners/filters for 2-side CCCD pages */
  cccd?: CccdPageData;
  /** Original image normalized/detached in memory, stored durably via originalBlobId */
  originalBlob: Blob;
  /** Perspective-warped & filtered scan image, stored durably via processedBlobId */
  processedBlob: Blob;
  /** Lightweight <= 360px preview thumbnail, stored durably via thumbnailBlobId */
  thumbnailBlob: Blob;
  originalWidth: number;
  originalHeight: number;
  width: number;
  height: number;
  /** Normalized [0..1] corners ordered [TL, TR, BR, BL] */
  corners: QuadPoints;
  detectionMethod: DetectionMethod;
  detectionConfidence: number;
  /** Zero-Touch Auto-Flattening & True Geometry Rectification toggle (default true) */
  autoRectify: boolean;
  /** Telemetry of automatic geometry/flattening corrections performed by Vision Worker */
  rectification?: RectificationReport;
  /** Origin source label when merging multiple external PDFs + scanned docs */
  sourceLabel?: string;
  /** True pixel-redaction rectangles permanently flattened during export */
  redactions?: RedactionRect[];
  /** Placed signatures/stamps rendered onto this page */
  annotations?: PageAnnotation[];
  filter: FilterMode;
  brightness: number;
  contrast: number;
  /** Adaptive anti-glare suppression intensity (0..100, default 50) */
  antiGlare?: number;
  rotation: RotationAngle;
  ocrResult?: OcrResult;
  editedText?: string;
  createdAt: number;
  updatedAt: number;
}

export type ExportFormat =
  | 'pdf'
  | 'searchable-pdf'
  | 'docx'
  | 'split-zip'
  | 'images-zip'
  | 'image';

export type PdfPageSize = 'a4' | 'letter' | 'fit';
export type PdfMarginPreset = 'none' | 'small' | 'standard';
export type PdfOrientationMode = 'auto' | 'portrait' | 'landscape';
export type PdfCompressionPreset = 'print' | 'balanced' | 'email' | 'target-size';

export type PageNumberPosition =
  | 'top-left'
  | 'top-center'
  | 'top-right'
  | 'bottom-left'
  | 'bottom-center'
  | 'bottom-right';

export type PageNumberFormat = 'trang-slash' | 'slash' | 'dash' | 'trang-only';

export type DocxContentMode = 'text-and-images' | 'text-only' | 'images-only';

export interface PdfExportOptions {
  title: string;
  searchable: boolean;
  pageSize: PdfPageSize;
  margin: PdfMarginPreset;
  orientation: PdfOrientationMode;
  compression: PdfCompressionPreset;
  /** Target max PDF size in MB when compression === 'target-size' */
  targetMaxMb?: number;
  watermarkText: string;
  watermarkOpacity: number;
  watermarkTiled: boolean;
  watermarkColor: string;
  showPageNumbers: boolean;
  pageNumberPosition: PageNumberPosition;
  pageNumberFormat: PageNumberFormat;
  pageNumberPrefix: string;
  pageNumberFontSize: number;
  pageNumberColor: string;
  skipCoverPage: boolean;
  headerText: string;
  footerText: string;
  stripMetadata: boolean;
  userPassword: string;
  ownerPassword: string;
  blockPrinting: boolean;
  blockCopying: boolean;
  blockModifying: boolean;
}

export type PdfSplitMode = 'ranges' | 'every-n' | 'single-pages';

export interface PdfSplitOptions {
  mode: PdfSplitMode;
  rangesText: string;
  everyN: number;
  pdfOptions: PdfExportOptions;
}

export interface ImageBatchExportOptions {
  title: string;
  format: 'jpg' | 'png';
  quality: number;
  asZip: boolean;
}

export interface DocxExportOptions {
  title: string;
  mode: DocxContentMode;
  includeHeaderFooter: boolean;
}

export interface ExportRecord {
  id: string;
  documentId: string;
  format: ExportFormat;
  fileName: string;
  /** Stored strictly as Blob, never Base64 */
  blob: Blob;
  size: number;
  /** Original estimated size before smart compression (for Before/After readout) */
  originalSize?: number;
  pageCount: number;
  createdAt: number;
}

export interface VisionEngineStatus {
  opencvReady: boolean;
  onnxReady: boolean;
  onnxModelName: string | null;
  onnxModelPath: string | null;
  onnxOutputKind: 'segmentation' | 'corner-heatmap' | null;
  onnxThreads: number;
  crossOriginIsolated: boolean;
}
