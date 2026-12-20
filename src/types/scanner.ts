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
  | 'original'
  | 'magic-color'
  | 'document-bw'
  | 'grayscale'
  | 'sharpen';

export type OcrLanguage = 'vie+eng' | 'vie' | 'eng';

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
  bbox: BoundingBox;
  words: OcrWord[];
}

export interface OcrResult {
  fullText: string;
  confidence: number;
  language: OcrLanguage;
  engineName: string;
  durationMs: number;
  imageWidth: number;
  imageHeight: number;
  lines: OcrLine[];
  words: OcrWord[];
  recognizedAt: number;
}

export interface CornerDetectionResult {
  corners: QuadPoints;
  confidence: number;
  method: DetectionMethod;
  durationMs: number;
  onnxUsed: boolean;
}

export interface ScannerDocument {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
}

export interface ScannerPage {
  id: string;
  documentId: string;
  order: number;
  /** Original image normalized to <= 2400px long edge, stored strictly as Blob */
  originalBlob: Blob;
  /** Perspective-warped & filtered scan image, stored strictly as Blob */
  processedBlob: Blob;
  /** Lightweight <= 420px preview thumbnail, stored strictly as Blob */
  thumbnailBlob: Blob;
  originalWidth: number;
  originalHeight: number;
  width: number;
  height: number;
  /** Normalized [0..1] corners ordered [TL, TR, BR, BL] */
  corners: QuadPoints;
  detectionMethod: DetectionMethod;
  detectionConfidence: number;
  filter: FilterMode;
  brightness: number;
  contrast: number;
  rotation: RotationAngle;
  ocrResult?: OcrResult;
  editedText?: string;
  createdAt: number;
  updatedAt: number;
}

export type ExportFormat = 'pdf' | 'searchable-pdf' | 'docx';

export type PdfPageSize = 'a4' | 'letter' | 'fit';

export type DocxContentMode = 'text-and-images' | 'text-only' | 'images-only';

export interface PdfExportOptions {
  title: string;
  searchable: boolean;
  pageSize: PdfPageSize;
  watermarkText: string;
  watermarkOpacity: number;
  showPageNumbers: boolean;
  pageNumberPrefix: string;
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

