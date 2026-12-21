/**
 * Minimal strict typings for the subset of the OpenCV.js (WASM) API used by the
 * vision pipeline. Kept dependency-free so detector modules can be unit-tested
 * in Node (type-stripping) against the real @techstark/opencv-js build.
 */

export interface CvDeletable {
  delete(): void;
}

export interface CvRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CvPoint {
  x: number;
  y: number;
}

export interface CvMat extends CvDeletable {
  rows: number;
  cols: number;
  data: Uint8Array;
  data32S: Int32Array;
  data32F: Float32Array;
  data64F: Float64Array;
  channels(): number;
  type(): number;
  empty(): boolean;
  clone(): CvMat;
  roi(rect: CvRect): CvMat;
  copyTo(dst: CvMat, mask?: CvMat): void;
  convertTo(dst: CvMat, rtype: number, alpha?: number, beta?: number): void;
  setTo(scalar: CvScalar): void;
}

export interface CvMatVector extends CvDeletable {
  size(): number;
  get(index: number): CvMat;
  push_back(mat: CvMat): void;
}

export interface CvScalar {
  [index: number]: number;
}

export interface CvSize {
  width: number;
  height: number;
}

export interface CvCLAHE extends CvDeletable {
  apply(src: CvMat, dst: CvMat): void;
}

export interface CvRotatedRect {
  center: { x: number; y: number };
  size: { width: number; height: number };
  angle: number;
}

export interface CvModule {
  CV_8UC1: number;
  CV_8UC3: number;
  CV_8UC4: number;
  CV_32F: number;
  CV_32FC1: number;
  CV_64F: number;
  CV_32SC2: number;
  CV_32FC2: number;
  COLOR_RGBA2RGB: number;
  COLOR_RGB2RGBA: number;
  COLOR_RGBA2GRAY: number;
  COLOR_GRAY2RGBA: number;
  COLOR_RGB2Lab: number;
  COLOR_Lab2RGB: number;
  COLOR_RGB2HSV: number;
  COLOR_RGB2GRAY: number;
  INTER_AREA: number;
  INTER_LINEAR: number;
  INTER_CUBIC: number;
  INTER_LANCZOS4?: number;
  BORDER_DEFAULT: number;
  BORDER_REPLICATE: number;
  BORDER_CONSTANT: number;
  MORPH_RECT: number;
  MORPH_ELLIPSE: number;
  MORPH_CLOSE: number;
  MORPH_OPEN: number;
  THRESH_BINARY: number;
  THRESH_BINARY_INV: number;
  THRESH_OTSU: number;
  ADAPTIVE_THRESH_GAUSSIAN_C: number;
  RETR_EXTERNAL: number;
  RETR_LIST: number;
  CHAIN_APPROX_SIMPLE: number;
  ROTATE_90_CLOCKWISE: number;
  ROTATE_180: number;
  ROTATE_90_COUNTERCLOCKWISE: number;
  Mat: {
    new (): CvMat;
    new (rows: number, cols: number, type: number, scalar?: CvScalar): CvMat;
  };
  MatVector: new () => CvMatVector;
  Size: new (w: number, h: number) => CvSize;
  Point: new (x: number, y: number) => CvPoint;
  Rect: new (x: number, y: number, w: number, h: number) => CvRect;
  Scalar: new (v0: number, v1?: number, v2?: number, v3?: number) => CvScalar;
  CLAHE: new (clipLimit?: number, tileGridSize?: CvSize) => CvCLAHE;
  createCLAHE?: (clipLimit?: number, tileGridSize?: CvSize) => CvCLAHE;
  matFromArray(rows: number, cols: number, type: number, array: number[]): CvMat;
  cvtColor(src: CvMat, dst: CvMat, code: number): void;
  resize(
    src: CvMat,
    dst: CvMat,
    dsize: CvSize,
    fx?: number,
    fy?: number,
    interpolation?: number
  ): void;
  GaussianBlur(src: CvMat, dst: CvMat, ksize: CvSize, sigmaX: number): void;
  medianBlur(src: CvMat, dst: CvMat, ksize: number): void;
  bilateralFilter(
    src: CvMat,
    dst: CvMat,
    d: number,
    sigmaColor: number,
    sigmaSpace: number,
    borderType?: number
  ): void;
  Laplacian(
    src: CvMat,
    dst: CvMat,
    ddepth: number,
    ksize?: number,
    scale?: number,
    delta?: number,
    borderType?: number
  ): void;
  Sobel(
    src: CvMat,
    dst: CvMat,
    ddepth: number,
    dx: number,
    dy: number,
    ksize?: number
  ): void;
  magnitude(x: CvMat, y: CvMat, magnitude: CvMat): void;
  meanStdDev(src: CvMat, mean: CvMat, stddev: CvMat): void;
  Canny(
    src: CvMat,
    dst: CvMat,
    threshold1: number,
    threshold2: number,
    apertureSize?: number,
    L2gradient?: boolean
  ): void;
  threshold(
    src: CvMat,
    dst: CvMat,
    thresh: number,
    maxval: number,
    type: number
  ): number;
  adaptiveThreshold(
    src: CvMat,
    dst: CvMat,
    maxValue: number,
    adaptiveMethod: number,
    thresholdType: number,
    blockSize: number,
    C: number
  ): void;
  getStructuringElement(shape: number, ksize: CvSize): CvMat;
  morphologyEx(
    src: CvMat,
    dst: CvMat,
    op: number,
    kernel: CvMat,
    anchor?: CvPoint,
    iterations?: number
  ): void;
  dilate(src: CvMat, dst: CvMat, kernel: CvMat): void;
  findContours(
    image: CvMat,
    contours: CvMatVector,
    hierarchy: CvMat,
    mode: number,
    method: number
  ): void;
  contourArea(contour: CvMat, oriented?: boolean): number;
  arcLength(curve: CvMat, closed: boolean): number;
  convexHull(
    points: CvMat,
    hull: CvMat,
    clockwise?: boolean,
    returnPoints?: boolean
  ): void;
  isContourConvex(contour: CvMat): boolean;
  approxPolyDP(
    curve: CvMat,
    approxCurve: CvMat,
    epsilon: number,
    closed: boolean
  ): void;
  minAreaRect(points: CvMat): CvRotatedRect;
  boundingRect(points: CvMat): CvRect;
  getPerspectiveTransform(src: CvMat, dst: CvMat): CvMat;
  warpPerspective(
    src: CvMat,
    dst: CvMat,
    M: CvMat,
    dsize: CvSize,
    flags?: number,
    borderMode?: number,
    borderValue?: CvScalar
  ): void;
  getRotationMatrix2D(center: CvPoint, angle: number, scale: number): CvMat;
  warpAffine(
    src: CvMat,
    dst: CvMat,
    M: CvMat,
    dsize: CvSize,
    flags?: number,
    borderMode?: number,
    borderValue?: CvScalar
  ): void;
  remap(
    src: CvMat,
    dst: CvMat,
    map1: CvMat,
    map2: CvMat,
    interpolation: number,
    borderMode?: number,
    borderValue?: CvScalar
  ): void;
  HoughLinesP(
    image: CvMat,
    lines: CvMat,
    rho: number,
    theta: number,
    threshold: number,
    minLineLength?: number,
    maxLineGap?: number
  ): void;
  rotate(src: CvMat, dst: CvMat, rotateCode: number): void;
  rectangle(
    img: CvMat,
    pt1: { x: number; y: number },
    pt2: { x: number; y: number },
    color: CvScalar,
    thickness?: number
  ): void;
  split(src: CvMat, mv: CvMatVector): void;
  merge(mv: CvMatVector, dst: CvMat): void;
  divide(
    src1: CvMat,
    src2: CvMat,
    dst: CvMat,
    scale?: number,
    dtype?: number
  ): void;
  multiply(
    src1: CvMat,
    src2: CvMat,
    dst: CvMat,
    scale?: number,
    dtype?: number
  ): void;
  boxFilter(
    src: CvMat,
    dst: CvMat,
    ddepth: number,
    ksize: CvSize,
    anchor?: CvPoint,
    normalize?: boolean,
    borderType?: number
  ): void;
  max(src1: CvMat, src2: CvMat, dst: CvMat): void;
  addWeighted(
    src1: CvMat,
    alpha: number,
    src2: CvMat,
    beta: number,
    gamma: number,
    dst: CvMat
  ): void;
}

/**
 * Engineering Rule 3 (OpenCV Memory Management):
 * Tracks every allocated cv.Mat / cv.MatVector / cv.CLAHE inside one operation and
 * guarantees .delete() on all of them (reverse allocation order) in a finally block.
 * Also tracks live active handle count for automated zero-leak verification.
 */
export class MatScope {
  private static _liveCount = 0;
  private readonly items: CvDeletable[] = [];

  static get liveCount(): number {
    return MatScope._liveCount;
  }

  track<T extends CvDeletable>(obj: T): T {
    this.items.push(obj);
    MatScope._liveCount += 1;
    return obj;
  }

  dispose(): void {
    for (let i = this.items.length - 1; i >= 0; i--) {
      try {
        this.items[i].delete();
      } catch {
        // already deleted
      }
      MatScope._liveCount = Math.max(0, MatScope._liveCount - 1);
    }
    this.items.length = 0;
  }
}

/** Resizes an RGBA/any Mat so its long edge is <= maxLongEdge (never upscales). */
export function resizeToLongEdge(
  cv: CvModule,
  src: CvMat,
  maxLongEdge: number,
  scope: MatScope
): CvMat {
  const longEdge = Math.max(src.cols, src.rows);
  if (longEdge <= maxLongEdge) return src;
  const scale = maxLongEdge / longEdge;
  const dst = scope.track(new cv.Mat());
  cv.resize(
    src,
    dst,
    new cv.Size(
      Math.max(16, Math.round(src.cols * scale)),
      Math.max(16, Math.round(src.rows * scale))
    ),
    0,
    0,
    cv.INTER_AREA
  );
  return dst;
}
