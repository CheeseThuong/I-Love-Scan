import type * as OrtTypes from 'onnxruntime-web/wasm';
import type { Point2D, QuadPoints } from '../../types/scanner';
import { clampQuad, cornerAnglesDeg, orderQuadPoints, quadArea } from '../../utils/geometry.ts';
import { MatScope, type CvMat, type CvModule } from './cvTypes.ts';
import { rotatedRectToQuad } from './OpenCvDocDetector.ts';
import { recoverQuadFromPolygon } from './quadRecovery.ts';

export type OnnxOutputKind = 'segmentation' | 'corner-heatmap';

/** Optional sidecar config: public/models/doc-seg.json */
export interface OnnxModelConfig {
  /** Square input resolution (default 256 → tensor [1,3,256,256]) */
  inputSize: number;
  /** Per-channel mean applied after dividing by pixelScale */
  mean: [number, number, number];
  /** Per-channel std applied after dividing by pixelScale */
  std: [number, number, number];
  /** Channel order fed to the model */
  channelOrder: 'rgb' | 'bgr';
  /** Pixel divisor before mean/std (255 → [0..1]) */
  pixelScale: number;
  /** Probability threshold for the document mask */
  threshold: number;
}

export interface OnnxModelSource {
  id: string;
  url: string;
  configUrl?: string;
  label: string;
}

export interface OnnxDetection {
  corners: QuadPoints;
  confidence: number;
  kind: OnnxOutputKind;
  inferMs: number;
}

export const DEFAULT_ONNX_CONFIG: OnnxModelConfig = {
  inputSize: 256,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
  channelOrder: 'rgb',
  pixelScale: 255,
  threshold: 0.5,
};

/**
 * Real ONNX Runtime Web document detector.
 *
 * Supports two model families, auto-detected from the output tensor shape at load time:
 *  - segmentation  : [1,1,H,W] (sigmoid prob or logits), [1,2,H,W] (bg/doc), [1,H,W]
 *                    → binary mask → largest contour → 4-corner polygon (OpenCV)
 *  - corner-heatmap: [1,4,H,W] (TL,TR,BR,BL heatmaps, e.g. DocAligner)
 *                    → per-channel sub-pixel peak
 *
 * Live frames are resized to inputSize x inputSize (default 256) for 15–30 FPS.
 */
let ortModulePromise: Promise<typeof OrtTypes> | null = null;
let configuredWasmPaths: string | null = null;
let configuredThreads = 1;

async function loadOrtRuntime(): Promise<typeof OrtTypes> {
  if (!ortModulePromise) {
    ortModulePromise = import('onnxruntime-web/wasm').then((mod) => {
      if (configuredWasmPaths) {
        mod.env.wasm.wasmPaths = configuredWasmPaths;
      }
      mod.env.wasm.simd = true;
      mod.env.wasm.numThreads = configuredThreads;
      return mod;
    });
  }
  const mod = await ortModulePromise;
  if (configuredWasmPaths) mod.env.wasm.wasmPaths = configuredWasmPaths;
  mod.env.wasm.numThreads = configuredThreads;
  return mod;
}

export class OnnxDocDetector {
  private readonly cv: CvModule;
  private session: OrtTypes.InferenceSession | null = null;
  private inputBuffer: Float32Array | null = null;
  private runQueue: Promise<unknown> = Promise.resolve();

  kind: OnnxOutputKind | null = null;
  config: OnnxModelConfig = { ...DEFAULT_ONNX_CONFIG };
  source: OnnxModelSource | null = null;
  readonly loadErrors: string[] = [];

  constructor(cv: CvModule) {
    this.cv = cv;
  }

  static configureRuntime(wasmPaths: string, numThreads: number): void {
    configuredWasmPaths = wasmPaths;
    configuredThreads = Math.max(1, numThreads);
  }

  /**
   * Validates real ONNX protobuf bytes. Rejects SPA HTML fallbacks (Vite dev/preview and
   * many static hosts answer 200 + index.html for missing files).
   * ModelProto always starts with field 1 (ir_version, varint) → first byte 0x08.
   */
  static isOnnxModelBytes(bytes: Uint8Array): boolean {
    if (bytes.byteLength < 1024) return false;
    if (bytes[0] !== 0x08) return false;
    const irVersion = bytes[1];
    return irVersion >= 3 && irVersion <= 15;
  }

  get ready(): boolean {
    return this.session !== null && this.kind !== null;
  }

  get inputSize(): number {
    return this.config.inputSize;
  }

  /** Tries model sources in order; the first valid ONNX file wins. */
  async loadFirstAvailable(
    sources: OnnxModelSource[],
    fetchFn: typeof fetch = fetch
  ): Promise<boolean> {
    for (const src of sources) {
      try {
        const res = await fetchFn(src.url, { cache: 'no-cache' });
        if (!res.ok) {
          this.loadErrors.push(`${src.url}: HTTP ${res.status}`);
          continue;
        }
        const contentType = res.headers.get('content-type') || '';
        if (contentType.includes('text/html')) {
          this.loadErrors.push(`${src.url}: không tồn tại (server trả về HTML fallback)`);
          continue;
        }
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (!OnnxDocDetector.isOnnxModelBytes(bytes)) {
          this.loadErrors.push(`${src.url}: không phải tệp ONNX hợp lệ`);
          continue;
        }

        let config: Partial<OnnxModelConfig> | undefined;
        if (src.configUrl) {
          try {
            const cfgRes = await fetchFn(src.configUrl, { cache: 'no-cache' });
            const cfgType = cfgRes.headers.get('content-type') || '';
            if (cfgRes.ok && !cfgType.includes('text/html')) {
              config = (await cfgRes.json()) as Partial<OnnxModelConfig>;
            }
          } catch {
            // Optional sidecar config — ignore when missing/invalid
          }
        }

        await this.loadFromBytes(bytes, src, config);
        return true;
      } catch (err) {
        this.loadErrors.push(`${src.url}: ${err instanceof Error ? err.message : String(err)}`);
        await this.release();
      }
    }
    return false;
  }

  async loadFromBytes(
    bytes: Uint8Array,
    source: OnnxModelSource,
    config?: Partial<OnnxModelConfig>
  ): Promise<OnnxOutputKind> {
    await this.release();
    const ort = await loadOrtRuntime();
    this.config = sanitizeConfig({ ...DEFAULT_ONNX_CONFIG, ...(config ?? {}) });
    this.session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    this.source = source;

    // Warm-up run (primes WASM kernels) + probe output shape to identify model family
    const size = this.config.inputSize;
    const probe = new ort.Tensor('float32', new Float32Array(3 * size * size), [1, 3, size, size]);
    const out = await this.session.run({ [this.session.inputNames[0]]: probe });
    const tensor = out[this.session.outputNames[0]];
    const dims = tensor.dims.map(Number);
    disposeOutputs(out);
    probe.dispose?.();

    if (dims.length === 4 && dims[1] === 4) {
      this.kind = 'corner-heatmap';
    } else if ((dims.length === 4 && (dims[1] === 1 || dims[1] === 2)) || dims.length === 3) {
      this.kind = 'segmentation';
    } else {
      await this.release();
      throw new Error(
        `Output tensor shape [${dims.join(',')}] không được hỗ trợ (cần [1,1,H,W], [1,2,H,W], [1,H,W] hoặc [1,4,H,W]).`
      );
    }
    return this.kind;
  }

  async release(): Promise<void> {
    if (this.session) {
      try {
        await this.session.release();
      } catch {
        // ignore
      }
    }
    this.session = null;
    this.kind = null;
    this.source = null;
  }

  /** Runs detection on an RGBA (CV_8UC4) frame Mat of any size. Serialized per session. */
  detect(rgba: CvMat): Promise<OnnxDetection | null> {
    const job = this.runQueue.then(() => this.detectInternal(rgba));
    this.runQueue = job.catch(() => undefined);
    return job;
  }

  private async detectInternal(rgba: CvMat): Promise<OnnxDetection | null> {
    const session = this.session;
    if (!session || !this.kind) return null;

    const cv = this.cv;
    const ort = await loadOrtRuntime();
    const size = this.config.inputSize;
    const plane = size * size;
    const scope = new MatScope();
    const start = performance.now();
    let tensor: OrtTypes.Tensor | null = null;
    let outputs: OrtTypes.InferenceSession.OnnxValueMapType | null = null;

    try {
      // Resize full frame → size x size (aspect is intentionally stretched; outputs are
      // therefore directly expressed in normalized frame coordinates).
      const resized = scope.track(new cv.Mat());
      cv.resize(rgba, resized, new cv.Size(size, size), 0, 0, cv.INTER_AREA);

      if (!this.inputBuffer || this.inputBuffer.length !== 3 * plane) {
        this.inputBuffer = new Float32Array(3 * plane);
      }
      const buf = this.inputBuffer;
      const px = resized.data;
      const ch = resized.channels();
      const { mean, std, pixelScale, channelOrder } = this.config;
      const rIdx = channelOrder === 'rgb' ? 0 : 2;
      const bIdx = channelOrder === 'rgb' ? 2 : 0;
      for (let i = 0; i < plane; i++) {
        const o = i * ch;
        const r = px[o] / pixelScale;
        const g = px[o + 1] / pixelScale;
        const b = px[o + 2] / pixelScale;
        const c0 = rIdx === 0 ? r : b;
        const c2 = bIdx === 2 ? b : r;
        buf[i] = (c0 - mean[0]) / std[0];
        buf[plane + i] = (g - mean[1]) / std[1];
        buf[2 * plane + i] = (c2 - mean[2]) / std[2];
      }

      tensor = new ort.Tensor('float32', buf, [1, 3, size, size]);
      outputs = await session.run({ [session.inputNames[0]]: tensor });
      const out = outputs[session.outputNames[0]];
      const inferMs = performance.now() - start;
      const data = out.data as Float32Array;
      const dims = out.dims.map(Number);

      const result =
        this.kind === 'corner-heatmap'
          ? decodeCornerHeatmaps(data, dims)
          : this.decodeSegmentation(data, dims);
      if (!result) return null;

      return {
        corners: result.corners,
        confidence: result.confidence,
        kind: this.kind,
        inferMs: Math.round(inferMs * 10) / 10,
      };
    } finally {
      tensor?.dispose?.();
      if (outputs) disposeOutputs(outputs);
      scope.dispose();
    }
  }

  private decodeSegmentation(
    data: Float32Array,
    dims: number[]
  ): { corners: QuadPoints; confidence: number } | null {
    const cv = this.cv;
    const H = dims.length === 4 ? dims[2] : dims[1];
    const W = dims.length === 4 ? dims[3] : dims[2];
    const C = dims.length === 4 ? dims[1] : 1;
    const plane = H * W;
    const prob = probabilityMap(data, C, plane);

    const thr = this.config.threshold;
    const scope = new MatScope();
    try {
      const mask = scope.track(new cv.Mat(H, W, cv.CV_8UC1));
      const md = mask.data;
      for (let i = 0; i < plane; i++) md[i] = prob[i] >= thr ? 255 : 0;

      const k3 = scope.track(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3)));
      const k5 = scope.track(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5)));
      const opened = scope.track(new cv.Mat());
      cv.morphologyEx(mask, opened, cv.MORPH_OPEN, k3);
      const closed = scope.track(new cv.Mat());
      cv.morphologyEx(opened, closed, cv.MORPH_CLOSE, k5);

      const contours = scope.track(new cv.MatVector());
      const hierarchy = scope.track(new cv.Mat());
      cv.findContours(closed, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

      let bestIdx = -1;
      let bestArea = 0;
      for (let i = 0; i < contours.size(); i++) {
        const c = scope.track(contours.get(i));
        const a = cv.contourArea(c);
        if (a > bestArea) {
          bestArea = a;
          bestIdx = i;
        }
      }
      if (bestIdx < 0 || bestArea < plane * 0.03) return null;

      const contour = scope.track(contours.get(bestIdx));
      const hull = scope.track(new cv.Mat());
      cv.convexHull(contour, hull, false, true);
      const peri = cv.arcLength(hull, true);

      // Standardized ONNX Segmentation Post-Processing:
      // Fit the 4 longest edges of the mask's convex hull and compute their 4 mathematical
      // line intersections so rounded/soft segmentation masks yield razor-sharp corners!
      let quad: QuadPoints | null = null;
      const fineApprox = scope.track(new cv.Mat());
      cv.approxPolyDP(hull, fineApprox, 0.008 * peri, true);
      if (fineApprox.rows >= 4) {
        const polyPx: Point2D[] = [];
        for (let i = 0; i < fineApprox.rows; i++) {
          polyPx.push({
            x: fineApprox.data32S[i * 2] + 0.5,
            y: fineApprox.data32S[i * 2 + 1] + 0.5,
          });
        }
        const fitted = recoverQuadFromPolygon(polyPx, W, H);
        if (fitted && isPlausible(fitted)) {
          quad = fitted;
        }
      }

      // Secondary fallback: multi-epsilon approxPolyDP -> extreme hull points -> minAreaRect
      if (!quad) {
        for (const eps of [0.015, 0.025, 0.04, 0.06, 0.085]) {
          const approx = scope.track(new cv.Mat());
          cv.approxPolyDP(hull, approx, eps * peri, true);
          if (approx.rows === 4) {
            const candidate = pointsToQuad(approx.data32S, approx.rows, W, H);
            if (isPlausible(candidate)) {
              quad = candidate;
              break;
            }
          }
          if (approx.rows < 4) break;
        }
      }
      if (!quad || !isPlausible(quad)) {
        quad = extremePointsQuad(hull.data32S, hull.rows, W, H);
      }
      if (!quad || !isPlausible(quad)) {
        quad = rotatedRectToQuad(cv.minAreaRect(hull), W, H);
      }
      if (!isPlausible(quad)) return null;

      // Confidence: mean foreground probability x how well the mask fills the polygon
      let sumP = 0;
      let count = 0;
      for (let i = 0; i < plane; i++) {
        if (prob[i] >= thr) {
          sumP += prob[i];
          count++;
        }
      }
      const meanP = count > 0 ? sumP / count : 0;
      const fill = Math.min(1, bestArea / Math.max(1, quadArea(quad) * plane));
      const confidence = Math.max(0, Math.min(0.99, meanP * (0.4 + 0.6 * fill)));
      if (confidence < 0.42) return null;
      return { corners: quad, confidence };
    } finally {
      scope.dispose();
    }
  }
}

function sanitizeConfig(cfg: OnnxModelConfig): OnnxModelConfig {
  const size = Math.round(Number(cfg.inputSize));
  return {
    inputSize: Number.isFinite(size) && size >= 64 && size <= 1024 ? size : 256,
    mean: Array.isArray(cfg.mean) && cfg.mean.length === 3 ? (cfg.mean.map(Number) as [number, number, number]) : DEFAULT_ONNX_CONFIG.mean,
    std: Array.isArray(cfg.std) && cfg.std.length === 3 ? (cfg.std.map((v) => Number(v) || 1) as [number, number, number]) : DEFAULT_ONNX_CONFIG.std,
    channelOrder: cfg.channelOrder === 'bgr' ? 'bgr' : 'rgb',
    pixelScale: Number(cfg.pixelScale) > 0 ? Number(cfg.pixelScale) : 255,
    threshold: Number(cfg.threshold) > 0 && Number(cfg.threshold) < 1 ? Number(cfg.threshold) : 0.5,
  };
}

/** Converts raw model output into a [0..1] document-probability map. */
export function probabilityMap(data: Float32Array, channels: number, plane: number): Float32Array {
  const prob = new Float32Array(plane);
  if (channels === 2) {
    // Already-softmaxed (bg + doc ≈ 1) or logits → softmax(doc)
    let looksSoftmaxed = true;
    const step = Math.max(1, Math.floor(plane / 64));
    for (let i = 0; i < plane; i += step) {
      const a = data[i];
      const b = data[plane + i];
      if (a < -1e-4 || b < -1e-4 || Math.abs(a + b - 1) > 0.02) {
        looksSoftmaxed = false;
        break;
      }
    }
    for (let i = 0; i < plane; i++) {
      prob[i] = looksSoftmaxed ? data[plane + i] : 1 / (1 + Math.exp(data[i] - data[plane + i]));
    }
    return prob;
  }

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < plane; i++) {
    const v = data[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const isLogits = min < -1e-4 || max > 1 + 1e-4;
  for (let i = 0; i < plane; i++) {
    prob[i] = isLogits ? 1 / (1 + Math.exp(-data[i])) : data[i];
  }
  return prob;
}

/** Decodes [1,4,H,W] corner heatmaps (TL,TR,BR,BL) with weighted sub-pixel peaks. */
export function decodeCornerHeatmaps(
  data: Float32Array,
  dims: number[]
): { corners: QuadPoints; confidence: number } | null {
  const H = dims[2];
  const W = dims[3];
  const stride = H * W;
  const pts: Point2D[] = [];
  const peaks: number[] = [];

  for (let c = 0; c < 4; c++) {
    const off = c * stride;
    let peak = -Infinity;
    let px = 0;
    let py = 0;
    for (let y = 0; y < H; y++) {
      const row = off + y * W;
      for (let x = 0; x < W; x++) {
        const v = data[row + x];
        if (v > peak) {
          peak = v;
          px = x;
          py = y;
        }
      }
    }
    const thresh = Math.max(0.15, peak * 0.55);
    let sw = 0;
    let sx = 0;
    let sy = 0;
    for (let y = Math.max(0, py - 3); y <= Math.min(H - 1, py + 3); y++) {
      const row = off + y * W;
      for (let x = Math.max(0, px - 3); x <= Math.min(W - 1, px + 3); x++) {
        const v = data[row + x];
        if (v >= thresh) {
          const w = v * v;
          sw += w;
          sx += (x + 0.5) * w;
          sy += (y + 0.5) * w;
        }
      }
    }
    pts.push({ x: (sw > 0 ? sx / sw : px + 0.5) / W, y: (sw > 0 ? sy / sw : py + 0.5) / H });
    peaks.push(peak);
  }

  const minPeak = Math.min(...peaks);
  const meanPeak = peaks.reduce((a, b) => a + b, 0) / 4;
  if (minPeak < 0.22 || meanPeak < 0.38) return null;

  const quad = clampQuad(orderQuadPoints(pts));
  if (!isPlausible(quad)) return null;
  return { corners: quad, confidence: Math.min(0.99, meanPeak) };
}

function pointsToQuad(data: Int32Array, rows: number, W: number, H: number): QuadPoints {
  const pts: Point2D[] = [];
  for (let i = 0; i < rows; i++) {
    pts.push({ x: (data[i * 2] + 0.5) / W, y: (data[i * 2 + 1] + 0.5) / H });
  }
  return clampQuad(orderQuadPoints(pts));
}

/** Quad from hull extreme points (min/max of x+y and x−y) — robust for rounded masks. */
function extremePointsQuad(data: Int32Array, rows: number, W: number, H: number): QuadPoints | null {
  if (rows < 4) return null;
  let tl = 0;
  let br = 0;
  let tr = 0;
  let bl = 0;
  for (let i = 1; i < rows; i++) {
    const s = data[i * 2] + data[i * 2 + 1];
    const d = data[i * 2] - data[i * 2 + 1];
    if (s < data[tl * 2] + data[tl * 2 + 1]) tl = i;
    if (s > data[br * 2] + data[br * 2 + 1]) br = i;
    if (d > data[tr * 2] - data[tr * 2 + 1]) tr = i;
    if (d < data[bl * 2] - data[bl * 2 + 1]) bl = i;
  }
  const pick = (i: number): Point2D => ({ x: (data[i * 2] + 0.5) / W, y: (data[i * 2 + 1] + 0.5) / H });
  return clampQuad(orderQuadPoints([pick(tl), pick(tr), pick(br), pick(bl)]));
}

function isPlausible(quad: QuadPoints): boolean {
  if (quadArea(quad) < 0.03) return false;
  // Angles in a square reference frame (model space is square) — reject degenerate shapes
  const angles = cornerAnglesDeg(quad, 1, 1);
  return angles.every((a) => a > 30 && a < 150);
}

function disposeOutputs(outputs: OrtTypes.InferenceSession.OnnxValueMapType): void {
  for (const key of Object.keys(outputs)) {
    try {
      outputs[key]?.dispose?.();
    } catch {
      // ignore
    }
  }
}

