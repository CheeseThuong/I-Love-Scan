import type * as OrtNamespace from 'onnxruntime-web/wasm';
import type { OcrProgressEvent } from '../../services/ocr/IOcrEngine';
import { MatScope, type CvMat, type CvModule } from '../vision/cvTypes';

export const VIETOCR_CACHE_NAME = 'scanner-ocr-onnx-v1';

export const VIETOCR_ASSET_PATHS = {
  vocab: '/models/ocr/vietocr_vocab.json',
  encoder: '/models/ocr/vietocr_encoder.onnx',
  decoder: '/models/ocr/vietocr_decoder.onnx',
} as const;

export interface VietOcrVocabManifest {
  version: string;
  architecture: string;
  precision: string;
  imageHeight: number;
  maxImageWidth: number;
  padToken: number;
  sosToken: number;
  eosToken: number;
  vocab: string[];
  io?: {
    encoderInputName?: string;
    encoderOutputName?: string;
    decoderTokenInputName?: string;
    decoderTokenShape?: string[];
    decoderMemoryInputName?: string;
    decoderOutputName?: string;
  };
  totalModelMb?: number;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function fetchAndCacheVietOcrAsset(
  url: string,
  label: string,
  contentTypeFallback: string,
  progressStart: number,
  progressEnd: number,
  onProgress?: (ev: OcrProgressEvent) => void
): Promise<{ bytes: Uint8Array; fromCache: boolean } | null> {
  const hasCaches = typeof caches !== 'undefined';
  const cache = hasCaches ? await caches.open(VIETOCR_CACHE_NAME) : null;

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
  if (!response.ok) return null;

  const contentType = response.headers.get('content-type') || contentTypeFallback;
  if (contentType.includes('text/html')) return null;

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
    await cache.put(
      url,
      new Response(fullBytes as unknown as BodyInit, {
        status: 200,
        statusText: 'OK',
        headers: {
          'Content-Type': contentType,
          'Content-Length': String(fullBytes.byteLength),
        },
      })
    );
  }

  return { bytes: fullBytes, fromCache: false };
}

/**
 * Checks whether VietOCR handwriting ONNX assets are cached offline.
 */
export async function isVietOcrModelCached(origin?: string): Promise<boolean> {
  if (typeof caches === 'undefined') return false;
  try {
    const base =
      origin ?? (typeof self !== 'undefined' && self.location ? self.location.origin : '');
    const cache = await caches.open(VIETOCR_CACHE_NAME);
    const urls = [
      `${base}${VIETOCR_ASSET_PATHS.vocab}`,
      `${base}${VIETOCR_ASSET_PATHS.encoder}`,
      `${base}${VIETOCR_ASSET_PATHS.decoder}`,
    ];
    const matches = await Promise.all(urls.map((u) => cache.match(u)));
    return matches.every((m) => Boolean(m));
  } catch {
    return false;
  }
}

/**
 * Offline Vietnamese Handwriting Recognition Engine (`VietOcrOnnxEngine`).
 *
 * Runs pretrained `vgg_transformer` fine-tuned on 56,669 Vietnamese handwritten lines
 * inside `ocr.worker.ts` using `onnxruntime-web/wasm` (encoder + autoregressive decoder).
 * Strictly disposes every ONNX tensor and OpenCV Mat inside `try...finally`.
 * Gracefully degrades (`tryInit() -> false`) if model weights are not present.
 */
export class VietOcrOnnxEngine {
  private ortMod: typeof OrtNamespace | null = null;
  private encSession: OrtNamespace.InferenceSession | null = null;
  private decSession: OrtNamespace.InferenceSession | null = null;
  private manifest: VietOcrVocabManifest | null = null;
  private unavailable = false;

  get isReady(): boolean {
    return this.encSession !== null && this.decSession !== null && this.manifest !== null;
  }

  async tryInit(
    ort: typeof OrtNamespace,
    origin: string,
    onProgress?: (ev: OcrProgressEvent) => void
  ): Promise<boolean> {
    if (this.isReady) return true;
    if (this.unavailable) return false;

    try {
      const vocabRes = await fetchAndCacheVietOcrAsset(
        `${origin}${VIETOCR_ASSET_PATHS.vocab}`,
        'VietOCR Từ điển viết tay',
        'application/json',
        0.35,
        0.37,
        onProgress
      );
      if (!vocabRes) {
        this.unavailable = true;
        return false;
      }

      const parsedManifest = JSON.parse(
        new TextDecoder('utf-8').decode(vocabRes.bytes)
      ) as VietOcrVocabManifest;

      const encRes = await fetchAndCacheVietOcrAsset(
        `${origin}${VIETOCR_ASSET_PATHS.encoder}`,
        'VietOCR Encoder viết tay (INT8)',
        'application/octet-stream',
        0.37,
        0.45,
        onProgress
      );
      const decRes = await fetchAndCacheVietOcrAsset(
        `${origin}${VIETOCR_ASSET_PATHS.decoder}`,
        'VietOCR Decoder viết tay (INT8)',
        'application/octet-stream',
        0.45,
        0.5,
        onProgress
      );
      if (!encRes || !decRes) {
        this.unavailable = true;
        return false;
      }

      const sessionOpts: OrtNamespace.InferenceSession.SessionOptions = {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      };

      this.encSession = await ort.InferenceSession.create(encRes.bytes, sessionOpts);
      this.decSession = await ort.InferenceSession.create(decRes.bytes, sessionOpts);
      this.manifest = parsedManifest;
      this.ortMod = ort;
      return true;
    } catch (err) {
      console.warn(
        '[VietOcrOnnxEngine] Không thể nạp VietOCR ONNX, tự động fallback về PaddleOCR + PostProcessor:',
        err
      );
      this.unavailable = true;
      return false;
    }
  }

  /**
   * Recognizes a single high-res cropped BGR text line via VietOCR encoder + autoregressive decoder.
   */
  async recognizeBgrLine(
    cv: CvModule,
    bgrCrop: CvMat,
    maxTokens = 72
  ): Promise<{ text: string; confidence: number } | null> {
    if (!this.ortMod || !this.encSession || !this.decSession || !this.manifest) {
      return null;
    }

    const ort = this.ortMod;
    const targetH = this.manifest.imageHeight || 32;
    const maxW = this.manifest.maxImageWidth || 512;
    const vocab = this.manifest.vocab;
    const sos = this.manifest.sosToken ?? 1;
    const eos = this.manifest.eosToken ?? 2;
    const pad = this.manifest.padToken ?? 0;

    const scope = new MatScope();
    let encTensor: OrtNamespace.Tensor | null = null;
    let encOutputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;

    try {
      const targetW = Math.max(
        32,
        Math.min(maxW, Math.round((targetH * bgrCrop.cols) / Math.max(1, bgrCrop.rows)))
      );
      const resized = scope.track(new cv.Mat());
      cv.resize(
        bgrCrop,
        resized,
        new cv.Size(targetW, targetH),
        0,
        0,
        bgrCrop.rows > targetH ? cv.INTER_AREA : cv.INTER_LINEAR
      );

      // BGR -> RGB normalized [0..1] in NCHW Float32 `[1, 3, 32, targetW]`
      const hw = targetW * targetH;
      const inputData = new Float32Array(3 * hw);
      const src = resized.data;
      const inv255 = 1 / 255;
      for (let i = 0, p = 0; i < hw; i++, p += 3) {
        inputData[i] = src[p + 2] * inv255; // R
        inputData[hw + i] = src[p + 1] * inv255; // G
        inputData[hw * 2 + i] = src[p] * inv255; // B
      }

      const encInName = this.encSession.inputNames[0];
      const encOutName = this.encSession.outputNames[0];
      encTensor = new ort.Tensor('float32', inputData, [1, 3, targetH, targetW]);
      encOutputs = await this.encSession.run({ [encInName]: encTensor });
      const memoryTensor = encOutputs[encOutName];

      // Identify decoder input names
      const decIn0 = this.decSession.inputNames[0];
      const decIn1 = this.decSession.inputNames[1];
      const tokName =
        /mem|enc/i.test(decIn0) && !/mem|enc/i.test(decIn1) ? decIn1 : decIn0;
      const memName = tokName === decIn0 ? decIn1 : decIn0;
      const decOutName = this.decSession.outputNames[0];

      const tokenShapeMeta = this.manifest.io?.decoderTokenShape;
      const batchFirstTokens =
        Array.isArray(tokenShapeMeta) &&
        tokenShapeMeta.length === 2 &&
        tokenShapeMeta[0] === '1' &&
        tokenShapeMeta[1] !== '1';

      const tokens: number[] = [sos];
      let confSum = 0;
      let confCount = 0;

      for (let step = 0; step < maxTokens; step++) {
        const bigArr = new BigInt64Array(tokens.length);
        for (let i = 0; i < tokens.length; i++) {
          bigArr[i] = BigInt(tokens[i]);
        }
        const tokDims = batchFirstTokens ? [1, tokens.length] : [tokens.length, 1];
        const tokTensor = new ort.Tensor('int64', bigArr, tokDims);
        let decOutputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;
        try {
          decOutputs = await this.decSession.run({
            [tokName]: tokTensor,
            [memName]: memoryTensor,
          });
          const outT = decOutputs[decOutName];
          const raw = outT.data as Float32Array;
          const dims = outT.dims;
          const vocabSize = dims[dims.length - 1] ?? vocab.length;
          // Extract last-step logits regardless of [1, V], [T, 1, V], or [1, T, V]
          const offset = Math.max(0, raw.length - vocabSize);

          let maxVal = raw[offset];
          let bestIdx = 0;
          for (let c = 1; c < vocabSize; c++) {
            const v = raw[offset + c];
            if (v > maxVal) {
              maxVal = v;
              bestIdx = c;
            }
          }

          if (bestIdx === eos) break;

          let expSum = 0;
          for (let c = 0; c < vocabSize; c++) {
            expSum += Math.exp(raw[offset + c] - maxVal);
          }
          const prob = 1 / Math.max(1e-12, expSum);

          tokens.push(bestIdx);
          confSum += prob;
          confCount++;
        } finally {
          tokTensor.dispose();
          if (decOutputs) {
            for (const key of Object.keys(decOutputs)) {
              decOutputs[key]?.dispose();
            }
          }
        }
      }

      const chars: string[] = [];
      for (let i = 1; i < tokens.length; i++) {
        const id = tokens[i];
        if (id !== pad && id !== sos && id !== eos && id < vocab.length) {
          chars.push(vocab[id]);
        }
      }

      return {
        text: chars.join('').trim(),
        confidence: confCount > 0 ? Number(((confSum / confCount) * 100).toFixed(1)) : 0,
      };
    } finally {
      scope.dispose();
      encTensor?.dispose();
      if (encOutputs) {
        for (const key of Object.keys(encOutputs)) {
          encOutputs[key]?.dispose();
        }
      }
    }
  }

  async terminate(): Promise<void> {
    try {
      await this.encSession?.release();
    } catch {
      // ignore
    }
    try {
      await this.decSession?.release();
    } catch {
      // ignore
    }
    this.encSession = null;
    this.decSession = null;
    this.manifest = null;
  }
}

