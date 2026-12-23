import type {
  IOcrEngine,
  OcrProgressEvent,
  OcrRecognizeOptions,
  OcrRecognizeOutput,
} from '../../services/ocr/IOcrEngine';
import type { OcrLanguage, OcrLine, OcrResult, OcrWord } from '../../types/scanner';

function clearCanvasMemory(canvas: HTMLCanvasElement | OffscreenCanvas | null | undefined): void {
  if (!canvas) return;
  try {
    canvas.width = 0;
    canvas.height = 0;
  } catch {
    // ignore
  }
}

export type AiVisionProvider = 'gemini' | 'openai-compatible';

export interface AiVisionConfig {
  provider: AiVisionProvider;
  /** Gemini Vision API (BYOK) */
  geminiApiKey: string;
  geminiModel: string;
  /** OpenAI-Compatible Vision API / Local VLM (Ollama, LM Studio, vLLM, OpenRouter...) */
  openaiBaseUrl: string;
  openaiModel: string;
  openaiApiKey: string;
}

export interface DiscoveredVisionModel {
  id: string;
  isVision: boolean;
  label: string;
}

export interface DiscoverModelsResult {
  ok: boolean;
  models: DiscoveredVisionModel[];
  visionModels: DiscoveredVisionModel[];
  isLocal: boolean;
  source: 'openai-models' | 'ollama-tags' | 'none';
  message: string;
}

export interface AiVisionConnectionTestResult {
  ok: boolean;
  latencyMs: number;
  message: string;
  isLocal: boolean;
  providerLabel: string;
  discoveredModels?: DiscoveredVisionModel[];
  missingModel?: string;
}

export interface AiVisionFriendlyErrorInfo {
  code: 'NOT_CONFIGURED' | 'MODEL_NOT_FOUND' | 'CONNECTION_FAILED' | 'API_ERROR';
  title: string;
  message: string;
  missingModel?: string;
  installCommands: string[];
  canSwitchToGemini: boolean;
}

export const AI_VISION_STORAGE_KEY = 'ils-ai-vision-ocr-config-v1';

export const DEFAULT_AI_VISION_CONFIG: AiVisionConfig = {
  provider: 'gemini',
  geminiApiKey: '',
  geminiModel: 'gemini-2.5-flash',
  openaiBaseUrl: 'http://localhost:11434/v1',
  openaiModel: 'qwen2.5vl:7b',
  openaiApiKey: '',
};

export const RECOMMENDED_OLLAMA_VISION_COMMANDS = [
  'ollama pull qwen2.5vl:7b',
  'ollama pull minicpm-v',
] as const;

/**
 * Specialized System/User OCR Prompt tuned for Vietnamese administrative forms,
 * cursive handwriting, handwritten digits (dates, CMND 9 digits, CCCD 12 digits, money),
 * red stamps, and dotted fill lines.
 */
export const VIETNAMESE_HANDWRITING_OCR_PROMPT = `Bạn là chuyên gia OCR hồ sơ hành chính, biểu mẫu và chữ viết tay tiếng Việt.

YÊU CẦU CHÍNH XÁC TUYỆT ĐỐI:
1. Phân biệt rõ chữ in sẵn của biểu mẫu và chữ viết tay (mực xanh/đen) điền vào chỗ trống; trích xuất ĐẦY ĐỦ 100% cả chữ in lẫn chữ viết tay với chuẩn dấu thanh điệu tiếng Việt (ă, â, đ, ê, ô, ơ, ư và 5 thanh).
2. Đọc CỰC KỲ CHÍNH XÁC từng chữ số viết tay:
   - Ngày/tháng/năm sinh và ngày lập đơn (DD/MM/YYYY hoặc ngày ... tháng ... năm ...).
   - Số CMND (9 chữ số), số CCCD (12 chữ số), số điện thoại, số nhà, mã số thuế, số tiền.
   - Không nhầm chữ cái với chữ số trong trường số (vd: số 0 không ghi thành D/O, số 1 không ghi thành I/l, số 5 không ghi thành S, số 8 không ghi thành B).
3. BỎ QUA hoàn toàn con dấu mộc đỏ đóng đè lên chữ và bỏ qua chuỗi dấu chấm kẻ dòng (......., _____).
4. Giữ bố cục gọn gàng bằng Markdown chuẩn:
   - Tiêu đề chính/mục lớn dùng #, ##.
   - Nhãn trường quan trọng dùng chữ đậm (**Họ và tên:** ...).
   - Bảng biểu chuyển thành bảng Markdown chuẩn (| Cột 1 | Cột 2 |).
5. TUYỆT ĐỐI KHÔNG bịa thêm hoặc suy diễn nội dung không có trong ảnh. Nếu chữ thực sự quá mờ không thể đọc chắc chắn, ghi đúng: [không rõ].
6. Định dạng xuất BẮT BUỘC:
   - Dòng 1: TITLE: <tên tài liệu thực tế ngắn gọn, KHÔNG chọn quốc hiệu/tiêu ngữ>
   - Dòng 2: ---
   - Từ dòng 3 trở đi: chỉ xuất nội dung văn bản OCR/Markdown (không lời dẫn thừa).`;

export class AiVisionNotConfiguredError extends Error {
  readonly code = 'AI_VISION_NOT_CONFIGURED';
  constructor(message: string) {
    super(message);
    this.name = 'AiVisionNotConfiguredError';
  }
}

export class AiVisionFriendlyError extends Error {
  readonly info: AiVisionFriendlyErrorInfo;
  constructor(info: AiVisionFriendlyErrorInfo) {
    super(info.message);
    this.name = 'AiVisionFriendlyError';
    this.info = info;
  }
}

/** Checks whether a model identifier supports image/vision multimodal input. */
export function isVisionCapableModelName(modelId: string): boolean {
  const s = modelId.toLowerCase();
  return (
    /(^|[-_/:.])vl(\b|[-_/:.0-9])/i.test(s) ||
    /qwen\d*(\.\d+)?[-_]?vl/i.test(s) ||
    /vision|gemma3|minicpm[-_]?v|llava|pixtral|internvl|moondream|bakllava|cogvlm|paligemma|molmo|smolvlm|granite-vision|gpt-4o|gpt-4\.1|gpt-5|gemini|claude-3|claude-4/i.test(
      s
    )
  );
}

export function loadAiVisionConfig(): AiVisionConfig {
  if (typeof localStorage === 'undefined') {
    return { ...DEFAULT_AI_VISION_CONFIG };
  }
  try {
    const raw = localStorage.getItem(AI_VISION_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_AI_VISION_CONFIG };
    const parsed = JSON.parse(raw) as Partial<AiVisionConfig>;
    return {
      provider: parsed.provider === 'openai-compatible' ? 'openai-compatible' : 'gemini',
      geminiApiKey: typeof parsed.geminiApiKey === 'string' ? parsed.geminiApiKey : '',
      geminiModel:
        typeof parsed.geminiModel === 'string' && parsed.geminiModel.trim()
          ? parsed.geminiModel.trim()
          : DEFAULT_AI_VISION_CONFIG.geminiModel,
      openaiBaseUrl:
        typeof parsed.openaiBaseUrl === 'string' && parsed.openaiBaseUrl.trim()
          ? parsed.openaiBaseUrl.trim()
          : DEFAULT_AI_VISION_CONFIG.openaiBaseUrl,
      openaiModel:
        typeof parsed.openaiModel === 'string' && parsed.openaiModel.trim()
          ? parsed.openaiModel.trim()
          : DEFAULT_AI_VISION_CONFIG.openaiModel,
      openaiApiKey: typeof parsed.openaiApiKey === 'string' ? parsed.openaiApiKey : '',
    };
  } catch {
    return { ...DEFAULT_AI_VISION_CONFIG };
  }
}

export function saveAiVisionConfig(config: AiVisionConfig): void {
  if (typeof localStorage === 'undefined') return;
  localStorage.setItem(AI_VISION_STORAGE_KEY, JSON.stringify(config));
}

export function isAiVisionConfigured(config: AiVisionConfig): boolean {
  if (config.provider === 'gemini') {
    return config.geminiApiKey.trim().length >= 8 && config.geminiModel.trim().length > 0;
  }
  const base = config.openaiBaseUrl.trim();
  const model = config.openaiModel.trim();
  if (!base || !model) return false;
  try {
    const parsed = new URL(base);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export function isLocalAiVisionEndpoint(config: AiVisionConfig): boolean {
  if (config.provider !== 'openai-compatible') return false;
  try {
    const host = new URL(config.openaiBaseUrl.trim()).hostname.toLowerCase();
    if (
      host === 'localhost' ||
      host === '127.0.0.1' ||
      host === '::1' ||
      host === '[::1]' ||
      host === '0.0.0.0' ||
      host.endsWith('.local')
    ) {
      return true;
    }
    if (/^10\./.test(host) || /^192\.168\./.test(host)) return true;
    const m172 = /^172\.(\d+)\./.exec(host);
    if (m172) {
      const oct = Number(m172[1]);
      if (oct >= 16 && oct <= 31) return true;
    }
    return false;
  } catch {
    return false;
  }
}

function normalizeOpenAiBaseUrl(rawUrl: string): string {
  return rawUrl.trim().replace(/\/+$/, '');
}

function extractApiErrorMessage(rawBody: string): string {
  const trimmed = rawBody.trim();
  if (!trimmed) return '';
  try {
    const parsed = JSON.parse(trimmed) as {
      error?: string | { message?: string };
      message?: string;
    };
    if (typeof parsed.error === 'string') return parsed.error;
    if (parsed.error && typeof parsed.error === 'object' && typeof parsed.error.message === 'string') {
      return parsed.error.message;
    }
    if (typeof parsed.message === 'string') return parsed.message;
  } catch {
    // Plain text error body
  }
  return trimmed.slice(0, 200);
}

/**
 * Automatically discovers installed models from an OpenAI-Compatible `/models` endpoint
 * with automatic Ollama `/api/tags` fallback, tagging and prioritizing Vision-capable models.
 */
export async function discoverAiVisionModels(
  config: Pick<AiVisionConfig, 'provider' | 'openaiBaseUrl' | 'openaiApiKey'>,
  fetchImpl: typeof fetch = fetch
): Promise<DiscoverModelsResult> {
  const isLocal = isLocalAiVisionEndpoint({
    ...DEFAULT_AI_VISION_CONFIG,
    ...config,
    provider: 'openai-compatible',
  });
  const baseUrl = normalizeOpenAiBaseUrl(config.openaiBaseUrl || 'http://localhost:11434/v1');
  const headers: Record<string, string> = {};
  if (config.openaiApiKey?.trim()) {
    headers.Authorization = `Bearer ${config.openaiApiKey.trim()}`;
  }

  const formatList = (ids: string[]): DiscoveredVisionModel[] => {
    const unique = [...new Set(ids.map((s) => s.trim()).filter(Boolean))];
    return unique
      .map((id) => {
        const isVision = isVisionCapableModelName(id);
        return {
          id,
          isVision,
          label: isVision ? `${id} — Hỗ trợ đọc ảnh (Vision)` : id,
        };
      })
      .sort((a, b) => Number(b.isVision) - Number(a.isVision) || a.id.localeCompare(b.id));
  };

  const fetchWithTimeout = async (
    url: string,
    init: RequestInit,
    timeoutMs = 3000
  ): Promise<Response> => {
    if (typeof AbortController === 'undefined') {
      return fetchImpl(url, init);
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await fetchImpl(url, { ...init, signal: controller.signal });
    } finally {
      clearTimeout(timer);
    }
  };

  let modelsFetchFailedByNetwork = false;

  // 1. Try standard OpenAI-compatible GET {baseUrl}/models
  try {
    const res = await fetchWithTimeout(`${baseUrl}/models`, { method: 'GET', headers }, 3000);
    if (res.ok) {
      const json = (await res.json()) as {
        data?: Array<{ id?: string }>;
        models?: Array<{ name?: string; model?: string }>;
      };
      const rawIds: string[] = [];
      if (Array.isArray(json.data)) {
        for (const item of json.data) {
          if (item?.id) rawIds.push(item.id);
        }
      } else if (Array.isArray(json.models)) {
        for (const item of json.models) {
          if (item?.name || item?.model) rawIds.push(item.name || item.model || '');
        }
      }
      if (rawIds.length > 0) {
        const models = formatList(rawIds);
        const visionModels = models.filter((m) => m.isVision);
        return {
          ok: true,
          models,
          visionModels,
          isLocal,
          source: 'openai-models',
          message:
            visionModels.length > 0
              ? `Tìm thấy ${models.length} model (${visionModels.length} model hỗ trợ đọc ảnh Vision).`
              : `Tìm thấy ${models.length} model trên máy chủ nhưng chưa có model hỗ trợ Vision (đọc ảnh).`,
        };
      }
    }
  } catch {
    modelsFetchFailedByNetwork = true;
  }

  // 2. Fallback to Ollama native GET {origin}/api/tags when server responded without OpenAI /models
  // (skip redundant probe when the host:port already timed out / refused TCP or was blocked by browser)
  if (isLocal && !modelsFetchFailedByNetwork) {
    try {
      const origin = new URL(baseUrl).origin;
      const res = await fetchWithTimeout(`${origin}/api/tags`, { method: 'GET' }, 2500);
      if (res.ok) {
        const json = (await res.json()) as {
          models?: Array<{ name?: string; model?: string }>;
        };
        const rawIds = (json.models ?? [])
          .map((m) => m.name || m.model || '')
          .filter(Boolean);
        const models = formatList(rawIds);
        const visionModels = models.filter((m) => m.isVision);
        return {
          ok: true,
          models,
          visionModels,
          isLocal: true,
          source: 'ollama-tags',
          message:
            visionModels.length > 0
              ? `Đã kết nối Ollama: tìm thấy ${models.length} model (${visionModels.length} model Vision).`
              : models.length > 0
                ? `Đã kết nối Ollama (${models.length} model) nhưng chưa cài model Vision nào. Hãy chạy lệnh cài đặt bên dưới.`
                : 'Đã kết nối Ollama nhưng chưa có model nào được tải về.',
        };
      }
    } catch {
      // ignore
    }
  }

  return {
    ok: false,
    models: [],
    visionModels: [],
    isLocal,
    source: 'none',
    message: isLocal
      ? 'Không kết nối được tới máy chủ Local VLM (Ollama / LM Studio). Hãy kiểm tra dịch vụ đang chạy và bật OLLAMA_ORIGINS=*.'
      : 'Không thể tải danh sách model từ Base URL đã nhập.',
  };
}

/**
 * Encodes transient JPEG payload bytes to Base64 strictly in-memory for API transport.
 */
export function uint8ArrayToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
    parts.push(String.fromCharCode(...slice));
  }
  return btoa(parts.join(''));
}

export function parseAiVisionResponse(raw: string): {
  suggestedTitle?: string;
  text: string;
  isMarkdown: boolean;
} {
  let cleaned = raw.trim();
  const fenced = /^```(?:markdown|md|text)?\r?\n([\s\S]*?)\r?\n```$/i.exec(cleaned);
  if (fenced) {
    cleaned = fenced[1].trim();
  }

  let suggestedTitle: string | undefined;
  let body = cleaned;

  const headerMatch = /^TITLE\s*:\s*(.+?)\r?\n(?:---+\r?\n)?([\s\S]*)$/i.exec(cleaned);
  if (headerMatch) {
    const rawTitle = headerMatch[1].trim().replace(/^["'`#*\s]+|["'`*\s]+$/g, '');
    if (rawTitle.length >= 2) {
      suggestedTitle = rawTitle;
    }
    body = headerMatch[2].trim();
  }

  const isMarkdown =
    /^#{1,6}\s+/m.test(body) ||
    /\*\*[^*\n]+\*\*/.test(body) ||
    (/^\|.+\|\s*$/m.test(body) && /^\|[\s:|-]+\|\s*$/m.test(body));

  return {
    suggestedTitle,
    text: body,
    isMarkdown,
  };
}

/**
 * Compresses page image to <= 2048px long edge (JPEG 0.92) preserving full pen-ink
 * color & cursive stroke detail for Vietnamese handwriting VLM accuracy.
 */
async function prepareImageForAiVision(
  blob: Blob,
  maxLongEdge = 2048,
  quality = 0.92
): Promise<{
  jpegBytes: Uint8Array;
  width: number;
  height: number;
}> {
  if (typeof OffscreenCanvas !== 'undefined' && typeof createImageBitmap === 'function') {
    const bitmap = await createImageBitmap(blob);
    try {
      const longSide = Math.max(bitmap.width, bitmap.height);
      const scale = longSide > maxLongEdge ? maxLongEdge / longSide : 1;
      const outW = Math.max(16, Math.round(bitmap.width * scale));
      const outH = Math.max(16, Math.round(bitmap.height * scale));

      const canvas = new OffscreenCanvas(outW, outH);
      try {
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Không thể khởi tạo OffscreenCanvas cho AI Vision.');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, outW, outH);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(bitmap, 0, 0, outW, outH);
        const outBlob = await canvas.convertToBlob({ type: 'image/jpeg', quality });
        return {
          jpegBytes: new Uint8Array(await outBlob.arrayBuffer()),
          width: outW,
          height: outH,
        };
      } finally {
        clearCanvasMemory(canvas);
      }
    } finally {
      bitmap.close();
    }
  }

  if (typeof document !== 'undefined') {
    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Không thể giải mã ảnh cho AI Vision.'));
        el.src = url;
      });
      const srcW = img.naturalWidth || img.width;
      const srcH = img.naturalHeight || img.height;
      const longSide = Math.max(srcW, srcH);
      const scale = longSide > maxLongEdge ? maxLongEdge / longSide : 1;
      const outW = Math.max(16, Math.round(srcW * scale));
      const outH = Math.max(16, Math.round(srcH * scale));

      const canvas = document.createElement('canvas');
      canvas.width = outW;
      canvas.height = outH;
      try {
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Không thể khởi tạo Canvas 2D cho AI Vision.');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, outW, outH);
        ctx.drawImage(img, 0, 0, outW, outH);
        const outBlob = await new Promise<Blob>((resolve, reject) => {
          canvas.toBlob(
            (b) => (b ? resolve(b) : reject(new Error('Không thể nén ảnh JPEG cho AI Vision.'))),
            'image/jpeg',
            quality
          );
        });
        return {
          jpegBytes: new Uint8Array(await outBlob.arrayBuffer()),
          width: outW,
          height: outH,
        };
      } finally {
        clearCanvasMemory(canvas);
      }
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  return {
    jpegBytes: new Uint8Array(await blob.arrayBuffer()),
    width: 1200,
    height: 1600,
  };
}

function buildApproximateLines(text: string, width: number, height: number): {
  lines: OcrLine[];
  words: OcrWord[];
} {
  const rawLines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (rawLines.length === 0) return { lines: [], words: [] };

  const padX = width * 0.05;
  const usableW = width * 0.9;
  const padY = height * 0.05;
  const rowH = (height * 0.9) / Math.max(1, rawLines.length);

  const lines: OcrLine[] = [];
  const words: OcrWord[] = [];

  for (let i = 0; i < rawLines.length; i++) {
    const lineText = rawLines[i];
    const y0 = padY + i * rowH;
    const y1 = Math.min(height, y0 + Math.min(rowH * 0.85, height * 0.04));
    const tokens = lineText.split(/\s+/).filter(Boolean);
    const totalChars = Math.max(
      1,
      tokens.reduce((a, t) => a + t.length, 0) + Math.max(0, tokens.length - 1)
    );
    const lineWords: OcrWord[] = [];
    let cursor = 0;
    for (const tok of tokens) {
      const wx0 = padX + (cursor / totalChars) * usableW;
      const wx1 = padX + ((cursor + tok.length) / totalChars) * usableW;
      const wObj: OcrWord = {
        text: tok,
        confidence: 96,
        bbox: {
          x0: Number(wx0.toFixed(1)),
          y0: Number(y0.toFixed(1)),
          x1: Number(wx1.toFixed(1)),
          y1: Number(y1.toFixed(1)),
        },
      };
      lineWords.push(wObj);
      words.push(wObj);
      cursor += tok.length + 1;
    }

    lines.push({
      text: lineText,
      confidence: 96,
      bbox: {
        x0: Number(padX.toFixed(1)),
        y0: Number(y0.toFixed(1)),
        x1: Number((padX + usableW).toFixed(1)),
        y1: Number(y1.toFixed(1)),
      },
      normBbox: {
        x0: 0.05,
        y0: Number((y0 / Math.max(1, height)).toFixed(5)),
        x1: 0.95,
        y1: Number((y1 / Math.max(1, height)).toFixed(5)),
      },
      words: lineWords,
    });
  }

  return { lines, words };
}

export async function testAiVisionConnection(
  config: AiVisionConfig,
  fetchImpl: typeof fetch = fetch
): Promise<AiVisionConnectionTestResult> {
  const start = performance.now();
  const isLocal = isLocalAiVisionEndpoint(config);

  if (!isAiVisionConfigured(config)) {
    return {
      ok: false,
      latencyMs: 0,
      isLocal,
      providerLabel: config.provider === 'gemini' ? 'Gemini Vision (BYOK)' : 'OpenAI-Compatible VLM',
      message:
        config.provider === 'gemini'
          ? 'Vui lòng nhập Gemini API Key và tên model (vd: gemini-2.5-flash).'
          : 'Vui lòng nhập Base URL hợp lệ (vd: http://localhost:11434/v1) và chọn tên model.',
    };
  }

  try {
    if (config.provider === 'gemini') {
      const model = config.geminiModel.trim();
      const apiKey = config.geminiApiKey.trim();
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
        model
      )}?key=${encodeURIComponent(apiKey)}`;
      const res = await fetchImpl(url, { method: 'GET' });
      const latencyMs = Math.round(performance.now() - start);
      if (!res.ok) {
        const cleanMsg = extractApiErrorMessage(await res.text().catch(() => ''));
        return {
          ok: false,
          latencyMs,
          isLocal: false,
          providerLabel: `Gemini (${model})`,
          message:
            res.status === 404
              ? `Không tìm thấy model Gemini "${model}". Hãy chọn gemini-2.5-flash hoặc kiểm tra lại API Key.`
              : `Kết nối Gemini chưa thành công (HTTP ${res.status}): ${cleanMsg || 'Kiểm tra lại API Key.'}`,
        };
      }
      return {
        ok: true,
        latencyMs,
        isLocal: false,
        providerLabel: `Gemini (${model})`,
        message: `Kết nối thành công tới Gemini model "${model}" (${latencyMs}ms).`,
      };
    }

    // OpenAI-Compatible / Local VLM: discover installed models and verify target model exists
    const discovered = await discoverAiVisionModels(config, fetchImpl);
    const latencyMs = Math.round(performance.now() - start);
    const targetModel = config.openaiModel.trim();

    if (!discovered.ok) {
      return {
        ok: false,
        latencyMs,
        isLocal,
        providerLabel: isLocal ? `Local VLM (${targetModel})` : `OpenAI API (${targetModel})`,
        message: discovered.message,
      };
    }

    const matched = discovered.models.find(
      (m) => m.id === targetModel || m.id.startsWith(`${targetModel}:`)
    );
    if (!matched) {
      return {
        ok: false,
        latencyMs,
        isLocal,
        providerLabel: isLocal ? `Local VLM (${targetModel})` : `OpenAI API (${targetModel})`,
        discoveredModels: discovered.models,
        missingModel: targetModel,
        message:
          discovered.visionModels.length > 0
            ? `Model "${targetModel}" chưa được cài đặt. Bạn có thể chọn ngay "${discovered.visionModels[0].id}" trong danh sách hoặc tải về bằng lệnh Ollama.`
            : `Máy chủ đã kết nối nhưng chưa cài model "${targetModel}" (và chưa có model Vision nào). Hãy cài bằng lệnh bên dưới hoặc chuyển sang Gemini Vision (BYOK).`,
      };
    }

    return {
      ok: true,
      latencyMs,
      isLocal,
      providerLabel: isLocal ? `Local VLM (${targetModel})` : `OpenAI API (${targetModel})`,
      discoveredModels: discovered.models,
      message: `Kết nối thành công tới "${matched.id}" (${latencyMs}ms)${
        matched.isVision ? ' · Hỗ trợ đọc ảnh Vision.' : ' · Lưu ý: model này có thể không hỗ trợ đầu vào ảnh.'
      }`,
    };
  } catch (err) {
    const latencyMs = Math.round(performance.now() - start);
    const detail = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      latencyMs,
      isLocal,
      providerLabel: config.provider === 'gemini' ? 'Gemini Vision' : 'OpenAI-Compatible VLM',
      message: isLocal
        ? `Không kết nối được tới máy chủ Local VLM (${detail}). Hãy kiểm tra Ollama đang chạy với OLLAMA_ORIGINS=* hoặc chuyển sang Gemini Vision (BYOK).`
        : `Không thể kết nối tới API (${detail}).`,
    };
  }
}

export class AiVisionOcrEngine implements IOcrEngine {
  readonly engineId = 'ai-vision';
  readonly supportedLanguages: readonly OcrLanguage[] = ['vie+eng', 'vie', 'eng'];

  private config: AiVisionConfig;
  private readonly fetchImpl: typeof fetch;

  constructor(config?: AiVisionConfig, fetchImpl: typeof fetch = fetch) {
    this.config = config ?? loadAiVisionConfig();
    this.fetchImpl = fetchImpl;
  }

  get displayName(): string {
    if (this.config.provider === 'gemini') {
      return `AI Vision · ${this.config.geminiModel} (BYOK)`;
    }
    const loc = isLocalAiVisionEndpoint(this.config) ? 'Local' : 'BYOK';
    return `AI Vision · ${this.config.openaiModel} (${loc})`;
  }

  setConfig(config: AiVisionConfig): void {
    this.config = config;
  }

  async init(
    _language: OcrLanguage,
    onProgress?: (event: OcrProgressEvent) => void
  ): Promise<void> {
    if (!isAiVisionConfigured(this.config)) {
      throw new AiVisionNotConfiguredError(
        this.config.provider === 'gemini'
          ? 'Chưa cấu hình Gemini API Key. Hãy bấm "Cài đặt API" để nhập API Key (BYOK) hoặc chọn Local VLM (Ollama).'
          : 'Chưa cấu hình Base URL & tên Model cho OpenAI-Compatible / Local VLM.'
      );
    }
    onProgress?.({
      stage: 'initializing',
      status: `Đã sẵn sàng kết nối trực tiếp tới ${this.displayName}`,
      progress: 0.15,
      fromCache: true,
    });
  }

  async recognize(
    imageBlob: Blob,
    options: OcrRecognizeOptions
  ): Promise<OcrRecognizeOutput> {
    const start = performance.now();
    await this.init(options.language, options.onProgress);

    options.onProgress?.({
      stage: 'recognizing',
      status: 'Đang tối ưu ảnh sắc nét (2048px, JPEG 92%) giữ trọn nét bút viết tay...',
      progress: 0.3,
    });

    const prepared = await prepareImageForAiVision(imageBlob, 2048, 0.92);
    const base64Jpeg = uint8ArrayToBase64(prepared.jpegBytes);
    const langHint =
      options.language === 'eng'
        ? '\nNgôn ngữ ưu tiên của tài liệu: Tiếng Anh (English).'
        : options.language === 'vie'
          ? '\nNgôn ngữ ưu tiên của tài liệu: Tiếng Việt có dấu.'
          : '\nNgôn ngữ ưu tiên của tài liệu: Song ngữ Tiếng Việt có dấu + Tiếng Anh.';
    const promptText = `${VIETNAMESE_HANDWRITING_OCR_PROMPT}${langHint}`;

    options.onProgress?.({
      stage: 'recognizing',
      status: `Đang phân tích chữ in & chữ viết tay bằng ${this.displayName}...`,
      progress: 0.58,
    });

    let rawResponseText = '';

    if (this.config.provider === 'gemini') {
      const model = this.config.geminiModel.trim();
      const apiKey = this.config.geminiApiKey.trim();
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
        model
      )}:generateContent?key=${encodeURIComponent(apiKey)}`;

      let res: Response;
      try {
        res = await this.fetchImpl(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            contents: [
              {
                parts: [
                  { text: promptText },
                  {
                    inline_data: {
                      mime_type: 'image/jpeg',
                      data: base64Jpeg,
                    },
                  },
                ],
              },
            ],
            generationConfig: {
              temperature: 0.08,
            },
          }),
        });
      } catch {
        throw new AiVisionFriendlyError({
          code: 'CONNECTION_FAILED',
          title: 'Không kết nối được tới Gemini Vision API',
          message: 'Kiểm tra kết nối Internet của thiết bị rồi thử lại.',
          installCommands: [],
          canSwitchToGemini: false,
        });
      }

      if (!res.ok) {
        const cleanMsg = extractApiErrorMessage(await res.text().catch(() => ''));
        throw new AiVisionFriendlyError({
          code: res.status === 404 ? 'MODEL_NOT_FOUND' : 'API_ERROR',
          title:
            res.status === 404
              ? `Model Gemini "${model}" không khả dụng`
              : `Gemini Vision phản hồi lỗi (${res.status})`,
          message:
            res.status === 404
              ? `Model "${model}" không tồn tại hoặc khóa API chưa có quyền truy cập. Hãy chọn "gemini-2.5-flash" trong Cài đặt API.`
              : cleanMsg || 'Kiểm tra lại Gemini API Key và hạn mức sử dụng.',
          missingModel: res.status === 404 ? model : undefined,
          installCommands: [],
          canSwitchToGemini: false,
        });
      }

      const json = (await res.json()) as {
        candidates?: Array<{
          content?: { parts?: Array<{ text?: string }> };
        }>;
      };
      rawResponseText =
        json.candidates?.[0]?.content?.parts
          ?.map((p) => p.text ?? '')
          .join('\n')
          .trim() ?? '';
    } else {
      const baseUrl = normalizeOpenAiBaseUrl(this.config.openaiBaseUrl);
      const model = this.config.openaiModel.trim();
      const isLocal = isLocalAiVisionEndpoint(this.config);
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };
      if (this.config.openaiApiKey.trim()) {
        headers.Authorization = `Bearer ${this.config.openaiApiKey.trim()}`;
      }

      let res: Response;
      try {
        res = await this.fetchImpl(`${baseUrl}/chat/completions`, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            model,
            temperature: 0.08,
            messages: [
              {
                role: 'user',
                content: [
                  { type: 'text', text: promptText },
                  {
                    type: 'image_url',
                    image_url: {
                      url: `data:image/jpeg;base64,${base64Jpeg}`,
                    },
                  },
                ],
              },
            ],
          }),
        });
      } catch {
        throw new AiVisionFriendlyError({
          code: 'CONNECTION_FAILED',
          title: isLocal
            ? 'Không thể kết nối tới Ollama / Local VLM'
            : 'Không thể kết nối tới OpenAI-Compatible API',
          message: isLocal
            ? `Không tìm thấy dịch vụ đang chạy tại ${baseUrl}. Hãy khởi động Ollama (với OLLAMA_ORIGINS=*) hoặc chuyển nhanh sang Gemini Vision (BYOK).`
            : `Không kết nối được tới ${baseUrl}. Kiểm tra mạng hoặc chuyển sang Gemini Vision (BYOK).`,
          installCommands: [...RECOMMENDED_OLLAMA_VISION_COMMANDS],
          canSwitchToGemini: true,
        });
      }

      if (!res.ok) {
        const cleanMsg = extractApiErrorMessage(await res.text().catch(() => ''));
        const isNotFound =
          res.status === 404 || /not found|does not exist|pull/i.test(cleanMsg);
        if (isNotFound) {
          throw new AiVisionFriendlyError({
            code: 'MODEL_NOT_FOUND',
            title: `Chưa cài đặt model "${model}" trên máy chủ VLM`,
            message: isLocal
              ? `Máy chủ tại ${baseUrl} chưa tải model "${model}". Bạn hãy chọn một model Vision đang có sẵn bên dưới, chạy lệnh tải nhanh trên Terminal, hoặc chuyển sang Gemini Vision (BYOK) trong 1 chạm.`
              : `Endpoint không tìm thấy model "${model}". Hãy chọn model khác trong Cài đặt API hoặc chuyển sang Gemini Vision (BYOK).`,
            missingModel: model,
            installCommands: [...RECOMMENDED_OLLAMA_VISION_COMMANDS],
            canSwitchToGemini: true,
          });
        }
        throw new AiVisionFriendlyError({
          code: 'API_ERROR',
          title: `Máy chủ AI Vision phản hồi lỗi (${res.status})`,
          message:
            cleanMsg || 'Yêu cầu đọc ảnh bị từ chối. Hãy kiểm tra model có hỗ trợ Vision hay không.',
          installCommands: isLocal ? [...RECOMMENDED_OLLAMA_VISION_COMMANDS] : [],
          canSwitchToGemini: true,
        });
      }

      const json = (await res.json()) as {
        choices?: Array<{
          message?: {
            content?: string | Array<{ type?: string; text?: string }>;
          };
        }>;
      };
      const content = json.choices?.[0]?.message?.content;
      if (typeof content === 'string') {
        rawResponseText = content.trim();
      } else if (Array.isArray(content)) {
        rawResponseText = content
          .map((c) => c.text ?? '')
          .join('\n')
          .trim();
      }
    }

    if (!rawResponseText) {
      throw new AiVisionFriendlyError({
        code: 'API_ERROR',
        title: 'AI Vision trả về kết quả trống',
        message: 'Hãy thử lại hoặc chọn model hỗ trợ đọc ảnh (Vision) như qwen2.5vl:7b hoặc gemini-2.5-flash.',
        installCommands: [...RECOMMENDED_OLLAMA_VISION_COMMANDS],
        canSwitchToGemini: this.config.provider !== 'gemini',
      });
    }

    options.onProgress?.({
      stage: 'recognizing',
      status: 'Đang chuẩn hóa Markdown & cấu trúc bảng biểu...',
      progress: 0.94,
    });

    const parsed = parseAiVisionResponse(rawResponseText);
    const approx = buildApproximateLines(parsed.text, prepared.width, prepared.height);

    const result: OcrResult = {
      fullText: parsed.text,
      confidence: 96,
      language: options.language,
      engineName: this.displayName,
      engineMode: 'ai-vision',
      durationMs: Math.round(performance.now() - start),
      imageWidth: prepared.width,
      imageHeight: prepared.height,
      lines: approx.lines,
      words: approx.words,
      recognizedAt: Date.now(),
      appliedRotationDeg: 0,
      loadedFromOfflineCache: false,
      suggestedTitle: parsed.suggestedTitle,
      isMarkdown: parsed.isMarkdown,
    };

    return { result };
  }

  async terminate(): Promise<void> {
    // Stateless direct fetch client
  }
}
