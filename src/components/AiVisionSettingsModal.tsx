import React, { useCallback, useEffect, useState } from 'react';
import {
  Check,
  CheckCircle2,
  Cloud,
  Copy,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  PlugZap,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
  Terminal,
  XCircle,
} from 'lucide-react';
import {
  RECOMMENDED_OLLAMA_VISION_COMMANDS,
  discoverAiVisionModels,
  isLocalAiVisionEndpoint,
  testAiVisionConnection,
  type AiVisionConfig,
  type AiVisionConnectionTestResult,
  type DiscoveredVisionModel,
} from '../core/ocr/aiVisionEngine';
import { getDeviceProfile } from '../core/deviceProfile';
import { MobileBottomSheet } from './MobileBottomSheet';

interface AiVisionSettingsModalProps {
  open: boolean;
  config: AiVisionConfig;
  onSave: (next: AiVisionConfig) => void;
  onClose: () => void;
}

const GEMINI_PRESETS = [
  'gemini-2.5-flash',
  'gemini-2.5-pro',
  'gemini-2.0-flash',
];

const LOCAL_VLM_PRESETS = [
  {
    label: 'Ollama Local',
    baseUrl: 'http://localhost:11434/v1',
    model: 'qwen2.5vl:7b',
  },
  {
    label: 'LM Studio',
    baseUrl: 'http://localhost:1234/v1',
    model: 'qwen2.5-vl-7b-instruct',
  },
  {
    label: 'OpenAI Cloud',
    baseUrl: 'https://api.openai.com/v1',
    model: 'gpt-4o-mini',
  },
];

export const AiVisionSettingsModal: React.FC<AiVisionSettingsModalProps> = ({
  open,
  config,
  onSave,
  onClose,
}) => {
  const [draft, setDraft] = useState<AiVisionConfig>(config);
  const [showKey, setShowKey] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<AiVisionConnectionTestResult | null>(null);
  const [scanningModels, setScanningModels] = useState(false);
  const [discoveredModels, setDiscoveredModels] = useState<DiscoveredVisionModel[]>([]);
  const [discoverNotice, setDiscoverNotice] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setDraft(config);
      setTestResult(null);
    }
  }, [open, config]);

  const runModelDiscovery = useCallback(
    async (targetCfg: AiVisionConfig) => {
      if (targetCfg.provider !== 'openai-compatible') return;
      setScanningModels(true);
      try {
        const res = await discoverAiVisionModels(targetCfg);
        setDiscoveredModels(res.models);
        setDiscoverNotice(res.message);
        // Auto-select first Vision-capable model if current model isn't installed
        if (
          res.ok &&
          res.visionModels.length > 0 &&
          !res.models.some((m) => m.id === targetCfg.openaiModel.trim())
        ) {
          setDraft((prev) => ({ ...prev, openaiModel: res.visionModels[0].id }));
        }
      } finally {
        setScanningModels(false);
      }
    },
    []
  );

  // Auto-scan installed models whenever modal opens on OpenAI-Compatible / Ollama mode.
  // On mobile phones, skip unsolicited probing of the desktop-only localhost:11434 default
  // (users enter their LAN IP or tap "Quét model đang cài" explicitly).
  useEffect(() => {
    if (!open || draft.provider !== 'openai-compatible') return;
    const isMobile = getDeviceProfile().isMobile;
    const isLoopbackDefault = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?(\/|$)/i.test(
      draft.openaiBaseUrl.trim()
    );
    if (isMobile && isLoopbackDefault) {
      setDiscoverNotice(
        'Trên điện thoại, nhập địa chỉ LAN Ollama/LM Studio (vd: http://192.168.1.x:11434/v1) rồi nhấn "Quét model đang cài".'
      );
      return;
    }
    void runModelDiscovery(draft);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, draft.provider]);

  if (!open) return null;

  const isLocal = isLocalAiVisionEndpoint(draft);
  const hasVisionModel = discoveredModels.some((m) => m.isVision);

  const handleCopyCommand = async (cmd: string) => {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCmd(cmd);
      window.setTimeout(() => setCopiedCmd(null), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await testAiVisionConnection(draft);
      setTestResult(res);
      if (res.discoveredModels && res.discoveredModels.length > 0) {
        setDiscoveredModels(res.discoveredModels);
      }
    } finally {
      setTesting(false);
    }
  };

  const handleSave = () => {
    onSave({
      ...draft,
      geminiApiKey: draft.geminiApiKey.trim(),
      geminiModel: draft.geminiModel.trim() || 'gemini-2.5-flash',
      openaiBaseUrl: draft.openaiBaseUrl.trim() || 'http://localhost:11434/v1',
      openaiModel: draft.openaiModel.trim() || 'qwen2.5vl:7b',
      openaiApiKey: draft.openaiApiKey.trim(),
    });
    onClose();
  };

  return (
    <MobileBottomSheet
      open={open}
      title="Cài đặt AI Vision (Chữ viết tay)"
      subtitle="Gọi trực tiếp từ trình duyệt · Không qua máy chủ trung gian (Zero Backend)"
      icon={
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:bg-indigo-500/20 dark:text-indigo-400">
          <Sparkles className="h-4 w-4" />
        </div>
      }
      onClose={onClose}
      footer={
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            className="min-h-[44px] rounded-xl border border-zinc-200 bg-white px-4 text-xs font-semibold text-zinc-700 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-200 transition"
          >
            Hủy
          </button>
          <button
            type="button"
            disabled={testing}
            onClick={() => void handleTest()}
            className="min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50 dark:border-indigo-500/30 dark:bg-indigo-950/50 dark:text-indigo-300 transition"
          >
            {testing ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <PlugZap className="h-4 w-4" />
            )}
            Kiểm tra kết nối
          </button>
          <button
            type="button"
            onClick={handleSave}
            className="min-h-[44px] flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white hover:bg-indigo-700 transition"
          >
            Áp dụng
          </button>
        </div>
      }
    >
      <div className="space-y-4">
        {/* Provider Selector */}
        <div className="space-y-1.5">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
            Chuẩn giao tiếp AI Vision
          </span>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => {
                setDraft((prev) => ({ ...prev, provider: 'gemini' }));
                setTestResult(null);
              }}
              className={`min-h-[52px] flex flex-col items-start justify-center gap-0.5 rounded-xl border px-3 py-2 text-left transition ${
                draft.provider === 'gemini'
                  ? 'border-indigo-600 bg-indigo-50/80 text-indigo-950 dark:bg-indigo-950/40 dark:text-indigo-100'
                  : 'border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300'
              }`}
            >
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                <Cloud className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
                Gemini Vision (BYOK)
              </span>
              <span className="text-[10px] text-zinc-500 dark:text-zinc-400">
                Nhanh, tiết kiệm, chữ thảo cực chuẩn
              </span>
            </button>

            <button
              type="button"
              onClick={() => {
                setDraft((prev) => ({ ...prev, provider: 'openai-compatible' }));
                setTestResult(null);
              }}
              className={`min-h-[52px] flex flex-col items-start justify-center gap-0.5 rounded-xl border px-3 py-2 text-left transition ${
                draft.provider === 'openai-compatible'
                  ? 'border-indigo-600 bg-indigo-50/80 text-indigo-950 dark:bg-indigo-950/40 dark:text-indigo-100'
                  : 'border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300'
              }`}
            >
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                <Server className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                Local VLM / OpenAI API
              </span>
              <span className="text-[10px] text-zinc-500 dark:text-zinc-400">
                Ollama, LM Studio hoặc endpoint riêng
              </span>
            </button>
          </div>
        </div>

        {/* Security / Routing Badge */}
        <div
          className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs ${
            isLocal
              ? 'border-emerald-200 bg-emerald-50/80 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-950/30 dark:text-emerald-300'
              : 'border-indigo-200 bg-indigo-50/70 text-indigo-800 dark:border-indigo-500/30 dark:bg-indigo-950/30 dark:text-indigo-300'
          }`}
        >
          {isLocal ? (
            <>
              <ShieldCheck className="h-4 w-4 shrink-0" />
              <span>
                <strong>Bảo mật nội bộ (Local):</strong> Ảnh tài liệu chỉ gửi trong mạng nội bộ / localhost, không rời khỏi máy của bạn.
              </span>
            </>
          ) : (
            <>
              <KeyRound className="h-4 w-4 shrink-0" />
              <span>
                <strong>BYOK Cloud:</strong> Trình duyệt gọi thẳng tới nhà cung cấp bằng API Key của riêng bạn (lưu cục bộ trên thiết bị này).
              </span>
            </>
          )}
        </div>

        {draft.provider === 'gemini' ? (
          <div className="space-y-3">
            <label className="block space-y-1">
              <span className="text-xs font-medium text-zinc-700 dark:text-zinc-300">
                Gemini API Key (Google AI Studio)
              </span>
              <div className="relative">
                <input
                  type={showKey ? 'text' : 'password'}
                  value={draft.geminiApiKey}
                  onChange={(e) => {
                    setDraft((p) => ({ ...p, geminiApiKey: e.target.value }));
                    setTestResult(null);
                  }}
                  placeholder="AIzaSy..."
                  autoComplete="off"
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 pl-3 pr-11 py-2.5 text-base md:text-xs text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((v) => !v)}
                  className="absolute right-1 top-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-lg text-zinc-500 hover:bg-zinc-200/70 dark:hover:bg-zinc-800"
                  aria-label={showKey ? 'Ẩn API Key' : 'Hiện API Key'}
                >
                  {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </label>

            <div className="space-y-1.5">
              <label className="block space-y-1">
                <span className="text-xs font-medium text-zinc-700 dark:text-zinc-300">
                  Tên Model Gemini
                </span>
                <input
                  type="text"
                  value={draft.geminiModel}
                  onChange={(e) => {
                    setDraft((p) => ({ ...p, geminiModel: e.target.value }));
                    setTestResult(null);
                  }}
                  placeholder="gemini-2.5-flash"
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2.5 text-base md:text-xs font-mono text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                />
              </label>
              <div className="flex flex-wrap gap-1.5">
                {GEMINI_PRESETS.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setDraft((p) => ({ ...p, geminiModel: m }))}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-mono transition ${
                      draft.geminiModel === m
                        ? 'border-indigo-600 bg-indigo-600 text-white'
                        : 'border-zinc-200 bg-zinc-50 text-zinc-600 hover:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex flex-wrap gap-1.5">
                {LOCAL_VLM_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      const next = {
                        ...draft,
                        openaiBaseUrl: preset.baseUrl,
                        openaiModel: preset.model,
                      };
                      setDraft(next);
                      setTestResult(null);
                      void runModelDiscovery(next);
                    }}
                    className="rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] font-medium text-zinc-700 hover:border-indigo-500 hover:text-indigo-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 transition"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                disabled={scanningModels}
                onClick={() => void runModelDiscovery(draft)}
                className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50 dark:border-indigo-500/30 dark:bg-indigo-950/40 dark:text-indigo-300"
              >
                <RefreshCw className={`h-3 w-3 ${scanningModels ? 'animate-spin' : ''}`} />
                Quét model đang cài
              </button>
            </div>

            <label className="block space-y-1">
              <span className="text-xs font-medium text-zinc-700 dark:text-zinc-300">
                Base URL (OpenAI-Compatible)
              </span>
              <input
                type="url"
                value={draft.openaiBaseUrl}
                onChange={(e) => {
                  setDraft((p) => ({ ...p, openaiBaseUrl: e.target.value }));
                  setTestResult(null);
                }}
                placeholder="http://localhost:11434/v1"
                className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2.5 text-base md:text-xs font-mono text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
              />
            </label>

            {/* Auto-Discovered Installed Models Dropdown */}
            {discoveredModels.length > 0 && (
              <div className="space-y-1">
                <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300">
                  Chọn nhanh Model đang có trên máy ({discoveredModels.length})
                </label>
                <select
                  aria-label="Chọn model đang cài đặt"
                  value={
                    discoveredModels.some((m) => m.id === draft.openaiModel)
                      ? draft.openaiModel
                      : ''
                  }
                  onChange={(e) => {
                    if (e.target.value) {
                      setDraft((p) => ({ ...p, openaiModel: e.target.value }));
                      setTestResult(null);
                    }
                  }}
                  className="w-full rounded-xl border border-indigo-300 bg-indigo-50/40 px-3 py-2.5 text-base md:text-xs font-medium text-zinc-900 focus:border-indigo-600 focus:outline-none dark:border-indigo-500/40 dark:bg-indigo-950/30 dark:text-zinc-100"
                >
                  {!discoveredModels.some((m) => m.id === draft.openaiModel) && (
                    <option value="">-- Chọn model đã cài đặt --</option>
                  )}
                  {discoveredModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.isVision ? `★ ${m.id} (Hỗ trợ Vision)` : m.id}
                    </option>
                  ))}
                </select>
                {discoverNotice && (
                  <p className="text-[11px] text-zinc-500 dark:text-zinc-400">{discoverNotice}</p>
                )}
              </div>
            )}

            <label className="block space-y-1">
              <span className="text-xs font-medium text-zinc-700 dark:text-zinc-300">
                Tên Model Vision
              </span>
              <input
                type="text"
                value={draft.openaiModel}
                onChange={(e) => {
                  setDraft((p) => ({ ...p, openaiModel: e.target.value }));
                  setTestResult(null);
                }}
                placeholder="qwen2.5vl:7b"
                className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2.5 text-base md:text-xs font-mono text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
              />
            </label>

            {/* Friendly Local Vision Install Helper when local endpoint has no Vision model or missing model */}
            {isLocal && (!hasVisionModel || testResult?.missingModel) && (
              <div className="rounded-xl border border-amber-200 bg-amber-50/80 p-3 space-y-2.5 text-xs dark:border-amber-500/30 dark:bg-amber-950/30">
                <div className="flex items-center gap-1.5 font-semibold text-amber-900 dark:text-amber-200">
                  <Terminal className="h-4 w-4 shrink-0" />
                  Cài nhanh model đọc ảnh cho Ollama hoặc dùng Gemini Cloud
                </div>
                <div className="space-y-1.5">
                  {RECOMMENDED_OLLAMA_VISION_COMMANDS.map((cmd) => (
                    <div
                      key={cmd}
                      className="flex items-center justify-between gap-2 rounded-lg border border-amber-200/80 bg-white px-2.5 py-1.5 dark:border-amber-500/20 dark:bg-zinc-900"
                    >
                      <code className="text-[11px] font-mono text-zinc-800 dark:text-zinc-200 truncate">
                        {cmd}
                      </code>
                      <button
                        type="button"
                        onClick={() => void handleCopyCommand(cmd)}
                        className="shrink-0 inline-flex items-center gap-1 rounded-md bg-zinc-100 px-2 py-1 text-[10px] font-semibold text-zinc-700 hover:bg-zinc-200 dark:bg-zinc-800 dark:text-zinc-200"
                      >
                        {copiedCmd === cmd ? (
                          <>
                            <Check className="h-3 w-3 text-emerald-600" /> Đã chép
                          </>
                        ) : (
                          <>
                            <Copy className="h-3 w-3" /> Chép lệnh
                          </>
                        )}
                      </button>
                    </div>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setDraft((prev) => ({ ...prev, provider: 'gemini' }));
                    setTestResult(null);
                  }}
                  className="w-full min-h-[38px] inline-flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 transition"
                >
                  <Cloud className="h-3.5 w-3.5" />
                  Chuyển nhanh sang Gemini Vision API (BYOK)
                </button>
              </div>
            )}

            <label className="block space-y-1">
              <span className="text-xs font-medium text-zinc-700 dark:text-zinc-300">
                API Key (tùy chọn — để trống nếu chạy Ollama / LM Studio nội bộ)
              </span>
              <div className="relative">
                <input
                  type={showKey ? 'text' : 'password'}
                  value={draft.openaiApiKey}
                  onChange={(e) => {
                    setDraft((p) => ({ ...p, openaiApiKey: e.target.value }));
                    setTestResult(null);
                  }}
                  placeholder="sk-... (không bắt buộc cho Local)"
                  autoComplete="off"
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 pl-3 pr-11 py-2.5 text-base md:text-xs text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((v) => !v)}
                  className="absolute right-1 top-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-lg text-zinc-500 hover:bg-zinc-200/70 dark:hover:bg-zinc-800"
                  aria-label={showKey ? 'Ẩn API Key' : 'Hiện API Key'}
                >
                  {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </label>
          </div>
        )}

        {/* Live Connection Test Result */}
        {testResult && (
          <div
            className={`flex items-start gap-2 rounded-xl border p-3 text-xs ${
              testResult.ok
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-950/35 dark:text-emerald-300'
                : 'border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-500/30 dark:bg-rose-950/35 dark:text-rose-300'
            }`}
          >
            {testResult.ok ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
            ) : (
              <XCircle className="h-4 w-4 shrink-0 mt-0.5" />
            )}
            <span className="leading-relaxed">{testResult.message}</span>
          </div>
        )}
      </div>
    </MobileBottomSheet>
  );
};
