import React, { useEffect, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Eye,
  EyeOff,
  Loader2,
  ScanText,
  Sparkles,
} from 'lucide-react';
import type { OcrLanguage, OcrWord, ScannerPage } from '../types/scanner';
import { BlobImage } from './BlobImage';

interface OcrSplitViewProps {
  page: ScannerPage;
  pageNumber: number;
  totalPages: number;
  language: OcrLanguage;
  onChangeLanguage: (lang: OcrLanguage) => void;
  onRunPageOcr: (page: ScannerPage, language: OcrLanguage) => Promise<void>;
  onRunBatchOcr: (language: OcrLanguage) => Promise<void>;
  onUpdateEditedText: (pageId: string, text: string) => Promise<void>;
  onNavigatePage: (delta: number) => void;
  ocrRunning: boolean;
  ocrStatusText: string;
  ocrProgress: number;
}

export const OcrSplitView: React.FC<OcrSplitViewProps> = ({
  page,
  pageNumber,
  totalPages,
  language,
  onChangeLanguage,
  onRunPageOcr,
  onRunBatchOcr,
  onUpdateEditedText,
  onNavigatePage,
  ocrRunning,
  ocrStatusText,
  ocrProgress,
}) => {
  const [textDraft, setTextDraft] = useState(
    page.editedText ?? page.ocrResult?.fullText ?? ''
  );
  const [showBoxes, setShowBoxes] = useState(true);
  const [hoveredWord, setHoveredWord] = useState<OcrWord | null>(null);
  const [copied, setCopied] = useState(false);
  const [mobilePane, setMobilePane] = useState<'split-text' | 'split-image'>('split-text');

  useEffect(() => {
    setTextDraft(page.editedText ?? page.ocrResult?.fullText ?? '');
    setHoveredWord(null);
  }, [page.id, page.ocrResult?.recognizedAt]);

  const handleCopy = async () => {
    if (!textDraft.trim()) return;
    try {
      await navigator.clipboard.writeText(textDraft);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback ignored
    }
  };

  const ocr = page.ocrResult;
  const wordCount = textDraft.trim() ? textDraft.trim().split(/\s+/).length : 0;
  const boxSrcW = Math.max(1, ocr?.imageWidth || page.width || 1);
  const boxSrcH = Math.max(1, ocr?.imageHeight || page.height || 1);

  return (
    <div className="flex h-full flex-col overflow-hidden bg-slate-950">
      {/* OCR Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/70 px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={language}
            onChange={(e) => onChangeLanguage(e.target.value as OcrLanguage)}
            disabled={ocrRunning}
            className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 focus:border-indigo-500 focus:outline-none"
            aria-label="Chọn ngôn ngữ OCR"
          >
            <option value="vie+eng">Tiếng Việt + English (vie+eng)</option>
            <option value="vie">Chỉ Tiếng Việt (vie)</option>
            <option value="eng">Chỉ English (eng)</option>
          </select>

          <button
            type="button"
            disabled={ocrRunning}
            onClick={() => void onRunPageOcr(page, language)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow hover:bg-indigo-500 disabled:opacity-50 transition"
          >
            {ocrRunning ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <ScanText className="h-3.5 w-3.5" />
            )}
            Nhận diện trang này
          </button>

          {totalPages > 1 && (
            <button
              type="button"
              disabled={ocrRunning}
              onClick={() => void onRunBatchOcr(language)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600/20 px-3 py-1.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/30 hover:bg-emerald-600/30 disabled:opacity-50 transition"
            >
              <Sparkles className="h-3.5 w-3.5" />
              OCR tất cả ({totalPages} trang)
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span
            className="hidden xl:inline-flex items-center gap-1.5 rounded-full bg-slate-800/80 px-2.5 py-1 text-[11px] text-slate-300 ring-1 ring-slate-700"
            title="Kiến trúc IOcrEngine sẵn sàng nâng cấp sang PaddleOCR ONNX"
          >
            <Cpu className="h-3 w-3 text-cyan-400" />
            IOcrEngine: {ocr?.engineName ?? 'Tesseract.js WASM'}
          </span>

          {totalPages > 1 && (
            <div className="flex items-center gap-1 rounded-lg bg-slate-800 px-2 py-1 text-xs">
              <button
                type="button"
                disabled={pageNumber <= 1}
                onClick={() => onNavigatePage(-1)}
                className="px-1 text-slate-300 hover:text-white disabled:opacity-30"
              >
                ‹
              </button>
              <span className="font-medium text-slate-200">
                Trang {pageNumber}/{totalPages}
              </span>
              <button
                type="button"
                disabled={pageNumber >= totalPages}
                onClick={() => onNavigatePage(1)}
                className="px-1 text-slate-300 hover:text-white disabled:opacity-30"
              >
                ›
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Live Progress Bar */}
      {ocrRunning && (
        <div className="border-b border-indigo-500/20 bg-indigo-950/40 px-4 py-2">
          <div className="flex items-center justify-between text-xs text-indigo-200 mb-1">
            <span>{ocrStatusText || 'Đang nhận diện văn bản trong ocr.worker.ts...'}</span>
            <span className="font-mono">{Math.round(ocrProgress * 100)}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-200"
              style={{ width: `${Math.max(5, Math.round(ocrProgress * 100))}%` }}
            />
          </div>
        </div>
      )}

      {/* Mobile Pane Switcher (< lg) */}
      <div className="flex lg:hidden border-b border-slate-800 bg-slate-900/50 p-1.5 gap-1.5">
        <button
          type="button"
          onClick={() => setMobilePane('split-text')}
          className={`flex-1 rounded-lg py-1.5 text-xs font-semibold ${
            mobilePane === 'split-text'
              ? 'bg-indigo-600 text-white'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          Văn bản OCR ({wordCount} từ)
        </button>
        <button
          type="button"
          onClick={() => setMobilePane('split-image')}
          className={`flex-1 rounded-lg py-1.5 text-xs font-semibold ${
            mobilePane === 'split-image'
              ? 'bg-indigo-600 text-white'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          Ảnh quét & Khung từ
        </button>
      </div>

      {/* Desktop Split-Screen (Left: Scanned Image + Word Boxes | Right: Editable OCR Text) */}
      <div className="flex flex-1 flex-col lg:flex-row overflow-hidden">
        {/* Left Pane: Scanned Image + Bounding Boxes */}
        <div
          className={`relative flex-1 lg:w-1/2 flex-col overflow-hidden border-b lg:border-b-0 lg:border-r border-slate-800 bg-slate-950 ${
            mobilePane === 'split-image' ? 'flex' : 'hidden lg:flex'
          }`}
        >
          <div className="flex items-center justify-between border-b border-slate-800/70 px-4 py-2 text-xs text-slate-400">
            <span className="font-medium text-slate-300">
              Bản quét ({page.width}×{page.height})
            </span>
            <div className="flex items-center gap-2">
              {hoveredWord && (
                <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-cyan-300">
                  “{hoveredWord.text}” ({Math.round(hoveredWord.confidence)}%)
                </span>
              )}
              {ocr && ocr.words.length > 0 && (
                <button
                  type="button"
                  onClick={() => setShowBoxes((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
                >
                  {showBoxes ? (
                    <>
                      <EyeOff className="h-3 w-3" /> Ẩn khung từ
                    </>
                  ) : (
                    <>
                      <Eye className="h-3 w-3" /> Hiện khung từ ({ocr.words.length})
                    </>
                  )}
                </button>
              )}
            </div>
          </div>

          <div className="flex flex-1 items-center justify-center overflow-auto p-4">
            <div className="relative inline-block max-h-full max-w-full">
              <BlobImage
                blob={page.processedBlob}
                alt={`Bản quét trang ${pageNumber}`}
                className="max-h-[calc(100vh-240px)] max-w-full rounded-lg object-contain shadow-2xl ring-1 ring-slate-800"
              />

              {/* Interactive OCR Word Bounding Box Overlay */}
              {showBoxes && ocr && ocr.words.length > 0 && (
                <svg
                  viewBox={`0 0 ${boxSrcW} ${boxSrcH}`}
                  preserveAspectRatio="none"
                  className="absolute inset-0 h-full w-full"
                >
                  {ocr.words.map((word, idx) => {
                    const conf = word.confidence;
                    const stroke =
                      conf >= 80 ? '#10b981' : conf >= 55 ? '#f59e0b' : '#f43f5e';
                    const fill =
                      hoveredWord === word
                        ? 'rgba(56, 189, 248, 0.35)'
                        : conf >= 80
                          ? 'rgba(16, 185, 129, 0.1)'
                          : 'rgba(245, 158, 11, 0.14)';

                    return (
                      <rect
                        key={idx}
                        x={word.bbox.x0}
                        y={word.bbox.y0}
                        width={Math.max(1, word.bbox.x1 - word.bbox.x0)}
                        height={Math.max(1, word.bbox.y1 - word.bbox.y0)}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={Math.max(1, boxSrcW * 0.0014)}
                        className="cursor-pointer transition-colors"
                        onMouseEnter={() => setHoveredWord(word)}
                        onMouseLeave={() => setHoveredWord(null)}
                      />
                    );
                  })}
                </svg>
              )}
            </div>
          </div>
        </div>

        {/* Right Pane: Editable OCR Text */}
        <div
          className={`flex-1 lg:w-1/2 flex-col overflow-hidden bg-slate-900/40 ${
            mobilePane === 'split-text' ? 'flex' : 'hidden lg:flex'
          }`}
        >
          <div className="flex items-center justify-between border-b border-slate-800/70 px-4 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2 text-slate-400">
              <span className="font-semibold text-slate-200">Văn bản trích xuất</span>
              <span>• {wordCount} từ</span>
              {ocr && (
                <>
                  <span>• Tin cậy {Math.round(ocr.confidence)}%</span>
                  <span>• {(ocr.durationMs / 1000).toFixed(2)}s</span>
                </>
              )}
            </div>

            <button
              type="button"
              disabled={!textDraft.trim()}
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-400" />
                  Đã chép
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  Sao chép
                </>
              )}
            </button>
          </div>

          <div className="flex-1 p-4 flex flex-col">
            <textarea
              value={textDraft}
              onChange={(e) => {
                const next = e.target.value;
                setTextDraft(next);
                void onUpdateEditedText(page.id, next);
              }}
              placeholder={
                ocrRunning
                  ? 'Đang nhận diện văn bản...'
                  : 'Nhấn "Nhận diện trang này" để chạy Tesseract.js OCR (Tiếng Việt + English) 100% offline. Bạn có thể sửa trực tiếp văn bản tại đây trước khi xuất Word (.docx) hoặc Searchable PDF.'
              }
              className="flex-1 w-full resize-none rounded-2xl border border-slate-800 bg-slate-950/90 p-4 text-sm leading-relaxed text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none font-sans"
              spellCheck={false}
            />
          </div>
        </div>
      </div>
    </div>
  );
};

