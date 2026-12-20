import React, { useEffect, useState } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Cpu,
  Eye,
  EyeOff,
  Loader2,
  ScanText,
  Sparkles,
  ZoomIn,
  ZoomOut,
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
  const [zoom, setZoom] = useState(1);
  const [hoveredWord, setHoveredWord] = useState<OcrWord | null>(null);
  const [copied, setCopied] = useState(false);
  const [mobilePane, setMobilePane] = useState<'split-text' | 'split-image'>('split-text');

  useEffect(() => {
    setTextDraft(page.editedText ?? page.ocrResult?.fullText ?? '');
    setHoveredWord(null);
    setZoom(1);
  }, [page.id, page.ocrResult?.recognizedAt]);

  const handleCopy = async () => {
    if (!textDraft.trim()) return;
    try {
      await navigator.clipboard.writeText(textDraft);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard permission ignored
    }
  };

  const ocr = page.ocrResult;
  const wordCount = textDraft.trim() ? textDraft.trim().split(/\s+/).length : 0;
  const boxSrcW = Math.max(1, ocr?.imageWidth || page.width || 1);
  const boxSrcH = Math.max(1, ocr?.imageHeight || page.height || 1);

  return (
    <div className="flex h-full flex-col overflow-hidden bg-white dark:bg-zinc-950">
      {/* Clean Studio OCR Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-white px-4 py-2 dark:border-zinc-800 dark:bg-zinc-950">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={language}
            onChange={(e) => onChangeLanguage(e.target.value as OcrLanguage)}
            disabled={ocrRunning}
            className="rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1.5 text-xs font-medium text-zinc-800 focus:border-indigo-600 focus:outline-none dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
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
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50 transition"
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
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition tabular-nums"
            >
              <Sparkles className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
              OCR tất cả ({totalPages})
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span
            className="hidden xl:inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-400"
            title="Kiến trúc IOcrEngine sẵn sàng nâng cấp sang PaddleOCR ONNX"
          >
            <Cpu className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
            {ocr?.engineName ?? 'Tesseract.js WASM'}
          </span>

          {totalPages > 1 && (
            <div className="flex items-center gap-0.5 rounded-lg border border-zinc-200 bg-zinc-50 px-1 py-0.5 text-xs dark:border-zinc-800 dark:bg-zinc-900 tabular-nums">
              <button
                type="button"
                disabled={pageNumber <= 1}
                onClick={() => onNavigatePage(-1)}
                className="rounded p-0.5 text-zinc-600 hover:bg-zinc-200/70 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
                aria-label="Trang trước"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="px-1.5 font-medium text-zinc-800 dark:text-zinc-200">
                {pageNumber}/{totalPages}
              </span>
              <button
                type="button"
                disabled={pageNumber >= totalPages}
                onClick={() => onNavigatePage(1)}
                className="rounded p-0.5 text-zinc-600 hover:bg-zinc-200/70 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
                aria-label="Trang sau"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Real Progress Bar */}
      {ocrRunning && (
        <div className="border-b border-zinc-200 bg-indigo-50/70 px-4 py-2 dark:border-zinc-800 dark:bg-indigo-950/30">
          <div className="flex items-center justify-between text-xs text-indigo-900 dark:text-indigo-200 mb-1.5 tabular-nums">
            <span className="font-medium">
              {ocrStatusText || 'Đang nhận diện văn bản trong ocr.worker.ts...'}
            </span>
            <span className="font-semibold">{Math.round(ocrProgress * 100)}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-indigo-200/70 dark:bg-zinc-800">
            <div
              className="h-full rounded-full bg-indigo-600 transition-all duration-200"
              style={{ width: `${Math.max(5, Math.round(ocrProgress * 100))}%` }}
            />
          </div>
        </div>
      )}

      {/* Mobile Pane Switcher */}
      <div className="flex lg:hidden border-b border-zinc-200 bg-zinc-50 p-1.5 gap-1.5 dark:border-zinc-800 dark:bg-zinc-900">
        <button
          type="button"
          onClick={() => setMobilePane('split-text')}
          className={`flex-1 rounded-lg py-1.5 text-xs font-semibold tabular-nums transition ${
            mobilePane === 'split-text'
              ? 'bg-indigo-600 text-white'
              : 'text-zinc-600 dark:text-zinc-400'
          }`}
        >
          Văn bản OCR ({wordCount} từ)
        </button>
        <button
          type="button"
          onClick={() => setMobilePane('split-image')}
          className={`flex-1 rounded-lg py-1.5 text-xs font-semibold transition ${
            mobilePane === 'split-image'
              ? 'bg-indigo-600 text-white'
              : 'text-zinc-600 dark:text-zinc-400'
          }`}
        >
          Ảnh quét & Khung từ
        </button>
      </div>

      {/* Desktop Split-Screen: Left Dot-Grid Image Canvas | Right Editorial Text */}
      <div className="flex flex-1 flex-col lg:flex-row overflow-hidden">
        {/* Left Pane: Scanned Document + Floating Glass Controls */}
        <div
          className={`canvas-dot-grid relative flex-1 lg:w-1/2 flex-col overflow-hidden border-b lg:border-b-0 lg:border-r border-zinc-200 dark:border-zinc-800 ${
            mobilePane === 'split-image' ? 'flex' : 'hidden lg:flex'
          }`}
        >
          {hoveredWord && (
            <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-20">
              <div className="studio-glass px-3 py-1 text-xs font-medium text-zinc-900 dark:text-zinc-100 tabular-nums">
                “{hoveredWord.text}” · {Math.round(hoveredWord.confidence)}%
              </div>
            </div>
          )}

          <div className="flex flex-1 items-center justify-center overflow-auto p-6 pb-20">
            <div
              style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
              className="relative inline-block max-h-full max-w-full transition-transform duration-150"
            >
              <BlobImage
                blob={page.processedBlob}
                alt={`Bản quét trang ${pageNumber}`}
                className="max-h-[calc(100vh-220px)] max-w-full rounded-[3px] bg-white object-contain shadow-md ring-1 ring-black/10 dark:ring-white/10"
              />

              {/* Word Bounding Box Overlay */}
              {showBoxes && ocr && ocr.words.length > 0 && (
                <svg
                  viewBox={`0 0 ${boxSrcW} ${boxSrcH}`}
                  preserveAspectRatio="none"
                  className="absolute inset-0 h-full w-full"
                >
                  {ocr.words.map((word, idx) => {
                    const conf = word.confidence;
                    const stroke =
                      conf >= 80 ? '#4f46e5' : conf >= 55 ? '#d97706' : '#e11d48';
                    const fill =
                      hoveredWord === word
                        ? 'rgba(79, 70, 229, 0.28)'
                        : conf >= 80
                          ? 'rgba(79, 70, 229, 0.08)'
                          : 'rgba(217, 119, 6, 0.12)';

                    return (
                      <rect
                        key={idx}
                        x={word.bbox.x0}
                        y={word.bbox.y0}
                        width={Math.max(1, word.bbox.x1 - word.bbox.x0)}
                        height={Math.max(1, word.bbox.y1 - word.bbox.y0)}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={Math.max(1, boxSrcW * 0.0012)}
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

          {/* Floating Glass Pill over Document Pane */}
          <div className="pointer-events-none absolute bottom-4 inset-x-4 z-20 flex justify-center">
            <div className="studio-glass pointer-events-auto flex items-center gap-1 p-1 text-xs">
              <button
                type="button"
                onClick={() =>
                  setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))
                }
                className="rounded-xl p-1.5 text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10"
                title="Thu nhỏ"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setZoom(1)}
                className="min-w-[2.7rem] rounded-xl px-1.5 py-1 font-medium text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10 tabular-nums"
              >
                {Math.round(zoom * 100)}%
              </button>
              <button
                type="button"
                onClick={() =>
                  setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))
                }
                className="rounded-xl p-1.5 text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10"
                title="Phóng to"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>

              {ocr && ocr.words.length > 0 && (
                <>
                  <div className="mx-0.5 h-4 w-px bg-zinc-200 dark:bg-white/15" />
                  <button
                    type="button"
                    onClick={() => setShowBoxes((v) => !v)}
                    className={`inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 font-medium transition tabular-nums ${
                      showBoxes
                        ? 'bg-indigo-600 text-white'
                        : 'text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10'
                    }`}
                  >
                    {showBoxes ? (
                      <>
                        <EyeOff className="h-3.5 w-3.5" /> Ẩn khung ({ocr.words.length})
                      </>
                    ) : (
                      <>
                        <Eye className="h-3.5 w-3.5" /> Khung từ ({ocr.words.length})
                      </>
                    )}
                  </button>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Right Pane: Crisp Editorial Text Area */}
        <div
          className={`flex-1 lg:w-1/2 flex-col overflow-hidden bg-white dark:bg-zinc-950 ${
            mobilePane === 'split-text' ? 'flex' : 'hidden lg:flex'
          }`}
        >
          <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-2 text-xs dark:border-zinc-800">
            <div className="flex flex-wrap items-center gap-2 text-zinc-500 dark:text-zinc-400 tabular-nums">
              <span className="font-semibold text-zinc-900 dark:text-zinc-100">
                Văn bản trích xuất
              </span>
              <span>· {wordCount} từ</span>
              {ocr && (
                <>
                  <span>· Tin cậy {Math.round(ocr.confidence)}%</span>
                  <span>· {(ocr.durationMs / 1000).toFixed(2)}s</span>
                </>
              )}
            </div>

            <button
              type="button"
              disabled={!textDraft.trim()}
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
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

          <div className="flex-1 p-4 lg:p-6 flex flex-col">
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
                  : 'Nhấn "Nhận diện trang này" để chạy Tesseract.js OCR (Tiếng Việt + English) 100% offline. Bạn có thể biên tập trực tiếp văn bản tại đây trước khi xuất Word (.docx) hoặc Searchable PDF.'
              }
              className="flex-1 w-full resize-none rounded-xl border border-zinc-200 bg-zinc-50/70 p-4 text-sm leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-900/50 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:bg-zinc-900 transition"
              spellCheck={false}
            />
          </div>
        </div>
      </div>
    </div>
  );
};
