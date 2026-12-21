import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Compass,
  Copy,
  Cpu,
  DownloadCloud,
  Eye,
  EyeOff,
  FileSignature,
  GripVertical,
  HardDrive,
  Loader2,
  Replace,
  RotateCw,
  ScanText,
  Search,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { OcrLanguage, OcrWord, ScannerPage } from '../types/scanner';
import type { OcrStage } from '../types/workers';
import { useVisualViewportOffset } from '../hooks/useVisualViewportOffset';
import { suggestDocumentTitleFromOcr } from '../utils/autoName';
import { BlobImage } from './BlobImage';

export interface OcrJobProgress {
  stage: OcrStage;
  status: string;
  progress: number;
  currentPage: number;
  totalPages: number;
  fromCache?: boolean;
  loadedBytes?: number;
  totalBytes?: number;
}

interface OcrSplitViewProps {
  documentTitle: string;
  page: ScannerPage;
  pageNumber: number;
  totalPages: number;
  language: OcrLanguage;
  autoOrient: boolean;
  onChangeLanguage: (lang: OcrLanguage) => void;
  onChangeAutoOrient: (enabled: boolean) => void;
  onRunPageOcr: (page: ScannerPage, language: OcrLanguage) => Promise<void>;
  onRunBatchOcr: (language: OcrLanguage) => Promise<void>;
  onUpdateEditedText: (pageId: string, text: string) => Promise<void>;
  onApplyDocumentTitle: (nextTitle: string) => Promise<void>;
  onNavigatePage: (delta: number) => void;
  ocrRunning: boolean;
  ocrJob: OcrJobProgress | null;
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export const OcrSplitView: React.FC<OcrSplitViewProps> = ({
  documentTitle,
  page,
  pageNumber,
  totalPages,
  language,
  autoOrient,
  onChangeLanguage,
  onChangeAutoOrient,
  onRunPageOcr,
  onRunBatchOcr,
  onUpdateEditedText,
  onApplyDocumentTitle,
  onNavigatePage,
  ocrRunning,
  ocrJob,
}) => {
  const [textDraft, setTextDraft] = useState(
    page.editedText ?? page.ocrResult?.fullText ?? ''
  );
  const [showBoxes, setShowBoxes] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [hoveredWord, setHoveredWord] = useState<OcrWord | null>(null);
  const [selectedWord, setSelectedWord] = useState<OcrWord | null>(null);
  const [selectedEditorQuery, setSelectedEditorQuery] = useState('');
  const [copied, setCopied] = useState(false);
  const [mobilePane, setMobilePane] = useState<'image' | 'text'>('text');
  const { keyboardHeight, isKeyboardOpen } = useVisualViewportOffset();

  // Desktop Resizable Split-Pane state (percentage width of left image pane)
  const [splitPercent, setSplitPercent] = useState(50);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const splitContainerRef = useRef<HTMLDivElement | null>(null);

  // Find & Replace toolbar state
  const [showFindReplace, setShowFindReplace] = useState(false);
  const [findQuery, setFindQuery] = useState('');
  const [replaceQuery, setReplaceQuery] = useState('');
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [activeMatchIdx, setActiveMatchIdx] = useState(0);
  const [replaceNotice, setReplaceNotice] = useState<string | null>(null);

  // Smart Auto-Naming banner state
  const [dismissedSuggestionKey, setDismissedSuggestionKey] = useState<string | null>(null);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const findInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    setTextDraft(page.editedText ?? page.ocrResult?.fullText ?? '');
    setHoveredWord(null);
    setSelectedWord(null);
    setSelectedEditorQuery('');
    setZoom(1);
  }, [page.id, page.ocrResult?.recognizedAt]);

  // Ctrl/Cmd + F opens Find & Replace inside OCR workspace
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') {
        e.preventDefault();
        setShowFindReplace(true);
        setMobilePane('text');
        window.setTimeout(() => findInputRef.current?.focus(), 20);
      } else if (e.key === 'Escape' && showFindReplace) {
        setShowFindReplace(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showFindReplace]);

  // Compute all match ranges in textDraft for Find & Replace
  const matches = useMemo(() => {
    if (!findQuery) return [] as Array<{ start: number; end: number }>;
    const rx = new RegExp(escapeRegExp(findQuery), caseSensitive ? 'g' : 'gi');
    const out: Array<{ start: number; end: number }> = [];
    let m: RegExpExecArray | null;
    while ((m = rx.exec(textDraft)) !== null) {
      if (m[0].length === 0) break;
      out.push({ start: m.index, end: m.index + m[0].length });
      if (out.length > 5000) break;
    }
    return out;
  }, [textDraft, findQuery, caseSensitive]);

  useEffect(() => {
    setActiveMatchIdx(0);
  }, [findQuery, caseSensitive, page.id]);

  // Smart Auto-Naming suggestion derived from OCR text
  const autoNameSuggestion = useMemo(() => {
    const sourceText = textDraft.trim() || page.ocrResult?.fullText || '';
    if (!sourceText) return null;
    return suggestDocumentTitleFromOcr(sourceText);
  }, [textDraft, page.ocrResult?.fullText]);

  const showAutoNameBanner =
    Boolean(autoNameSuggestion) &&
    autoNameSuggestion!.fileName !== documentTitle &&
    dismissedSuggestionKey !== `${page.id}:${autoNameSuggestion!.fileName}`;

  const commitTextChange = (nextText: string) => {
    setTextDraft(nextText);
    void onUpdateEditedText(page.id, nextText);
  };

  const focusRangeInTextarea = (start: number, end: number) => {
    const el = textareaRef.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(start, end);
  };

  const handleStepMatch = (delta: number) => {
    if (matches.length === 0) return;
    const nextIdx = (activeMatchIdx + delta + matches.length) % matches.length;
    setActiveMatchIdx(nextIdx);
    const m = matches[nextIdx];
    focusRangeInTextarea(m.start, m.end);
  };

  const handleReplaceCurrent = () => {
    if (!findQuery || matches.length === 0) return;
    const idx = Math.min(activeMatchIdx, matches.length - 1);
    const m = matches[idx];
    const nextText =
      textDraft.slice(0, m.start) + replaceQuery + textDraft.slice(m.end);
    commitTextChange(nextText);
    setReplaceNotice('Đã thay thế 1 vị trí');
    window.setTimeout(() => setReplaceNotice(null), 1800);
    window.setTimeout(() => {
      focusRangeInTextarea(m.start, m.start + replaceQuery.length);
    }, 10);
  };

  const handleReplaceAll = () => {
    if (!findQuery || matches.length === 0) return;
    const count = matches.length;
    const rx = new RegExp(escapeRegExp(findQuery), caseSensitive ? 'g' : 'gi');
    const nextText = textDraft.replace(rx, () => replaceQuery);
    commitTextChange(nextText);
    setReplaceNotice(`Đã thay thế tất cả ${count} vị trí`);
    window.setTimeout(() => setReplaceNotice(null), 2200);
  };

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

  // Click on a word box in the left scanned image -> highlight & locate in editor
  const handleSelectWordOnImage = (word: OcrWord) => {
    setSelectedWord((prev) => (prev === word ? null : word));
    const needle = word.text.trim();
    if (!needle) return;
    const idx = textDraft.toLowerCase().indexOf(needle.toLowerCase());
    if (idx >= 0) {
      focusRangeInTextarea(idx, idx + needle.length);
    }
  };

  // Capture text selection inside the editor to highlight matching boxes on the scanned image
  const handleTextareaSelect = () => {
    const el = textareaRef.current;
    if (!el) return;
    const sel = textDraft.slice(el.selectionStart, el.selectionEnd).trim();
    setSelectedEditorQuery(sel.length >= 2 && sel.length <= 60 ? sel : '');
  };

  // Pointer drag for Desktop Split-Pane handle
  const handleSplitterPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDraggingSplit(true);
  };

  const handleSplitterPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingSplit || !splitContainerRef.current) return;
    const rect = splitContainerRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((e.clientX - rect.left) / rect.width) * 100;
    setSplitPercent(Math.max(28, Math.min(72, Number(pct.toFixed(1)))));
  };

  const handleSplitterPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDraggingSplit(false);
  };

  const ocr = page.ocrResult;
  const wordCount = textDraft.trim() ? textDraft.trim().split(/\s+/).length : 0;
  const boxSrcW = Math.max(1, ocr?.imageWidth || page.width || 1);
  const boxSrcH = Math.max(1, ocr?.imageHeight || page.height || 1);

  // Determine which words on the image match current Find query or text editor selection
  const activeHighlightNeedle = (
    showFindReplace && findQuery.trim() ? findQuery.trim() : selectedEditorQuery
  ).toLowerCase();
  const activeHighlightTokens = useMemo(() => {
    if (!activeHighlightNeedle) return [] as string[];
    return activeHighlightNeedle.split(/\s+/).filter((t) => t.length >= 2);
  }, [activeHighlightNeedle]);

  const isWordHighlighted = (word: OcrWord): boolean => {
    if (selectedWord === word) return true;
    if (activeHighlightTokens.length === 0) return false;
    const norm = word.text.toLowerCase();
    return activeHighlightTokens.some((tok) => norm.includes(tok) || tok.includes(norm));
  };

  const activeStageIndex = !ocrJob
    ? 0
    : ocrJob.stage === 'downloading-model' || ocrJob.stage === 'loading-cache'
      ? 0
      : ocrJob.stage === 'initializing' || ocrJob.stage === 'auto-orienting'
        ? 1
        : 2;

  return (
    <div className="relative flex h-full flex-col overflow-hidden bg-white dark:bg-zinc-950">
      {/* Studio OCR Top Toolbar */}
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
            className="min-h-[44px] md:min-h-0 inline-flex items-center gap-1.5 rounded-xl md:rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50 transition"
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
              OCR cả hồ sơ ({totalPages})
            </button>
          )}

          <label
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1.5 text-[11px] font-medium text-zinc-700 cursor-pointer dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
            title="Tự phát hiện và xoay trang chụp ngang/ngược (90°/180°/270°) trước khi OCR"
          >
            <input
              type="checkbox"
              checked={autoOrient}
              disabled={ocrRunning}
              onChange={(e) => onChangeAutoOrient(e.target.checked)}
              className="h-3.5 w-3.5 rounded accent-indigo-600"
            />
            <Compass className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
            <span className="hidden sm:inline">Tự xoay chiều chữ</span>
          </label>
        </div>

        <div className="flex items-center gap-2">
          <span
            className="hidden xl:inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-400"
            title="Kiến trúc IOcrEngine sẵn sàng nâng cấp sang PaddleOCR ONNX"
          >
            <Cpu className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
            {ocr?.engineName ?? 'Tesseract.js WASM'}
            {ocr?.loadedFromOfflineCache ? ' · Offline Cache' : ''}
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

      {/* Mobile Segmented Control (Ảnh gốc / Văn bản OCR) */}
      <div className="lg:hidden border-b border-zinc-200 bg-zinc-50 px-3 py-2 dark:border-zinc-800 dark:bg-zinc-900/80">
        <div className="grid grid-cols-2 rounded-xl bg-zinc-200/80 p-0.5 dark:bg-zinc-800">
          <button
            type="button"
            onClick={() => setMobilePane('image')}
            className={`rounded-lg py-1.5 text-xs font-semibold transition ${
              mobilePane === 'image'
                ? 'bg-white text-zinc-900 shadow-xs dark:bg-zinc-950 dark:text-white'
                : 'text-zinc-600 dark:text-zinc-400'
            }`}
          >
            Ảnh gốc
          </button>
          <button
            type="button"
            onClick={() => setMobilePane('text')}
            className={`rounded-lg py-1.5 text-xs font-semibold tabular-nums transition ${
              mobilePane === 'text'
                ? 'bg-white text-zinc-900 shadow-xs dark:bg-zinc-950 dark:text-white'
                : 'text-zinc-600 dark:text-zinc-400'
            }`}
          >
            Văn bản ({wordCount} từ)
          </button>
        </div>
      </div>

      {/* Desktop Resizable Split-Pane Container */}
      <div
        ref={splitContainerRef}
        className={`flex flex-1 flex-col lg:flex-row overflow-hidden ${
          draggingSplit ? 'select-none cursor-col-resize' : ''
        }`}
      >
        {/* LEFT PANE: Scanned Image + Interactive Highlight Overlay + Floating Zoom Pill */}
        <div
          style={{ flexBasis: `${splitPercent}%` }}
          className={`canvas-dot-grid relative flex-col overflow-hidden lg:shrink-0 lg:grow-0 ${
            mobilePane === 'image' ? 'flex flex-1' : 'hidden lg:flex'
          }`}
        >
          {(hoveredWord || selectedWord) && (
            <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-20">
              <div className="studio-glass px-3 py-1 text-xs font-medium text-zinc-900 dark:text-zinc-100 tabular-nums">
                “{(hoveredWord ?? selectedWord)!.text}” · Tin cậy{' '}
                {Math.round((hoveredWord ?? selectedWord)!.confidence)}%
              </div>
            </div>
          )}

          {ocr?.appliedRotationDeg ? (
            <div className="pointer-events-none absolute top-3 left-3 z-20">
              <div className="studio-glass inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium text-indigo-700 dark:text-indigo-300 tabular-nums">
                <RotateCw className="h-3 w-3" />
                Đã tự xoay +{ocr.appliedRotationDeg}°
              </div>
            </div>
          ) : null}

          <div className="flex flex-1 items-center justify-center overflow-auto p-6 pb-20">
            <div
              style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
              className="relative inline-block max-h-full max-w-full transition-transform duration-150"
            >
              <BlobImage
                blob={page.processedBlob}
                alt={`Bản quét trang ${pageNumber}`}
                className="max-h-[calc(100dvh-220px)] max-w-full rounded-[3px] bg-white object-contain shadow-md ring-1 ring-black/10 dark:ring-white/10"
              />

              {/* Word Bounding Box & Live Search/Selection Highlight Overlay */}
              {showBoxes && ocr && ocr.words.length > 0 && (
                <svg
                  viewBox={`0 0 ${boxSrcW} ${boxSrcH}`}
                  preserveAspectRatio="none"
                  className="absolute inset-0 h-full w-full"
                >
                  {ocr.words.map((word, idx) => {
                    const highlighted = isWordHighlighted(word);
                    const hovered = hoveredWord === word;
                    const conf = word.confidence;
                    const stroke = highlighted
                      ? '#f59e0b'
                      : conf >= 80
                        ? '#4f46e5'
                        : conf >= 55
                          ? '#d97706'
                          : '#e11d48';
                    const fill = highlighted
                      ? 'rgba(245, 158, 11, 0.36)'
                      : hovered
                        ? 'rgba(79, 70, 229, 0.28)'
                        : conf >= 80
                          ? 'rgba(79, 70, 229, 0.07)'
                          : 'rgba(217, 119, 6, 0.11)';

                    return (
                      <rect
                        key={idx}
                        x={word.bbox.x0}
                        y={word.bbox.y0}
                        width={Math.max(1, word.bbox.x1 - word.bbox.x0)}
                        height={Math.max(1, word.bbox.y1 - word.bbox.y0)}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={
                          highlighted
                            ? Math.max(2, boxSrcW * 0.0024)
                            : Math.max(1, boxSrcW * 0.0012)
                        }
                        className="cursor-pointer transition-colors"
                        onClick={() => handleSelectWordOnImage(word)}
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

        {/* DESKTOP DRAGGABLE SPLITTER BAR */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Kéo để thay đổi tỷ lệ chia đôi màn hình OCR"
          tabIndex={0}
          onPointerDown={handleSplitterPointerDown}
          onPointerMove={handleSplitterPointerMove}
          onPointerUp={handleSplitterPointerUp}
          onPointerCancel={handleSplitterPointerUp}
          onDoubleClick={() => setSplitPercent(50)}
          title="Kéo để chỉnh độ rộng · Nhấp đúp để đặt lại 50/50"
          className={`hidden lg:flex w-2 shrink-0 cursor-col-resize items-center justify-center border-x border-zinc-200 bg-zinc-100/90 hover:bg-indigo-100 dark:border-zinc-800 dark:bg-zinc-900 dark:hover:bg-indigo-950/60 transition-colors ${
            draggingSplit ? 'bg-indigo-200 dark:bg-indigo-900/80' : ''
          }`}
        >
          <GripVertical className="h-4 w-4 text-zinc-400" />
        </div>

        {/* RIGHT PANE: Smart Auto-Naming + Find & Replace + Editorial Text Editor */}
        <div
          className={`flex-1 min-w-0 flex-col overflow-hidden bg-white dark:bg-zinc-950 ${
            mobilePane === 'text' ? 'flex' : 'hidden lg:flex'
          }`}
        >
          {/* Editor Utility Sub-Header */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 px-4 py-2 text-xs dark:border-zinc-800">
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

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setShowFindReplace((v) => !v);
                  if (!showFindReplace) {
                    window.setTimeout(() => findInputRef.current?.focus(), 20);
                  }
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                  showFindReplace
                    ? 'border-indigo-600 bg-indigo-600 text-white'
                    : 'border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800'
                }`}
                title="Tìm & Thay thế (Ctrl+F)"
              >
                <Search className="h-3 w-3" />
                Tìm & Thay thế
              </button>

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
          </div>

          {/* Smart Auto-Naming Banner (YYYY-MM-DD_...) */}
          {showAutoNameBanner && autoNameSuggestion && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-indigo-200/80 bg-indigo-50/70 px-4 py-2 text-xs dark:border-indigo-500/20 dark:bg-indigo-950/30">
              <div className="flex items-center gap-2 min-w-0">
                <FileSignature className="h-4 w-4 shrink-0 text-indigo-600 dark:text-indigo-400" />
                <div className="min-w-0">
                  <span className="text-zinc-600 dark:text-zinc-400">
                    Gợi ý tên tài liệu:{' '}
                  </span>
                  <code className="rounded bg-white/90 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 dark:bg-zinc-900 dark:text-indigo-300">
                    {autoNameSuggestion.fileName}
                  </code>
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => void onApplyDocumentTitle(autoNameSuggestion.fileName)}
                  className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-700 transition"
                >
                  <Check className="h-3 w-3" />
                  Đặt tên này
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setDismissedSuggestionKey(
                      `${page.id}:${autoNameSuggestion.fileName}`
                    )
                  }
                  className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-200/70 hover:text-zinc-700 dark:hover:bg-zinc-800"
                  aria-label="Ẩn gợi ý tên"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* Find & Replace Toolbar */}
          {showFindReplace && (
            <div className="border-b border-zinc-200 bg-zinc-50/90 px-4 py-2.5 space-y-2 dark:border-zinc-800 dark:bg-zinc-900/80">
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative flex-1 min-w-[160px]">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
                  <input
                    ref={findInputRef}
                    type="text"
                    value={findQuery}
                    onChange={(e) => setFindQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        handleStepMatch(e.shiftKey ? -1 : 1);
                      }
                    }}
                    placeholder="Tìm từ hoặc cụm từ..."
                    className="w-full rounded-lg border border-zinc-200 bg-white pl-8 pr-2.5 py-1.5 text-xs text-zinc-900 focus:border-indigo-600 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                  />
                </div>

                <button
                  type="button"
                  onClick={() => setCaseSensitive((v) => !v)}
                  className={`rounded-lg border px-2 py-1.5 text-[11px] font-mono font-semibold transition ${
                    caseSensitive
                      ? 'border-indigo-600 bg-indigo-600 text-white'
                      : 'border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-300'
                  }`}
                  title="Phân biệt chữ hoa / chữ thường"
                >
                  Aa
                </button>

                <span className="min-w-[4.5rem] text-center text-[11px] text-zinc-500 tabular-nums">
                  {findQuery
                    ? matches.length > 0
                      ? `${activeMatchIdx + 1}/${matches.length}`
                      : '0 kết quả'
                    : '—'}
                </span>

                <div className="flex items-center gap-0.5">
                  <button
                    type="button"
                    disabled={matches.length === 0}
                    onClick={() => handleStepMatch(-1)}
                    className="rounded-lg border border-zinc-200 bg-white p-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-300"
                    title="Kết quả trước"
                  >
                    <ChevronUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={matches.length === 0}
                    onClick={() => handleStepMatch(1)}
                    className="rounded-lg border border-zinc-200 bg-white p-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-300"
                    title="Kết quả tiếp theo"
                  >
                    <ChevronDown className="h-3.5 w-3.5" />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => setShowFindReplace(false)}
                  className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-200/70 hover:text-zinc-700 dark:hover:bg-zinc-800"
                  aria-label="Đóng Tìm & Thay thế"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative flex-1 min-w-[160px]">
                  <Replace className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
                  <input
                    type="text"
                    value={replaceQuery}
                    onChange={(e) => setReplaceQuery(e.target.value)}
                    placeholder="Thay thế bằng..."
                    className="w-full rounded-lg border border-zinc-200 bg-white pl-8 pr-2.5 py-1.5 text-xs text-zinc-900 focus:border-indigo-600 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                  />
                </div>

                <button
                  type="button"
                  disabled={matches.length === 0}
                  onClick={handleReplaceCurrent}
                  className="rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
                >
                  Thay thế
                </button>
                <button
                  type="button"
                  disabled={matches.length === 0}
                  onClick={handleReplaceAll}
                  className="rounded-lg bg-indigo-600 px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-indigo-700 disabled:opacity-40 transition"
                >
                  Thay tất cả
                </button>

                {replaceNotice && (
                  <span className="text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                    {replaceNotice}
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Editorial Textarea */}
          <div className="flex-1 p-4 lg:p-6 flex flex-col">
            <textarea
              ref={textareaRef}
              value={textDraft}
              onChange={(e) => commitTextChange(e.target.value)}
              onSelect={handleTextareaSelect}
              placeholder={
                ocrRunning
                  ? 'Đang nhận diện văn bản...'
                  : 'Nhấn "Nhận diện trang này" để tải (lần đầu) & lưu Offline gói ngôn ngữ Tiếng Việt + English. Chọn từ trên ảnh bên trái hoặc bôi đen văn bản để đối chiếu trực tiếp trước khi xuất Word (.docx) hoặc Searchable PDF.'
              }
              className="flex-1 w-full resize-none rounded-xl border border-zinc-200 bg-zinc-50/70 p-4 text-sm leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-900/50 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:bg-zinc-900 transition"
              spellCheck={false}
            />
          </div>
        </div>
      </div>

      {/* Clear OCR Pipeline Progress Dialog (Model Lazy-Load -> Auto-Orient -> Recognize Pages) */}
      {ocrRunning && ocrJob && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/45 backdrop-blur-xs p-4">
          <div className="w-full max-w-md rounded-2xl border border-zinc-200 bg-white p-5 shadow-2xl space-y-4 dark:border-zinc-800 dark:bg-zinc-900">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:bg-indigo-500/20 dark:text-indigo-400">
                  <Loader2 className="h-5 w-5 animate-spin" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                    Đang chạy OCR Offline ({language})
                  </h3>
                  <p className="text-[11px] text-zinc-500 tabular-nums">
                    Trang {ocrJob.currentPage} / {ocrJob.totalPages} · Web Worker
                  </p>
                </div>
              </div>
              <span className="rounded-lg bg-zinc-100 px-2 py-1 font-mono text-xs font-semibold text-indigo-600 dark:bg-zinc-800 dark:text-indigo-400 tabular-nums">
                {Math.round(ocrJob.progress * 100)}%
              </span>
            </div>

            {/* 3-Step Pipeline Tracker */}
            <div className="space-y-2 text-xs">
              {[
                {
                  idx: 0,
                  icon: ocrJob.fromCache ? HardDrive : DownloadCloud,
                  label: ocrJob.fromCache
                    ? 'Nạp gói ngôn ngữ từ Cache Offline'
                    : 'Tải & lưu vĩnh viễn gói ngôn ngữ (vie/eng)',
                },
                {
                  idx: 1,
                  icon: Compass,
                  label: 'Khởi tạo WASM & tự xoay đúng chiều chữ',
                },
                {
                  idx: 2,
                  icon: ScanText,
                  label: `Nhận diện văn bản trang ${ocrJob.currentPage}/${ocrJob.totalPages}`,
                },
              ].map((step) => {
                const Icon = step.icon;
                const done = activeStageIndex > step.idx;
                const active = activeStageIndex === step.idx;
                return (
                  <div
                    key={step.idx}
                    className={`flex items-center gap-2.5 rounded-xl px-3 py-2 border transition ${
                      active
                        ? 'border-indigo-500/40 bg-indigo-50/70 text-indigo-900 dark:bg-indigo-950/40 dark:text-indigo-200'
                        : done
                          ? 'border-zinc-200/70 bg-zinc-50 text-zinc-700 dark:border-zinc-800 dark:bg-zinc-950/60 dark:text-zinc-300'
                          : 'border-transparent text-zinc-400 dark:text-zinc-500'
                    }`}
                  >
                    {done ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
                    ) : (
                      <Icon
                        className={`h-4 w-4 shrink-0 ${
                          active ? 'text-indigo-600 dark:text-indigo-400' : ''
                        }`}
                      />
                    )}
                    <span className="font-medium">{step.label}</span>
                  </div>
                );
              })}
            </div>

            <div className="space-y-1.5">
              <div className="truncate text-[11px] text-zinc-600 dark:text-zinc-400 tabular-nums">
                {ocrJob.status}
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                <div
                  className="h-full rounded-full bg-indigo-600 transition-all duration-150"
                  style={{ width: `${Math.max(6, Math.round(ocrJob.progress * 100))}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      )}
      {/* Mobile Virtual Keyboard Bar: lifts Xong / Lưu right above on-screen keyboard */}
      {isKeyboardOpen && (
        <div
          style={{ bottom: `${keyboardHeight}px` }}
          className="md:hidden fixed inset-x-0 z-40 flex items-center justify-between border-t border-zinc-200 bg-white/95 px-4 py-2 backdrop-blur-md shadow-lg dark:border-zinc-800 dark:bg-zinc-900/95"
        >
          <span className="text-xs text-zinc-500 tabular-nums">
            Đã tự lưu · {wordCount} từ
          </span>
          <button
            type="button"
            onClick={() => (document.activeElement as HTMLElement | null)?.blur?.()}
            className="min-h-[40px] inline-flex items-center gap-1 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white"
          >
            <Check className="h-4 w-4" />
            Xong / Lưu
          </button>
        </div>
      )}
    </div>
  );
};
