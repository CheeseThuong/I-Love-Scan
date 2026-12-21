import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Crop,
  Maximize2,
  RefreshCw,
  RotateCw,
  ScanText,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { FilterMode, ScannerPage } from '../types/scanner';
import { formatBytes } from '../utils/format';
import { BlobImage } from './BlobImage';

const FILTER_BADGE_LABEL: Record<FilterMode, string> = {
  'auto-pro': 'Auto Pro',
  'magic-color': 'Magic v2',
  original: 'Gốc',
  'document-bw': 'B&W Sauvola',
  grayscale: 'Thang xám',
  sharpen: 'Làm nét',
};

function buildQuickLookSummary(page: ScannerPage): string {
  const parts: string[] = [
    FILTER_BADGE_LABEL[page.filter] ?? 'Auto Pro',
    `${page.width}×${page.height}`,
  ];
  const r = page.rectification;
  if (r?.autoRectified) {
    if (r.dewarped) parts.push('Cân phẳng cong');
    if (Math.abs(r.deskewAngleDeg) >= 0.35) {
      parts.push(`Bù nghiêng ${Math.abs(r.deskewAngleDeg).toFixed(1)}°`);
    }
    if (r.antiGlareApplied) parts.push('Khử chói');
    if (r.snappedPaperLabel) parts.push(`Chuẩn ${r.snappedPaperLabel}`);
  }
  return parts.join(' · ');
}

interface QuickLookModalProps {
  pages: ScannerPage[];
  activePageId: string;
  onChangePage: (pageId: string) => void;
  onClose: () => void;
  onRotate: (page: ScannerPage) => void;
  onReprocess: (page: ScannerPage) => void;
  onOpenCrop: (pageId: string) => void;
  onOpenOcr: (pageId: string) => void;
}

/**
 * Apple Preview-style Quick Look Lightbox (triggered by Space or double-click).
 * Opens in Fit-to-Viewport mode filling ~85% of the screen cleanly while preserving
 * exact aspect ratio, true pixel dimensions, file size, and AI processing telemetry.
 */
export const QuickLookModal: React.FC<QuickLookModalProps> = ({
  pages,
  activePageId,
  onChangePage,
  onClose,
  onRotate,
  onReprocess,
  onOpenCrop,
  onOpenOcr,
}) => {
  const [zoom, setZoom] = useState(1);

  const index = pages.findIndex((p) => p.id === activePageId);
  const page = index >= 0 ? pages[index] : null;

  useEffect(() => {
    setZoom(1);
  }, [activePageId]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' || e.code === 'Space') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowLeft' && index > 0) {
        e.preventDefault();
        onChangePage(pages[index - 1].id);
      } else if (e.key === 'ArrowRight' && index >= 0 && index < pages.length - 1) {
        e.preventDefault();
        onChangePage(pages[index + 1].id);
      } else if ((e.key === 'r' || e.key === 'R') && page) {
        e.preventDefault();
        onRotate(page);
      } else if (e.key === '+' || e.key === '=') {
        setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))));
      } else if (e.key === '-') {
        setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
      } else if (e.key === '0') {
        setZoom(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [index, pages, page, onChangePage, onClose, onRotate]);

  if (!page) return null;

  const summaryBadge = buildQuickLookSummary(page);
  const origW = page.originalWidth || page.width;
  const origH = page.originalHeight || page.height;
  const isLegacyLowRes = Math.max(origW, origH) > 0 && Math.max(origW, origH) < 500;

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col bg-zinc-950/92 backdrop-blur-md text-zinc-100"
      onClick={onClose}
    >
      {/* Top Floating Glass Bar */}
      <div
        className="pt-safe z-20 flex flex-wrap items-center justify-between gap-2 px-4 py-3"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-white/15 bg-zinc-900/85 px-3.5 py-1.5 text-xs backdrop-blur-md tabular-nums">
          <span className="font-semibold text-white">
            Trang {index + 1} / {pages.length}
          </span>
          <span className="text-zinc-500">·</span>
          <span className="inline-flex items-center gap-1.5 text-indigo-300 font-medium">
            <Sparkles className="h-3 w-3 shrink-0" />
            {summaryBadge}
          </span>
          <span className="hidden sm:inline text-zinc-500">·</span>
          <span className="hidden sm:inline text-zinc-400">
            {formatBytes(page.processedBlob.size)}
          </span>
          {isLegacyLowRes && (
            <span
              className="inline-flex items-center gap-1 rounded-full bg-amber-500/20 px-2 py-0.5 text-[11px] font-medium text-amber-300"
              title="Ảnh gốc trong DB < 500px. Hãy nạp lại ảnh gốc mới để có chất lượng 2800px."
            >
              <AlertTriangle className="h-3 w-3" />
              Ảnh gốc nhỏ ({origW}×{origH}px) — nên tải lại ảnh mới
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onClose}
          className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/15 bg-zinc-900/80 text-zinc-300 hover:bg-zinc-800 hover:text-white backdrop-blur-md transition"
          aria-label="Đóng xem nhanh"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Main High-Res Fit-to-Viewport (85% Viewport) Stage */}
      <div
        className="relative flex-1 overflow-auto flex items-center justify-center p-4"
        onClick={(e) => e.stopPropagation()}
      >
        {index > 0 && (
          <button
            type="button"
            onClick={() => onChangePage(pages[index - 1].id)}
            className="fixed left-4 top-1/2 -translate-y-1/2 z-20 flex h-10 w-10 items-center justify-center rounded-2xl border border-white/15 bg-zinc-900/80 text-zinc-200 hover:bg-zinc-800 backdrop-blur-md transition"
            aria-label="Trang trước"
          >
            <ChevronLeft className="h-5 w-5" />
          </button>
        )}

        {/* Fit-to-Viewport box fills 85% height / 88% width cleanly at zoom=1 */}
        <div
          style={{
            width: `${Math.round(88 * zoom)}vw`,
            height: `${Math.round(82 * zoom)}dvh`,
          }}
          className="flex items-center justify-center transition-all duration-150"
        >
          <BlobImage
            blob={page.processedBlob}
            alt={`Xem nhanh trang ${index + 1}`}
            className="h-full w-full object-contain drop-shadow-2xl"
          />
        </div>

        {index < pages.length - 1 && (
          <button
            type="button"
            onClick={() => onChangePage(pages[index + 1].id)}
            className="fixed right-4 top-1/2 -translate-y-1/2 z-20 flex h-10 w-10 items-center justify-center rounded-2xl border border-white/15 bg-zinc-900/80 text-zinc-200 hover:bg-zinc-800 backdrop-blur-md transition"
            aria-label="Trang tiếp theo"
          >
            <ChevronRight className="h-5 w-5" />
          </button>
        )}
      </div>

      {/* Bottom Floating Glass Toolbar */}
      <div
        className="pb-safe z-20 flex justify-center px-4 pb-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center justify-center gap-1 rounded-2xl border border-white/15 bg-zinc-900/85 p-1.5 text-xs backdrop-blur-md shadow-xl">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
            className="rounded-xl p-2 text-zinc-300 hover:bg-white/10 hover:text-white transition"
            title="Thu nhỏ (-)"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="min-w-[3.4rem] rounded-xl px-2 py-1.5 font-medium text-zinc-200 hover:bg-white/10 tabular-nums transition"
            title="Vừa khung 85% (0)"
          >
            {zoom === 1 ? 'Vừa' : `${Math.round(zoom * 100)}%`}
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
            className="rounded-xl p-2 text-zinc-300 hover:bg-white/10 hover:text-white transition"
            title="Phóng to (+)"
          >
            <ZoomIn className="h-4 w-4" />
          </button>

          <div className="mx-1 h-4 w-px bg-white/15" />

          <button
            type="button"
            onClick={() => onRotate(page)}
            className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 font-medium text-zinc-200 hover:bg-white/10 transition"
            title="Xoay phải 90° (R)"
          >
            <RotateCw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Xoay</span>
          </button>
          <button
            type="button"
            onClick={() => onReprocess(page)}
            className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 font-medium text-indigo-300 hover:bg-indigo-500/20 hover:text-indigo-200 transition"
            title="Xử lý lại trang này từ ảnh gốc bằng Vision Engine v3 (Auto Pro)"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Xử lý lại</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onClose();
              onOpenCrop(page.id);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 font-medium text-zinc-200 hover:bg-white/10 transition"
          >
            <Crop className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Cắt & Lọc</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onClose();
              onOpenOcr(page.id);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 font-medium text-zinc-200 hover:bg-white/10 transition"
          >
            <ScanText className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">OCR</span>
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => (z === 1 ? 1.75 : 1))}
            className="rounded-xl p-2 text-zinc-300 hover:bg-white/10 hover:text-white transition"
            title="Chuyển tỷ lệ xem"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
};
