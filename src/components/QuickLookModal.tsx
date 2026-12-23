import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronLeft,
  ChevronRight,
  Crop,
  Maximize2,
  RefreshCw,
  RotateCw,
  ScanText,
  Sparkles,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { FilterMode, ScannerPage } from '../types/scanner';
import { triggerHaptic } from '../utils/canvasMemory';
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
    else parts.push('Khổ tự do');
    if (r.lowResUpscaled) {
      parts.push(`Gốc ${page.originalWidth}×${page.originalHeight}px`);
    }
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
  const [swipeOffset, setSwipeOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{ dist: number; zoom: number } | null>(null);
  const swipeStartRef = useRef<{ x: number; y: number; t: number } | null>(null);
  const lastTapRef = useRef<{ t: number; x: number; y: number } | null>(null);

  const index = pages.findIndex((p) => p.id === activePageId);
  const page = index >= 0 ? pages[index] : null;

  useEffect(() => {
    setZoom(1);
    setSwipeOffset({ x: 0, y: 0 });
  }, [activePageId]);

  // Mobile Touch Gestures: Pinch-to-Zoom (2 fingers), Double-Tap Zoom, Swipe Left/Right & Swipe Down to Close
  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse') return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      const [p1, p2] = Array.from(pointersRef.current.values());
      pinchStartRef.current = {
        dist: Math.max(10, Math.hypot(p2.x - p1.x, p2.y - p1.y)),
        zoom,
      };
      swipeStartRef.current = null;
      setSwipeOffset({ x: 0, y: 0 });
      return;
    }

    if (pointersRef.current.size === 1) {
      const now = performance.now();
      const prev = lastTapRef.current;
      if (prev && now - prev.t < 290 && Math.hypot(e.clientX - prev.x, e.clientY - prev.y) < 36) {
        lastTapRef.current = null;
        triggerHaptic(10);
        setZoom((z) => (z > 1.15 ? 1 : 2));
        swipeStartRef.current = null;
        return;
      }
      lastTapRef.current = { t: now, x: e.clientX, y: e.clientY };
      swipeStartRef.current = { x: e.clientX, y: e.clientY, t: now };
    }
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse' || !pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const [p1, p2] = Array.from(pointersRef.current.values());
      const curDist = Math.max(10, Math.hypot(p2.x - p1.x, p2.y - p1.y));
      const nextZoom = Math.max(
        1,
        Math.min(3, pinchStartRef.current.zoom * (curDist / pinchStartRef.current.dist))
      );
      setZoom(Number(nextZoom.toFixed(2)));
      return;
    }

    if (pointersRef.current.size === 1 && swipeStartRef.current && zoom <= 1.05) {
      const dx = e.clientX - swipeStartRef.current.x;
      const dy = e.clientY - swipeStartRef.current.y;
      setSwipeOffset({ x: dx, y: dy > 0 ? dy : 0 });
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }

    if (swipeStartRef.current && zoom <= 1.05) {
      const dx = e.clientX - swipeStartRef.current.x;
      const dy = e.clientY - swipeStartRef.current.y;
      swipeStartRef.current = null;
      setSwipeOffset({ x: 0, y: 0 });

      // Swipe down to close
      if (dy > 95 && Math.abs(dy) > Math.abs(dx) * 1.2) {
        triggerHaptic(10);
        onClose();
        return;
      }
      // Swipe left / right to navigate pages
      if (Math.abs(dx) > 58 && Math.abs(dx) > Math.abs(dy) * 1.2) {
        if (dx < 0 && index < pages.length - 1) {
          triggerHaptic(8);
          onChangePage(pages[index + 1].id);
        } else if (dx > 0 && index > 0) {
          triggerHaptic(8);
          onChangePage(pages[index - 1].id);
        }
      }
    } else {
      swipeStartRef.current = null;
      setSwipeOffset({ x: 0, y: 0 });
    }
  };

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
          className="inline-flex h-11 min-w-[68px] items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 text-xs font-semibold text-white hover:bg-indigo-500 shadow-lg transition"
          aria-label="Xong"
        >
          <Check className="h-4 w-4" />
          <span>Xong</span>
        </button>
      </div>

      {/* Main High-Res Fit-to-Viewport Stage with Swipe / Pinch / Double-Tap Gestures */}
      <div
        className="relative flex-1 overflow-auto flex items-center justify-center p-4 touch-none select-none"
        onClick={(e) => e.stopPropagation()}
        onPointerDown={handleStagePointerDown}
        onPointerMove={handleStagePointerMove}
        onPointerUp={handleStagePointerUp}
        onPointerCancel={handleStagePointerUp}
      >
        {index > 0 && (
          <button
            type="button"
            onClick={() => onChangePage(pages[index - 1].id)}
            className="fixed left-3 top-1/2 -translate-y-1/2 z-20 flex h-11 w-11 items-center justify-center rounded-2xl border border-white/15 bg-zinc-900/80 text-zinc-200 hover:bg-zinc-800 backdrop-blur-md transition"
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
            transform:
              swipeOffset.x !== 0 || swipeOffset.y !== 0
                ? `translate(${Math.round(swipeOffset.x * 0.45)}px, ${Math.round(swipeOffset.y * 0.6)}px)`
                : undefined,
          }}
          className="flex items-center justify-center transition-all duration-150"
        >
          <BlobImage
            blob={page.processedBlob}
            blobId={page.processedBlobId}
            alt={`Xem nhanh trang ${index + 1}`}
            className="h-full w-full object-contain drop-shadow-2xl pointer-events-none"
          />
        </div>

        {index < pages.length - 1 && (
          <button
            type="button"
            onClick={() => onChangePage(pages[index + 1].id)}
            className="fixed right-3 top-1/2 -translate-y-1/2 z-20 flex h-11 w-11 items-center justify-center rounded-2xl border border-white/15 bg-zinc-900/80 text-zinc-200 hover:bg-zinc-800 backdrop-blur-md transition"
            aria-label="Trang tiếp theo"
          >
            <ChevronRight className="h-5 w-5" />
          </button>
        )}
      </div>

      {/* Bottom Floating Glass Toolbar (>= 44px touch targets) */}
      <div
        className="pb-safe z-20 flex justify-center px-3 pb-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center justify-center gap-1 rounded-2xl border border-white/15 bg-zinc-900/85 p-1.5 text-xs backdrop-blur-md shadow-xl">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
            className="flex h-11 w-11 items-center justify-center rounded-xl text-zinc-300 hover:bg-white/10 hover:text-white transition"
            title="Thu nhỏ (-)"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="min-h-[44px] min-w-[44px] rounded-xl px-2 font-medium text-zinc-200 hover:bg-white/10 tabular-nums transition"
            title="Vừa khung 85% (0)"
          >
            {zoom === 1 ? 'Vừa' : `${Math.round(zoom * 100)}%`}
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
            className="flex h-11 w-11 items-center justify-center rounded-xl text-zinc-300 hover:bg-white/10 hover:text-white transition"
            title="Phóng to (+)"
          >
            <ZoomIn className="h-4 w-4" />
          </button>

          <div className="mx-1 h-4 w-px bg-white/15" />

          <button
            type="button"
            onClick={() => onRotate(page)}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl px-2.5 font-medium text-zinc-200 hover:bg-white/10 transition"
            title="Xoay phải 90° (R)"
          >
            <RotateCw className="h-4 w-4" />
            <span className="hidden sm:inline">Xoay</span>
          </button>
          <button
            type="button"
            onClick={() => onReprocess(page)}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl px-2.5 font-medium text-indigo-300 hover:bg-indigo-500/20 hover:text-indigo-200 transition"
            title="Xử lý lại trang này từ ảnh gốc bằng Flatbed v4 (Auto Pro)"
          >
            <RefreshCw className="h-4 w-4" />
            <span className="hidden sm:inline">Xử lý lại</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onClose();
              onOpenCrop(page.id);
            }}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl px-2.5 font-medium text-zinc-200 hover:bg-white/10 transition"
          >
            <Crop className="h-4 w-4" />
            <span className="hidden sm:inline">Cắt & Lọc</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onClose();
              onOpenOcr(page.id);
            }}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl px-2.5 font-medium text-zinc-200 hover:bg-white/10 transition"
          >
            <ScanText className="h-4 w-4" />
            <span className="hidden sm:inline">OCR</span>
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => (z === 1 ? 2 : 1))}
            className="flex h-11 w-11 items-center justify-center rounded-xl text-zinc-300 hover:bg-white/10 hover:text-white transition"
            title="Chuyển tỷ lệ xem"
          >
            <Maximize2 className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
};
