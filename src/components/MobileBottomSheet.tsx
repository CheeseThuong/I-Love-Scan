import React, { useRef, useState } from 'react';
import { X } from 'lucide-react';
import { useVisualViewportOffset } from '../hooks/useVisualViewportOffset';

interface MobileBottomSheetProps {
  open: boolean;
  title: string;
  subtitle?: string;
  icon?: React.ReactNode;
  maxWidthClass?: string;
  onClose: () => void;
  /** Optional extra buttons in the top-right header next to the 44x44px Close button */
  headerExtra?: React.ReactNode;
  /** Fixed sticky footer (typically Secondary "Hủy/Đặt lại" + full-width Primary "Áp dụng/Hoàn thành") */
  footer?: React.ReactNode;
  children: React.ReactNode;
}

/**
 * Standardized 3-part Mobile Bottom Sheet (< 768px) / Studio Modal (>= 768px):
 *  1. Fixed Header with drag handle + title + 44x44px Close button (drag down > 30% dismisses)
 *  2. Independently scrollable Body (`overscroll-contain`)
 *  3. Fixed Sticky Footer anchored above safe-area & virtual keyboard (`visualViewport`)
 */
export const MobileBottomSheet: React.FC<MobileBottomSheetProps> = ({
  open,
  title,
  subtitle,
  icon,
  maxWidthClass = 'md:max-w-2xl',
  onClose,
  headerExtra,
  footer,
  children,
}) => {
  const { keyboardHeight } = useVisualViewportOffset();
  const sheetRef = useRef<HTMLDivElement | null>(null);
  const dragStartYRef = useRef<number | null>(null);
  const [dragOffsetY, setDragOffsetY] = useState(0);

  if (!open) return null;

  const handleHeaderPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    // Only engage swipe-to-dismiss on touch/pen or narrow mobile viewports
    if (typeof window !== 'undefined' && window.innerWidth >= 768 && e.pointerType === 'mouse') {
      return;
    }
    const target = e.target as HTMLElement | null;
    if (target?.closest('button, input, select, textarea, a')) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Safari/WebKit compatibility
    }
    dragStartYRef.current = e.clientY;
    setDragOffsetY(0);
  };

  const handleHeaderPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragStartYRef.current === null) return;
    const dy = Math.max(0, e.clientY - dragStartYRef.current);
    setDragOffsetY(dy);
  };

  const handleHeaderPointerUp = () => {
    if (dragStartYRef.current === null) return;
    const sheetH = sheetRef.current?.getBoundingClientRect().height ?? 420;
    const shouldDismiss = dragOffsetY > Math.max(96, sheetH * 0.3);
    dragStartYRef.current = null;
    setDragOffsetY(0);
    if (shouldDismiss) {
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-zinc-950/60 backdrop-blur-xs md:p-4"
      style={keyboardHeight > 0 ? { paddingBottom: `${keyboardHeight}px` } : undefined}
      onClick={onClose}
    >
      <div
        ref={sheetRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        style={
          dragOffsetY > 0
            ? { transform: `translateY(${dragOffsetY}px)`, transition: 'none' }
            : undefined
        }
        className={`flex max-h-[88dvh] md:max-h-[90dvh] w-full ${maxWidthClass} flex-col overflow-hidden rounded-t-2xl md:rounded-2xl border-t md:border border-zinc-200 bg-white shadow-2xl transition-transform duration-200 dark:border-zinc-800 dark:bg-zinc-900`}
        onClick={(e) => e.stopPropagation()}
      >
        {/* 1. Fixed Drag-Dismissible Header */}
        <div
          onPointerDown={handleHeaderPointerDown}
          onPointerMove={handleHeaderPointerMove}
          onPointerUp={handleHeaderPointerUp}
          onPointerCancel={handleHeaderPointerUp}
          className="shrink-0 touch-none select-none border-b border-zinc-200 px-4 pt-2 pb-3 md:px-5 md:py-3.5 dark:border-zinc-800"
        >
          {/* Mobile Drag Pill Indicator */}
          <div className="mb-2 flex justify-center md:hidden">
            <span className="h-1.5 w-11 rounded-full bg-zinc-300 dark:bg-zinc-700" />
          </div>

          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 min-w-0">
              {icon}
              <div className="min-w-0">
                <h2 className="truncate text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                  {title}
                </h2>
                {subtitle && (
                  <p className="truncate text-[11px] text-zinc-500 dark:text-zinc-400">
                    {subtitle}
                  </p>
                )}
              </div>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              {headerExtra}
              <button
                type="button"
                onClick={onClose}
                className="flex h-11 w-11 items-center justify-center rounded-xl text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 active:bg-zinc-200 dark:hover:bg-zinc-800 dark:hover:text-zinc-100 transition"
                aria-label="Đóng"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
          </div>
        </div>

        {/* 2. Independent Scrollable Body */}
        <div className="flex-1 overflow-y-auto overscroll-contain p-4 md:p-5">
          {children}
        </div>

        {/* 3. Fixed Sticky Footer */}
        {footer && (
          <div className="shrink-0 pb-safe border-t border-zinc-200 bg-white/95 px-4 pt-3 pb-3 md:px-5 backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-900/95">
            {footer}
          </div>
        )}
      </div>
    </div>
  );
};

