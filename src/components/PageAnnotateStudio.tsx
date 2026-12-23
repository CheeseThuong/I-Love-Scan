import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Droplets,
  EyeOff,
  Grid3X3,
  Loader2,
  PenTool,
  Plus,
  Redo2,
  ShieldAlert,
  Trash2,
  Undo2,
  X,
} from 'lucide-react';
import type {
  PageAnnotation,
  RedactionRect,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';
import { createId } from '../db/scannerDb';
import { useObjectUrl } from '../hooks/useObjectUrl';
import { triggerHaptic } from '../utils/canvasMemory';
import { flattenPageRedactionsAndSignatures } from '../utils/flattenAnnotations';
import { clamp01 } from '../utils/geometry';
import { BlobImage } from './BlobImage';

interface PageAnnotateStudioProps {
  page: ScannerPage;
  pageNumber: number;
  totalPages: number;
  signatures: SignatureAsset[];
  onUpdatePage: (pageId: string, changes: Partial<ScannerPage>) => Promise<void>;
  onOpenSignatureModal: () => void;
  onDeleteSignature: (sigId: string) => Promise<void>;
  onDone?: () => void;
  onCancel?: () => void;
  onNavigatePage: (delta: number) => void;
}

interface AnnotateSnapshot {
  redactions: RedactionRect[];
  annotations: PageAnnotation[];
}

type StudioTool = 'redact' | 'sign';
type CornerHandle = 'nw' | 'ne' | 'se' | 'sw';

type DragOp =
  | { kind: 'draw-redact'; startX: number; startY: number; curX: number; curY: number }
  | {
      kind: 'move-redact';
      id: string;
      startX: number;
      startY: number;
      origX: number;
      origY: number;
    }
  | {
      kind: 'resize-redact';
      id: string;
      corner: CornerHandle;
      origX: number;
      origY: number;
      origW: number;
      origH: number;
    }
  | {
      kind: 'move-ann';
      id: string;
      startX: number;
      startY: number;
      origX: number;
      origY: number;
    }
  | {
      kind: 'resize-ann';
      id: string;
      startX: number;
      origW: number;
      origH: number;
    };

export const PageAnnotateStudio: React.FC<PageAnnotateStudioProps> = ({
  page,
  pageNumber,
  totalPages,
  signatures,
  onUpdatePage,
  onOpenSignatureModal,
  onDeleteSignature,
  onDone,
  onCancel,
  onNavigatePage,
}) => {
  const [tool, setTool] = useState<StudioTool>('redact');
  const [redactMode, setRedactMode] = useState<RedactionRect['mode']>('blackout');
  const [selectedAnnId, setSelectedAnnId] = useState<string | null>(null);
  const [selectedRedactionId, setSelectedRedactionId] = useState<string | null>(null);
  const [dragOp, setDragOp] = useState<DragOp | null>(null);
  const dragOpRef = useRef<DragOp | null>(null);

  // Local draft overlays for instant 60fps interaction; flattened permanently on "Hoàn thành"
  const [draftRedactions, setDraftRedactions] = useState<RedactionRect[]>(
    () => (page.redactions ?? []).filter((r) => !r.baked)
  );
  const [draftAnnotations, setDraftAnnotations] = useState<PageAnnotation[]>(
    () => (page.annotations ?? []).filter((a) => !a.baked)
  );
  const [undoHistory, setUndoHistory] = useState<AnnotateSnapshot[]>([]);
  const [redoHistory, setRedoHistory] = useState<AnnotateSnapshot[]>([]);
  const [isFlattening, setIsFlattening] = useState(false);

  // ResizeObserver-measured viewport bounds so the page canvas ALWAYS has explicit crisp dimensions
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [containerBox, setContainerBox] = useState<{ w: number; h: number }>({
    w: 640,
    h: 480,
  });
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({
    w: Math.max(1, page.width || 1200),
    h: Math.max(1, page.height || 1600),
  });

  // Load page blob directly via persistent blobId ObjectURL (processedBlob with fallback to originalBlob)
  const displayBlob = page.processedBlob ?? page.originalBlob;
  const displayBlobId = page.processedBlob ? page.processedBlobId : page.originalBlobId;
  const pageImageUrl = useObjectUrl(displayBlob, displayBlobId);

  const setActiveDragOp = (next: DragOp | null) => {
    dragOpRef.current = next;
    setDragOp(next);
  };

  useEffect(() => {
    setDraftRedactions((page.redactions ?? []).filter((r) => !r.baked));
    setDraftAnnotations((page.annotations ?? []).filter((a) => !a.baked));
    setUndoHistory([]);
    setRedoHistory([]);
    setSelectedAnnId(null);
    setSelectedRedactionId(null);
    setNaturalSize({
      w: Math.max(1, page.width || 1200),
      h: Math.max(1, page.height || 1600),
    });
  }, [page.id]);

  // ResizeObserver guarantees crisp non-zero fitted dimensions on mount & window resize
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 40 && rect.height > 40) {
        setContainerBox({ w: rect.width, h: rect.height });
      }
    };
    measure();
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(() => measure());
      ro.observe(el);
      return () => ro.disconnect();
    }
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, []);

  // Compute exact fitted image box inside viewport (never collapses to 0!)
  const fittedStage = useMemo(() => {
    const padX = 24;
    const padY = 24;
    const availW = Math.max(220, containerBox.w - padX);
    const availH = Math.max(280, containerBox.h - padY);
    const aspect = naturalSize.w / Math.max(1, naturalSize.h);

    let drawW = availW;
    let drawH = drawW / aspect;
    if (drawH > availH) {
      drawH = availH;
      drawW = drawH * aspect;
    }
    return {
      width: Math.max(160, Math.round(drawW)),
      height: Math.max(220, Math.round(drawH)),
    };
  }, [containerBox.w, containerBox.h, naturalSize.w, naturalSize.h]);

  const sigMap = useMemo(
    () => new Map(signatures.map((s) => [s.id, s])),
    [signatures]
  );

  const selectedAnn = draftAnnotations.find((a) => a.id === selectedAnnId) ?? null;

  const pushSnapshot = (
    nextRedactions: RedactionRect[],
    nextAnnotations: PageAnnotation[]
  ) => {
    setUndoHistory((prev) => [
      ...prev.slice(-24),
      { redactions: draftRedactions, annotations: draftAnnotations },
    ]);
    setRedoHistory([]);
    setDraftRedactions(nextRedactions);
    setDraftAnnotations(nextAnnotations);
  };

  const handleLocalUndo = () => {
    if (undoHistory.length === 0) return;
    const prevSnap = undoHistory[undoHistory.length - 1];
    setUndoHistory((h) => h.slice(0, -1));
    setRedoHistory((r) => [
      ...r.slice(-24),
      { redactions: draftRedactions, annotations: draftAnnotations },
    ]);
    setDraftRedactions(prevSnap.redactions);
    setDraftAnnotations(prevSnap.annotations);
  };

  const handleLocalRedo = () => {
    if (redoHistory.length === 0) return;
    const nextSnap = redoHistory[redoHistory.length - 1];
    setRedoHistory((r) => r.slice(0, -1));
    setUndoHistory((h) => [
      ...h.slice(-24),
      { redactions: draftRedactions, annotations: draftAnnotations },
    ]);
    setDraftRedactions(nextSnap.redactions);
    setDraftAnnotations(nextSnap.annotations);
  };

  const handleClearAll = () => {
    if (draftRedactions.length === 0 && draftAnnotations.length === 0) return;
    setSelectedAnnId(null);
    setSelectedRedactionId(null);
    pushSnapshot([], []);
  };

  const removeRedaction = (id: string) => {
    if (selectedRedactionId === id) setSelectedRedactionId(null);
    pushSnapshot(
      draftRedactions.filter((r) => r.id !== id),
      draftAnnotations
    );
  };

  const removeAnnotation = (id: string) => {
    if (selectedAnnId === id) setSelectedAnnId(null);
    pushSnapshot(
      draftRedactions,
      draftAnnotations.filter((a) => a.id !== id)
    );
  };

  const getNormPos = (e: React.PointerEvent): { x: number; y: number } | null => {
    const box = stageRef.current;
    if (!box) return null;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: clamp01((e.clientX - rect.left) / rect.width),
      y: clamp01((e.clientY - rect.top) / rect.height),
    };
  };

  const handleStagePointerDown = (e: React.PointerEvent) => {
    if (tool !== 'redact') {
      setSelectedAnnId(null);
      setSelectedRedactionId(null);
      return;
    }
    const pt = getNormPos(e);
    if (!pt) return;
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Safari/WebKit may reject pointer capture on synthetic pointers
    }
    setSelectedAnnId(null);
    setSelectedRedactionId(null);
    setActiveDragOp({
      kind: 'draw-redact',
      startX: pt.x,
      startY: pt.y,
      curX: pt.x,
      curY: pt.y,
    });
  };

  const handleStagePointerMove = (e: React.PointerEvent) => {
    const currentOp = dragOpRef.current;
    if (!currentOp) return;
    const pt = getNormPos(e);
    if (!pt) return;

    if (currentOp.kind === 'draw-redact') {
      setActiveDragOp({ ...currentOp, curX: pt.x, curY: pt.y });
    } else if (currentOp.kind === 'move-redact') {
      const dx = pt.x - currentOp.startX;
      const dy = pt.y - currentOp.startY;
      setDraftRedactions((prev) =>
        prev.map((r) =>
          r.id === currentOp.id
            ? {
                ...r,
                x: Math.max(0, Math.min(1 - r.width, currentOp.origX + dx)),
                y: Math.max(0, Math.min(1 - r.height, currentOp.origY + dy)),
              }
            : r
        )
      );
    } else if (currentOp.kind === 'resize-redact') {
      const minSize = 0.02;
      const origR = currentOp.origX + currentOp.origW;
      const origB = currentOp.origY + currentOp.origH;

      let nx = currentOp.origX;
      let ny = currentOp.origY;
      let nr = origR;
      let nb = origB;

      if (currentOp.corner === 'nw' || currentOp.corner === 'sw') {
        nx = Math.max(0, Math.min(origR - minSize, pt.x));
      }
      if (currentOp.corner === 'ne' || currentOp.corner === 'se') {
        nr = Math.min(1, Math.max(currentOp.origX + minSize, pt.x));
      }
      if (currentOp.corner === 'nw' || currentOp.corner === 'ne') {
        ny = Math.max(0, Math.min(origB - minSize, pt.y));
      }
      if (currentOp.corner === 'sw' || currentOp.corner === 'se') {
        nb = Math.min(1, Math.max(currentOp.origY + minSize, pt.y));
      }

      setDraftRedactions((prev) =>
        prev.map((r) =>
          r.id === currentOp.id
            ? { ...r, x: nx, y: ny, width: nr - nx, height: nb - ny }
            : r
        )
      );
    } else if (currentOp.kind === 'move-ann') {
      const dx = pt.x - currentOp.startX;
      const dy = pt.y - currentOp.startY;
      setDraftAnnotations((prev) =>
        prev.map((a) =>
          a.id === currentOp.id
            ? {
                ...a,
                x: Math.max(0, Math.min(1 - a.width, currentOp.origX + dx)),
                y: Math.max(0, Math.min(1 - a.height, currentOp.origY + dy)),
              }
            : a
        )
      );
    } else if (currentOp.kind === 'resize-ann') {
      const dx = pt.x - currentOp.startX;
      const aspect = currentOp.origW / Math.max(0.01, currentOp.origH);
      const nextW = Math.max(0.06, Math.min(0.85, currentOp.origW + dx));
      const nextH = Math.max(0.03, Math.min(0.6, nextW / aspect));
      setDraftAnnotations((prev) =>
        prev.map((a) =>
          a.id === currentOp.id ? { ...a, width: nextW, height: nextH } : a
        )
      );
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent) => {
    const currentOp = dragOpRef.current;
    if (currentOp?.kind === 'draw-redact') {
      const endPt = getNormPos(e);
      const endX = endPt ? endPt.x : currentOp.curX;
      const endY = endPt ? endPt.y : currentOp.curY;
      const x = Math.min(currentOp.startX, endX);
      const y = Math.min(currentOp.startY, endY);
      const width = Math.abs(endX - currentOp.startX);
      const height = Math.abs(endY - currentOp.startY);
      if (width >= 0.015 && height >= 0.01) {
        const newRect: RedactionRect = {
          id: createId('red'),
          x,
          y,
          width,
          height,
          mode: redactMode,
        };
        setSelectedRedactionId(newRect.id);
        triggerHaptic(10);
        pushSnapshot([...draftRedactions, newRect], draftAnnotations);
      }
    }
    setActiveDragOp(null);
  };

  const handleStagePointerCancel = () => {
    setActiveDragOp(null);
  };

  const handlePlaceSignature = (sig: SignatureAsset) => {
    const pageAspect = naturalSize.w / Math.max(1, naturalSize.h);
    const sigAspect = sig.width / Math.max(1, sig.height);
    const width = sig.kind === 'stamp' ? 0.24 : 0.28;
    const height = Math.min(0.35, (width * pageAspect) / Math.max(0.25, sigAspect));

    const newAnn: PageAnnotation = {
      id: createId('ann'),
      signatureId: sig.id,
      x: Math.max(0.05, 0.5 - width / 2),
      y: Math.max(0.05, 0.72 - height / 2),
      width,
      height,
      rotation: 0,
      opacity: 0.95,
    };
    setTool('sign');
    setSelectedAnnId(newAnn.id);
    setSelectedRedactionId(null);
    triggerHaptic(10);
    pushSnapshot(draftRedactions, [...draftAnnotations, newAnn]);
  };

  const updateSelectedAnn = (patch: Partial<PageAnnotation>) => {
    if (!selectedAnnId) return;
    setDraftAnnotations((prev) =>
      prev.map((a) => (a.id === selectedAnnId ? { ...a, ...patch } : a))
    );
  };

  // Real Full-Res Pixel Flatten + OCR Scrubbing on "Hoàn thành"
  const handleCommitAndFlatten = async () => {
    if (isFlattening) return;
    triggerHaptic(12);
    setSelectedAnnId(null);
    setSelectedRedactionId(null);

    const existingBakedRedactions = (page.redactions ?? []).filter((r) => r.baked);
    const existingBakedAnnotations = (page.annotations ?? []).filter((a) => a.baked);

    if (draftRedactions.length === 0 && draftAnnotations.length === 0) {
      onDone?.();
      return;
    }

    setIsFlattening(true);
    try {
      const flattened = await flattenPageRedactionsAndSignatures({
        page,
        redactions: [...existingBakedRedactions, ...draftRedactions],
        annotations: [...existingBakedAnnotations, ...draftAnnotations],
        signatures,
      });

      await onUpdatePage(page.id, {
        processedBlob: flattened.processedBlob,
        thumbnailBlob: flattened.thumbnailBlob,
        width: flattened.width,
        height: flattened.height,
        redactions: flattened.redactions,
        annotations: flattened.annotations,
        ocrResult: flattened.ocrResult,
        editedText: flattened.editedText,
      });
      onDone?.();
    } finally {
      setIsFlattening(false);
    }
  };

  const totalDraftCount = draftRedactions.length + draftAnnotations.length;

  return (
    <div className="flex flex-1 min-h-0 h-full flex-col overflow-hidden bg-white dark:bg-zinc-950">
      {/* TOP MODE SWITCHER BAR: Che mờ bảo mật (Redaction) | Chữ ký & Con dấu (Signature) */}
      <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
        <div
          role="tablist"
          aria-label="Chế độ biên tập trang"
          className="grid grid-cols-2 gap-1 rounded-xl bg-zinc-100 p-1 dark:bg-zinc-900 flex-1 sm:flex-none sm:min-w-[360px]"
        >
          <button
            type="button"
            role="tab"
            aria-selected={tool === 'redact'}
            onClick={() => {
              setTool('redact');
              setSelectedAnnId(null);
            }}
            className={`min-h-[44px] md:min-h-[36px] inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              tool === 'redact'
                ? 'bg-indigo-600 text-white shadow-xs'
                : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-300 dark:hover:text-white'
            }`}
          >
            <EyeOff className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">Che mờ ({draftRedactions.length})</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={tool === 'sign'}
            onClick={() => {
              setTool('sign');
              setSelectedRedactionId(null);
            }}
            className={`min-h-[44px] md:min-h-[36px] inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              tool === 'sign'
                ? 'bg-indigo-600 text-white shadow-xs'
                : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-300 dark:hover:text-white'
            }`}
          >
            <PenTool className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">Chữ ký ({draftAnnotations.length})</span>
          </button>
        </div>

        {totalPages > 1 && (
          <div className="flex items-center gap-0.5 rounded-xl border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 text-xs dark:border-zinc-800 dark:bg-zinc-900 tabular-nums">
            <button
              type="button"
              disabled={pageNumber <= 1 || isFlattening}
              onClick={() => onNavigatePage(-1)}
              className="flex h-9 w-9 md:h-7 md:w-7 items-center justify-center rounded-lg text-zinc-600 hover:bg-zinc-200/70 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
              aria-label="Trang trước"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="px-1.5 font-semibold text-zinc-800 dark:text-zinc-200">
              {pageNumber}/{totalPages}
            </span>
            <button
              type="button"
              disabled={pageNumber >= totalPages || isFlattening}
              onClick={() => onNavigatePage(1)}
              className="flex h-9 w-9 md:h-7 md:w-7 items-center justify-center rounded-lg text-zinc-600 hover:bg-zinc-200/70 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
              aria-label="Trang sau"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        )}
      </div>

      {/* MAIN BODY: Guaranteed Visible Canvas Workspace + Inspector Sidebar */}
      <div className="flex flex-1 min-h-0 flex-col lg:flex-row overflow-y-auto lg:overflow-hidden">
        {/* PAGE CANVAS CONTAINER — explicit min-h-[380px] prevents zero-height collapse */}
        <div
          ref={viewportRef}
          className="canvas-dot-grid relative flex flex-1 min-h-[380px] lg:min-h-0 items-center justify-center overflow-hidden bg-zinc-100 p-3 sm:p-5 select-none dark:bg-zinc-950"
        >
          <div
            ref={stageRef}
            style={{
              width: `${fittedStage.width}px`,
              height: `${fittedStage.height}px`,
            }}
            onPointerDown={handleStagePointerDown}
            onPointerMove={handleStagePointerMove}
            onPointerUp={handleStagePointerUp}
            onPointerCancel={handleStagePointerCancel}
            className={`relative shrink-0 rounded-[3px] bg-white shadow-lg ring-1 ring-black/15 dark:ring-white/15 touch-none select-none ${
              tool === 'redact' ? 'cursor-crosshair' : 'cursor-default'
            }`}
          >
            {pageImageUrl ? (
              <img
                src={pageImageUrl}
                alt={`Biên tập trang ${pageNumber}`}
                draggable={false}
                onLoad={(e) => {
                  const el = e.currentTarget;
                  if (el.naturalWidth > 0 && el.naturalHeight > 0) {
                    setNaturalSize({ w: el.naturalWidth, h: el.naturalHeight });
                  }
                }}
                className="pointer-events-none block h-full w-full rounded-[3px] object-contain select-none"
              />
            ) : (
              <div className="flex h-full w-full items-center justify-center text-xs text-zinc-400">
                <Loader2 className="h-5 w-5 animate-spin mr-2" />
                Đang tải ảnh trang...
              </div>
            )}

            {/* Interactive Redaction Boxes (Move + 4-Corner Resize + Delete + ✓ Xong) */}
            {draftRedactions.map((rect) => {
              const isSelRed = selectedRedactionId === rect.id;
              return (
                <div
                  key={rect.id}
                  style={{
                    left: `${rect.x * 100}%`,
                    top: `${rect.y * 100}%`,
                    width: `${rect.width * 100}%`,
                    height: `${rect.height * 100}%`,
                  }}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    const pt = getNormPos(e);
                    if (!pt) return;
                    setTool('redact');
                    setSelectedRedactionId(rect.id);
                    setSelectedAnnId(null);
                    try {
                      stageRef.current?.setPointerCapture(e.pointerId);
                    } catch {
                      // ignore
                    }
                    setActiveDragOp({
                      kind: 'move-redact',
                      id: rect.id,
                      startX: pt.x,
                      startY: pt.y,
                      origX: rect.x,
                      origY: rect.y,
                    });
                  }}
                  className={`group absolute cursor-move border ${
                    isSelRed
                      ? 'border-2 border-indigo-500 ring-2 ring-indigo-500/40 z-10'
                      : 'border-rose-500/85'
                  } ${
                    rect.mode === 'pixelate'
                      ? 'bg-zinc-800/85 backdrop-blur-sm'
                      : rect.mode === 'blur'
                        ? 'bg-zinc-200/45 backdrop-blur-lg'
                        : 'bg-black'
                  }`}
                >
                  {/* Delete button (×) positioned clearly above box so all 4 corners remain draggable */}
                  <button
                    type="button"
                    onPointerDown={(e) => e.stopPropagation()}
                    onClick={() => removeRedaction(rect.id)}
                    className="absolute -top-8 right-0 z-20 flex h-7 w-7 items-center justify-center rounded-full bg-rose-600 text-white shadow hover:bg-rose-700 transition"
                    title="Xóa vùng che mờ"
                    aria-label="Xóa vùng che mờ"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>

                  {isSelRed && (
                    <>
                      {/* 4-Corner Resize Handles */}
                      {(
                        [
                          { corner: 'nw' as const, cls: '-left-2.5 -top-2.5 cursor-nwse-resize' },
                          { corner: 'ne' as const, cls: '-right-2.5 -top-2.5 cursor-nesw-resize' },
                          { corner: 'se' as const, cls: '-right-2.5 -bottom-2.5 cursor-nwse-resize' },
                          { corner: 'sw' as const, cls: '-left-2.5 -bottom-2.5 cursor-nesw-resize' },
                        ] as const
                      ).map((h) => (
                        <button
                          key={h.corner}
                          type="button"
                          aria-label={`Đổi kích thước góc ${h.corner}`}
                          onPointerDown={(e) => {
                            e.stopPropagation();
                            try {
                              stageRef.current?.setPointerCapture(e.pointerId);
                            } catch {
                              // ignore
                            }
                            setActiveDragOp({
                              kind: 'resize-redact',
                              id: rect.id,
                              corner: h.corner,
                              origX: rect.x,
                              origY: rect.y,
                              origW: rect.width,
                              origH: rect.height,
                            });
                          }}
                          className={`absolute z-20 flex h-5 w-5 items-center justify-center rounded-full border-2 border-white bg-indigo-600 shadow touch-none ${h.cls}`}
                        />
                      ))}

                      <button
                        type="button"
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={() => {
                          triggerHaptic(8);
                          setSelectedRedactionId(null);
                        }}
                        className="absolute -bottom-9 left-1/2 -translate-x-1/2 z-20 inline-flex min-h-[32px] items-center gap-1 rounded-full bg-emerald-600 px-3 text-[11px] font-semibold text-white shadow-lg whitespace-nowrap"
                      >
                        <Check className="h-3.5 w-3.5" />
                        Xong
                      </button>
                    </>
                  )}
                </div>
              );
            })}

            {/* Active Redaction Drag Preview */}
            {dragOp?.kind === 'draw-redact' && (
              <div
                style={{
                  left: `${Math.min(dragOp.startX, dragOp.curX) * 100}%`,
                  top: `${Math.min(dragOp.startY, dragOp.curY) * 100}%`,
                  width: `${Math.abs(dragOp.curX - dragOp.startX) * 100}%`,
                  height: `${Math.abs(dragOp.curY - dragOp.startY) * 100}%`,
                }}
                className={`pointer-events-none absolute border-2 border-dashed border-rose-500 ${
                  redactMode === 'blur' ? 'bg-zinc-200/50 backdrop-blur-md' : 'bg-black/75'
                }`}
              />
            )}

            {/* Placed Interactive Signatures / Stamps */}
            {draftAnnotations.map((ann) => {
              const sig = sigMap.get(ann.signatureId);
              if (!sig) return null;
              const isSel = selectedAnnId === ann.id;
              return (
                <div
                  key={ann.id}
                  style={{
                    left: `${ann.x * 100}%`,
                    top: `${ann.y * 100}%`,
                    width: `${ann.width * 100}%`,
                    height: `${ann.height * 100}%`,
                    opacity: ann.opacity,
                    transform: `rotate(${ann.rotation}deg)`,
                  }}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    const pt = getNormPos(e);
                    if (!pt) return;
                    setTool('sign');
                    setSelectedAnnId(ann.id);
                    setSelectedRedactionId(null);
                    try {
                      stageRef.current?.setPointerCapture(e.pointerId);
                    } catch {
                      // ignore
                    }
                    setActiveDragOp({
                      kind: 'move-ann',
                      id: ann.id,
                      startX: pt.x,
                      startY: pt.y,
                      origX: ann.x,
                      origY: ann.y,
                    });
                  }}
                  className={`absolute cursor-move select-none ${
                    isSel
                      ? 'z-10 ring-2 ring-indigo-600 bg-indigo-600/5'
                      : 'hover:ring-1 hover:ring-indigo-400'
                  }`}
                >
                  <BlobImage
                    blob={sig.blob}
                    alt={sig.name}
                    draggable={false}
                    className="h-full w-full object-contain pointer-events-none"
                  />

                  {isSel && (
                    <>
                      <button
                        type="button"
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={() => removeAnnotation(ann.id)}
                        className="absolute -right-3 -top-3 z-20 flex h-7 w-7 items-center justify-center rounded-full bg-rose-600 text-white shadow"
                        title="Xóa chữ ký khỏi trang"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={() => {
                          triggerHaptic(8);
                          setSelectedAnnId(null);
                        }}
                        className="absolute -top-9 left-1/2 -translate-x-1/2 z-20 inline-flex min-h-[32px] items-center gap-1 rounded-full bg-emerald-600 px-3 text-[11px] font-semibold text-white shadow-lg whitespace-nowrap"
                      >
                        <Check className="h-3.5 w-3.5" />
                        Xong
                      </button>
                      <button
                        type="button"
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          const pt = getNormPos(e);
                          if (!pt) return;
                          try {
                            stageRef.current?.setPointerCapture(e.pointerId);
                          } catch {
                            // ignore
                          }
                          setActiveDragOp({
                            kind: 'resize-ann',
                            id: ann.id,
                            startX: pt.x,
                            origW: ann.width,
                            origH: ann.height,
                          });
                        }}
                        className="absolute -bottom-5 -right-5 z-20 flex h-12 w-12 items-center justify-center touch-none cursor-nwse-resize"
                        title="Kéo để đổi kích thước"
                      >
                        <span className="h-4 w-4 rounded-full border-2 border-white bg-indigo-600 shadow" />
                      </button>
                    </>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Right / Bottom Tool Inspector Panel */}
        <aside className="w-full lg:w-80 shrink-0 border-t lg:border-t-0 lg:border-l border-zinc-200 bg-white lg:overflow-y-auto p-4 space-y-4 dark:border-zinc-800 dark:bg-zinc-950">
          {tool === 'redact' ? (
            <div className="space-y-4">
              <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3 text-xs space-y-1 dark:border-zinc-800 dark:bg-zinc-900/70">
                <div className="flex items-center gap-1.5 font-semibold text-zinc-900 dark:text-zinc-100">
                  <ShieldAlert className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                  Che mờ bảo mật thật (True Pixel Redaction)
                </div>
                <p className="text-[11px] text-zinc-500 dark:text-zinc-400 leading-relaxed">
                  Kéo trực tiếp trên trang để che CCCD, SĐT, chữ ký. Khi bấm{' '}
                  <strong>Hoàn thành</strong>, điểm ảnh gốc và chữ OCR bên dưới sẽ bị xóa vĩnh viễn.
                </p>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  Kiểu che mờ
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    type="button"
                    onClick={() => setRedactMode('blackout')}
                    className={`min-h-[44px] inline-flex flex-col items-center justify-center gap-1 rounded-xl border px-2 py-1.5 text-[11px] font-medium transition ${
                      redactMode === 'blackout'
                        ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                        : 'border-zinc-200 text-zinc-700 dark:border-zinc-800 dark:text-zinc-300'
                    }`}
                  >
                    <EyeOff className="h-3.5 w-3.5" />
                    <span>Đen đặc</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setRedactMode('pixelate')}
                    className={`min-h-[44px] inline-flex flex-col items-center justify-center gap-1 rounded-xl border px-2 py-1.5 text-[11px] font-medium transition ${
                      redactMode === 'pixelate'
                        ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                        : 'border-zinc-200 text-zinc-700 dark:border-zinc-800 dark:text-zinc-300'
                    }`}
                  >
                    <Grid3X3 className="h-3.5 w-3.5" />
                    <span>Khối pixel</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setRedactMode('blur')}
                    className={`min-h-[44px] inline-flex flex-col items-center justify-center gap-1 rounded-xl border px-2 py-1.5 text-[11px] font-medium transition ${
                      redactMode === 'blur'
                        ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                        : 'border-zinc-200 text-zinc-700 dark:border-zinc-800 dark:text-zinc-300'
                    }`}
                  >
                    <Droplets className="h-3.5 w-3.5" />
                    <span>Làm mờ</span>
                  </button>
                </div>
              </div>

              {draftRedactions.length > 0 && (
                <div className="space-y-2 border-t border-zinc-200 pt-3 dark:border-zinc-800">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-zinc-800 dark:text-zinc-200 tabular-nums">
                      Vùng đã che ({draftRedactions.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => pushSnapshot([], draftAnnotations)}
                      className="text-[11px] text-rose-600 hover:underline dark:text-rose-400"
                    >
                      Xóa tất cả
                    </button>
                  </div>
                  <div className="space-y-1 max-h-40 overflow-y-auto">
                    {draftRedactions.map((r, i) => (
                      <div
                        key={r.id}
                        onClick={() => setSelectedRedactionId(r.id)}
                        className={`flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-[11px] cursor-pointer tabular-nums ${
                          selectedRedactionId === r.id
                            ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/30'
                            : 'border-zinc-200 dark:border-zinc-800'
                        }`}
                      >
                        <span className="text-zinc-700 dark:text-zinc-300">
                          Vùng #{i + 1} ·{' '}
                          {r.mode === 'pixelate'
                            ? 'Khối pixel'
                            : r.mode === 'blur'
                              ? 'Làm mờ'
                              : 'Đen đặc'}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            removeRedaction(r.id);
                          }}
                          className="text-zinc-400 hover:text-rose-600"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  Kho Chữ ký & Con dấu
                </h3>
                <button
                  type="button"
                  onClick={onOpenSignatureModal}
                  className="min-h-[36px] inline-flex items-center gap-1 rounded-xl bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-700 transition"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Tạo mới
                </button>
              </div>

              {signatures.length === 0 ? (
                <div className="rounded-xl border border-dashed border-zinc-300 p-4 text-center text-xs text-zinc-500 space-y-2 dark:border-zinc-800">
                  <p>
                    Chưa có chữ ký nào. Nhấn <strong>Tạo mới</strong> để ký tay mượt (Bezier),
                    gõ tên tiếng Việt hoặc tải ảnh chữ ký trên giấy trắng tách nền PNG.
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  {signatures.map((sig) => (
                    <div
                      key={sig.id}
                      onClick={() => handlePlaceSignature(sig)}
                      className="group relative flex flex-col items-center rounded-xl border border-zinc-200 bg-zinc-50 p-2 cursor-pointer hover:border-indigo-600 transition dark:border-zinc-800 dark:bg-zinc-900"
                      title="Nhấn để chèn lên trang"
                    >
                      <div className="flex h-12 w-full items-center justify-center overflow-hidden rounded bg-white p-1">
                        <BlobImage
                          blob={sig.blob}
                          alt={sig.name}
                          className="max-h-full max-w-full object-contain"
                        />
                      </div>
                      <span className="mt-1 w-full truncate text-center text-[10px] font-medium text-zinc-700 dark:text-zinc-300">
                        {sig.name}
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void onDeleteSignature(sig.id);
                        }}
                        className="absolute right-1 top-1 hidden group-hover:flex h-5 w-5 items-center justify-center rounded-full bg-rose-600 text-white"
                        title="Xóa khỏi kho"
                      >
                        <Trash2 className="h-2.5 w-2.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {selectedAnn && (
                <div className="space-y-3 border-t border-zinc-200 pt-3 dark:border-zinc-800 tabular-nums">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    Thuộc tính chữ ký đang chọn
                  </h4>
                  <div className="space-y-1">
                    <div className="flex justify-between text-xs text-zinc-600 dark:text-zinc-300">
                      <span>Góc xoay</span>
                      <span>{selectedAnn.rotation}°</span>
                    </div>
                    <input
                      type="range"
                      min={-45}
                      max={45}
                      value={selectedAnn.rotation}
                      onChange={(e) => updateSelectedAnn({ rotation: Number(e.target.value) })}
                      className="w-full accent-indigo-600"
                    />
                  </div>
                  <div className="space-y-1">
                    <div className="flex justify-between text-xs text-zinc-600 dark:text-zinc-300">
                      <span>Độ đậm</span>
                      <span>{Math.round(selectedAnn.opacity * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={1}
                      step={0.05}
                      value={selectedAnn.opacity}
                      onChange={(e) => updateSelectedAnn({ opacity: Number(e.target.value) })}
                      className="w-full accent-indigo-600"
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </aside>
      </div>

      {/* STICKY BOTTOM ACTION BAR: Hoàn tác | Làm lại | Xóa tất cả | Hủy | Hoàn thành */}
      <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-200 bg-white/95 px-3 py-2 backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-950/95">
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={undoHistory.length === 0 || isFlattening}
            onClick={handleLocalUndo}
            className="min-h-[44px] md:min-h-[36px] min-w-[44px] md:min-w-0 inline-flex items-center justify-center gap-1 rounded-xl border border-zinc-200 bg-zinc-50 px-2.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-35 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
            title="Hoàn tác"
          >
            <Undo2 className="h-4 w-4 md:h-3.5 md:w-3.5" />
            <span className="hidden sm:inline">Hoàn tác</span>
          </button>

          <button
            type="button"
            disabled={redoHistory.length === 0 || isFlattening}
            onClick={handleLocalRedo}
            className="min-h-[44px] md:min-h-[36px] min-w-[44px] md:min-w-0 inline-flex items-center justify-center gap-1 rounded-xl border border-zinc-200 bg-zinc-50 px-2.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-35 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
            title="Làm lại"
          >
            <Redo2 className="h-4 w-4 md:h-3.5 md:w-3.5" />
            <span className="hidden sm:inline">Làm lại</span>
          </button>

          <button
            type="button"
            disabled={totalDraftCount === 0 || isFlattening}
            onClick={handleClearAll}
            className="min-h-[44px] md:min-h-[36px] min-w-[44px] md:min-w-0 inline-flex items-center justify-center gap-1 rounded-xl border border-rose-200 bg-rose-50 px-2.5 text-xs font-medium text-rose-700 hover:bg-rose-100 disabled:opacity-35 dark:border-rose-500/30 dark:bg-rose-950/40 dark:text-rose-300"
            title="Xóa tất cả"
          >
            <Trash2 className="h-4 w-4 md:h-3.5 md:w-3.5" />
            <span className="hidden sm:inline">Xóa tất cả</span>
          </button>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={isFlattening}
            onClick={() => {
              if (onCancel) onCancel();
              else onDone?.();
            }}
            className="min-h-[44px] md:min-h-[36px] rounded-xl border border-zinc-200 bg-white px-3.5 text-xs font-semibold text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
          >
            Hủy
          </button>

          <button
            type="button"
            disabled={isFlattening}
            onClick={() => void handleCommitAndFlatten()}
            className="min-h-[44px] md:min-h-[36px] inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-4 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50 shadow-xs transition"
          >
            {isFlattening ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Đang làm phẳng...</span>
              </>
            ) : (
              <>
                <Check className="h-4 w-4 md:h-3.5 md:w-3.5" />
                <span>Hoàn thành</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
