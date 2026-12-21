import React, { useMemo, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  EyeOff,
  Grid3X3,
  PenTool,
  Plus,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import type {
  PageAnnotation,
  RedactionRect,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';
import { createId } from '../db/scannerDb';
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
  onNavigatePage: (delta: number) => void;
}

type StudioTool = 'redact' | 'sign';

type DragOp =
  | { kind: 'draw-redact'; startX: number; startY: number; curX: number; curY: number }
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
  onNavigatePage,
}) => {
  const [tool, setTool] = useState<StudioTool>('redact');
  const [redactMode, setRedactMode] = useState<'blackout' | 'pixelate'>('blackout');
  const [selectedAnnId, setSelectedAnnId] = useState<string | null>(null);
  const [dragOp, setDragOp] = useState<DragOp | null>(null);

  const stageRef = useRef<HTMLDivElement | null>(null);

  const redactions = page.redactions ?? [];
  const annotations = page.annotations ?? [];
  const sigMap = useMemo(
    () => new Map(signatures.map((s) => [s.id, s])),
    [signatures]
  );

  const selectedAnn = annotations.find((a) => a.id === selectedAnnId) ?? null;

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
      return;
    }
    const pt = getNormPos(e);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragOp({
      kind: 'draw-redact',
      startX: pt.x,
      startY: pt.y,
      curX: pt.x,
      curY: pt.y,
    });
  };

  const handleStagePointerMove = (e: React.PointerEvent) => {
    if (!dragOp) return;
    const pt = getNormPos(e);
    if (!pt) return;

    if (dragOp.kind === 'draw-redact') {
      setDragOp({ ...dragOp, curX: pt.x, curY: pt.y });
    } else if (dragOp.kind === 'move-ann') {
      const dx = pt.x - dragOp.startX;
      const dy = pt.y - dragOp.startY;
      const next = annotations.map((a) =>
        a.id === dragOp.id
          ? {
              ...a,
              x: Math.max(0, Math.min(1 - a.width, dragOp.origX + dx)),
              y: Math.max(0, Math.min(1 - a.height, dragOp.origY + dy)),
            }
          : a
      );
      void onUpdatePage(page.id, { annotations: next });
    } else if (dragOp.kind === 'resize-ann') {
      const dx = pt.x - dragOp.startX;
      const aspect = dragOp.origW / Math.max(0.01, dragOp.origH);
      const nextW = Math.max(0.06, Math.min(0.85, dragOp.origW + dx));
      const nextH = Math.max(0.03, Math.min(0.6, nextW / aspect));
      const next = annotations.map((a) =>
        a.id === dragOp.id ? { ...a, width: nextW, height: nextH } : a
      );
      void onUpdatePage(page.id, { annotations: next });
    }
  };

  const handleStagePointerUp = () => {
    if (dragOp?.kind === 'draw-redact') {
      const x = Math.min(dragOp.startX, dragOp.curX);
      const y = Math.min(dragOp.startY, dragOp.curY);
      const width = Math.abs(dragOp.curX - dragOp.startX);
      const height = Math.abs(dragOp.curY - dragOp.startY);
      if (width >= 0.015 && height >= 0.01) {
        const newRect: RedactionRect = {
          id: createId('red'),
          x,
          y,
          width,
          height,
          mode: redactMode,
        };
        void onUpdatePage(page.id, { redactions: [...redactions, newRect] });
      }
    }
    setDragOp(null);
  };

  const handlePlaceSignature = (sig: SignatureAsset) => {
    const pageAspect = (page.width || 1200) / Math.max(1, page.height || 1600);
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
    void onUpdatePage(page.id, { annotations: [...annotations, newAnn] });
  };

  const updateSelectedAnn = (patch: Partial<PageAnnotation>) => {
    if (!selectedAnnId) return;
    const next = annotations.map((a) =>
      a.id === selectedAnnId ? { ...a, ...patch } : a
    );
    void onUpdatePage(page.id, { annotations: next });
  };

  const removeRedaction = (id: string) => {
    void onUpdatePage(page.id, {
      redactions: redactions.filter((r) => r.id !== id),
    });
  };

  const removeAnnotation = (id: string) => {
    if (selectedAnnId === id) setSelectedAnnId(null);
    void onUpdatePage(page.id, {
      annotations: annotations.filter((a) => a.id !== id),
    });
  };

  return (
    <div className="flex h-full flex-col lg:flex-row overflow-hidden">
      {/* Dot-Grid Interactive Page Canvas */}
      <div className="canvas-dot-grid relative flex flex-1 flex-col overflow-hidden">
        <div className="flex flex-1 items-center justify-center overflow-auto p-6 pb-24 select-none">
          <div
            ref={stageRef}
            onPointerDown={handleStagePointerDown}
            onPointerMove={handleStagePointerMove}
            onPointerUp={handleStagePointerUp}
            onPointerCancel={handleStagePointerUp}
            className={`relative inline-flex max-h-full max-w-full touch-none select-none ${
              tool === 'redact' ? 'cursor-crosshair' : 'cursor-default'
            }`}
          >
            <BlobImage
              blob={page.processedBlob}
              alt={`Biên tập trang ${pageNumber}`}
              draggable={false}
              className="max-h-[calc(100dvh-230px)] lg:max-h-[calc(100dvh-170px)] max-w-full rounded-[3px] bg-white object-contain shadow-md ring-1 ring-black/10 select-none"
            />

            {/* Rendered Redaction Boxes */}
            {redactions.map((rect) => (
              <div
                key={rect.id}
                style={{
                  left: `${rect.x * 100}%`,
                  top: `${rect.y * 100}%`,
                  width: `${rect.width * 100}%`,
                  height: `${rect.height * 100}%`,
                }}
                onPointerDown={(e) => e.stopPropagation()}
                className={`group absolute border border-rose-500/80 ${
                  rect.mode === 'pixelate'
                    ? 'bg-zinc-900/85 backdrop-blur-md'
                    : 'bg-black'
                }`}
              >
                <button
                  type="button"
                  onClick={() => removeRedaction(rect.id)}
                  className="absolute -right-2 -top-2 flex h-5 w-5 items-center justify-center rounded-full bg-rose-600 text-white opacity-100 sm:opacity-0 sm:group-hover:opacity-100 shadow transition"
                  title="Xóa vùng che mờ"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            ))}

            {/* Active Redaction Drag Preview */}
            {dragOp?.kind === 'draw-redact' && (
              <div
                style={{
                  left: `${Math.min(dragOp.startX, dragOp.curX) * 100}%`,
                  top: `${Math.min(dragOp.startY, dragOp.curY) * 100}%`,
                  width: `${Math.abs(dragOp.curX - dragOp.startX) * 100}%`,
                  height: `${Math.abs(dragOp.curY - dragOp.startY) * 100}%`,
                }}
                className="pointer-events-none absolute border-2 border-dashed border-rose-500 bg-black/75"
              />
            )}

            {/* Placed Interactive Signatures / Stamps */}
            {annotations.map((ann) => {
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
                    e.currentTarget.setPointerCapture(e.pointerId);
                    setDragOp({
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
                      ? 'ring-2 ring-indigo-600 bg-indigo-600/5'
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
                        className="absolute -right-2.5 -top-2.5 flex h-5 w-5 items-center justify-center rounded-full bg-rose-600 text-white shadow"
                        title="Xóa chữ ký khỏi trang"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          const pt = getNormPos(e);
                          if (!pt) return;
                          e.currentTarget.setPointerCapture(e.pointerId);
                          setDragOp({
                            kind: 'resize-ann',
                            id: ann.id,
                            startX: pt.x,
                            origW: ann.width,
                            origH: ann.height,
                          });
                        }}
                        className="absolute -bottom-5 -right-5 flex h-12 w-12 items-center justify-center touch-none cursor-nwse-resize"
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

        {/* Floating Glass Pill Toolbar */}
        <div className="pointer-events-none absolute bottom-4 inset-x-3 z-20 flex justify-center">
          <div className="studio-glass pointer-events-auto flex flex-wrap items-center gap-1 p-1.5 text-xs">
            <button
              type="button"
              onClick={() => setTool('redact')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 font-medium transition ${
                tool === 'redact'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10'
              }`}
            >
              <EyeOff className="h-3.5 w-3.5" />
              Che mờ thật ({redactions.length})
            </button>
            <button
              type="button"
              onClick={() => setTool('sign')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 font-medium transition ${
                tool === 'sign'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10'
              }`}
            >
              <PenTool className="h-3.5 w-3.5" />
              Chữ ký & Dấu ({annotations.length})
            </button>

            {totalPages > 1 && (
              <>
                <div className="mx-0.5 h-4 w-px bg-zinc-200 dark:bg-white/15" />
                <div className="flex items-center gap-0.5 tabular-nums">
                  <button
                    type="button"
                    disabled={pageNumber <= 1}
                    onClick={() => onNavigatePage(-1)}
                    className="rounded-xl p-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-white/10"
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>
                  <span className="px-1 text-[11px] font-medium text-zinc-700 dark:text-zinc-300">
                    {pageNumber}/{totalPages}
                  </span>
                  <button
                    type="button"
                    disabled={pageNumber >= totalPages}
                    onClick={() => onNavigatePage(1)}
                    className="rounded-xl p-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-white/10"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Right Inspector Panel */}
      <aside className="w-full lg:w-76 shrink-0 border-t lg:border-t-0 lg:border-l border-zinc-200 bg-white overflow-y-auto p-4 space-y-5 dark:border-zinc-800 dark:bg-zinc-950">
        {tool === 'redact' ? (
          <div className="space-y-4">
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3 text-xs space-y-1.5 dark:border-zinc-800 dark:bg-zinc-900/70">
              <div className="flex items-center gap-1.5 font-semibold text-zinc-900 dark:text-zinc-100">
                <ShieldAlert className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                True Pixel Redaction
              </div>
              <p className="text-[11px] text-zinc-500 dark:text-zinc-400 leading-relaxed">
                Kéo trực tiếp trên trang để che số CCCD, SĐT, chữ ký. Khi xuất PDF/ảnh, điểm
                ảnh gốc và lớp chữ OCR bên dưới sẽ bị xóa vĩnh viễn (không thể khôi phục).
              </p>
            </div>

            <div className="space-y-1.5">
              <label className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                Kiểu che mờ
              </label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setRedactMode('blackout')}
                  className={`inline-flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
                    redactMode === 'blackout'
                      ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                      : 'border-zinc-200 text-zinc-700 dark:border-zinc-800 dark:text-zinc-300'
                  }`}
                >
                  <EyeOff className="h-3.5 w-3.5" />
                  Đen đặc
                </button>
                <button
                  type="button"
                  onClick={() => setRedactMode('pixelate')}
                  className={`inline-flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
                    redactMode === 'pixelate'
                      ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                      : 'border-zinc-200 text-zinc-700 dark:border-zinc-800 dark:text-zinc-300'
                  }`}
                >
                  <Grid3X3 className="h-3.5 w-3.5" />
                  Khối pixel
                </button>
              </div>
            </div>

            {redactions.length > 0 && (
              <div className="space-y-2 border-t border-zinc-200 pt-3 dark:border-zinc-800">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-zinc-800 dark:text-zinc-200 tabular-nums">
                    Vùng đã che ({redactions.length})
                  </span>
                  <button
                    type="button"
                    onClick={() => void onUpdatePage(page.id, { redactions: [] })}
                    className="text-[11px] text-rose-600 hover:underline dark:text-rose-400"
                  >
                    Xóa tất cả
                  </button>
                </div>
                <div className="space-y-1">
                  {redactions.map((r, i) => (
                    <div
                      key={r.id}
                      className="flex items-center justify-between rounded-lg border border-zinc-200 px-2.5 py-1.5 text-[11px] dark:border-zinc-800 tabular-nums"
                    >
                      <span className="text-zinc-700 dark:text-zinc-300">
                        Vùng #{i + 1} · {r.mode === 'pixelate' ? 'Pixel' : 'Đen đặc'}
                      </span>
                      <button
                        type="button"
                        onClick={() => removeRedaction(r.id)}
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
            <div className="flex items-center justify-between">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                Kho Chữ ký & Con dấu
              </h3>
              <button
                type="button"
                onClick={onOpenSignatureModal}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-700"
              >
                <Plus className="h-3 w-3" />
                Tạo mới
              </button>
            </div>

            {signatures.length === 0 ? (
              <div className="rounded-xl border border-dashed border-zinc-300 p-4 text-center text-xs text-zinc-500 dark:border-zinc-800">
                Chưa có chữ ký nào. Nhấn <strong>Tạo mới</strong> để vẽ tay, gõ chữ hoặc tải
                ảnh chữ ký trên giấy trắng.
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

            {/* Selected Placed Annotation Properties */}
            {selectedAnn && (
              <div className="space-y-3 border-t border-zinc-200 pt-4 dark:border-zinc-800 tabular-nums">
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
  );
};

