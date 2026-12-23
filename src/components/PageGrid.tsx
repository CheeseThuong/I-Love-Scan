import React, { useMemo, useRef, useState } from 'react';
import {
  DndContext,
  DragOverlay,
  KeyboardSensor,
  MouseSensor,
  TouchSensor,
  closestCenter,
  useSensor,
  useSensors,
  type DragEndEvent,
  type DragStartEvent,
} from '@dnd-kit/core';
import {
  SortableContext,
  arrayMove,
  rectSortingStrategy,
  sortableKeyboardCoordinates,
  useSortable,
} from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import {
  Camera,
  Check,
  CopyPlus,
  CreditCard,
  Crop,
  Eye,
  EyeOff,
  FileDown,
  FileText,
  FileUp,
  GripVertical,
  PenTool,
  RefreshCw,
  RotateCw,
  ScanText,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import type { FilterMode, ScannerPage } from '../types/scanner';
import { triggerHaptic } from '../utils/canvasMemory';
import { BlobImage } from './BlobImage';

const FILTER_LABELS: Record<FilterMode, string> = {
  'auto-pro': 'Auto Pro',
  'magic-color': 'Magic v2',
  original: 'Gốc',
  'document-bw': 'B&W',
  grayscale: 'Xám',
  sharpen: 'Làm nét',
};

interface PageGridProps {
  pages: ScannerPage[];
  selectedPageIds: Set<string>;
  primaryPageId: string | null;
  pendingSkeletonCount: number;
  onCardClick: (pageId: string, index: number, e: React.MouseEvent) => void;
  onToggleCheckbox: (pageId: string, index: number) => void;
  onClearSelection: () => void;
  onSelectAll: () => void;
  onOpenQuickLook: (pageId: string) => void;
  onOpenCropEditor: (pageId: string) => void;
  onOpenAnnotateStudio: (pageId: string) => void;
  onOpenOcrSplit: (pageId: string) => void;
  onRotatePages: (pageIds: string[]) => void;
  onReprocessPages: (pageIds: string[]) => void;
  onBatchFilterPages: (pageIds: string[], filter: FilterMode) => void;
  onExtractSelectedPdf: (pageIds: string[]) => void;
  onDuplicatePages: (pageIds: string[]) => void;
  onComposeCccdSelected: (pageIds: [string, string]) => void;
  onDeletePages: (pageIds: string[]) => void;
  onOcrPages: (pageIds: string[]) => void;
  onReorderPages: (orderedIds: string[]) => void;
  onUploadClick: () => void;
  onOpenCamera: () => void;
  batchOcrRunning: boolean;
}

interface SortablePageCardProps {
  page: ScannerPage;
  index: number;
  isSelected: boolean;
  isPrimary: boolean;
  anySelected: boolean;
  selectionMode: boolean;
  onCardClick: (e: React.MouseEvent) => void;
  onLongPressSelect: () => void;
  onToggleCheckbox: () => void;
  onOpenQuickLook: () => void;
  onOpenCropEditor: () => void;
  onOpenAnnotateStudio: () => void;
  onOpenOcrSplit: () => void;
}

const SortablePageCard: React.FC<SortablePageCardProps> = ({
  page,
  index,
  isSelected,
  isPrimary,
  anySelected,
  selectionMode,
  onCardClick,
  onLongPressSelect,
  onToggleCheckbox,
  onOpenQuickLook,
  onOpenCropEditor,
  onOpenAnnotateStudio,
  onOpenOcrSplit,
}) => {
  const {
    attributes,
    listeners,
    setNodeRef,
    transform,
    transition,
    isDragging,
  } = useSortable({ id: page.id });

  const longPressTimerRef = useRef<number | null>(null);
  const longPressOriginRef = useRef<{ x: number; y: number } | null>(null);
  const longPressFiredRef = useRef(false);

  const cancelLongPress = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
    longPressOriginRef.current = null;
  };

  const handleTouchPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== 'touch') return;
    longPressFiredRef.current = false;
    longPressOriginRef.current = { x: e.clientX, y: e.clientY };
    longPressTimerRef.current = window.setTimeout(() => {
      longPressFiredRef.current = true;
      longPressTimerRef.current = null;
      triggerHaptic(15);
      onLongPressSelect();
    }, 350);
  };

  const handleTouchPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!longPressOriginRef.current) return;
    if (
      Math.hypot(
        e.clientX - longPressOriginRef.current.x,
        e.clientY - longPressOriginRef.current.y
      ) > 10
    ) {
      cancelLongPress();
    }
  };

  const style: React.CSSProperties = {
    transform: CSS.Transform.toString(transform),
    transition,
  };

  const hasOcr = Boolean(page.ocrResult?.fullText || page.editedText);
  const hasRedactions = Boolean(page.redactions && page.redactions.length > 0);
  const hasSignatures = Boolean(page.annotations && page.annotations.length > 0);

  return (
    <div
      ref={setNodeRef}
      style={style}
      onPointerDown={handleTouchPointerDown}
      onPointerMove={handleTouchPointerMove}
      onPointerUp={cancelLongPress}
      onPointerCancel={cancelLongPress}
      onClick={(e) => {
        if (longPressFiredRef.current) {
          longPressFiredRef.current = false;
          e.preventDefault();
          return;
        }
        if (selectionMode) {
          onToggleCheckbox();
          return;
        }
        onCardClick(e);
      }}
      onDoubleClick={(e) => {
        e.stopPropagation();
        onOpenQuickLook();
      }}
      className={`group relative flex flex-col select-none rounded-xl transition-all duration-150 ${
        isDragging
          ? 'opacity-30 scale-[0.98] ring-2 ring-dashed ring-indigo-600/70 bg-indigo-500/5'
          : ''
      }`}
    >
      {/* Document Paper Stage */}
      <div
        className={`relative aspect-[3/4] w-full overflow-hidden rounded-xl border p-2.5 flex items-center justify-center transition-all ${
          isSelected
            ? 'border-indigo-600 bg-indigo-600/[0.04] ring-2 ring-indigo-600/25 dark:border-indigo-500 dark:bg-indigo-500/10 dark:ring-indigo-500/30'
            : isPrimary
              ? 'border-zinc-300 bg-white/80 dark:border-zinc-700 dark:bg-zinc-900/70'
              : 'border-zinc-200/90 bg-white/75 hover:border-zinc-300 dark:border-zinc-800 dark:bg-zinc-900/60 dark:hover:border-zinc-700'
        }`}
      >
        {/* Crisp Paper Sheet Presentation */}
        <div className="relative flex h-full w-full items-center justify-center">
          <BlobImage
            blob={page.thumbnailBlob}
            blobId={page.thumbnailBlobId}
            lazy
            alt={`Trang ${index + 1}`}
            className="max-h-full max-w-full rounded-[3px] bg-white object-contain shadow-sm ring-1 ring-black/10 dark:ring-white/10"
          />
        </div>

        {/* Multi-Select Checkbox (Top-Left, 44x44px invisible touch hit area) */}
        <button
          type="button"
          onPointerDown={(e) => e.stopPropagation()}
          onClick={(e) => {
            e.stopPropagation();
            onToggleCheckbox();
          }}
          aria-label={`Chọn trang ${index + 1}`}
          className="absolute left-0 top-0 z-10 flex h-11 w-11 items-start justify-start p-2"
        >
          <span
            className={`flex h-6 w-6 items-center justify-center rounded-md border transition ${
              isSelected
                ? 'border-indigo-600 bg-indigo-600 text-white'
                : anySelected || selectionMode
                  ? 'border-zinc-400/80 bg-white/90 text-transparent hover:border-indigo-600 dark:border-zinc-600 dark:bg-zinc-900/90'
                  : 'border-zinc-300 bg-white/90 text-transparent opacity-100 sm:opacity-0 sm:group-hover:opacity-100 hover:border-indigo-600 dark:border-zinc-600 dark:bg-zinc-900/90'
            }`}
          >
            <Check className="h-3.5 w-3.5 stroke-[2.5]" />
          </span>
        </button>

        {/* Dedicated Touch & Mouse Drag Handle (avoids fighting vertical scroll on mobile!) */}
        <button
          type="button"
          {...attributes}
          {...listeners}
          onClick={(e) => e.stopPropagation()}
          className="absolute right-0 bottom-11 z-10 flex h-9 w-9 items-center justify-center rounded-lg text-zinc-500 hover:bg-white/80 hover:text-zinc-900 touch-none cursor-grab active:cursor-grabbing dark:text-zinc-400 dark:hover:bg-zinc-900/80"
          aria-label={`Kéo sắp xếp trang ${index + 1}`}
          title="Kéo để đổi vị trí trang"
        >
          <GripVertical className="h-4 w-4" />
        </button>

        {/* Subtle Status Indicator (Top-Right) */}
        <div className="pointer-events-none absolute right-2 top-2 flex items-center gap-1">
          {page.pageKind === 'cccd' && (
            <span
              className="rounded-md bg-cyan-600/90 px-1.5 py-0.5 text-[10px] font-semibold text-white backdrop-blur-sm"
              title="Trang ghép CCCD 2 mặt chỉnh độc lập"
            >
              CCCD
            </span>
          )}
          {hasRedactions && (
            <span
              className="rounded-md bg-rose-600/90 p-1 text-white backdrop-blur-sm"
              title="Có vùng che mờ vĩnh viễn"
            >
              <EyeOff className="h-2.5 w-2.5" />
            </span>
          )}
          {hasSignatures && (
            <span
              className="rounded-md bg-indigo-600/90 p-1 text-white backdrop-blur-sm"
              title="Đã chèn chữ ký / con dấu"
            >
              <PenTool className="h-2.5 w-2.5" />
            </span>
          )}
          {hasOcr && (
            <span className="rounded-md bg-zinc-900/80 px-1.5 py-0.5 text-[10px] font-medium text-white backdrop-blur-sm dark:bg-zinc-100/90 dark:text-zinc-900">
              OCR
            </span>
          )}
          <span className="rounded-md bg-white/85 px-1.5 py-0.5 text-[10px] font-medium text-zinc-700 ring-1 ring-zinc-200/80 backdrop-blur-sm dark:bg-zinc-900/80 dark:text-zinc-300 dark:ring-white/10">
            {FILTER_LABELS[page.filter]}
          </span>
        </div>

        {/* Subtle Hover Floating Pill Actions (Bottom Center) */}
        <div
          onPointerDown={(e) => e.stopPropagation()}
          className="absolute inset-x-2 bottom-2 flex items-center justify-center gap-0.5 rounded-xl border border-zinc-200/80 bg-white/90 p-1 opacity-100 sm:opacity-0 sm:group-hover:opacity-100 transition backdrop-blur-md shadow-sm dark:border-white/15 dark:bg-zinc-900/90"
        >
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onOpenQuickLook();
            }}
            className="flex items-center justify-center rounded-lg p-1.5 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white transition"
            title="Xem nhanh (Space / Double-Click)"
          >
            <Eye className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onOpenCropEditor();
            }}
            className="flex flex-1 items-center justify-center gap-1 rounded-lg px-1.5 py-1 text-[11px] font-medium text-zinc-700 hover:bg-indigo-600 hover:text-white dark:text-zinc-200 transition"
            title="Chỉnh sửa 4 góc & Bộ lọc"
          >
            <Crop className="h-3.5 w-3.5" />
            <span>Sửa</span>
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onOpenAnnotateStudio();
            }}
            className="flex items-center justify-center rounded-lg p-1.5 text-zinc-600 hover:bg-indigo-600 hover:text-white dark:text-zinc-300 transition"
            title="Che mờ thật & Chèn chữ ký"
          >
            <PenTool className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onOpenOcrSplit();
            }}
            className="flex items-center justify-center rounded-lg p-1.5 text-zinc-600 hover:bg-indigo-600 hover:text-white dark:text-zinc-300 transition"
            title="Nhận diện OCR"
          >
            <ScanText className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Minimal Apple Preview Metadata Caption + Smart Merge Source Tag */}
      <div className="mt-1.5 flex items-center justify-between gap-1 px-1 text-[11px] tabular-nums">
        <span
          className={`truncate font-medium ${
            isSelected
              ? 'text-indigo-600 dark:text-indigo-400'
              : 'text-zinc-700 dark:text-zinc-300'
          }`}
          title={page.sourceLabel}
        >
          Tr.{index + 1}
          {page.sourceLabel ? (
            <span className="ml-1 font-normal text-zinc-400">· {page.sourceLabel}</span>
          ) : null}
        </span>
        <span className="shrink-0 text-zinc-500 dark:text-zinc-500">
          {page.width}×{page.height}
        </span>
      </div>
    </div>
  );
};

export const PageGrid: React.FC<PageGridProps> = ({
  pages,
  selectedPageIds,
  primaryPageId,
  pendingSkeletonCount,
  onCardClick,
  onToggleCheckbox,
  onClearSelection,
  onSelectAll,
  onOpenQuickLook,
  onOpenCropEditor,
  onOpenAnnotateStudio,
  onOpenOcrSplit,
  onRotatePages,
  onReprocessPages,
  onBatchFilterPages,
  onExtractSelectedPdf,
  onDuplicatePages,
  onComposeCccdSelected,
  onDeletePages,
  onOcrPages,
  onReorderPages,
  onUploadClick,
  onOpenCamera,
  batchOcrRunning,
}) => {
  const [activeDragId, setActiveDragId] = useState<string | null>(null);
  const [filterMenuOpen, setFilterMenuOpen] = useState(false);
  const [selectionMode, setSelectionMode] = useState(false);

  // Separate MouseSensor & TouchSensor (delay 220ms, tolerance 8px) so mobile scroll never fights drag
  const sensors = useSensors(
    useSensor(MouseSensor, {
      activationConstraint: { distance: 6 },
    }),
    useSensor(TouchSensor, {
      activationConstraint: { delay: 220, tolerance: 8 },
    }),
    useSensor(KeyboardSensor, {
      coordinateGetter: sortableKeyboardCoordinates,
    })
  );

  const pageIds = useMemo(() => pages.map((p) => p.id), [pages]);
  const activeDragIndex = activeDragId ? pages.findIndex((p) => p.id === activeDragId) : -1;
  const activeDragPage = activeDragIndex >= 0 ? pages[activeDragIndex] : null;
  const selectedIdsArray = useMemo(() => Array.from(selectedPageIds), [selectedPageIds]);
  const selectedCount = selectedIdsArray.length;

  const handleDragStart = (event: DragStartEvent) => {
    setActiveDragId(String(event.active.id));
  };

  const handleDragEnd = (event: DragEndEvent) => {
    const { active, over } = event;
    setActiveDragId(null);
    if (!over || active.id === over.id) return;
    const oldIdx = pages.findIndex((p) => p.id === active.id);
    const newIdx = pages.findIndex((p) => p.id === over.id);
    if (oldIdx !== -1 && newIdx !== -1) {
      const reordered = arrayMove(pages, oldIdx, newIdx);
      onReorderPages(reordered.map((p) => p.id));
    }
  };

  if (pages.length === 0 && pendingSkeletonCount === 0) {
    return (
      <div className="canvas-dot-grid flex h-full flex-col items-center justify-center px-4 py-10">
        <div className="w-full max-w-lg rounded-2xl border border-dashed border-zinc-300 bg-white/90 p-8 text-center backdrop-blur-sm dark:border-zinc-800 dark:bg-zinc-900/80">
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:bg-indigo-500/15 dark:text-indigo-400">
            <FileUp className="h-6 w-6" />
          </div>
          <h2 className="text-lg font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
            Bắt đầu quét tài liệu
          </h2>
          <p className="mt-1.5 text-sm text-zinc-500 dark:text-zinc-400 leading-relaxed">
            Kéo thả ảnh (JPG, PNG, WebP) hoặc tệp PDF nhiều trang vào đây, hay mở Camera AI
            chụp hàng loạt. Xử lý 100% offline trên trình duyệt.
          </p>

          <div className="mt-6 flex flex-col sm:flex-row items-center justify-center gap-2.5">
            <button
              type="button"
              onClick={onOpenCamera}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 transition"
            >
              <Camera className="h-4 w-4" />
              Mở Camera AI
            </button>
            <button
              type="button"
              onClick={onUploadClick}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 rounded-xl border border-zinc-200 bg-white px-4 py-2.5 text-sm font-medium text-zinc-800 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700/80 transition"
            >
              <FileUp className="h-4 w-4" />
              Chọn ảnh hoặc PDF
            </button>
          </div>

          <div className="mt-6 grid grid-cols-3 gap-2 border-t border-zinc-200/80 pt-4 text-[11px] text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
            <div className="flex flex-col items-center gap-1">
              <Sparkles className="h-4 w-4 text-zinc-400 dark:text-zinc-500" />
              <span>ONNX + OpenCV</span>
            </div>
            <div className="flex flex-col items-center gap-1">
              <ScanText className="h-4 w-4 text-zinc-400 dark:text-zinc-500" />
              <span>OCR Việt · Anh</span>
            </div>
            <div className="flex flex-col items-center gap-1">
              <FileText className="h-4 w-4 text-zinc-400 dark:text-zinc-500" />
              <span>Searchable PDF</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="canvas-dot-grid relative flex h-full flex-col overflow-hidden">
      {/* Minimal Studio Sub-Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200/80 bg-white/80 px-4 py-2 backdrop-blur-md dark:border-zinc-800/80 dark:bg-zinc-950/70">
        <div className="flex items-center gap-2.5 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
          <span className="font-semibold text-zinc-900 dark:text-zinc-100">
            {pages.length} trang
          </span>
          <span className="hidden md:inline text-zinc-300 dark:text-zinc-700">|</span>
          <span className="hidden md:inline">
            Kéo thả sắp xếp · Shift+Click chọn khoảng · Space xem nhanh
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {pages.length > 0 && !selectionMode && selectedCount === 0 && (
            <button
              type="button"
              onClick={() => setSelectionMode(true)}
              className="min-h-[44px] md:min-h-0 rounded-xl md:rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-semibold text-zinc-700 hover:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 transition"
            >
              Chọn
            </button>
          )}

          {pages.length > 0 && (selectionMode || selectedCount > 0) && (
            <span className="inline-flex items-center rounded-lg bg-indigo-600/10 px-2.5 py-1 text-xs font-semibold text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300 tabular-nums">
              Đã chọn {selectedCount}
            </span>
          )}

          {pages.length > 0 && (
            <button
              type="button"
              onClick={selectedCount === pages.length ? onClearSelection : onSelectAll}
              className="hidden sm:inline-flex rounded-lg px-2.5 py-1.5 text-xs font-medium text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100 transition"
            >
              {selectedCount === pages.length ? 'Bỏ chọn tất cả' : 'Chọn tất cả'}
            </button>
          )}

          <button
            type="button"
            disabled={pages.length === 0}
            onClick={() => onReprocessPages(pageIds)}
            className="inline-flex min-h-[44px] md:min-h-0 items-center gap-1.5 rounded-xl md:rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
            title="Chạy lại Flatbed Vision v4 (Full-Res + Cân phẳng + Auto Pro Khử chói) từ ảnh gốc cho mọi trang"
          >
            <RefreshCw className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            <span className="hidden sm:inline">Xử lý lại</span>
          </button>

          <button
            type="button"
            disabled={batchOcrRunning || pages.length === 0}
            onClick={() => onOcrPages(pageIds)}
            className="hidden md:inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
          >
            <ScanText className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            {batchOcrRunning ? 'Đang OCR...' : 'OCR tất cả'}
          </button>

          <button
            type="button"
            onClick={onUploadClick}
            className="inline-flex min-h-[44px] md:min-h-0 items-center gap-1.5 rounded-xl md:rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 transition"
          >
            <FileUp className="h-3.5 w-3.5" />
            <span>Thêm</span>
          </button>
        </div>
      </div>

      {/* Sortable Document Grid with Lazy IntersectionObserver Thumbnails */}
      <div
        className="flex-1 overflow-y-auto p-4 lg:p-6 pb-28"
        onClick={(e) => {
          if (e.target === e.currentTarget && selectedCount > 0) {
            onClearSelection();
          }
        }}
      >
        <DndContext
          sensors={sensors}
          collisionDetection={closestCenter}
          onDragStart={handleDragStart}
          onDragEnd={handleDragEnd}
          onDragCancel={() => setActiveDragId(null)}
        >
          <SortableContext items={pageIds} strategy={rectSortingStrategy}>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6">
              {pages.map((page, index) => (
                <SortablePageCard
                  key={page.id}
                  page={page}
                  index={index}
                  isSelected={selectedPageIds.has(page.id)}
                  isPrimary={primaryPageId === page.id}
                  anySelected={selectedCount > 0}
                  selectionMode={selectionMode}
                  onCardClick={(e) => onCardClick(page.id, index, e)}
                  onLongPressSelect={() => {
                    setSelectionMode(true);
                    if (!selectedPageIds.has(page.id)) {
                      onToggleCheckbox(page.id, index);
                    }
                  }}
                  onToggleCheckbox={() => onToggleCheckbox(page.id, index)}
                  onOpenQuickLook={() => onOpenQuickLook(page.id)}
                  onOpenCropEditor={() => onOpenCropEditor(page.id)}
                  onOpenAnnotateStudio={() => onOpenAnnotateStudio(page.id)}
                  onOpenOcrSplit={() => onOpenOcrSplit(page.id)}
                />
              ))}

              {/* Skeleton Loaders while PDF pages or Batch photos are rendering */}
              {Array.from({ length: pendingSkeletonCount }).map((_, idx) => (
                <div key={`skel-${idx}`} className="flex flex-col">
                  <div className="aspect-[3/4] w-full rounded-xl border border-zinc-200/80 bg-white/80 p-3 dark:border-zinc-800 dark:bg-zinc-900/70">
                    <div className="flex h-full w-full flex-col justify-between rounded-md bg-zinc-200/75 p-3 animate-pulse dark:bg-zinc-800/80">
                      <div className="space-y-2">
                        <div className="h-2.5 w-3/4 rounded bg-zinc-300 dark:bg-zinc-700" />
                        <div className="h-2 w-full rounded bg-zinc-300/80 dark:bg-zinc-700/80" />
                        <div className="h-2 w-5/6 rounded bg-zinc-300/80 dark:bg-zinc-700/80" />
                      </div>
                      <div className="space-y-1.5">
                        <div className="h-2 w-2/3 rounded bg-zinc-300/70 dark:bg-zinc-700/70" />
                        <div className="h-2 w-1/2 rounded bg-zinc-300/70 dark:bg-zinc-700/70" />
                      </div>
                    </div>
                  </div>
                  <div className="mt-2 flex items-center justify-between px-1">
                    <div className="h-3 w-12 animate-pulse rounded bg-zinc-200 dark:bg-zinc-800" />
                    <div className="h-3 w-14 animate-pulse rounded bg-zinc-200 dark:bg-zinc-800" />
                  </div>
                </div>
              ))}
            </div>
          </SortableContext>

          {/* Smooth Floating Drag Ghost Overlay */}
          <DragOverlay adjustScale={false} dropAnimation={{ duration: 180, easing: 'cubic-bezier(0.2, 0, 0, 1)' }}>
            {activeDragPage ? (
              <div className="w-44 rounded-xl border-2 border-indigo-600 bg-white/95 p-2.5 shadow-xl backdrop-blur-md dark:bg-zinc-900/95">
                <div className="aspect-[3/4] flex items-center justify-center overflow-hidden rounded">
                  <BlobImage
                    blob={activeDragPage.thumbnailBlob}
                    blobId={activeDragPage.thumbnailBlobId}
                    alt={`Đang kéo trang ${activeDragIndex + 1}`}
                    className="max-h-full max-w-full rounded-[3px] object-contain"
                  />
                </div>
                <div className="mt-1.5 flex items-center justify-between text-[11px] font-medium text-indigo-600 dark:text-indigo-400 tabular-nums">
                  <span>Trang {activeDragIndex + 1}</span>
                  <span>
                    {activeDragPage.width}×{activeDragPage.height}
                  </span>
                </div>
              </div>
            ) : null}
          </DragOverlay>
        </DndContext>
      </div>

      {/* Sliding Floating Bulk Action Bar (visible in multi-select mode or when >= 1 page selected) */}
      {(selectedCount > 0 || selectionMode) && (
        <div
          style={{ bottom: 'calc(76px + env(safe-area-inset-bottom, 0px))' }}
          className="pointer-events-none fixed md:!bottom-6 inset-x-0 z-30 flex justify-center px-2.5"
        >
          <div className="studio-glass pointer-events-auto relative flex flex-wrap items-center justify-center gap-1 px-2.5 py-2 shadow-lg max-w-full">
            <button
              type="button"
              onClick={selectedCount === pages.length ? onClearSelection : onSelectAll}
              className="min-h-[44px] md:min-h-0 rounded-xl px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-50 dark:text-indigo-300 dark:hover:bg-indigo-500/15 tabular-nums transition"
            >
              {selectedCount === pages.length ? 'Bỏ hết' : `Chọn tất cả (${selectedCount})`}
            </button>

            <div className="h-4 w-px bg-zinc-200 dark:bg-white/15" />

            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={() => onRotatePages(selectedIdsArray)}
              className="inline-flex min-h-[44px] min-w-[44px] md:min-h-0 md:min-w-0 items-center justify-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:text-zinc-200 dark:hover:bg-white/10 transition"
              title="Xoay hàng loạt 90° (R)"
            >
              <RotateCw className="h-4 w-4 md:h-3.5 md:w-3.5" />
              <span className="hidden md:inline">Xoay</span>
            </button>

            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={() => onReprocessPages(selectedIdsArray)}
              className="inline-flex min-h-[44px] min-w-[44px] md:min-h-0 md:min-w-0 items-center justify-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-50 disabled:opacity-40 dark:text-indigo-300 dark:hover:bg-indigo-500/15 transition"
              title="Xử lý lại trang chọn từ ảnh gốc bằng Flatbed v4 (Auto Pro)"
            >
              <RefreshCw className="h-4 w-4 md:h-3.5 md:w-3.5" />
              <span className="hidden md:inline">Xử lý lại</span>
            </button>

            {/* Batch Filter Popover */}
            <div className="relative">
              <button
                type="button"
                disabled={selectedCount === 0}
                onClick={() => setFilterMenuOpen((v) => !v)}
                className={`inline-flex min-h-[44px] min-w-[44px] md:min-h-0 md:min-w-0 items-center justify-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium disabled:opacity-40 transition ${
                  filterMenuOpen
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10'
                }`}
                title="Áp bộ lọc hàng loạt"
              >
                <Wand2 className="h-4 w-4 md:h-3.5 md:w-3.5" />
                <span className="hidden md:inline">Bộ lọc</span>
              </button>
              {filterMenuOpen && (
                <div className="studio-glass absolute bottom-full left-1/2 mb-2 w-48 -translate-x-1/2 p-1 shadow-xl">
                  {(
                    [
                      ['auto-pro', 'Tự động (Auto Pro)'],
                      ['magic-color', 'Magic Color v2'],
                      ['original', 'Gốc (Đã căn phẳng)'],
                      ['document-bw', 'Đen trắng (Sauvola)'],
                      ['grayscale', 'Thang xám'],
                    ] as Array<[FilterMode, string]>
                  ).map(([fid, flabel]) => (
                    <button
                      key={fid}
                      type="button"
                      onClick={() => {
                        setFilterMenuOpen(false);
                        onBatchFilterPages(selectedIdsArray, fid);
                      }}
                      className="block w-full min-h-[40px] rounded-lg px-2.5 py-1.5 text-left text-xs font-medium text-zinc-700 hover:bg-indigo-600 hover:text-white dark:text-zinc-200 transition"
                    >
                      {flabel}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={() => onExtractSelectedPdf(selectedIdsArray)}
              className="inline-flex min-h-[44px] min-w-[44px] md:min-h-0 md:min-w-0 items-center justify-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:text-zinc-200 dark:hover:bg-white/10 transition"
              title="Trích xuất các trang đang chọn thành PDF mới"
            >
              <FileDown className="h-4 w-4 md:h-3.5 md:w-3.5 text-indigo-600 dark:text-indigo-400" />
              <span className="hidden md:inline">Xuất PDF</span>
            </button>

            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={() => onDuplicatePages(selectedIdsArray)}
              className="hidden sm:inline-flex items-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:text-zinc-200 dark:hover:bg-white/10 transition"
              title="Nhân bản trang chọn"
            >
              <CopyPlus className="h-3.5 w-3.5" />
              <span className="hidden md:inline">Nhân bản</span>
            </button>

            {selectedCount === 2 && (
              <button
                type="button"
                onClick={() =>
                  onComposeCccdSelected([selectedIdsArray[0], selectedIdsArray[1]])
                }
                className="inline-flex min-h-[44px] md:min-h-0 items-center gap-1 rounded-xl bg-indigo-600/10 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-600 hover:text-white dark:bg-indigo-500/20 dark:text-indigo-300 transition"
                title="Ghép 2 trang đã chọn thành 1 trang A4 CCCD"
              >
                <CreditCard className="h-3.5 w-3.5" />
                <span>Ghép CCCD A4</span>
              </button>
            )}

            <button
              type="button"
              disabled={batchOcrRunning || selectedCount === 0}
              onClick={() => onOcrPages(selectedIdsArray)}
              className="hidden sm:inline-flex items-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:text-zinc-200 dark:hover:bg-white/10 transition"
              title="Chạy OCR cho các trang đang chọn"
            >
              <ScanText className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">OCR</span>
            </button>

            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={() => onDeletePages(selectedIdsArray)}
              className="inline-flex min-h-[44px] min-w-[44px] md:min-h-0 md:min-w-0 items-center justify-center gap-1 rounded-xl px-2 py-1.5 text-xs font-medium text-rose-600 hover:bg-rose-50 disabled:opacity-40 dark:text-rose-400 dark:hover:bg-rose-500/15 transition"
              title="Xóa trang chọn (Delete)"
            >
              <Trash2 className="h-4 w-4 md:h-3.5 md:w-3.5" />
              <span className="hidden sm:inline">Xóa</span>
            </button>

            <div className="h-4 w-px bg-zinc-200 dark:bg-white/15" />

            <button
              type="button"
              onClick={() => {
                setFilterMenuOpen(false);
                setSelectionMode(false);
                onClearSelection();
              }}
              className="inline-flex min-h-[44px] min-w-[52px] md:min-h-0 items-center justify-center rounded-xl bg-zinc-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-zinc-800 dark:bg-white dark:text-zinc-900 transition"
              title="Thoát chế độ chọn (Esc)"
            >
              <X className="h-3.5 w-3.5 mr-1 md:hidden" />
              <span>Xong</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
