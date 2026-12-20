import React, { useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  CheckCircle2,
  Crop,
  FileText,
  FileUp,
  GripVertical,
  RotateCw,
  ScanText,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type { FilterMode, ScannerPage } from '../types/scanner';
import { BlobImage } from './BlobImage';

const FILTER_LABELS: Record<FilterMode, string> = {
  original: 'Gốc',
  'magic-color': 'Magic Color',
  'document-bw': 'Văn bản B&W',
  grayscale: 'Thang xám',
  sharpen: 'Làm nét',
};

interface PageGridProps {
  pages: ScannerPage[];
  selectedPageId: string | null;
  onSelectPage: (pageId: string) => void;
  onOpenCropEditor: (pageId: string) => void;
  onOpenOcrSplit: (pageId: string) => void;
  onRotatePage: (page: ScannerPage) => void;
  onDeletePage: (pageId: string) => void;
  onReorderPages: (orderedIds: string[]) => void;
  onUploadClick: () => void;
  onOpenCamera: () => void;
  onBatchOcr: () => void;
  batchOcrRunning: boolean;
}

export const PageGrid: React.FC<PageGridProps> = ({
  pages,
  selectedPageId,
  onSelectPage,
  onOpenCropEditor,
  onOpenOcrSplit,
  onRotatePage,
  onDeletePage,
  onReorderPages,
  onUploadClick,
  onOpenCamera,
  onBatchOcr,
  batchOcrRunning,
}) => {
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const [dragOverId, setDragOverId] = useState<string | null>(null);

  const movePage = (fromIdx: number, toIdx: number) => {
    if (toIdx < 0 || toIdx >= pages.length || fromIdx === toIdx) return;
    const next = [...pages];
    const [moved] = next.splice(fromIdx, 1);
    next.splice(toIdx, 0, moved);
    onReorderPages(next.map((p) => p.id));
  };

  const handleDropOnCard = (targetId: string) => {
    if (!draggedId || draggedId === targetId) {
      setDraggedId(null);
      setDragOverId(null);
      return;
    }
    const fromIdx = pages.findIndex((p) => p.id === draggedId);
    const toIdx = pages.findIndex((p) => p.id === targetId);
    if (fromIdx !== -1 && toIdx !== -1) {
      movePage(fromIdx, toIdx);
    }
    setDraggedId(null);
    setDragOverId(null);
  };

  if (pages.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-4 py-10">
        <div className="w-full max-w-xl rounded-3xl border-2 border-dashed border-slate-700/80 bg-slate-900/50 p-8 text-center shadow-2xl">
          <div className="mx-auto mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-indigo-500/15 text-indigo-400 ring-1 ring-indigo-500/30">
            <FileUp className="h-8 w-8" />
          </div>
          <h2 className="text-xl font-bold text-white">
            Bắt đầu quét tài liệu thông minh
          </h2>
          <p className="mt-2 text-sm text-slate-400 leading-relaxed">
            Kéo & thả nhiều ảnh (<span className="text-slate-200">JPG, PNG, WebP</span>) hoặc
            tệp <span className="text-slate-200">PDF nhiều trang</span> vào bất cứ đâu trên màn
            hình, hoặc mở Camera chụp hàng loạt. 100% xử lý offline trên trình duyệt.
          </p>

          <div className="mt-6 flex flex-col sm:flex-row items-center justify-center gap-3">
            <button
              type="button"
              onClick={onOpenCamera}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-950/60 hover:bg-indigo-500 transition"
            >
              <Camera className="h-4 w-4" />
              Mở Camera chụp hàng loạt
            </button>
            <button
              type="button"
              onClick={onUploadClick}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 rounded-xl bg-slate-800 px-5 py-3 text-sm font-semibold text-slate-100 ring-1 ring-slate-700 hover:bg-slate-700 transition"
            >
              <FileUp className="h-4 w-4" />
              Chọn ảnh hoặc PDF
            </button>
          </div>

          <div className="mt-6 grid grid-cols-3 gap-2 border-t border-slate-800 pt-5 text-[11px] text-slate-400">
            <div className="flex flex-col items-center gap-1">
              <Sparkles className="h-4 w-4 text-cyan-400" />
              <span>AI ONNX + OpenCV</span>
            </div>
            <div className="flex flex-col items-center gap-1">
              <ScanText className="h-4 w-4 text-emerald-400" />
              <span>OCR Việt + Anh</span>
            </div>
            <div className="flex flex-col items-center gap-1">
              <FileText className="h-4 w-4 text-indigo-400" />
              <span>Searchable PDF & Word</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      {/* Grid Action Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-900/40 px-4 py-2.5">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span className="font-semibold text-slate-200">{pages.length} trang</span>
          <span className="hidden sm:inline">•</span>
          <span className="hidden sm:inline">
            Kéo thả thẻ trang để sắp xếp lại thứ tự xuất PDF / Word
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={batchOcrRunning}
            onClick={onBatchOcr}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600/20 px-3 py-1.5 text-xs font-medium text-emerald-300 ring-1 ring-emerald-500/30 hover:bg-emerald-600/30 disabled:opacity-50 transition"
          >
            <ScanText className="h-3.5 w-3.5" />
            {batchOcrRunning ? 'Đang chạy OCR...' : 'OCR tất cả trang'}
          </button>

          <button
            type="button"
            onClick={onUploadClick}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 ring-1 ring-slate-700 hover:bg-slate-700 transition"
          >
            <FileUp className="h-3.5 w-3.5" />
            Thêm ảnh / PDF
          </button>
        </div>
      </div>

      {/* Responsive Reorderable Page Grid */}
      <div className="flex-1 overflow-y-auto p-4">
        <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-3 xl:grid-cols-4 2xl:grid-cols-5">
          {pages.map((page, index) => {
            const isSelected = page.id === selectedPageId;
            const isDragTarget = dragOverId === page.id && draggedId !== page.id;
            const hasOcr = Boolean(page.ocrResult?.fullText || page.editedText);

            return (
              <div
                key={page.id}
                draggable
                onDragStart={() => setDraggedId(page.id)}
                onDragOver={(e) => {
                  e.preventDefault();
                  if (draggedId && draggedId !== page.id) {
                    setDragOverId(page.id);
                  }
                }}
                onDragLeave={() => {
                  if (dragOverId === page.id) setDragOverId(null);
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  handleDropOnCard(page.id);
                }}
                onDragEnd={() => {
                  setDraggedId(null);
                  setDragOverId(null);
                }}
                onClick={() => onSelectPage(page.id)}
                className={`group relative flex flex-col overflow-hidden rounded-2xl border bg-slate-900/80 transition cursor-pointer ${
                  isDragTarget
                    ? 'border-cyan-400 ring-2 ring-cyan-400/40 scale-[1.01]'
                    : isSelected
                      ? 'border-indigo-500 ring-2 ring-indigo-500/35'
                      : 'border-slate-800 hover:border-slate-700'
                }`}
              >
                {/* Preview Container */}
                <div className="relative aspect-[3/4] w-full overflow-hidden bg-slate-950 flex items-center justify-center p-2">
                  <BlobImage
                    blob={page.thumbnailBlob}
                    alt={`Trang ${index + 1}`}
                    className="max-h-full max-w-full rounded object-contain shadow-md"
                  />

                  {/* Top-left order & drag badge */}
                  <div className="absolute left-2 top-2 flex items-center gap-1 rounded-lg bg-slate-950/85 px-2 py-0.5 text-[11px] font-bold text-white ring-1 ring-white/10 backdrop-blur-sm">
                    <GripVertical className="h-3 w-3 text-slate-400 hidden sm:inline" />
                    <span>{index + 1}</span>
                  </div>

                  {/* Top-right status badges */}
                  <div className="absolute right-2 top-2 flex flex-col items-end gap-1">
                    {hasOcr && (
                      <span
                        className="inline-flex items-center gap-1 rounded-md bg-emerald-500/90 px-1.5 py-0.5 text-[10px] font-semibold text-slate-950 shadow"
                        title={`Đã nhận diện OCR (${page.ocrResult?.words.length ?? 0} từ)`}
                      >
                        <CheckCircle2 className="h-3 w-3" />
                        OCR
                      </span>
                    )}
                    <span className="rounded-md bg-slate-950/80 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300 ring-1 ring-white/10">
                      {FILTER_LABELS[page.filter]}
                    </span>
                  </div>

                  {/* Quick Hover Actions on Desktop */}
                  <div className="absolute inset-x-2 bottom-2 flex items-center justify-between gap-1 rounded-xl bg-slate-950/90 p-1 opacity-100 sm:opacity-0 sm:group-hover:opacity-100 transition backdrop-blur-md ring-1 ring-white/10">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenCropEditor(page.id);
                      }}
                      className="flex flex-1 items-center justify-center gap-1 rounded-lg py-1.5 text-[11px] font-medium text-slate-200 hover:bg-indigo-600 hover:text-white transition"
                      title="Chỉnh 4 góc & Bộ lọc"
                    >
                      <Crop className="h-3.5 w-3.5" />
                      <span className="hidden md:inline">Cắt</span>
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenOcrSplit(page.id);
                      }}
                      className="flex flex-1 items-center justify-center gap-1 rounded-lg py-1.5 text-[11px] font-medium text-slate-200 hover:bg-emerald-600 hover:text-white transition"
                      title="Mở OCR chia đôi"
                    >
                      <ScanText className="h-3.5 w-3.5" />
                      <span className="hidden md:inline">OCR</span>
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onRotatePage(page);
                      }}
                      className="flex items-center justify-center rounded-lg p-1.5 text-slate-300 hover:bg-slate-800 hover:text-white transition"
                      title="Xoay 90°"
                    >
                      <RotateCw className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeletePage(page.id);
                      }}
                      className="flex items-center justify-center rounded-lg p-1.5 text-rose-400 hover:bg-rose-600 hover:text-white transition"
                      title="Xóa trang"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Card Footer: Metadata & Reorder arrows */}
                <div className="flex items-center justify-between border-t border-slate-800/80 px-2.5 py-2 text-[11px] text-slate-400">
                  <div className="truncate">
                    <span className="text-slate-300 font-medium">
                      {page.width}×{page.height}
                    </span>
                    <span className="ml-1.5 text-[10px] text-slate-500">
                      {page.detectionMethod === 'onnx+opencv'
                        ? 'AI+CV'
                        : page.detectionMethod === 'onnx-seg'
                          ? 'AI Seg'
                          : page.detectionMethod === 'onnx'
                            ? 'AI'
                            : page.detectionMethod === 'opencv'
                              ? 'CV'
                              : 'Full'}
                    </span>
                  </div>

                  <div className="flex items-center gap-0.5">
                    <button
                      type="button"
                      disabled={index === 0}
                      onClick={(e) => {
                        e.stopPropagation();
                        movePage(index, index - 1);
                      }}
                      className="rounded p-1 hover:bg-slate-800 hover:text-white disabled:opacity-25"
                      title="Di chuyển lên trước"
                    >
                      <ArrowLeft className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      disabled={index === pages.length - 1}
                      onClick={(e) => {
                        e.stopPropagation();
                        movePage(index, index + 1);
                      }}
                      className="rounded p-1 hover:bg-slate-800 hover:text-white disabled:opacity-25"
                      title="Di chuyển ra sau"
                    >
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

