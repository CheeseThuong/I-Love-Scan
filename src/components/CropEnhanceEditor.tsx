import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Contrast,
  Crop,
  Eye,
  Loader2,
  Maximize2,
  RotateCcw,
  RotateCw,
  Sliders,
  Sparkles,
  Sun,
  Wand2,
} from 'lucide-react';
import type {
  DetectionMethod,
  FilterMode,
  Point2D,
  QuadPoints,
  RotationAngle,
  ScannerPage,
} from '../types/scanner';
import { useObjectUrl } from '../hooks/useObjectUrl';
import { visionClient } from '../services/workers/visionClient';
import { DEFAULT_FULL_FRAME_QUAD, clamp01, clampQuad } from '../utils/geometry';
import { BlobImage } from './BlobImage';

const FILTERS: Array<{ id: FilterMode; label: string; desc: string }> = [
  { id: 'magic-color', label: 'Magic Color', desc: 'Tẩy bóng & làm sáng giấy' },
  { id: 'document-bw', label: 'Văn bản B&W', desc: 'Đen trắng sắc nét' },
  { id: 'grayscale', label: 'Thang xám', desc: 'Tăng tương phản CLAHE' },
  { id: 'sharpen', label: 'Làm nét', desc: 'Unsharp Mask chữ in' },
  { id: 'original', label: 'Ảnh gốc', desc: 'Giữ màu nguyên bản' },
];

interface CropEnhanceEditorProps {
  page: ScannerPage;
  pageNumber: number;
  totalPages: number;
  useOnnx: boolean;
  onSavePage: (pageId: string, changes: Partial<ScannerPage>) => Promise<void>;
  onNavigatePage: (delta: number) => void;
}

type DragTarget =
  | { kind: 'corner'; index: number }
  | { kind: 'edge'; index: number; startPt: Point2D; startQuad: QuadPoints };

export const CropEnhanceEditor: React.FC<CropEnhanceEditorProps> = ({
  page,
  pageNumber,
  totalPages,
  useOnnx,
  onSavePage,
  onNavigatePage,
}) => {
  const [mode, setMode] = useState<'enhance' | 'crop'>('crop');
  const [corners, setCorners] = useState<QuadPoints>(page.corners);
  const [filter, setFilter] = useState<FilterMode>(page.filter);
  const [brightness, setBrightness] = useState<number>(page.brightness);
  const [contrast, setContrast] = useState<number>(page.contrast);
  const [rotation, setRotation] = useState<RotationAngle>(page.rotation);
  const [detectionMethod, setDetectionMethod] = useState<DetectionMethod>(
    page.detectionMethod
  );
  const [detectionConfidence, setDetectionConfidence] = useState<number>(
    page.detectionConfidence
  );
  const [detectMs, setDetectMs] = useState<number | null>(null);
  const [processMs, setProcessMs] = useState<number | null>(null);
  const [isDetecting, setIsDetecting] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [showOriginalCompare, setShowOriginalCompare] = useState(false);
  const [dragTarget, setDragTarget] = useState<DragTarget | null>(null);
  const [loupePoint, setLoupePoint] = useState<Point2D | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const imgBoxRef = useRef<HTMLDivElement | null>(null);
  const originalImgRef = useRef<HTMLImageElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Manage original ObjectURL strictly via hook (revokes on change/unmount)
  const originalUrl = useObjectUrl(page.originalBlob);

  // Sync local editor controls when switching active page
  useEffect(() => {
    setCorners(page.corners);
    setFilter(page.filter);
    setBrightness(page.brightness);
    setContrast(page.contrast);
    setRotation(page.rotation);
    setDetectionMethod(page.detectionMethod);
    setDetectionConfidence(page.detectionConfidence);
    setErrorMsg(null);
    setShowOriginalCompare(false);
  }, [page.id]);

  // Draw live zoomed pixel loupe while dragging a corner
  useEffect(() => {
    if (!loupePoint || !loupeCanvasRef.current || !originalImgRef.current) return;
    const img = originalImgRef.current;
    if (!img.naturalWidth || !img.naturalHeight) return;

    const canvas = loupeCanvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = canvas.width;
    const zoom = 2.6;
    const srcSpan = Math.min(img.naturalWidth, img.naturalHeight) / (zoom * 4);
    const cx = loupePoint.x * img.naturalWidth;
    const cy = loupePoint.y * img.naturalHeight;

    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#020617';
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(
      img,
      cx - srcSpan / 2,
      cy - srcSpan / 2,
      srcSpan,
      srcSpan,
      0,
      0,
      size,
      size
    );

    // Crosshair
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(size / 2, 12);
    ctx.lineTo(size / 2, size - 12);
    ctx.moveTo(12, size / 2);
    ctx.lineTo(size - 12, size / 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(size / 2, size / 2, 5, 0, Math.PI * 2);
    ctx.stroke();
  }, [loupePoint]);

  const applyWarpAndEnhance = useCallback(
    async (overrides?: {
      corners?: QuadPoints;
      filter?: FilterMode;
      brightness?: number;
      contrast?: number;
      rotation?: RotationAngle;
      detectionMethod?: DetectionMethod;
      detectionConfidence?: number;
    }) => {
      const nextCorners = overrides?.corners ?? corners;
      const nextFilter = overrides?.filter ?? filter;
      const nextBrightness = overrides?.brightness ?? brightness;
      const nextContrast = overrides?.contrast ?? contrast;
      const nextRotation = overrides?.rotation ?? rotation;

      setIsProcessing(true);
      setErrorMsg(null);
      try {
        const result = await visionClient.warpAndEnhance({
          originalBlob: page.originalBlob,
          corners: nextCorners,
          filter: nextFilter,
          brightness: nextBrightness,
          contrast: nextContrast,
          rotation: nextRotation,
        });

        setProcessMs(result.durationMs);
        await onSavePage(page.id, {
          corners: nextCorners,
          filter: nextFilter,
          brightness: nextBrightness,
          contrast: nextContrast,
          rotation: nextRotation,
          detectionMethod: overrides?.detectionMethod ?? detectionMethod,
          detectionConfidence: overrides?.detectionConfidence ?? detectionConfidence,
          processedBlob: result.processedBlob,
          thumbnailBlob: result.thumbnailBlob,
          width: result.width,
          height: result.height,
        });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Lỗi xử lý ảnh trong OpenCV Worker.');
      } finally {
        setIsProcessing(false);
      }
    },
    [
      page.id,
      page.originalBlob,
      corners,
      filter,
      brightness,
      contrast,
      rotation,
      detectionMethod,
      detectionConfidence,
      onSavePage,
    ]
  );

  const handleAutoDetect = async () => {
    setIsDetecting(true);
    setErrorMsg(null);
    try {
      const result = await visionClient.detectCorners(page.originalBlob, useOnnx);
      setCorners(result.corners);
      setDetectionMethod(result.method);
      setDetectionConfidence(result.confidence);
      setDetectMs(result.durationMs);
      await applyWarpAndEnhance({
        corners: result.corners,
        detectionMethod: result.method,
        detectionConfidence: result.confidence,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Không thể tự động dò 4 góc.');
    } finally {
      setIsDetecting(false);
    }
  };

  const handleResetFullFrame = () => {
    const full: QuadPoints = [
      { ...DEFAULT_FULL_FRAME_QUAD[0] },
      { ...DEFAULT_FULL_FRAME_QUAD[1] },
      { ...DEFAULT_FULL_FRAME_QUAD[2] },
      { ...DEFAULT_FULL_FRAME_QUAD[3] },
    ];
    setCorners(full);
    setDetectionMethod('full-frame');
    setDetectionConfidence(1);
  };

  const getNormalizedPointer = (e: React.PointerEvent): Point2D | null => {
    const box = imgBoxRef.current;
    if (!box) return null;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: clamp01((e.clientX - rect.left) / rect.width),
      y: clamp01((e.clientY - rect.top) / rect.height),
    };
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragTarget) return;
    const pt = getNormalizedPointer(e);
    if (!pt) return;

    if (dragTarget.kind === 'corner') {
      setLoupePoint(pt);
      setCorners((prev) => {
        const next: QuadPoints = [
          { ...prev[0] },
          { ...prev[1] },
          { ...prev[2] },
          { ...prev[3] },
        ];
        next[dragTarget.index] = pt;
        return clampQuad(next);
      });
    } else if (dragTarget.kind === 'edge') {
      const dx = pt.x - dragTarget.startPt.x;
      const dy = pt.y - dragTarget.startPt.y;
      const i1 = dragTarget.index;
      const i2 = (dragTarget.index + 1) % 4;
      const next: QuadPoints = [
        { ...dragTarget.startQuad[0] },
        { ...dragTarget.startQuad[1] },
        { ...dragTarget.startQuad[2] },
        { ...dragTarget.startQuad[3] },
      ];
      next[i1] = {
        x: clamp01(dragTarget.startQuad[i1].x + dx),
        y: clamp01(dragTarget.startQuad[i1].y + dy),
      };
      next[i2] = {
        x: clamp01(dragTarget.startQuad[i2].x + dx),
        y: clamp01(dragTarget.startQuad[i2].y + dy),
      };
      setCorners(next);
    }
  };

  const handlePointerUp = () => {
    setDragTarget(null);
    setLoupePoint(null);
  };

  const handleRotate = (delta: 90 | -90) => {
    const nextRot = (((rotation + delta) % 360) + 360) % 360 as RotationAngle;
    setRotation(nextRot);
    void applyWarpAndEnhance({ rotation: nextRot });
  };

  const handleSelectFilter = (nextFilter: FilterMode) => {
    setFilter(nextFilter);
    void applyWarpAndEnhance({ filter: nextFilter });
  };

  const polygonStr = corners.map((c) => `${c.x * 100},${c.y * 100}`).join(' ');
  const midpoints: Point2D[] = [0, 1, 2, 3].map((i) => {
    const a = corners[i];
    const b = corners[(i + 1) % 4];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  });

  return (
    <div className="flex h-full flex-col lg:flex-row overflow-hidden">
      {/* Main Canvas Stage */}
      <div className="relative flex flex-1 flex-col overflow-hidden bg-slate-950">
        {/* Stage Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-900/60 px-4 py-2">
          <div className="flex items-center gap-1.5 rounded-xl bg-slate-950 p-1 ring-1 ring-slate-800">
            <button
              type="button"
              onClick={() => setMode('crop')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === 'crop'
                  ? 'bg-indigo-600 text-white shadow'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <Crop className="h-3.5 w-3.5" />
              Cắt 4 góc phối cảnh
            </button>
            <button
              type="button"
              onClick={() => setMode('enhance')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === 'enhance'
                  ? 'bg-indigo-600 text-white shadow'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <Wand2 className="h-3.5 w-3.5" />
              Xem bản quét & Bộ lọc
            </button>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span className="hidden sm:inline-flex items-center gap-1 rounded-full bg-slate-800/90 px-2.5 py-1 text-[11px] text-cyan-300">
              <Sparkles className="h-3 w-3" />
              {detectionMethod === 'onnx+opencv'
                ? 'ONNX AI + OpenCV'
                : detectionMethod === 'onnx-seg'
                  ? 'ONNX Segmentation'
                  : detectionMethod === 'onnx'
                    ? 'DocAligner ONNX'
                    : detectionMethod === 'opencv'
                      ? 'OpenCV Contours'
                      : 'Toàn khung'}
              {detectionConfidence > 0 && detectionMethod !== 'full-frame'
                ? ` (${Math.round(detectionConfidence * 100)}%)`
                : ''}
              {detectMs !== null ? ` • ${detectMs}ms` : ''}
            </span>

            {totalPages > 1 && (
              <div className="flex items-center gap-1 rounded-lg bg-slate-800/80 px-1.5 py-1">
                <button
                  type="button"
                  disabled={pageNumber <= 1}
                  onClick={() => onNavigatePage(-1)}
                  className="px-1.5 text-slate-300 hover:text-white disabled:opacity-30"
                >
                  ‹
                </button>
                <span className="text-[11px] font-medium text-slate-200">
                  {pageNumber}/{totalPages}
                </span>
                <button
                  type="button"
                  disabled={pageNumber >= totalPages}
                  onClick={() => onNavigatePage(1)}
                  className="px-1.5 text-slate-300 hover:text-white disabled:opacity-30"
                >
                  ›
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Viewport */}
        <div
          className="relative flex flex-1 items-center justify-center overflow-hidden p-4 select-none"
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        >
          {mode === 'crop' ? (
            <div
              ref={imgBoxRef}
              className="relative inline-flex max-h-full max-w-full items-center justify-center touch-none"
            >
              {originalUrl && (
                <img
                  ref={originalImgRef}
                  src={originalUrl}
                  alt="Ảnh gốc hiệu chỉnh 4 góc"
                  draggable={false}
                  className="max-h-[calc(100vh-270px)] lg:max-h-[calc(100vh-170px)] max-w-full object-contain rounded-lg shadow-2xl select-none"
                />
              )}

              {/* Interactive SVG Perspective Quad Overlay */}
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="pointer-events-none absolute inset-0 h-full w-full"
              >
                {/* Dim exterior outside the selected document polygon */}
                <defs>
                  <mask id="doc-crop-mask">
                    <rect x="0" y="0" width="100" height="100" fill="white" />
                    <polygon points={polygonStr} fill="black" />
                  </mask>
                </defs>
                <rect
                  x="0"
                  y="0"
                  width="100"
                  height="100"
                  fill="rgba(2, 6, 23, 0.58)"
                  mask="url(#doc-crop-mask)"
                />
                <polygon
                  points={polygonStr}
                  fill="rgba(56, 189, 248, 0.08)"
                  stroke="#38bdf8"
                  strokeWidth="2.2"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>

              {/* Edge Midpoint Handles */}
              {midpoints.map((mid, idx) => (
                <button
                  key={`edge-${idx}`}
                  type="button"
                  style={{ left: `${mid.x * 100}%`, top: `${mid.y * 100}%` }}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    e.currentTarget.setPointerCapture(e.pointerId);
                    const pt = getNormalizedPointer(e);
                    if (pt) {
                      setDragTarget({
                        kind: 'edge',
                        index: idx,
                        startPt: pt,
                        startQuad: corners,
                      });
                    }
                  }}
                  className="absolute -translate-x-1/2 -translate-y-1/2 h-4 w-4 rounded-full bg-cyan-400/90 border-2 border-white shadow-md hover:scale-125 transition touch-none cursor-move"
                  aria-label={`Kéo cạnh ${idx + 1}`}
                />
              ))}

              {/* 4 Draggable Corner Handles */}
              {corners.map((corner, idx) => {
                const labels = ['TL', 'TR', 'BR', 'BL'];
                return (
                  <button
                    key={`corner-${idx}`}
                    type="button"
                    style={{ left: `${corner.x * 100}%`, top: `${corner.y * 100}%` }}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      e.currentTarget.setPointerCapture(e.pointerId);
                      setDragTarget({ kind: 'corner', index: idx });
                      setLoupePoint(corner);
                    }}
                    className="absolute -translate-x-1/2 -translate-y-1/2 flex h-7 w-7 items-center justify-center rounded-full bg-indigo-600 text-[9px] font-bold text-white border-2 border-white shadow-lg shadow-black/70 hover:scale-110 active:scale-125 transition touch-none cursor-grab active:cursor-grabbing"
                    aria-label={`Kéo góc ${labels[idx]}`}
                  >
                    {labels[idx]}
                  </button>
                );
              })}

              {/* Precision Magnifier Loupe during corner drag */}
              {loupePoint && (
                <div className="pointer-events-none fixed left-6 top-20 z-30 overflow-hidden rounded-full border-2 border-cyan-400 bg-slate-950 shadow-2xl">
                  <canvas ref={loupeCanvasRef} width={128} height={128} className="block" />
                </div>
              )}
            </div>
          ) : (
            <div className="relative flex max-h-full max-w-full items-center justify-center">
              <BlobImage
                blob={showOriginalCompare ? page.originalBlob : page.processedBlob}
                alt={showOriginalCompare ? 'Ảnh gốc' : 'Bản quét đã xử lý'}
                className="max-h-[calc(100vh-270px)] lg:max-h-[calc(100vh-170px)] max-w-full rounded-lg object-contain shadow-2xl ring-1 ring-slate-800"
              />
              <button
                type="button"
                onPointerDown={() => setShowOriginalCompare(true)}
                onPointerUp={() => setShowOriginalCompare(false)}
                onPointerLeave={() => setShowOriginalCompare(false)}
                onClick={() => setShowOriginalCompare((v) => !v)}
                className="absolute bottom-3 right-3 inline-flex items-center gap-1.5 rounded-xl bg-slate-950/85 px-3 py-1.5 text-xs font-medium text-slate-200 ring-1 ring-white/15 backdrop-blur-md hover:bg-slate-900"
              >
                <Eye className="h-3.5 w-3.5 text-cyan-400" />
                {showOriginalCompare ? 'Đang xem ảnh gốc' : 'So sánh ảnh gốc'}
              </button>
            </div>
          )}

          {/* Worker Busy Overlay */}
          {(isProcessing || isDetecting) && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-slate-950/55 backdrop-blur-[2px]">
              <div className="flex items-center gap-3 rounded-2xl bg-slate-900 px-5 py-3.5 text-sm font-medium text-white shadow-2xl ring-1 ring-slate-700">
                <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
                <span>
                  {isDetecting
                    ? 'Đang dò 4 góc bằng ONNX AI + OpenCV...'
                    : 'Đang cắt phối cảnh & áp dụng bộ lọc OpenCV...'}
                </span>
              </div>
            </div>
          )}
        </div>

        {errorMsg && (
          <div className="border-t border-rose-500/30 bg-rose-950/60 px-4 py-2 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Right / Bottom Inspector Controls */}
      <aside className="w-full lg:w-80 shrink-0 border-t lg:border-t-0 lg:border-l border-slate-800 bg-slate-900/90 overflow-y-auto p-4 space-y-5">
        {/* Perspective Actions */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Cắt phối cảnh (OpenCV + ONNX)
            </h3>
            {processMs !== null && (
              <span className="text-[11px] text-slate-500">{processMs}ms</span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={isDetecting || isProcessing}
              onClick={() => void handleAutoDetect()}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-500/30 hover:bg-cyan-500/25 disabled:opacity-50 transition"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Tự dò 4 góc
            </button>
            <button
              type="button"
              disabled={isProcessing}
              onClick={handleResetFullFrame}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-slate-800 px-3 py-2 text-xs font-medium text-slate-300 ring-1 ring-slate-700 hover:bg-slate-700 transition"
            >
              <Maximize2 className="h-3.5 w-3.5" />
              Toàn khung
            </button>
          </div>

          <button
            type="button"
            disabled={isProcessing}
            onClick={async () => {
              await applyWarpAndEnhance();
              setMode('enhance');
            }}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-950/50 hover:bg-indigo-500 disabled:opacity-50 transition"
          >
            <Check className="h-4 w-4" />
            Cắt phối cảnh & Lưu kết quả
          </button>
        </div>

        {/* Rotation */}
        <div className="space-y-2 border-t border-slate-800 pt-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Xoay trang ({rotation}°)
          </h3>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => handleRotate(-90)}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-slate-800 py-2 text-xs font-medium text-slate-200 ring-1 ring-slate-700 hover:bg-slate-700"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Xoay trái 90°
            </button>
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => handleRotate(90)}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-slate-800 py-2 text-xs font-medium text-slate-200 ring-1 ring-slate-700 hover:bg-slate-700"
            >
              <RotateCw className="h-3.5 w-3.5" />
              Xoay phải 90°
            </button>
          </div>
        </div>

        {/* Filter Presets */}
        <div className="space-y-2.5 border-t border-slate-800 pt-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Bộ lọc văn bản OpenCV
          </h3>
          <div className="grid grid-cols-2 lg:grid-cols-1 gap-1.5">
            {FILTERS.map((item) => {
              const active = filter === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  disabled={isProcessing}
                  onClick={() => handleSelectFilter(item.id)}
                  className={`flex items-center justify-between rounded-xl px-3 py-2 text-left transition ${
                    active
                      ? 'bg-indigo-600/20 text-white ring-1 ring-indigo-500'
                      : 'bg-slate-800/60 text-slate-300 ring-1 ring-slate-800 hover:bg-slate-800'
                  }`}
                >
                  <div>
                    <div className="text-xs font-semibold">{item.label}</div>
                    <div className="text-[10px] text-slate-400">{item.desc}</div>
                  </div>
                  {active && <Check className="h-4 w-4 text-indigo-400 shrink-0" />}
                </button>
              );
            })}
          </div>
        </div>

        {/* Fine Adjustments */}
        <div className="space-y-3 border-t border-slate-800 pt-4">
          <div className="flex items-center justify-between">
            <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Sliders className="h-3.5 w-3.5" />
              Tinh chỉnh ánh sáng
            </h3>
            {(brightness !== 0 || contrast !== 0) && (
              <button
                type="button"
                onClick={() => {
                  setBrightness(0);
                  setContrast(0);
                  void applyWarpAndEnhance({ brightness: 0, contrast: 0 });
                }}
                className="text-[11px] text-indigo-400 hover:text-indigo-300"
              >
                Đặt lại
              </button>
            )}
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <Sun className="h-3.5 w-3.5 text-amber-400" />
                Độ sáng
              </span>
              <span className="font-mono text-[11px] text-slate-400">{brightness}</span>
            </div>
            <input
              type="range"
              min={-50}
              max={50}
              value={brightness}
              onChange={(e) => setBrightness(Number(e.target.value))}
              onMouseUp={() => void applyWarpAndEnhance()}
              onTouchEnd={() => void applyWarpAndEnhance()}
              className="w-full accent-indigo-500"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <Contrast className="h-3.5 w-3.5 text-cyan-400" />
                Độ tương phản
              </span>
              <span className="font-mono text-[11px] text-slate-400">{contrast}</span>
            </div>
            <input
              type="range"
              min={-50}
              max={50}
              value={contrast}
              onChange={(e) => setContrast(Number(e.target.value))}
              onMouseUp={() => void applyWarpAndEnhance()}
              onTouchEnd={() => void applyWarpAndEnhance()}
              className="w-full accent-indigo-500"
            />
          </div>
        </div>
      </aside>
    </div>
  );
};

