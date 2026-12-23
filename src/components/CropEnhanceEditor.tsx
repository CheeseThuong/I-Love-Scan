import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Contrast,
  Crop,
  Eye,
  Layers,
  Loader2,
  Maximize2,
  RefreshCw,
  RotateCcw,
  RotateCw,
  ShieldAlert,
  Sliders,
  Sparkles,
  Sun,
  Wand2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  DetectionMethod,
  FilterMode,
  Point2D,
  QuadPoints,
  RectificationReport,
  RotationAngle,
  ScannerPage,
} from '../types/scanner';
import { useDebouncedRafCallback } from '../hooks/useDebouncedCallback';
import { useObjectUrl } from '../hooks/useObjectUrl';
import { getDeviceProfile } from '../core/deviceProfile';
import { visionClient } from '../services/workers/visionClient';
import { triggerHaptic } from '../utils/canvasMemory';
import { DEFAULT_FULL_FRAME_QUAD, clamp01, clampQuad } from '../utils/geometry';
import { BlobImage } from './BlobImage';

const FILTERS: Array<{ id: FilterMode; label: string; desc: string }> = [
  {
    id: 'auto-pro',
    label: 'Tự động (Auto Pro)',
    desc: 'Phân loại cảnh, khử chói & chống cháy trắng',
  },
  {
    id: 'magic-color',
    label: 'Tài liệu rõ nét (Magic Color v2)',
    desc: 'Nền giấy sáng đều, giữ nguyên màu chữ & dấu',
  },
  {
    id: 'original',
    label: 'Gốc (Đã căn phẳng)',
    desc: 'Giữ nguyên tông màu ảnh gốc sau cắt phẳng',
  },
  {
    id: 'document-bw',
    label: 'Đen trắng sắc nét (B&W)',
    desc: 'Ngưỡng Sauvola cục bộ sắc nét như in laser',
  },
  {
    id: 'grayscale',
    label: 'Thang xám',
    desc: 'Cân bằng sáng mềm CIE Lab & CLAHE',
  },
];

const FILTER_SHORT_NAME: Record<FilterMode, string> = {
  'auto-pro': 'Auto Pro',
  'magic-color': 'Magic v2',
  original: 'Gốc',
  'document-bw': 'B&W',
  grayscale: 'Thang xám',
  sharpen: 'Làm nét',
};

interface CropEnhanceEditorProps {
  page: ScannerPage;
  pageNumber: number;
  totalPages: number;
  useOnnx: boolean;
  initialMode?: 'enhance' | 'crop';
  onSavePage: (pageId: string, changes: Partial<ScannerPage>) => Promise<void>;
  onApplyToAllPages?: (settings: {
    filter: FilterMode;
    brightness: number;
    contrast: number;
    antiGlare: number;
  }) => Promise<void>;
  onDone?: () => void;
  onCancel?: () => void;
  onNavigatePage: (delta: number) => void;
}

type MobileEditorTab = 'crop' | 'filter' | 'adjust' | 'rotate';

type DragTarget =
  | { kind: 'corner'; index: number }
  | { kind: 'edge'; index: number; startPt: Point2D; startQuad: QuadPoints };

function buildRectificationBadges(
  report: RectificationReport | undefined,
  filter: FilterMode,
  width: number,
  height: number
): string[] {
  const tags: string[] = [FILTER_SHORT_NAME[filter] ?? 'Auto Pro', `${width}×${height}`];
  if (!report || !report.autoRectified) return tags;
  if (report.dewarped) {
    tags.push('Đã cân phẳng');
  }
  if (report.orientationRotated90) {
    tags.push('Tự xoay 90°');
  }
  if (Math.abs(report.deskewAngleDeg) >= 0.35) {
    tags.push(`Bù nghiêng ${Math.abs(report.deskewAngleDeg).toFixed(1)}°`);
  }
  if (report.antiGlareApplied) {
    tags.push('Khử chói');
  }
  if (report.sceneType === 'color_glossy') {
    tags.push('Màu/Chói');
  }
  if (report.snappedPaperLabel) {
    tags.push(`Chuẩn ${report.snappedPaperLabel}`);
  } else {
    tags.push('Khổ tự do');
  }
  if (report.lowResUpscaled) {
    tags.push('Ảnh gốc nhỏ · 2x');
  }
  return tags;
}

export const CropEnhanceEditor: React.FC<CropEnhanceEditorProps> = ({
  page,
  pageNumber,
  totalPages,
  useOnnx,
  initialMode = 'enhance',
  onSavePage,
  onApplyToAllPages,
  onDone,
  onCancel,
  onNavigatePage,
}) => {
  const [mode, setMode] = useState<'enhance' | 'crop'>(initialMode);
  const [mobileTab, setMobileTab] = useState<MobileEditorTab>(
    initialMode === 'crop' ? 'crop' : 'filter'
  );
  const [mobileTrayOpen, setMobileTrayOpen] = useState(false);
  const [confirmCancelOpen, setConfirmCancelOpen] = useState(false);
  const [isDirty, setIsDirty] = useState(false);
  const [applyingAll, setApplyingAll] = useState(false);
  const initialSnapshotRef = useRef<Partial<ScannerPage>>({
    corners: page.corners,
    autoRectify: page.autoRectify ?? true,
    rectification: page.rectification,
    filter: page.filter,
    brightness: page.brightness,
    contrast: page.contrast,
    antiGlare: page.antiGlare ?? 50,
    rotation: page.rotation,
    processedBlob: page.processedBlob,
    thumbnailBlob: page.thumbnailBlob,
    width: page.width,
    height: page.height,
  });
  const [corners, setCorners] = useState<QuadPoints>(page.corners);
  const [autoRectify, setAutoRectify] = useState<boolean>(page.autoRectify ?? true);
  const [rectification, setRectification] = useState<RectificationReport | undefined>(
    page.rectification
  );
  const [filter, setFilter] = useState<FilterMode>(page.filter);
  const [brightness, setBrightness] = useState<number>(page.brightness);
  const [contrast, setContrast] = useState<number>(page.contrast);
  const [antiGlare, setAntiGlare] = useState<number>(page.antiGlare ?? 50);
  const [rotation, setRotation] = useState<RotationAngle>(page.rotation);
  const [quickToneOpen, setQuickToneOpen] = useState(false);
  const [zoom, setZoom] = useState<number>(1);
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
  // Instant optimistic preview Blob rendered BEFORE IndexedDB write finishes
  const [livePreviewBlob, setLivePreviewBlob] = useState<Blob | null>(null);
  const [liveDimensions, setLiveDimensions] = useState<{ w: number; h: number }>({
    w: page.width,
    h: page.height,
  });
  const [isDraggingTone, setIsDraggingTone] = useState(false);
  const committedToneRef = useRef({
    brightness: page.brightness,
    contrast: page.contrast,
    antiGlare: page.antiGlare ?? 50,
  });
  const isMobileDevice = getDeviceProfile().isMobile;

  const imgBoxRef = useRef<HTMLDivElement | null>(null);
  const originalImgRef = useRef<HTMLImageElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const warpSeqRef = useRef(0);

  // Strict ObjectURL lifecycle for original image when cropping/comparing
  const originalUrl = useObjectUrl(mode === 'crop' ? page.originalBlob : null);

  // Sync editor state when active page switches
  useEffect(() => {
    setCorners(page.corners);
    setAutoRectify(page.autoRectify ?? true);
    setRectification(page.rectification);
    setFilter(page.filter);
    setBrightness(page.brightness);
    setContrast(page.contrast);
    setAntiGlare(page.antiGlare ?? 50);
    setRotation(page.rotation);
    setDetectionMethod(page.detectionMethod);
    setDetectionConfidence(page.detectionConfidence);
    setZoom(1);
    setErrorMsg(null);
    setShowOriginalCompare(false);
    setDragTarget(null);
    setLoupePoint(null);
    setLivePreviewBlob(null);
    setLiveDimensions({ w: page.width, h: page.height });
    setIsDraggingTone(false);
    setIsDirty(false);
    setConfirmCancelOpen(false);
    initialSnapshotRef.current = {
      corners: page.corners,
      autoRectify: page.autoRectify ?? true,
      rectification: page.rectification,
      filter: page.filter,
      brightness: page.brightness,
      contrast: page.contrast,
      antiGlare: page.antiGlare ?? 50,
      rotation: page.rotation,
      processedBlob: page.processedBlob,
      thumbnailBlob: page.thumbnailBlob,
      width: page.width,
      height: page.height,
    };
    committedToneRef.current = {
      brightness: page.brightness,
      contrast: page.contrast,
      antiGlare: page.antiGlare ?? 50,
    };
  }, [page.id]);

  useEffect(() => {
    setLiveDimensions({ w: page.width, h: page.height });
  }, [page.width, page.height]);

  // Precision 2.5x magnifier loupe while dragging any corner or midpoint handle
  useEffect(() => {
    if (!loupePoint || !loupeCanvasRef.current || !originalImgRef.current) return;
    const img = originalImgRef.current;
    if (!img.naturalWidth || !img.naturalHeight) return;

    const canvas = loupeCanvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = canvas.width;
    const LOUPE_ZOOM = 2.5;
    // Compute rendered-pixel-to-natural-pixel scale for true 2.5x visual zoom
    const displayW = img.clientWidth || img.naturalWidth;
    const displayH = img.clientHeight || img.naturalHeight;
    const scaleX = img.naturalWidth / Math.max(1, displayW);
    const scaleY = img.naturalHeight / Math.max(1, displayH);
    const srcW = (size / LOUPE_ZOOM) * scaleX;
    const srcH = (size / LOUPE_ZOOM) * scaleY;

    const cx = loupePoint.x * img.naturalWidth;
    const cy = loupePoint.y * img.naturalHeight;

    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#09090b';
    ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(
      img,
      cx - srcW / 2,
      cy - srcH / 2,
      srcW,
      srcH,
      0,
      0,
      size,
      size
    );

    // Subtle precision crosshair
    ctx.strokeStyle = '#4f46e5';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(size / 2, 14);
    ctx.lineTo(size / 2, size - 14);
    ctx.moveTo(14, size / 2);
    ctx.lineTo(size - 14, size / 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(size / 2, size / 2, 5, 0, Math.PI * 2);
    ctx.stroke();
  }, [loupePoint]);

  const applyWarpAndEnhance = useCallback(
    async (overrides?: {
      corners?: QuadPoints;
      autoRectify?: boolean;
      filter?: FilterMode;
      brightness?: number;
      contrast?: number;
      antiGlare?: number;
      rotation?: RotationAngle;
      detectionMethod?: DetectionMethod;
      detectionConfidence?: number;
    }) => {
      const seq = ++warpSeqRef.current;
      const nextCorners = overrides?.corners ?? corners;
      const nextAutoRectify = overrides?.autoRectify ?? autoRectify;
      const nextFilter = overrides?.filter ?? filter;
      const nextBrightness = overrides?.brightness ?? brightness;
      const nextContrast = overrides?.contrast ?? contrast;
      const nextAntiGlare = overrides?.antiGlare ?? antiGlare;
      const nextRotation = overrides?.rotation ?? rotation;

      setIsProcessing(true);
      setErrorMsg(null);
      try {
        const result = await visionClient.warpAndEnhance({
          originalBlob: page.originalBlob,
          corners: nextCorners,
          autoRectify: nextAutoRectify,
          filter: nextFilter,
          brightness: nextBrightness,
          contrast: nextContrast,
          antiGlare: nextAntiGlare,
          rotation: nextRotation,
        });

        // Ignore stale out-of-order responses from rapid slider drags
        if (seq !== warpSeqRef.current) return;

        // Render high-res processedBlob immediately in UI; persist to IndexedDB asynchronously!
        committedToneRef.current = {
          brightness: nextBrightness,
          contrast: nextContrast,
          antiGlare: nextAntiGlare,
        };
        setLivePreviewBlob(result.processedBlob);
        setLiveDimensions({ w: result.width, h: result.height });
        setProcessMs(result.durationMs);
        setRectification(result.rectification);
        setIsProcessing(false);
        setIsDirty(true);

        void onSavePage(page.id, {
          corners: nextCorners,
          autoRectify: nextAutoRectify,
          rectification: result.rectification,
          filter: nextFilter,
          brightness: nextBrightness,
          contrast: nextContrast,
          antiGlare: nextAntiGlare,
          rotation: nextRotation,
          detectionMethod: overrides?.detectionMethod ?? detectionMethod,
          detectionConfidence: overrides?.detectionConfidence ?? detectionConfidence,
          processedBlob: result.processedBlob,
          thumbnailBlob: result.thumbnailBlob,
          width: result.width,
          height: result.height,
        });
      } catch (err) {
        if (seq === warpSeqRef.current) {
          setErrorMsg(err instanceof Error ? err.message : 'Lỗi xử lý ảnh trong Vision Worker.');
        }
      } finally {
        if (seq === warpSeqRef.current) {
          setIsProcessing(false);
        }
      }
    },
    [
      page.id,
      page.originalBlob,
      corners,
      autoRectify,
      filter,
      brightness,
      contrast,
      antiGlare,
      rotation,
      detectionMethod,
      detectionConfidence,
      onSavePage,
    ]
  );

  // Performance Guardrail: 150ms debounce + rAF before sending slider changes to Vision Worker;
  // while dragging on mobile/desktop, instant 60fps CSS filter preview runs with zero Worker lag.
  const debouncedToneApply = useDebouncedRafCallback(
    (nextBrightness: number, nextContrast: number, nextAntiGlare: number) => {
      void applyWarpAndEnhance({
        brightness: nextBrightness,
        contrast: nextContrast,
        antiGlare: nextAntiGlare,
      });
    },
    150
  );

  const commitToneOnRelease = (
    nextBrightness = brightness,
    nextContrast = contrast,
    nextAntiGlare = antiGlare
  ) => {
    setIsDraggingTone(false);
    debouncedToneApply.cancel();
    const committed = committedToneRef.current;
    if (
      committed.brightness !== nextBrightness ||
      committed.contrast !== nextContrast ||
      committed.antiGlare !== nextAntiGlare
    ) {
      void applyWarpAndEnhance({
        brightness: nextBrightness,
        contrast: nextContrast,
        antiGlare: nextAntiGlare,
      });
    }
  };

  const handleBrightnessChange = (val: number) => {
    setBrightness(val);
    if (!isDraggingTone || !isMobileDevice) {
      debouncedToneApply.trigger(val, contrast, antiGlare);
    }
  };

  const handleContrastChange = (val: number) => {
    setContrast(val);
    if (!isDraggingTone || !isMobileDevice) {
      debouncedToneApply.trigger(brightness, val, antiGlare);
    }
  };

  const handleAntiGlareChange = (val: number) => {
    setAntiGlare(val);
    if (!isDraggingTone || !isMobileDevice) {
      debouncedToneApply.trigger(brightness, contrast, val);
    }
  };

  // Instant 60fps CSS filter preview while user drags tone sliders before Worker finishes
  const cssPreviewFilter = (() => {
    const dB = brightness - committedToneRef.current.brightness;
    const dC = contrast - committedToneRef.current.contrast;
    const dG = antiGlare - committedToneRef.current.antiGlare;
    if (!isDraggingTone && dB === 0 && dC === 0 && dG === 0) return undefined;
    const bFactor = Math.max(0.55, Math.min(1.6, 1 + dB * 0.008 - dG * 0.0012));
    const cFactor = Math.max(0.6, Math.min(1.75, 1 + dC * 0.011 + dG * 0.0022));
    return `brightness(${bFactor.toFixed(3)}) contrast(${cFactor.toFixed(3)})`;
  })();

  const handleReprocessFromOriginal = async () => {
    setIsDetecting(true);
    setErrorMsg(null);
    try {
      const result = await visionClient.detectCorners(page.originalBlob, useOnnx);
      setCorners(result.corners);
      setDetectionMethod(result.method);
      setDetectionConfidence(result.confidence);
      setDetectMs(result.durationMs);
      setAutoRectify(true);
      setFilter('auto-pro');
      setBrightness(0);
      setContrast(0);
      setAntiGlare(50);
      await applyWarpAndEnhance({
        corners: result.corners,
        autoRectify: true,
        filter: 'auto-pro',
        brightness: 0,
        contrast: 0,
        antiGlare: 50,
        detectionMethod: result.method,
        detectionConfidence: result.confidence,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Không thể xử lý lại trang từ ảnh gốc.');
    } finally {
      setIsDetecting(false);
    }
  };

  const handleAutoDetect = async () => {
    setIsDetecting(true);
    setErrorMsg(null);
    try {
      const result = await visionClient.detectCorners(page.originalBlob, useOnnx);
      setCorners(result.corners);
      setDetectionMethod(result.method);
      setDetectionConfidence(result.confidence);
      setDetectMs(result.durationMs);
      triggerHaptic(10);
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
      setLoupePoint({
        x: (next[i1].x + next[i2].x) / 2,
        y: (next[i1].y + next[i2].y) / 2,
      });
    }
  };

  const handlePointerUp = () => {
    if (dragTarget) {
      triggerHaptic(10);
      setIsDirty(true);
    }
    setDragTarget(null);
    setLoupePoint(null);
  };

  const handleDoneClick = async () => {
    triggerHaptic(10);
    debouncedToneApply.cancel();
    if (mode === 'crop') {
      await applyWarpAndEnhance();
      setMode('enhance');
    } else {
      const committed = committedToneRef.current;
      if (
        committed.brightness !== brightness ||
        committed.contrast !== contrast ||
        committed.antiGlare !== antiGlare
      ) {
        await applyWarpAndEnhance({ brightness, contrast, antiGlare });
      }
    }
    setIsDirty(false);
    onDone?.();
  };

  const handleCancelClick = () => {
    if (isDirty) {
      setConfirmCancelOpen(true);
    } else {
      onCancel?.();
    }
  };

  const handleConfirmDiscard = async () => {
    setConfirmCancelOpen(false);
    debouncedToneApply.cancel();
    await onSavePage(page.id, initialSnapshotRef.current);
    setIsDirty(false);
    onCancel?.();
  };

  const handleApplyCurrentToAll = async () => {
    if (!onApplyToAllPages || totalPages <= 1) return;
    setApplyingAll(true);
    try {
      await onApplyToAllPages({ filter, brightness, contrast, antiGlare });
      triggerHaptic(12);
    } finally {
      setApplyingAll(false);
    }
  };

  const handleRotate = (delta: 90 | -90) => {
    const nextRot = ((((rotation + delta) % 360) + 360) % 360) as RotationAngle;
    setRotation(nextRot);
    void applyWarpAndEnhance({ rotation: nextRot });
  };

  const handleSelectFilter = (nextFilter: FilterMode) => {
    setFilter(nextFilter);
    void applyWarpAndEnhance({ filter: nextFilter });
  };

  const polygonStr = corners.map((c) => `${c.x * 100},${c.y * 100}`).join(' ');
  const midpoints: Array<{ x: number; y: number; angleDeg: number }> = [0, 1, 2, 3].map((i) => {
    const a = corners[i];
    const b = corners[(i + 1) % 4];
    return {
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
      angleDeg: (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI,
    };
  });

  // Bilinear perspective 3x3 guide lines inside the selected 4-corner quadrilateral
  const lerpPt = (a: Point2D, b: Point2D, t: number): Point2D => ({
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
  });
  const grid3x3Lines: Array<{ x1: number; y1: number; x2: number; y2: number }> = [
    1 / 3,
    2 / 3,
  ].flatMap((t) => {
    const top = lerpPt(corners[0], corners[1], t);
    const bottom = lerpPt(corners[3], corners[2], t);
    const left = lerpPt(corners[0], corners[3], t);
    const right = lerpPt(corners[1], corners[2], t);
    return [
      { x1: top.x * 100, y1: top.y * 100, x2: bottom.x * 100, y2: bottom.y * 100 },
      { x1: left.x * 100, y1: left.y * 100, x2: right.x * 100, y2: right.y * 100 },
    ];
  });

  // Auto finger-dodging placement for 2.5x magnifier loupe inside canvas viewport:
  // Jumps to the opposite corner whenever the dragged handle approaches the top edge.
  const loupePositionClass = (() => {
    if (!loupePoint) return 'left-4 top-4';
    const nearTop = loupePoint.y < 0.38;
    const onLeftHalf = loupePoint.x < 0.5;
    if (nearTop) {
      return onLeftHalf ? 'right-4 bottom-20' : 'left-4 bottom-20';
    }
    return onLeftHalf ? 'right-4 top-4' : 'left-4 top-4';
  })();

  const handleToggleAutoRectify = () => {
    const next = !autoRectify;
    setAutoRectify(next);
    void applyWarpAndEnhance({ autoRectify: next });
  };

  const origW = page.originalWidth || page.width;
  const origH = page.originalHeight || page.height;
  const isLegacyLowResOriginal = Math.max(origW, origH) > 0 && Math.max(origW, origH) < 500;

  const rectificationBadges = buildRectificationBadges(
    rectification,
    filter,
    liveDimensions.w,
    liveDimensions.h
  );

  const renderInspectorControls = () => (
    <div className="space-y-5">
      {isLegacyLowResOriginal && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-[11px] text-amber-900 dark:border-amber-500/40 dark:bg-amber-950/40 dark:text-amber-200 space-y-1">
          <div className="flex items-center gap-1.5 font-semibold">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>Ảnh gốc lưu cũ quá nhỏ ({origW}×{origH}px)</span>
          </div>
          <p className="leading-relaxed opacity-90">
            Trang này có `originalBlob` dưới 500px từ phiên bản cũ. Hãy tải lại tệp ảnh gốc mới
            để đạt độ nét Flatbed v4 (2800px) thay vì bấm Xử lý lại.
          </p>
        </div>
      )}

      {/* Zero-Touch Auto-Flattening Single Toggle + AI Correction Badge */}
      <div className="rounded-xl border border-zinc-200/90 bg-zinc-50/90 p-3 space-y-2 dark:border-zinc-800 dark:bg-zinc-900/70">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              Tự căn phẳng: {autoRectify ? 'Bật' : 'Tắt'}
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-zinc-400">
              Tỷ lệ 3D · Phẳng cong · Bù nghiêng
            </div>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={autoRectify}
            disabled={isProcessing}
            onClick={handleToggleAutoRectify}
            className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors disabled:opacity-50 ${
              autoRectify ? 'bg-indigo-600' : 'bg-zinc-300 dark:bg-zinc-700'
            }`}
            aria-label="Bật hoặc tắt tự căn phẳng AI"
          >
            <span
              className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow transition-transform ${
                autoRectify ? 'translate-x-4.5' : 'translate-x-1'
              }`}
              style={{ transform: autoRectify ? 'translateX(18px)' : 'translateX(3px)' }}
            />
          </button>
        </div>

        {autoRectify && rectificationBadges.length > 0 && (
          <div className="flex flex-wrap items-center gap-1 pt-0.5 text-[10px] font-medium text-indigo-700 dark:text-indigo-300 tabular-nums">
            <span className="inline-flex items-center gap-1 rounded-md bg-indigo-600/10 px-2 py-0.5 dark:bg-indigo-500/20">
              <Sparkles className="h-2.5 w-2.5 shrink-0" />
              {rectificationBadges.join(' · ')}
            </span>
          </div>
        )}
      </div>

      {/* Perspective Controls */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Cắt phối cảnh
          </h3>
          {processMs !== null && (
            <span className="text-[11px] text-zinc-400 tabular-nums">{processMs} ms</span>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={isDetecting || isProcessing}
            onClick={() => void handleAutoDetect()}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-medium text-zinc-800 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
          >
            <Sparkles className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            Tự dò góc
          </button>
          <button
            type="button"
            disabled={isProcessing}
            onClick={() => {
              handleResetFullFrame();
              setMode('crop');
            }}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 transition"
          >
            <Maximize2 className="h-3.5 w-3.5" />
            Toàn khung
          </button>
        </div>

        <button
          type="button"
          disabled={isDetecting || isProcessing}
          onClick={() => void handleReprocessFromOriginal()}
          className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50/80 px-3 py-2 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-40 dark:border-indigo-500/30 dark:bg-indigo-950/40 dark:text-indigo-300 dark:hover:bg-indigo-950/70 transition"
          title="Chạy lại toàn bộ Vision Engine v3 (dò 4 góc + cắt full-res + cân phẳng + Auto Pro) từ ảnh gốc"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Xử lý lại trang từ ảnh gốc (v3)
        </button>

        {mode === 'crop' && (
          <button
            type="button"
            disabled={isProcessing}
            onClick={async () => {
              await applyWarpAndEnhance();
              setMode('enhance');
            }}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 transition"
          >
            <Check className="h-4 w-4" />
            Áp dụng cắt 4 góc
          </button>
        )}
      </div>

      {/* Document Filters */}
      <div className="space-y-2 border-t border-zinc-200/80 pt-4 dark:border-zinc-800">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
          Bộ lọc văn bản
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
                className={`flex items-center justify-between rounded-xl border px-3 py-2 text-left transition ${
                  active
                    ? 'border-indigo-600 bg-indigo-600/[0.06] text-indigo-700 dark:border-indigo-500 dark:bg-indigo-500/15 dark:text-indigo-200'
                    : 'border-zinc-200/80 bg-white text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900/50 dark:text-zinc-300 dark:hover:bg-zinc-800/70'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div className="truncate text-[10px] text-zinc-500 dark:text-zinc-400">
                    {item.desc}
                  </div>
                </div>
                {active && (
                  <Check className="h-3.5 w-3.5 shrink-0 text-indigo-600 dark:text-indigo-400" />
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Tone & Anti-Glare Sliders (120ms debounced + rAF) */}
      <div className="space-y-3 border-t border-zinc-200/80 pt-4 dark:border-zinc-800">
        <div className="flex items-center justify-between">
          <h3 className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            <Sliders className="h-3.5 w-3.5" />
            Ánh sáng & Khử chói
          </h3>
          {(brightness !== 0 || contrast !== 0 || antiGlare !== 50) && (
            <button
              type="button"
              onClick={() => {
                debouncedToneApply.cancel();
                setBrightness(0);
                setContrast(0);
                setAntiGlare(50);
                void applyWarpAndEnhance({ brightness: 0, contrast: 0, antiGlare: 50 });
              }}
              className="text-[11px] font-medium text-indigo-600 hover:text-indigo-700 dark:text-indigo-400"
            >
              Đặt lại
            </button>
          )}
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs text-zinc-700 dark:text-zinc-300">
            <span className="inline-flex items-center gap-1.5">
              <Sun className="h-3.5 w-3.5 text-zinc-400" />
              Độ sáng
            </span>
            <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
              {brightness > 0 ? `+${brightness}` : brightness}
            </span>
          </div>
          <input
            type="range"
            min={-50}
            max={50}
            value={brightness}
            onPointerDown={() => setIsDraggingTone(true)}
            onPointerUp={() => commitToneOnRelease()}
            onPointerCancel={() => commitToneOnRelease()}
            onTouchEnd={() => commitToneOnRelease()}
            onChange={(e) => handleBrightnessChange(Number(e.target.value))}
            className="w-full accent-indigo-600"
          />
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs text-zinc-700 dark:text-zinc-300">
            <span className="inline-flex items-center gap-1.5">
              <Contrast className="h-3.5 w-3.5 text-zinc-400" />
              Tương phản
            </span>
            <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
              {contrast > 0 ? `+${contrast}` : contrast}
            </span>
          </div>
          <input
            type="range"
            min={-50}
            max={50}
            value={contrast}
            onPointerDown={() => setIsDraggingTone(true)}
            onPointerUp={() => commitToneOnRelease()}
            onPointerCancel={() => commitToneOnRelease()}
            onTouchEnd={() => commitToneOnRelease()}
            onChange={(e) => handleContrastChange(Number(e.target.value))}
            className="w-full accent-indigo-600"
          />
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs text-zinc-700 dark:text-zinc-300">
            <span className="inline-flex items-center gap-1.5">
              <ShieldAlert className="h-3.5 w-3.5 text-zinc-400" />
              Khử chói (Anti-Glare)
            </span>
            <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
              {antiGlare}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={antiGlare}
            onPointerDown={() => setIsDraggingTone(true)}
            onPointerUp={() => commitToneOnRelease()}
            onPointerCancel={() => commitToneOnRelease()}
            onTouchEnd={() => commitToneOnRelease()}
            onChange={(e) => handleAntiGlareChange(Number(e.target.value))}
            className="w-full accent-indigo-600"
          />
        </div>
      </div>

      {/* Document Info Summary */}
      <div className="border-t border-zinc-200/80 pt-3.5 text-[11px] text-zinc-500 dark:border-zinc-800 dark:text-zinc-400 space-y-1 tabular-nums">
        <div className="flex justify-between">
          <span>Ảnh gốc lưu trữ</span>
          <span className="font-medium text-zinc-800 dark:text-zinc-200">
            {origW} × {origH} px
          </span>
        </div>
        <div className="flex justify-between">
          <span>Kích thước đầu ra</span>
          <span className="font-medium text-zinc-800 dark:text-zinc-200">
            {liveDimensions.w} × {liveDimensions.h} px
          </span>
        </div>
        <div className="flex justify-between">
          <span>Góc xoay</span>
          <span className="font-medium text-zinc-800 dark:text-zinc-200">{rotation}°</span>
        </div>
        <div className="flex justify-between">
          <span>Bộ dò 4 góc</span>
          <span className="font-medium text-zinc-800 dark:text-zinc-200">
            {detectionMethod === 'onnx+opencv'
              ? 'ONNX + OpenCV'
              : detectionMethod === 'onnx-seg'
                ? 'ONNX Seg'
                : detectionMethod === 'onnx'
                  ? 'DocAligner ONNX'
                  : detectionMethod === 'opencv'
                    ? 'OpenCV'
                    : 'Toàn khung'}
            {detectionConfidence > 0 && detectionMethod !== 'full-frame'
              ? ` (${Math.round(detectionConfidence * 100)}%)`
              : ''}
            {detectMs !== null ? ` · ${detectMs}ms` : ''}
          </span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="relative flex h-full flex-col overflow-hidden">
      {/* Sticky Top Confirmation Bar (Hủy | Trang X / Y | Xong) */}
      <div className="sticky top-0 z-30 flex items-center justify-between gap-2 border-b border-zinc-200 bg-white/95 px-3 py-1.5 backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-950/95">
        <button
          type="button"
          onClick={handleCancelClick}
          className="inline-flex min-h-[44px] min-w-[56px] md:min-h-[34px] items-center justify-center rounded-xl px-3 text-xs font-semibold text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 transition"
        >
          Hủy
        </button>

        <div className="flex items-center gap-1 text-xs font-semibold text-zinc-900 dark:text-zinc-100 tabular-nums">
          {totalPages > 1 && (
            <button
              type="button"
              disabled={pageNumber <= 1}
              onClick={() => onNavigatePage(-1)}
              className="flex h-11 w-11 md:h-8 md:w-8 items-center justify-center rounded-xl text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
              aria-label="Trang trước"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
          )}
          <span className="px-1">
            Trang {pageNumber} / {totalPages}
          </span>
          {totalPages > 1 && (
            <button
              type="button"
              disabled={pageNumber >= totalPages}
              onClick={() => onNavigatePage(1)}
              className="flex h-11 w-11 md:h-8 md:w-8 items-center justify-center rounded-xl text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
              aria-label="Trang sau"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          )}
        </div>

        <button
          type="button"
          disabled={isProcessing}
          onClick={() => void handleDoneClick()}
          className="inline-flex min-h-[44px] min-w-[72px] md:min-h-[34px] items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 shadow-xs transition"
        >
          <Check className="h-4 w-4" />
          <span>Xong</span>
        </button>
      </div>

      <div className="relative flex flex-1 flex-col lg:flex-row overflow-hidden">
      {/* Full-Bleed Dot-Grid Document Canvas */}
      <div className="canvas-dot-grid relative flex flex-1 flex-col overflow-hidden">
        {/* Main Interactive Viewport */}
        <div
          className="relative flex flex-1 items-center justify-center overflow-auto p-6 pb-24 select-none"
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        >
          {mode === 'crop' ? (
            <div
              ref={imgBoxRef}
              className="relative inline-flex max-h-full max-w-full items-center justify-center touch-none select-none"
            >
              {originalUrl && (
                <img
                  ref={originalImgRef}
                  src={originalUrl}
                  alt="Ảnh gốc hiệu chỉnh 4 góc"
                  draggable={false}
                  className="max-h-[calc(100dvh-230px)] lg:max-h-[calc(100dvh-165px)] max-w-full rounded bg-white object-contain shadow-md ring-1 ring-black/10 select-none"
                />
              )}

              {/* Crisp Perspective Quad Overlay */}
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="pointer-events-none absolute inset-0 h-full w-full"
              >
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
                  fill="rgba(9, 9, 11, 0.52)"
                  mask="url(#doc-crop-mask)"
                />
                <polygon
                  points={polygonStr}
                  fill="rgba(79, 70, 229, 0.06)"
                  stroke="#4f46e5"
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                />
                {/* Subtle Perspective 3x3 Alignment Grid inside the selected document */}
                {grid3x3Lines.map((ln, idx) => (
                  <line
                    key={`grid3x3-${idx}`}
                    x1={ln.x1}
                    y1={ln.y1}
                    x2={ln.x2}
                    y2={ln.y2}
                    stroke="rgba(255, 255, 255, 0.55)"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
              </svg>

              {/* 4 Tangent Edge Midpoint Handles (48x48px invisible touch hit area) */}
              {midpoints.map((mid, idx) => (
                <button
                  key={`edge-${idx}`}
                  type="button"
                  style={{
                    left: `${mid.x * 100}%`,
                    top: `${mid.y * 100}%`,
                    transform: `translate(-50%, -50%) rotate(${mid.angleDeg}deg)`,
                  }}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    try {
                      e.currentTarget.setPointerCapture(e.pointerId);
                    } catch {
                      // Safari/WebKit compatibility
                    }
                    const pt = getNormalizedPointer(e);
                    if (pt) {
                      setDragTarget({
                        kind: 'edge',
                        index: idx,
                        startPt: pt,
                        startQuad: corners,
                      });
                      setLoupePoint({ x: mid.x, y: mid.y });
                    }
                  }}
                  className="group absolute flex h-12 w-12 items-center justify-center touch-none select-none cursor-move"
                  aria-label={`Kéo cạnh giữa ${idx + 1}`}
                  title="Kéo cạnh giữa"
                >
                  <span className="h-2.5 w-7 rounded-full bg-white border-2 border-indigo-600 shadow-md group-hover:scale-125 group-active:scale-125 transition-transform" />
                </button>
              ))}

              {/* 4 Corner Handles (48x48px invisible touch hit area wrapping crisp 22px target) */}
              {corners.map((corner, idx) => {
                const labels = ['TL', 'TR', 'BR', 'BL'];
                return (
                  <button
                    key={`corner-${idx}`}
                    type="button"
                    style={{ left: `${corner.x * 100}%`, top: `${corner.y * 100}%` }}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      try {
                      e.currentTarget.setPointerCapture(e.pointerId);
                    } catch {
                      // Safari/WebKit compatibility
                    }
                      setDragTarget({ kind: 'corner', index: idx });
                      setLoupePoint(corner);
                    }}
                    className="group absolute -translate-x-1/2 -translate-y-1/2 flex h-12 w-12 items-center justify-center touch-none select-none cursor-grab active:cursor-grabbing"
                    aria-label={`Kéo góc ${labels[idx]}`}
                  >
                    <span className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-600 text-[9px] font-semibold text-white border-2 border-white shadow-md group-hover:scale-110 group-active:scale-125 transition">
                      {labels[idx]}
                    </span>
                  </button>
                );
              })}

              {/* Mobile Finger-Offset 2.5x Loupe anchored -90px above pointer (jumps to opposite corner near top edge) */}
              {loupePoint && isMobileDevice && loupePoint.y >= 0.35 && (
                <div
                  style={{
                    left: `${Math.max(16, Math.min(84, loupePoint.x * 100))}%`,
                    top: `${loupePoint.y * 100}%`,
                    transform: 'translate(-50%, calc(-100% - 90px))',
                  }}
                  className="pointer-events-none absolute z-30 flex flex-col items-center gap-1"
                >
                  <div className="overflow-hidden rounded-full border-2 border-indigo-600 bg-zinc-950 shadow-xl ring-2 ring-white/80 dark:ring-zinc-900">
                    <canvas ref={loupeCanvasRef} width={132} height={132} className="block" />
                  </div>
                  <span className="rounded-full bg-zinc-900/85 px-2 py-0.5 text-[10px] font-semibold text-white tabular-nums backdrop-blur-sm">
                    2.5×
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div
              style={{
                transform: `scale(${zoom})`,
                transformOrigin: 'center center',
                filter: showOriginalCompare ? undefined : cssPreviewFilter,
              }}
              className="transition-transform duration-150 will-change-transform"
            >
              <BlobImage
                blob={
                  showOriginalCompare
                    ? page.originalBlob
                    : (livePreviewBlob ?? page.processedBlob)
                }
                alt={showOriginalCompare ? 'Ảnh gốc' : 'Bản quét đã xử lý'}
                className="max-h-[calc(100dvh-230px)] lg:max-h-[calc(100dvh-165px)] max-w-full rounded-[3px] bg-white object-contain shadow-md ring-1 ring-black/10 dark:ring-white/10"
              />
            </div>
          )}

          {/* 2.5x Precision Magnifier Loupe (Desktop & Top-Edge Opposite-Corner Dodge on Mobile) */}
          {mode === 'crop' && loupePoint && (!isMobileDevice || loupePoint.y < 0.35) && (
            <div
              className={`pointer-events-none absolute ${loupePositionClass} z-30 flex flex-col items-center gap-1 transition-all duration-150`}
            >
              <div className="overflow-hidden rounded-full border-2 border-indigo-600 bg-zinc-950 shadow-xl ring-2 ring-white/80 dark:ring-zinc-900">
                <canvas ref={loupeCanvasRef} width={132} height={132} className="block" />
              </div>
              <span className="rounded-full bg-zinc-900/85 px-2 py-0.5 text-[10px] font-semibold text-white tabular-nums backdrop-blur-sm">
                2.5×
              </span>
            </div>
          )}

          {/* Compact AI Auto-Rectification Summary Badge (Top-Left of Document Stage) */}
          {mode === 'enhance' && autoRectify && rectificationBadges.length > 0 && !isProcessing && (
            <div className="pointer-events-none absolute top-3.5 left-3.5 z-10 max-w-[calc(100%-2rem)]">
              <div className="studio-glass inline-flex items-center gap-1.5 px-3 py-1 text-[11px] font-medium text-zinc-700 dark:text-zinc-200 tabular-nums">
                <Sparkles className="h-3 w-3 shrink-0 text-indigo-600 dark:text-indigo-400" />
                <span className="truncate">{rectificationBadges.join(' · ')}</span>
              </div>
            </div>
          )}

          {/* Subtle Worker Busy Indicator Pill */}
          {(isProcessing || isDetecting) && (
            <div className="pointer-events-none absolute top-4 left-1/2 -translate-x-1/2 z-20">
              <div className="studio-glass flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-zinc-800 dark:text-zinc-100">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600 dark:text-indigo-400" />
                <span>
                  {isDetecting ? 'Đang dò 4 góc AI...' : 'Đang xử lý OpenCV...'}
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Desktop Floating Glass Pill Toolbar over Canvas */}
        <div className="hidden lg:flex pointer-events-none absolute bottom-5 inset-x-3 z-20 justify-center">
          <div className="studio-glass pointer-events-auto flex flex-wrap items-center justify-center gap-1 p-1.5 text-xs">
            {/* Mode Switch */}
            <div className="flex items-center gap-0.5 rounded-xl bg-zinc-100/90 p-0.5 dark:bg-zinc-800/80">
              <button
                type="button"
                onClick={() => setMode('crop')}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium transition ${
                  mode === 'crop'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white'
                }`}
              >
                <Crop className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">4 góc</span>
              </button>
              <button
                type="button"
                onClick={() => setMode('enhance')}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium transition ${
                  mode === 'enhance'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white'
                }`}
              >
                <Wand2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Bản quét</span>
              </button>
            </div>

            <div className="mx-0.5 h-4 w-px bg-zinc-200 dark:bg-white/15" />

            {/* Rotate Left / Right */}
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => handleRotate(-90)}
              className="rounded-xl p-1.5 text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:text-zinc-200 dark:hover:bg-white/10 transition"
              title="Xoay trái 90°"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => handleRotate(90)}
              className="rounded-xl p-1.5 text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:text-zinc-200 dark:hover:bg-white/10 transition"
              title="Xoay phải 90° (R)"
            >
              <RotateCw className="h-4 w-4" />
            </button>

            {/* Zoom & Quick Tone Popover Controls (Enhance Mode) */}
            {mode === 'enhance' && (
              <>
                <div className="mx-0.5 h-4 w-px bg-zinc-200 dark:bg-white/15" />
                <div className="relative">
                  <button
                    type="button"
                    onClick={() => setQuickToneOpen((v) => !v)}
                    className={`hidden lg:inline-flex items-center gap-1 rounded-xl px-2 py-1.5 font-medium transition ${
                      quickToneOpen
                        ? 'bg-indigo-600 text-white'
                        : 'text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10'
                    }`}
                    title="Chỉnh nhanh Độ sáng, Tương phản & Khử chói"
                  >
                    <Sliders className="h-3.5 w-3.5" />
                    <span>Tinh chỉnh</span>
                  </button>
                  {quickToneOpen && (
                    <div className="studio-glass absolute bottom-full left-1/2 mb-2.5 w-64 -translate-x-1/2 p-3.5 space-y-2.5 shadow-xl text-left">
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] tabular-nums">
                          <span>Độ sáng</span>
                          <span className="font-mono">{brightness > 0 ? `+${brightness}` : brightness}</span>
                        </div>
                        <input
                          type="range"
                          min={-50}
                          max={50}
                          value={brightness}
                          onChange={(e) => handleBrightnessChange(Number(e.target.value))}
                          className="w-full accent-indigo-600"
                        />
                      </div>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] tabular-nums">
                          <span>Tương phản</span>
                          <span className="font-mono">{contrast > 0 ? `+${contrast}` : contrast}</span>
                        </div>
                        <input
                          type="range"
                          min={-50}
                          max={50}
                          value={contrast}
                          onChange={(e) => handleContrastChange(Number(e.target.value))}
                          className="w-full accent-indigo-600"
                        />
                      </div>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] tabular-nums">
                          <span>Khử chói (Anti-Glare)</span>
                          <span className="font-mono">{antiGlare}%</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          value={antiGlare}
                          onChange={(e) => handleAntiGlareChange(Number(e.target.value))}
                          className="w-full accent-indigo-600"
                        />
                      </div>
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() =>
                    setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))
                  }
                  className="rounded-xl p-1.5 text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10 transition"
                  title="Thu nhỏ"
                >
                  <ZoomOut className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setZoom(1)}
                  className="min-w-[2.9rem] rounded-xl px-1.5 py-1 font-medium text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10 tabular-nums transition"
                  title="Vừa khung"
                >
                  {Math.round(zoom * 100)}%
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))
                  }
                  className="rounded-xl p-1.5 text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10 transition"
                  title="Phóng to"
                >
                  <ZoomIn className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setShowOriginalCompare((v) => !v)}
                  className={`rounded-xl p-1.5 transition ${
                    showOriginalCompare
                      ? 'bg-indigo-600 text-white'
                      : 'text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10'
                  }`}
                  title="So sánh với ảnh gốc"
                >
                  <Eye className="h-4 w-4" />
                </button>
              </>
            )}

            {/* Page Navigation */}
            {totalPages > 1 && (
              <>
                <div className="mx-0.5 h-4 w-px bg-zinc-200 dark:bg-white/15" />
                <div className="flex items-center gap-0.5 tabular-nums">
                  <button
                    type="button"
                    disabled={pageNumber <= 1}
                    onClick={() => onNavigatePage(-1)}
                    className="rounded-xl p-1 text-zinc-600 hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-white/10"
                    aria-label="Trang trước"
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
                    aria-label="Trang sau"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>
              </>
            )}

            {/* Desktop only toolbar tail */}
          </div>
        </div>

        {errorMsg && (
          <div className="border-t border-rose-500/30 bg-rose-50 px-4 py-2 text-xs text-rose-700 dark:bg-rose-950/60 dark:text-rose-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Desktop Right Inspector Panel */}
      <aside className="hidden lg:block w-72 shrink-0 border-l border-zinc-200 bg-white overflow-y-auto p-4 dark:border-zinc-800 dark:bg-zinc-950">
        {renderInspectorControls()}
      </aside>

      {/* Mobile Docked Tool Tray (Bộ lọc / Tinh chỉnh / Xoay / 4 Góc actions) */}
      {mobileTrayOpen && (
        <div className="lg:hidden shrink-0 max-h-[42dvh] overflow-y-auto overscroll-contain border-t border-zinc-200 bg-white/95 px-4 py-3 backdrop-blur-md shadow-xl dark:border-zinc-800 dark:bg-zinc-950/95 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              {mobileTab === 'filter'
                ? 'Chọn bộ lọc tài liệu'
                : mobileTab === 'adjust'
                  ? 'Tinh chỉnh Ánh sáng & Khử chói'
                  : mobileTab === 'rotate'
                    ? 'Xoay & Căn phẳng trang'
                    : 'Công cụ cắt 4 góc'}
            </span>
            <button
              type="button"
              onClick={() => setMobileTrayOpen(false)}
              className="flex h-10 w-10 items-center justify-center rounded-xl text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
              aria-label="Thu gọn khay công cụ"
            >
              <ChevronDown className="h-4 w-4" />
            </button>
          </div>

          {mobileTab === 'crop' && (
            <div className="grid grid-cols-3 gap-2">
              <button
                type="button"
                disabled={isDetecting || isProcessing}
                onClick={() => void handleAutoDetect()}
                className="min-h-[44px] inline-flex items-center justify-center gap-1 rounded-xl border border-zinc-200 bg-zinc-50 px-2 text-xs font-medium text-zinc-800 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
              >
                <Sparkles className="h-3.5 w-3.5 text-indigo-600" />
                Tự dò
              </button>
              <button
                type="button"
                onClick={() => {
                  handleResetFullFrame();
                  setMode('crop');
                }}
                className="min-h-[44px] inline-flex items-center justify-center gap-1 rounded-xl border border-zinc-200 bg-zinc-50 px-2 text-xs font-medium text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
              >
                <Maximize2 className="h-3.5 w-3.5" />
                Toàn khung
              </button>
              <button
                type="button"
                disabled={isProcessing}
                onClick={async () => {
                  setMode('enhance');
                  setMobileTrayOpen(false);
                  await applyWarpAndEnhance();
                }}
                className="min-h-[44px] inline-flex items-center justify-center gap-1 rounded-xl bg-indigo-600 px-2 text-xs font-semibold text-white"
              >
                <Check className="h-4 w-4" />
                Áp dụng
              </button>
            </div>
          )}

          {mobileTab === 'filter' && (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2">
                {FILTERS.map((item) => {
                  const active = filter === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      disabled={isProcessing}
                      onClick={() => handleSelectFilter(item.id)}
                      className={`min-h-[44px] flex items-center justify-between rounded-xl border px-3 py-2 text-left text-xs font-semibold transition ${
                        active
                          ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-200'
                          : 'border-zinc-200 bg-white text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300'
                      }`}
                    >
                      <span className="truncate">{FILTER_SHORT_NAME[item.id]}</span>
                      {active && <Check className="h-3.5 w-3.5 shrink-0 text-indigo-600" />}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => handleSelectFilter('auto-pro')}
                  className="min-h-[44px] rounded-xl border border-zinc-200 px-3 text-xs font-medium text-zinc-700 dark:border-zinc-800 dark:text-zinc-300"
                >
                  Đặt lại
                </button>
                {onApplyToAllPages && totalPages > 1 && (
                  <button
                    type="button"
                    disabled={applyingAll || isProcessing}
                    onClick={() => void handleApplyCurrentToAll()}
                    className="flex-1 min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-3 text-xs font-semibold text-white disabled:opacity-50"
                  >
                    <Layers className="h-3.5 w-3.5" />
                    {applyingAll ? 'Đang áp dụng...' : `Áp dụng cho tất cả (${totalPages})`}
                  </button>
                )}
              </div>
            </div>
          )}

          {mobileTab === 'adjust' && (
            <div className="space-y-3">
              <div className="space-y-1">
                <div className="flex justify-between text-xs tabular-nums">
                  <span>Độ sáng</span>
                  <span className="font-mono">{brightness > 0 ? `+${brightness}` : brightness}</span>
                </div>
                <input
                  type="range"
                  min={-50}
                  max={50}
                  value={brightness}
                  onPointerDown={() => setIsDraggingTone(true)}
                  onPointerUp={() => commitToneOnRelease()}
                  onPointerCancel={() => commitToneOnRelease()}
                  onTouchEnd={() => commitToneOnRelease()}
                  onChange={(e) => handleBrightnessChange(Number(e.target.value))}
                  className="w-full h-8 accent-indigo-600"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs tabular-nums">
                  <span>Tương phản</span>
                  <span className="font-mono">{contrast > 0 ? `+${contrast}` : contrast}</span>
                </div>
                <input
                  type="range"
                  min={-50}
                  max={50}
                  value={contrast}
                  onPointerDown={() => setIsDraggingTone(true)}
                  onPointerUp={() => commitToneOnRelease()}
                  onPointerCancel={() => commitToneOnRelease()}
                  onTouchEnd={() => commitToneOnRelease()}
                  onChange={(e) => handleContrastChange(Number(e.target.value))}
                  className="w-full h-8 accent-indigo-600"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs tabular-nums">
                  <span>Khử chói (Anti-Glare)</span>
                  <span className="font-mono">{antiGlare}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={antiGlare}
                  onPointerDown={() => setIsDraggingTone(true)}
                  onPointerUp={() => commitToneOnRelease()}
                  onPointerCancel={() => commitToneOnRelease()}
                  onTouchEnd={() => commitToneOnRelease()}
                  onChange={(e) => handleAntiGlareChange(Number(e.target.value))}
                  className="w-full h-8 accent-indigo-600"
                />
              </div>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    debouncedToneApply.cancel();
                    setBrightness(0);
                    setContrast(0);
                    setAntiGlare(50);
                    void applyWarpAndEnhance({ brightness: 0, contrast: 0, antiGlare: 50 });
                  }}
                  className="min-h-[44px] rounded-xl border border-zinc-200 px-3 text-xs font-medium text-zinc-700 dark:border-zinc-800 dark:text-zinc-300"
                >
                  Đặt lại
                </button>
                {onApplyToAllPages && totalPages > 1 && (
                  <button
                    type="button"
                    disabled={applyingAll || isProcessing}
                    onClick={() => void handleApplyCurrentToAll()}
                    className="flex-1 min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-3 text-xs font-semibold text-white disabled:opacity-50"
                  >
                    <Layers className="h-3.5 w-3.5" />
                    {applyingAll ? 'Đang áp dụng...' : `Áp dụng cho tất cả (${totalPages})`}
                  </button>
                )}
              </div>
            </div>
          )}

          {mobileTab === 'rotate' && (
            <div className="grid grid-cols-3 gap-2">
              <button
                type="button"
                disabled={isProcessing}
                onClick={() => handleRotate(-90)}
                className="min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 text-xs font-semibold text-zinc-800 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
              >
                <RotateCcw className="h-4 w-4" />
                Trái 90°
              </button>
              <button
                type="button"
                disabled={isProcessing}
                onClick={() => handleRotate(90)}
                className="min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 text-xs font-semibold text-zinc-800 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
              >
                <RotateCw className="h-4 w-4" />
                Phải 90°
              </button>
              <button
                type="button"
                disabled={isProcessing}
                onClick={handleToggleAutoRectify}
                className={`min-h-[44px] inline-flex items-center justify-center gap-1 rounded-xl border text-xs font-semibold ${
                  autoRectify
                    ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                    : 'border-zinc-200 text-zinc-600 dark:border-zinc-800 dark:text-zinc-400'
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                {autoRectify ? 'Phẳng: Bật' : 'Phẳng: Tắt'}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Mobile 4-Tab Editor Bottom Bar: 4 Góc | Bộ lọc | Tinh chỉnh | Xoay (>= 44px touch targets) */}
      <div className="lg:hidden shrink-0 border-t border-zinc-200 bg-white/95 px-2 py-1.5 pb-safe dark:border-zinc-800 dark:bg-zinc-950/95">
        <div className="grid grid-cols-4 gap-1">
          {[
            { id: 'crop' as const, label: '4 Góc', icon: Crop },
            { id: 'filter' as const, label: 'Bộ lọc', icon: Wand2 },
            { id: 'adjust' as const, label: 'Tinh chỉnh', icon: Sliders },
            { id: 'rotate' as const, label: 'Xoay', icon: RotateCw },
          ].map((item) => {
            const Icon = item.icon;
            const active =
              item.id === 'crop'
                ? mode === 'crop'
                : mobileTrayOpen && mobileTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setMobileTab(item.id);
                  if (item.id === 'crop') {
                    setMode('crop');
                    setMobileTrayOpen(true);
                  } else {
                    setMode('enhance');
                    setMobileTrayOpen((prev) => (mobileTab === item.id ? !prev : true));
                  }
                }}
                className={`flex min-h-[48px] flex-col items-center justify-center gap-0.5 rounded-xl text-[11px] font-semibold transition ${
                  active
                    ? 'bg-indigo-600/10 text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300'
                    : 'text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-900'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>
      </div>
      </div>

      {/* Dirty Unsaved Changes Confirmation Dialog */}
      {confirmCancelOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/60 backdrop-blur-xs p-4"
          onClick={() => setConfirmCancelOpen(false)}
        >
          <div
            className="w-full max-w-sm rounded-2xl border border-zinc-200 bg-white p-5 shadow-2xl space-y-4 dark:border-zinc-800 dark:bg-zinc-900"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                  Hủy các chỉnh sửa trên trang này?
                </h3>
                <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
                  Mọi thay đổi 4 góc, bộ lọc hoặc độ sáng vừa chỉnh sẽ được hoàn tác về trạng thái trước đó.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setConfirmCancelOpen(false)}
                className="flex h-10 w-10 items-center justify-center rounded-xl text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setConfirmCancelOpen(false)}
                className="min-h-[44px] rounded-xl border border-zinc-200 px-3 text-xs font-semibold text-zinc-700 hover:bg-zinc-50 dark:border-zinc-700 dark:text-zinc-200"
              >
                Tiếp tục sửa
              </button>
              <button
                type="button"
                onClick={() => void handleConfirmDiscard()}
                className="min-h-[44px] rounded-xl bg-rose-600 px-3 text-xs font-semibold text-white hover:bg-rose-700"
              >
                Bỏ thay đổi
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
