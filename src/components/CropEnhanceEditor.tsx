import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Contrast,
  CreditCard,
  Crop,
  Eye,
  Layers,
  Link2,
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
  CccdPageData,
  CccdSideState,
  DetectionMethod,
  FilterMode,
  Point2D,
  QuadPoints,
  RectificationReport,
  RotationAngle,
  ScannerPage,
} from '../types/scanner';
import {
  createId,
  resolveCccdSideSourceBlob,
  resolvePageSourceBlob,
} from '../db/scannerDb';
import { useDebouncedRafCallback } from '../hooks/useDebouncedCallback';
import { useResilientObjectUrl } from '../hooks/useObjectUrl';
import { getDeviceProfile } from '../core/deviceProfile';
import { visionClient } from '../services/workers/visionClient';
import { releaseCanvas, triggerHaptic } from '../utils/canvasMemory';
import { formatVietnameseError } from '../utils/errorMessages';
import {
  DEFAULT_FULL_FRAME_QUAD,
  clamp01,
  clampQuad,
  cloneQuad,
} from '../utils/geometry';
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
type CccdViewMode = 'front' | 'back' | 'sheet';

type DragTarget =
  | { kind: 'corner'; index: number }
  | { kind: 'edge'; index: number; startPt: Point2D; startQuad: QuadPoints };

function cloneSideState(side: CccdSideState): CccdSideState {
  return {
    ...side,
    corners: cloneQuad(side.corners),
  };
}

function buildRectificationBadges(
  report: RectificationReport | undefined,
  filter: FilterMode,
  width: number,
  height: number,
  cccdView?: CccdViewMode,
  isCccdPage?: boolean
): string[] {
  const tags: string[] = [];
  if (isCccdPage) {
    if (cccdView === 'front') tags.push('Mặt trước · ISO ID-1');
    else if (cccdView === 'back') tags.push('Mặt sau · ISO ID-1');
    else tags.push('CCCD 2 mặt');
  }
  tags.push(FILTER_SHORT_NAME[filter] ?? 'Auto Pro');
  if (width > 0 && height > 0) {
    tags.push(`${width}×${height}`);
  }
  if (isCccdPage && cccdView === 'sheet') {
    tags.push('Chuẩn A4 dọc');
    return tags;
  }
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
  const isCccdPage = page.pageKind === 'cccd' && Boolean(page.cccd);

  const [mode, setMode] = useState<'enhance' | 'crop'>(initialMode);
  const [cccdView, setCccdView] = useState<CccdViewMode>(() =>
    isCccdPage ? (initialMode === 'crop' ? 'front' : 'sheet') : 'sheet'
  );
  const [cccdFront, setCccdFront] = useState<CccdSideState | null>(() =>
    page.cccd ? cloneSideState(page.cccd.front) : null
  );
  const [cccdBack, setCccdBack] = useState<CccdSideState | null>(() =>
    page.cccd ? cloneSideState(page.cccd.back) : null
  );
  const [syncCccdFilters, setSyncCccdFilters] = useState<boolean>(
    () => page.cccd?.layout?.syncFilters ?? true
  );
  const [cccdCornersPendingApply, setCccdCornersPendingApply] = useState(false);

  const [mobileTab, setMobileTab] = useState<MobileEditorTab>(
    initialMode === 'crop' ? 'crop' : 'filter'
  );
  const [mobileTrayOpen, setMobileTrayOpen] = useState(initialMode === 'crop');
  const [confirmCancelOpen, setConfirmCancelOpen] = useState(false);
  const [isDirty, setIsDirty] = useState(false);
  const [applyingAll, setApplyingAll] = useState(false);

  const initialSnapshotRef = useRef<Partial<ScannerPage>>({
    corners: cloneQuad(page.corners),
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
    cccd: page.cccd
      ? {
          front: cloneSideState(page.cccd.front),
          back: cloneSideState(page.cccd.back),
          layout: { ...page.cccd.layout },
        }
      : undefined,
  });

  const [corners, setCorners] = useState<QuadPoints>(cloneQuad(page.corners));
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
  const lastRetryActionRef = useRef<(() => Promise<void>) | null>(null);

  // Instant optimistic preview Blob rendered BEFORE IndexedDB write finishes
  const [livePreviewBlob, setLivePreviewBlob] = useState<Blob | null>(null);
  const [livePreviewBlobId, setLivePreviewBlobId] = useState<string | null>(null);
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

  const stageViewportRef = useRef<HTMLDivElement | null>(null);
  const imgBoxRef = useRef<HTMLDivElement | null>(null);
  const originalImgRef = useRef<HTMLImageElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const warpSeqRef = useRef(0);
  const cropImgRetryRef = useRef(0);

  const [stageBox, setStageBox] = useState<{ w: number; h: number }>({ w: 360, h: 480 });
  const [cropNaturalSize, setCropNaturalSize] = useState<{ w: number; h: number }>({
    w: Math.max(1, page.originalWidth || page.width || 1200),
    h: Math.max(1, page.originalHeight || page.height || 1600),
  });

  // Active CCCD side helper
  const activeCccdSide: CccdSideState | null =
    isCccdPage && cccdView === 'front'
      ? cccdFront
      : isCccdPage && cccdView === 'back'
        ? cccdBack
        : null;

  // Derived active values for the current editing target (Front side, Back side, A4 Sheet, or Standard page)
  const activeCorners = activeCccdSide ? activeCccdSide.corners : corners;
  const activeFilter = activeCccdSide ? activeCccdSide.filter : filter;
  const activeBrightness = activeCccdSide ? activeCccdSide.brightness : brightness;
  const activeContrast = activeCccdSide ? activeCccdSide.contrast : contrast;
  const activeAntiGlare = activeCccdSide ? activeCccdSide.antiGlare : antiGlare;
  const activeRotation = activeCccdSide ? activeCccdSide.rotation : rotation;
  const activeAutoRectify = activeCccdSide ? activeCccdSide.autoRectify : autoRectify;
  const activeDetectionMethod = activeCccdSide
    ? activeCccdSide.detectionMethod
    : detectionMethod;
  const activeDetectionConfidence = activeCccdSide
    ? activeCccdSide.detectionConfidence
    : detectionConfidence;

  // Active source Blob for 4-corner crop mode (with automatic fallback to processedBlob if original missing!)
  const cropSourceBlob: Blob | null = useMemo(() => {
    if (isCccdPage) {
      const targetSide =
        cccdView === 'back' ? cccdBack : cccdFront;
      if (targetSide?.originalBlob && targetSide.originalBlob.size > 0) {
        return targetSide.originalBlob;
      }
      if (targetSide?.processedBlob && targetSide.processedBlob.size > 0) {
        return targetSide.processedBlob;
      }
    }
    if (page.originalBlob && page.originalBlob.size > 0) {
      return page.originalBlob;
    }
    return page.processedBlob && page.processedBlob.size > 0 ? page.processedBlob : null;
  }, [isCccdPage, cccdView, cccdFront, cccdBack, page.originalBlob, page.processedBlob]);

  const cropSourceBlobId: string | null = useMemo(() => {
    if (isCccdPage) {
      const targetSide = cccdView === 'back' ? cccdBack : cccdFront;
      if (targetSide?.originalBlobId) return targetSide.originalBlobId;
      if (targetSide?.processedBlobId) return targetSide.processedBlobId;
    }
    return page.originalBlobId ?? page.processedBlobId ?? null;
  }, [isCccdPage, cccdView, cccdFront, cccdBack, page.originalBlobId, page.processedBlobId]);

  // Persistent blobId-cached ObjectURL — NEVER revoked on tab switches!
  const { url: cropOriginalUrl, recover: recoverCropOriginalUrl } = useResilientObjectUrl(
    cropSourceBlob,
    cropSourceBlobId
  );

  // Sync editor state when active page switches
  useEffect(() => {
    const nextIsCccd = page.pageKind === 'cccd' && Boolean(page.cccd);
    setCorners(cloneQuad(page.corners));
    setAutoRectify(page.autoRectify ?? true);
    setRectification(page.rectification);
    setFilter(page.filter);
    setBrightness(page.brightness);
    setContrast(page.contrast);
    setAntiGlare(page.antiGlare ?? 50);
    setRotation(page.rotation);
    setDetectionMethod(page.detectionMethod);
    setDetectionConfidence(page.detectionConfidence);
    setCccdFront(page.cccd ? cloneSideState(page.cccd.front) : null);
    setCccdBack(page.cccd ? cloneSideState(page.cccd.back) : null);
    setSyncCccdFilters(page.cccd?.layout?.syncFilters ?? true);
    setCccdView(nextIsCccd ? (initialMode === 'crop' ? 'front' : 'sheet') : 'sheet');
    setCccdCornersPendingApply(false);
    setZoom(1);
    setErrorMsg(null);
    lastRetryActionRef.current = null;
    setShowOriginalCompare(false);
    setDragTarget(null);
    setLoupePoint(null);
    setLivePreviewBlob(null);
    setLivePreviewBlobId(null);
    setLiveDimensions({ w: page.width, h: page.height });
    setIsDraggingTone(false);
    setIsDirty(false);
    setConfirmCancelOpen(false);
    setCropNaturalSize({
      w: Math.max(1, page.originalWidth || page.width || 1200),
      h: Math.max(1, page.originalHeight || page.height || 1600),
    });
    initialSnapshotRef.current = {
      corners: cloneQuad(page.corners),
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
      cccd: page.cccd
        ? {
            front: cloneSideState(page.cccd.front),
            back: cloneSideState(page.cccd.back),
            layout: { ...page.cccd.layout },
          }
        : undefined,
    };
    committedToneRef.current = {
      brightness: page.brightness,
      contrast: page.contrast,
      antiGlare: page.antiGlare ?? 50,
    };
  }, [page.id]);

  // Update natural aspect hint when switching CCCD front/back crop target
  useEffect(() => {
    cropImgRetryRef.current = 0;
    if (isCccdPage) {
      const s = cccdView === 'back' ? cccdBack : cccdFront;
      if (s && s.originalWidth > 0 && s.originalHeight > 0) {
        setCropNaturalSize({ w: s.originalWidth, h: s.originalHeight });
      }
    } else if (page.originalWidth > 0 && page.originalHeight > 0) {
      setCropNaturalSize({ w: page.originalWidth, h: page.originalHeight });
    }
  }, [isCccdPage, cccdView, cccdFront?.originalWidth, cccdFront?.originalHeight, cccdBack?.originalWidth, cccdBack?.originalHeight, page.originalWidth, page.originalHeight]);

  // Update committed tone ref when switching CCCD view
  useEffect(() => {
    committedToneRef.current = {
      brightness: activeBrightness,
      contrast: activeContrast,
      antiGlare: activeAntiGlare,
    };
  }, [cccdView]);

  useEffect(() => {
    setLiveDimensions({ w: page.width, h: page.height });
  }, [page.width, page.height]);

  // ResizeObserver on preview stage: dynamically adapts preview box when mobile tool tray opens/closes
  // so the full document/card is ALWAYS visible without ever clipping top/bottom edges!
  useEffect(() => {
    const el = stageViewportRef.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 32 && rect.height > 32) {
        setStageBox({ w: rect.width, h: rect.height });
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
  }, [mobileTrayOpen, mode, cccdView]);

  // Exact fitted dimensions for 4-corner crop box so corner handles stay 100% aligned & unclipped
  const fittedCropBox = useMemo(() => {
    const handlePad = 48; // 24px per side for 48x48px touch handles
    const availW = Math.max(120, stageBox.w - handlePad);
    const availH = Math.max(120, stageBox.h - handlePad);
    const aspect = cropNaturalSize.w / Math.max(1, cropNaturalSize.h);

    let w = availW;
    let h = w / aspect;
    if (h > availH) {
      h = availH;
      w = h * aspect;
    }
    return {
      width: Math.max(96, Math.round(w)),
      height: Math.max(96, Math.round(h)),
    };
  }, [stageBox.w, stageBox.h, cropNaturalSize.w, cropNaturalSize.h]);

  // Precision 2.5x magnifier loupe while dragging any corner or midpoint handle
  useEffect(() => {
    const canvas = loupeCanvasRef.current;
    if (!loupePoint || !canvas || !originalImgRef.current) return;
    const img = originalImgRef.current;
    if (!img.complete || !img.naturalWidth || !img.naturalHeight) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = canvas.width;
    const LOUPE_ZOOM = 2.5;
    const displayW = img.clientWidth || fittedCropBox.width || img.naturalWidth;
    const displayH = img.clientHeight || fittedCropBox.height || img.naturalHeight;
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

    // Precision crosshair centered on the exact corner coordinate
    ctx.strokeStyle = '#4f46e5';
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    ctx.moveTo(size / 2, 12);
    ctx.lineTo(size / 2, size - 12);
    ctx.moveTo(12, size / 2);
    ctx.lineTo(size - 12, size / 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(size / 2, size / 2, 5, 0, Math.PI * 2);
    ctx.stroke();
  }, [loupePoint, fittedCropBox.width, fittedCropBox.height]);

  // Free loupe canvas GPU texture on unmount for iOS Safari RAM safety
  useEffect(() => {
    return () => {
      releaseCanvas(loupeCanvasRef.current);
    };
  }, []);

  // ==================== CCCD DUAL-SIDE RECOMPOSITION ====================

  const applyCccdCompose = useCallback(
    async (overrides?: {
      front?: CccdSideState;
      back?: CccdSideState;
      pageRotation?: RotationAngle;
      syncFilters?: boolean;
    }) => {
      const fState = overrides?.front ?? cccdFront;
      const bState = overrides?.back ?? cccdBack;
      if (!fState || !bState) return;

      const seq = ++warpSeqRef.current;
      const nextPageRot = overrides?.pageRotation ?? rotation;
      const nextSync = overrides?.syncFilters ?? syncCccdFilters;

      const runner = async () => {
        setIsProcessing(true);
        setErrorMsg(null);
        try {
          const [frontSrc, backSrc] = await Promise.all([
            resolveCccdSideSourceBlob(fState, page),
            resolveCccdSideSourceBlob(bState, page),
          ]);

          const composed = await visionClient.composeCccd({
            front: {
              blob: frontSrc,
              corners: fState.corners,
              rotation: fState.rotation,
              filter: fState.filter,
              brightness: fState.brightness,
              contrast: fState.contrast,
              antiGlare: fState.antiGlare,
              autoRectify: fState.autoRectify,
            },
            back: {
              blob: backSrc,
              corners: bState.corners,
              rotation: bState.rotation,
              filter: bState.filter,
              brightness: bState.brightness,
              contrast: bState.contrast,
              antiGlare: bState.antiGlare,
              autoRectify: bState.autoRectify,
            },
            useOnnx,
            filter: fState.filter,
            pageRotation: nextPageRot,
            pageWidth: page.cccd?.layout?.pageWidth || 1556,
            pageHeight: page.cccd?.layout?.pageHeight || 2200,
          });

          if (seq !== warpSeqRef.current) return;

          const nextFront: CccdSideState = {
            ...fState,
            originalBlob: composed.frontOriginalBlob,
            processedBlobId: createId('blob'),
            processedBlob: composed.frontProcessedBlob,
            originalWidth: composed.frontMeta.originalWidth,
            originalHeight: composed.frontMeta.originalHeight,
            corners: cloneQuad(fState.corners),
          };
          const nextBack: CccdSideState = {
            ...bState,
            originalBlob: composed.backOriginalBlob,
            processedBlobId: createId('blob'),
            processedBlob: composed.backProcessedBlob,
            originalWidth: composed.backMeta.originalWidth,
            originalHeight: composed.backMeta.originalHeight,
            corners: cloneQuad(bState.corners),
          };
          const nextCccd: CccdPageData = {
            front: nextFront,
            back: nextBack,
            layout: {
              pageWidth: page.cccd?.layout?.pageWidth || 1556,
              pageHeight: page.cccd?.layout?.pageHeight || 2200,
              cardAspectRatio: page.cccd?.layout?.cardAspectRatio || 85.6 / 53.98,
              syncFilters: nextSync,
            },
          };

          const previewId = createId('blob');
          setCccdFront(nextFront);
          setCccdBack(nextBack);
          setLivePreviewBlob(composed.processedBlob);
          setLivePreviewBlobId(previewId);
          setLiveDimensions({ w: composed.width, h: composed.height });
          setProcessMs(composed.durationMs);
          setCccdCornersPendingApply(false);
          setIsProcessing(false);
          setIsDirty(true);

          const activeSideAfter =
            cccdView === 'front' ? nextFront : cccdView === 'back' ? nextBack : nextFront;
          committedToneRef.current = {
            brightness: activeSideAfter.brightness,
            contrast: activeSideAfter.contrast,
            antiGlare: activeSideAfter.antiGlare,
          };

          void onSavePage(page.id, {
            pageKind: 'cccd',
            cccd: nextCccd,
            filter: nextFront.filter,
            brightness: nextFront.brightness,
            contrast: nextFront.contrast,
            antiGlare: nextFront.antiGlare,
            autoRectify: nextFront.autoRectify || nextBack.autoRectify,
            rotation: nextPageRot,
            processedBlob: composed.processedBlob,
            thumbnailBlob: composed.thumbnailBlob,
            width: composed.width,
            height: composed.height,
          });
        } catch (err) {
          if (seq === warpSeqRef.current) {
            setErrorMsg(formatVietnameseError(err, 'Lỗi ghép lại 2 mặt CCCD'));
          }
        } finally {
          if (seq === warpSeqRef.current) {
            setIsProcessing(false);
          }
        }
      };

      lastRetryActionRef.current = runner;
      await runner();
    },
    [cccdFront, cccdBack, rotation, syncCccdFilters, page, useOnnx, cccdView, onSavePage]
  );

  // ==================== STANDARD SINGLE-PAGE WARP & ENHANCE ====================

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
      // Delegate dual-side CCCD pages to independent 2-side composer
      if (isCccdPage && cccdFront && cccdBack) {
        let nextFront = cloneSideState(cccdFront);
        let nextBack = cloneSideState(cccdBack);
        let nextPageRot = rotation;

        const applyTonePatch = (side: CccdSideState): CccdSideState => ({
          ...side,
          filter: overrides?.filter ?? side.filter,
          brightness: overrides?.brightness ?? side.brightness,
          contrast: overrides?.contrast ?? side.contrast,
          antiGlare: overrides?.antiGlare ?? side.antiGlare,
          autoRectify: overrides?.autoRectify ?? side.autoRectify,
        });

        if (cccdView === 'front') {
          nextFront = applyTonePatch({
            ...nextFront,
            corners: overrides?.corners ? cloneQuad(overrides.corners) : nextFront.corners,
            rotation: overrides?.rotation ?? nextFront.rotation,
            detectionMethod: overrides?.detectionMethod ?? nextFront.detectionMethod,
            detectionConfidence: overrides?.detectionConfidence ?? nextFront.detectionConfidence,
          });
          if (
            syncCccdFilters &&
            (overrides?.filter !== undefined ||
              overrides?.brightness !== undefined ||
              overrides?.contrast !== undefined ||
              overrides?.antiGlare !== undefined ||
              overrides?.autoRectify !== undefined)
          ) {
            nextBack = applyTonePatch(nextBack);
          }
        } else if (cccdView === 'back') {
          nextBack = applyTonePatch({
            ...nextBack,
            corners: overrides?.corners ? cloneQuad(overrides.corners) : nextBack.corners,
            rotation: overrides?.rotation ?? nextBack.rotation,
            detectionMethod: overrides?.detectionMethod ?? nextBack.detectionMethod,
            detectionConfidence: overrides?.detectionConfidence ?? nextBack.detectionConfidence,
          });
          if (
            syncCccdFilters &&
            (overrides?.filter !== undefined ||
              overrides?.brightness !== undefined ||
              overrides?.contrast !== undefined ||
              overrides?.antiGlare !== undefined ||
              overrides?.autoRectify !== undefined)
          ) {
            nextFront = applyTonePatch(nextFront);
          }
        } else {
          // Sheet-level changes apply filter/tone/autoRectify to both sides, rotation to the A4 sheet
          nextFront = applyTonePatch(nextFront);
          nextBack = applyTonePatch(nextBack);
          if (overrides?.rotation !== undefined) {
            nextPageRot = overrides.rotation;
          }
        }

        setCccdFront(nextFront);
        setCccdBack(nextBack);
        if (overrides?.filter !== undefined) setFilter(overrides.filter);
        if (overrides?.brightness !== undefined) setBrightness(overrides.brightness);
        if (overrides?.contrast !== undefined) setContrast(overrides.contrast);
        if (overrides?.antiGlare !== undefined) setAntiGlare(overrides.antiGlare);
        if (overrides?.autoRectify !== undefined) setAutoRectify(overrides.autoRectify);
        if (cccdView === 'sheet' && overrides?.rotation !== undefined) {
          setRotation(overrides.rotation);
        }

        await applyCccdCompose({
          front: nextFront,
          back: nextBack,
          pageRotation: nextPageRot,
        });
        return;
      }

      const seq = ++warpSeqRef.current;
      const nextCorners = overrides?.corners ?? corners;
      const nextAutoRectify = overrides?.autoRectify ?? autoRectify;
      const nextFilter = overrides?.filter ?? filter;
      const nextBrightness = overrides?.brightness ?? brightness;
      const nextContrast = overrides?.contrast ?? contrast;
      const nextAntiGlare = overrides?.antiGlare ?? antiGlare;
      const nextRotation = overrides?.rotation ?? rotation;

      const runner = async () => {
        setIsProcessing(true);
        setErrorMsg(null);
        try {
          const sourceBlob = await resolvePageSourceBlob(page);
          const result = await visionClient.warpAndEnhance({
            originalBlob: sourceBlob,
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

          committedToneRef.current = {
            brightness: nextBrightness,
            contrast: nextContrast,
            antiGlare: nextAntiGlare,
          };
          setLivePreviewBlob(result.processedBlob);
          setLivePreviewBlobId(createId('blob'));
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
            setErrorMsg(formatVietnameseError(err, 'Lỗi xử lý ảnh'));
          }
        } finally {
          if (seq === warpSeqRef.current) {
            setIsProcessing(false);
          }
        }
      };

      lastRetryActionRef.current = runner;
      await runner();
    },
    [
      isCccdPage,
      cccdFront,
      cccdBack,
      cccdView,
      syncCccdFilters,
      applyCccdCompose,
      page,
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
    nextBrightness = activeBrightness,
    nextContrast = activeContrast,
    nextAntiGlare = activeAntiGlare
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

  const updateLocalToneDraft = (patch: {
    brightness?: number;
    contrast?: number;
    antiGlare?: number;
  }) => {
    if (isCccdPage && cccdView === 'front' && cccdFront) {
      setCccdFront((prev) => (prev ? { ...prev, ...patch } : prev));
    } else if (isCccdPage && cccdView === 'back' && cccdBack) {
      setCccdBack((prev) => (prev ? { ...prev, ...patch } : prev));
    } else {
      if (patch.brightness !== undefined) setBrightness(patch.brightness);
      if (patch.contrast !== undefined) setContrast(patch.contrast);
      if (patch.antiGlare !== undefined) setAntiGlare(patch.antiGlare);
    }
  };

  const handleBrightnessChange = (val: number) => {
    updateLocalToneDraft({ brightness: val });
    if (!isDraggingTone || !isMobileDevice) {
      debouncedToneApply.trigger(val, activeContrast, activeAntiGlare);
    }
  };

  const handleContrastChange = (val: number) => {
    updateLocalToneDraft({ contrast: val });
    if (!isDraggingTone || !isMobileDevice) {
      debouncedToneApply.trigger(activeBrightness, val, activeAntiGlare);
    }
  };

  const handleAntiGlareChange = (val: number) => {
    updateLocalToneDraft({ antiGlare: val });
    if (!isDraggingTone || !isMobileDevice) {
      debouncedToneApply.trigger(activeBrightness, activeContrast, val);
    }
  };

  // Instant 60fps CSS filter preview while user drags tone sliders before Worker finishes
  const cssPreviewFilter = (() => {
    const dB = activeBrightness - committedToneRef.current.brightness;
    const dC = activeContrast - committedToneRef.current.contrast;
    const dG = activeAntiGlare - committedToneRef.current.antiGlare;
    if (!isDraggingTone && dB === 0 && dC === 0 && dG === 0) return undefined;
    const bFactor = Math.max(0.55, Math.min(1.6, 1 + dB * 0.008 - dG * 0.0012));
    const cFactor = Math.max(0.6, Math.min(1.75, 1 + dC * 0.011 + dG * 0.0022));
    return `brightness(${bFactor.toFixed(3)}) contrast(${cFactor.toFixed(3)})`;
  })();

  const updateActiveCornersState = (
    updater: (prev: QuadPoints) => QuadPoints,
    meta?: { detectionMethod?: DetectionMethod; detectionConfidence?: number }
  ) => {
    if (isCccdPage && cccdView === 'front') {
      setCccdFront((prev) =>
        prev
          ? {
              ...prev,
              corners: updater(prev.corners),
              detectionMethod: meta?.detectionMethod ?? prev.detectionMethod,
              detectionConfidence: meta?.detectionConfidence ?? prev.detectionConfidence,
            }
          : prev
      );
      setCccdCornersPendingApply(true);
      return;
    }
    if (isCccdPage && cccdView === 'back') {
      setCccdBack((prev) =>
        prev
          ? {
              ...prev,
              corners: updater(prev.corners),
              detectionMethod: meta?.detectionMethod ?? prev.detectionMethod,
              detectionConfidence: meta?.detectionConfidence ?? prev.detectionConfidence,
            }
          : prev
      );
      setCccdCornersPendingApply(true);
      return;
    }
    setCorners(updater);
    if (meta?.detectionMethod !== undefined) setDetectionMethod(meta.detectionMethod);
    if (meta?.detectionConfidence !== undefined) setDetectionConfidence(meta.detectionConfidence);
  };

  const handleReprocessFromOriginal = async () => {
    const runner = async () => {
      setIsDetecting(true);
      setErrorMsg(null);
      try {
        if (isCccdPage && cccdFront && cccdBack) {
          const [frontSrc, backSrc] = await Promise.all([
            resolveCccdSideSourceBlob(cccdFront, page),
            resolveCccdSideSourceBlob(cccdBack, page),
          ]);
          const [fDet, bDet] = await Promise.all([
            visionClient.detectCorners(frontSrc, useOnnx, { minAreaFraction: 0.03 }),
            visionClient.detectCorners(backSrc, useOnnx, { minAreaFraction: 0.03 }),
          ]);
          const nextFront: CccdSideState = {
            ...cccdFront,
            corners: fDet.corners,
            detectionMethod: fDet.method,
            detectionConfidence: fDet.confidence,
            autoRectify: true,
            filter: 'auto-pro',
            brightness: 0,
            contrast: 0,
            antiGlare: 50,
          };
          const nextBack: CccdSideState = {
            ...cccdBack,
            corners: bDet.corners,
            detectionMethod: bDet.method,
            detectionConfidence: bDet.confidence,
            autoRectify: true,
            filter: 'auto-pro',
            brightness: 0,
            contrast: 0,
            antiGlare: 50,
          };
          setCccdFront(nextFront);
          setCccdBack(nextBack);
          setDetectMs(fDet.durationMs + bDet.durationMs);
          await applyCccdCompose({ front: nextFront, back: nextBack });
          return;
        }

        const sourceBlob = await resolvePageSourceBlob(page);
        const result = await visionClient.detectCorners(sourceBlob, useOnnx);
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
        setErrorMsg(formatVietnameseError(err, 'Không thể xử lý lại trang từ ảnh gốc'));
      } finally {
        setIsDetecting(false);
      }
    };
    lastRetryActionRef.current = runner;
    await runner();
  };

  const handleAutoDetect = async () => {
    const runner = async () => {
      setIsDetecting(true);
      setErrorMsg(null);
      try {
        if (isCccdPage && cccdFront && cccdBack) {
          const targetKey: 'front' | 'back' = cccdView === 'back' ? 'back' : 'front';
          const targetSide = targetKey === 'back' ? cccdBack : cccdFront;
          if (cccdView === 'sheet') setCccdView('front');
          const sideSrc = await resolveCccdSideSourceBlob(targetSide, page);
          const result = await visionClient.detectCorners(sideSrc, useOnnx, {
            minAreaFraction: 0.03,
          });
          const updatedSide: CccdSideState = {
            ...targetSide,
            corners: result.corners,
            detectionMethod: result.method,
            detectionConfidence: result.confidence,
          };
          setDetectMs(result.durationMs);
          triggerHaptic(10);
          if (targetKey === 'front') {
            setCccdFront(updatedSide);
            await applyCccdCompose({ front: updatedSide, back: cccdBack });
          } else {
            setCccdBack(updatedSide);
            await applyCccdCompose({ front: cccdFront, back: updatedSide });
          }
          return;
        }

        const sourceBlob = await resolvePageSourceBlob(page);
        const result = await visionClient.detectCorners(sourceBlob, useOnnx);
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
        setErrorMsg(formatVietnameseError(err, 'Không thể tự động dò 4 góc'));
      } finally {
        setIsDetecting(false);
      }
    };
    lastRetryActionRef.current = runner;
    await runner();
  };

  const handleResetFullFrame = () => {
    const full: QuadPoints = cloneQuad(DEFAULT_FULL_FRAME_QUAD);
    if (isCccdPage && cccdView === 'sheet') {
      setCccdView('front');
    }
    updateActiveCornersState(() => full, {
      detectionMethod: 'full-frame',
      detectionConfidence: 1,
    });
    setIsDirty(true);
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
      updateActiveCornersState((prev) => {
        const next: QuadPoints = cloneQuad(prev);
        next[dragTarget.index] = pt;
        return clampQuad(next);
      });
    } else if (dragTarget.kind === 'edge') {
      const dx = pt.x - dragTarget.startPt.x;
      const dy = pt.y - dragTarget.startPt.y;
      const i1 = dragTarget.index;
      const i2 = (dragTarget.index + 1) % 4;
      const next: QuadPoints = cloneQuad(dragTarget.startQuad);
      next[i1] = {
        x: clamp01(dragTarget.startQuad[i1].x + dx),
        y: clamp01(dragTarget.startQuad[i1].y + dy),
      };
      next[i2] = {
        x: clamp01(dragTarget.startQuad[i2].x + dx),
        y: clamp01(dragTarget.startQuad[i2].y + dy),
      };
      updateActiveCornersState(() => next);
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

  const handleSwitchCccdView = async (nextView: CccdViewMode) => {
    if (!isCccdPage || nextView === cccdView) return;
    setDragTarget(null);
    setLoupePoint(null);

    if (nextView === 'sheet') {
      setCccdView('sheet');
      setMode('enhance');
      if (cccdCornersPendingApply) {
        await applyCccdCompose();
      }
      return;
    }

    // Switching between Front & Back keeps current crop/enhance mode smoothly
    setCccdView(nextView);
  };

  const handleEnterCropMode = () => {
    if (isCccdPage && cccdView === 'sheet') {
      setCccdView('front');
    }
    setMode('crop');
  };

  const handleApplyCrop = async () => {
    if (isCccdPage && cccdFront && cccdBack) {
      await applyCccdCompose({ front: cccdFront, back: cccdBack });
      setCccdView('sheet');
      setMode('enhance');
      return;
    }
    await applyWarpAndEnhance();
    setMode('enhance');
  };

  const handleDoneClick = async () => {
    triggerHaptic(10);
    debouncedToneApply.cancel();
    if (mode === 'crop' || cccdCornersPendingApply) {
      await handleApplyCrop();
    } else {
      const committed = committedToneRef.current;
      if (
        committed.brightness !== activeBrightness ||
        committed.contrast !== activeContrast ||
        committed.antiGlare !== activeAntiGlare
      ) {
        await applyWarpAndEnhance({
          brightness: activeBrightness,
          contrast: activeContrast,
          antiGlare: activeAntiGlare,
        });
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
      await onApplyToAllPages({
        filter: activeFilter,
        brightness: activeBrightness,
        contrast: activeContrast,
        antiGlare: activeAntiGlare,
      });
      triggerHaptic(12);
    } finally {
      setApplyingAll(false);
    }
  };

  const handleRotate = (delta: 90 | -90) => {
    const nextRot = ((((activeRotation + delta) % 360) + 360) % 360) as RotationAngle;
    if (isCccdPage && cccdView === 'front' && cccdFront) {
      setCccdFront((prev) => (prev ? { ...prev, rotation: nextRot } : prev));
    } else if (isCccdPage && cccdView === 'back' && cccdBack) {
      setCccdBack((prev) => (prev ? { ...prev, rotation: nextRot } : prev));
    } else {
      setRotation(nextRot);
    }
    void applyWarpAndEnhance({ rotation: nextRot });
  };

  const handleSelectFilter = (nextFilter: FilterMode) => {
    if (isCccdPage && cccdView === 'front' && cccdFront) {
      setCccdFront((prev) => (prev ? { ...prev, filter: nextFilter } : prev));
    } else if (isCccdPage && cccdView === 'back' && cccdBack) {
      setCccdBack((prev) => (prev ? { ...prev, filter: nextFilter } : prev));
    } else {
      setFilter(nextFilter);
    }
    void applyWarpAndEnhance({ filter: nextFilter });
  };

  const handleToggleAutoRectify = () => {
    const next = !activeAutoRectify;
    if (isCccdPage && cccdView === 'front' && cccdFront) {
      setCccdFront((prev) => (prev ? { ...prev, autoRectify: next } : prev));
    } else if (isCccdPage && cccdView === 'back' && cccdBack) {
      setCccdBack((prev) => (prev ? { ...prev, autoRectify: next } : prev));
    } else {
      setAutoRectify(next);
    }
    void applyWarpAndEnhance({ autoRectify: next });
  };

  const polygonStr = activeCorners.map((c) => `${c.x * 100},${c.y * 100}`).join(' ');
  const midpoints: Array<{ x: number; y: number; angleDeg: number }> = [0, 1, 2, 3].map((i) => {
    const a = activeCorners[i];
    const b = activeCorners[(i + 1) % 4];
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
    const top = lerpPt(activeCorners[0], activeCorners[1], t);
    const bottom = lerpPt(activeCorners[3], activeCorners[2], t);
    const left = lerpPt(activeCorners[0], activeCorners[3], t);
    const right = lerpPt(activeCorners[1], activeCorners[2], t);
    return [
      { x1: top.x * 100, y1: top.y * 100, x2: bottom.x * 100, y2: bottom.y * 100 },
      { x1: left.x * 100, y1: left.y * 100, x2: right.x * 100, y2: right.y * 100 },
    ];
  });

  // Finger-dodging loupe placement when dragged corner is near the top edge
  const loupePositionClass = (() => {
    if (!loupePoint) return 'left-3 bottom-3';
    const onLeftHalf = loupePoint.x < 0.5;
    return onLeftHalf ? 'right-3 bottom-3' : 'left-3 bottom-3';
  })();

  const origW = activeCccdSide?.originalWidth || page.originalWidth || page.width;
  const origH = activeCccdSide?.originalHeight || page.originalHeight || page.height;
  const isLegacyLowResOriginal = Math.max(origW, origH) > 0 && Math.max(origW, origH) < 500;

  const displayDimensions =
    isCccdPage && cccdView !== 'sheet'
      ? { w: 1040, h: 656 }
      : liveDimensions;

  const rectificationBadges = buildRectificationBadges(
    rectification,
    activeFilter,
    displayDimensions.w,
    displayDimensions.h,
    isCccdPage ? cccdView : undefined,
    isCccdPage
  );

  // Enhance-mode display blob + stable blobId
  const enhanceDisplay = useMemo(() => {
    if (showOriginalCompare) {
      return {
        blob: cropSourceBlob,
        blobId: cropSourceBlobId,
        alt: isCccdPage
          ? cccdView === 'front'
            ? 'Ảnh gốc mặt trước CCCD'
            : cccdView === 'back'
              ? 'Ảnh gốc mặt sau CCCD'
              : 'Ảnh gốc CCCD'
          : 'Ảnh gốc',
      };
    }
    if (isCccdPage && cccdView === 'front' && cccdFront) {
      const b = cccdFront.processedBlob ?? cccdFront.originalBlob;
      const id = cccdFront.processedBlob ? cccdFront.processedBlobId : cccdFront.originalBlobId;
      return { blob: b, blobId: id ?? null, alt: 'Mặt trước CCCD đã cắt phẳng' };
    }
    if (isCccdPage && cccdView === 'back' && cccdBack) {
      const b = cccdBack.processedBlob ?? cccdBack.originalBlob;
      const id = cccdBack.processedBlob ? cccdBack.processedBlobId : cccdBack.originalBlobId;
      return { blob: b, blobId: id ?? null, alt: 'Mặt sau CCCD đã cắt phẳng' };
    }
    return {
      blob: livePreviewBlob ?? page.processedBlob,
      blobId: livePreviewBlob ? livePreviewBlobId : page.processedBlobId ?? null,
      alt: isCccdPage ? 'Trang ghép 2 mặt CCCD A4' : 'Bản quét đã xử lý',
    };
  }, [
    showOriginalCompare,
    cropSourceBlob,
    cropSourceBlobId,
    isCccdPage,
    cccdView,
    cccdFront,
    cccdBack,
    livePreviewBlob,
    livePreviewBlobId,
    page.processedBlob,
    page.processedBlobId,
  ]);

  const cropAltText = isCccdPage
    ? cccdView === 'back'
      ? 'Ảnh gốc mặt sau CCCD hiệu chỉnh 4 góc'
      : 'Ảnh gốc mặt trước CCCD hiệu chỉnh 4 góc'
    : 'Ảnh gốc hiệu chỉnh 4 góc';

  const renderInspectorControls = () => (
    <div className="space-y-5">
      {isLegacyLowResOriginal && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-[11px] text-amber-900 dark:border-amber-500/40 dark:bg-amber-950/40 dark:text-amber-200 space-y-1">
          <div className="flex items-center gap-1.5 font-semibold">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>Ảnh gốc lưu cũ quá nhỏ ({origW}×{origH}px)</span>
          </div>
          <p className="leading-relaxed opacity-90">
            Trang này có ảnh gốc dưới 500px từ phiên bản cũ. Hãy tải lại tệp ảnh gốc mới
            để đạt độ nét Flatbed v4 tối đa.
          </p>
        </div>
      )}

      {/* CCCD 2-Side Sync Filter Toggle */}
      {isCccdPage && (
        <div className="rounded-xl border border-cyan-200/80 bg-cyan-50/70 p-3 space-y-2 dark:border-cyan-500/30 dark:bg-cyan-950/30">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-950 dark:text-cyan-100">
                <CreditCard className="h-3.5 w-3.5 text-cyan-600 dark:text-cyan-400" />
                <span>CCCD 2 mặt · A4 1556×2200</span>
              </div>
              <div className="text-[10px] text-cyan-800/80 dark:text-cyan-300/80">
                Chuẩn thẻ ISO ID-1 (85.6 × 53.98 mm · 1.586:1)
              </div>
            </div>
          </div>
          <label className="flex items-center justify-between gap-2 pt-1 text-[11px] font-medium text-cyan-900 dark:text-cyan-200 cursor-pointer">
            <span className="inline-flex items-center gap-1.5">
              <Link2 className="h-3 w-3" />
              Đồng bộ bộ lọc 2 mặt
            </span>
            <input
              type="checkbox"
              checked={syncCccdFilters}
              onChange={(e) => setSyncCccdFilters(e.target.checked)}
              className="h-4 w-4 rounded accent-indigo-600"
            />
          </label>
        </div>
      )}

      {/* Zero-Touch Auto-Flattening Single Toggle + AI Correction Badge */}
      <div className="rounded-xl border border-zinc-200/90 bg-zinc-50/90 p-3 space-y-2 dark:border-zinc-800 dark:bg-zinc-900/70">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              Tự căn phẳng: {activeAutoRectify ? 'Bật' : 'Tắt'}
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-zinc-400">
              Tỷ lệ 3D · Phẳng cong · Bù nghiêng
            </div>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={activeAutoRectify}
            disabled={isProcessing}
            onClick={handleToggleAutoRectify}
            className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors disabled:opacity-50 ${
              activeAutoRectify ? 'bg-indigo-600' : 'bg-zinc-300 dark:bg-zinc-700'
            }`}
            aria-label="Bật hoặc tắt tự căn phẳng AI"
          >
            <span
              className="inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow transition-transform"
              style={{ transform: activeAutoRectify ? 'translateX(18px)' : 'translateX(3px)' }}
            />
          </button>
        </div>

        {activeAutoRectify && rectificationBadges.length > 0 && (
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
            {isCccdPage && cccdView !== 'sheet'
              ? ` (${cccdView === 'front' ? 'Mặt trước' : 'Mặt sau'})`
              : ''}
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
              handleEnterCropMode();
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
          title="Chạy lại toàn bộ Vision Engine từ ảnh gốc"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Xử lý lại trang từ ảnh gốc
        </button>

        {mode === 'crop' && (
          <button
            type="button"
            disabled={isProcessing}
            onClick={() => void handleApplyCrop()}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 transition"
          >
            <Check className="h-4 w-4" />
            {isCccdPage ? 'Áp dụng & Ghép lại A4' : 'Áp dụng cắt 4 góc'}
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
            const active = activeFilter === item.id;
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

      {/* Tone & Anti-Glare Sliders (150ms debounced + rAF) */}
      <div className="space-y-3 border-t border-zinc-200/80 pt-4 dark:border-zinc-800">
        <div className="flex items-center justify-between">
          <h3 className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            <Sliders className="h-3.5 w-3.5" />
            Ánh sáng & Khử chói
          </h3>
          {(activeBrightness !== 0 || activeContrast !== 0 || activeAntiGlare !== 50) && (
            <button
              type="button"
              onClick={() => {
                debouncedToneApply.cancel();
                updateLocalToneDraft({ brightness: 0, contrast: 0, antiGlare: 50 });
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
              {activeBrightness > 0 ? `+${activeBrightness}` : activeBrightness}
            </span>
          </div>
          <input
            type="range"
            min={-50}
            max={50}
            value={activeBrightness}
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
              {activeContrast > 0 ? `+${activeContrast}` : activeContrast}
            </span>
          </div>
          <input
            type="range"
            min={-50}
            max={50}
            value={activeContrast}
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
              {activeAntiGlare}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={activeAntiGlare}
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
            {displayDimensions.w} × {displayDimensions.h} px
          </span>
        </div>
        <div className="flex justify-between">
          <span>Góc xoay</span>
          <span className="font-medium text-zinc-800 dark:text-zinc-200">{activeRotation}°</span>
        </div>
        <div className="flex justify-between">
          <span>Bộ dò 4 góc</span>
          <span className="font-medium text-zinc-800 dark:text-zinc-200">
            {activeDetectionMethod === 'onnx+opencv'
              ? 'ONNX + OpenCV'
              : activeDetectionMethod === 'onnx-seg'
                ? 'ONNX Seg'
                : activeDetectionMethod === 'onnx'
                  ? 'DocAligner ONNX'
                  : activeDetectionMethod === 'opencv'
                    ? 'OpenCV'
                    : 'Toàn khung'}
            {activeDetectionConfidence > 0 && activeDetectionMethod !== 'full-frame'
              ? ` (${Math.round(activeDetectionConfidence * 100)}%)`
              : ''}
            {detectMs !== null ? ` · ${detectMs}ms` : ''}
          </span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="relative flex h-full min-h-0 flex-col overflow-hidden">
      {/* Sticky Top Confirmation Bar (Hủy | Trang X / Y | Xong) */}
      <div className="shrink-0 z-30 flex items-center justify-between gap-2 border-b border-zinc-200 bg-white/95 px-3 py-1.5 backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-950/95">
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

      {/* Dual-Side CCCD Segmented Mode Switcher: Mặt trước | Mặt sau | Trang ghép A4 */}
      {isCccdPage && (
        <div
          role="tablist"
          aria-label="Chế độ chỉnh sửa CCCD 2 mặt"
          className="shrink-0 z-20 flex items-center justify-center gap-1 border-b border-zinc-200/90 bg-zinc-50/95 px-2.5 py-1.5 dark:border-zinc-800 dark:bg-zinc-900/90"
        >
          {(
            [
              { id: 'front' as const, label: 'Mặt trước' },
              { id: 'back' as const, label: 'Mặt sau' },
              { id: 'sheet' as const, label: 'Trang ghép A4' },
            ] as const
          ).map((tab) => {
            const active = cccdView === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                disabled={isProcessing}
                onClick={() => void handleSwitchCccdView(tab.id)}
                className={`flex-1 max-w-[160px] min-h-[40px] sm:min-h-[34px] inline-flex items-center justify-center gap-1.5 rounded-xl px-2.5 text-xs font-semibold transition ${
                  active
                    ? 'bg-indigo-600 text-white shadow-xs'
                    : 'bg-white text-zinc-700 ring-1 ring-zinc-200 hover:bg-zinc-100 dark:bg-zinc-950 dark:text-zinc-300 dark:ring-zinc-800 dark:hover:bg-zinc-800'
                }`}
              >
                <span className="truncate">{tab.label}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Non-Overlapping Dedicated Metadata Info Bar (Never covers the document image!) */}
      {rectificationBadges.length > 0 && (
        <div className="shrink-0 z-10 flex items-center justify-center border-b border-zinc-200/70 bg-white/90 px-3 py-1 dark:border-zinc-800/80 dark:bg-zinc-950/90">
          <div className="inline-flex max-w-full items-center gap-1.5 text-[11px] font-medium text-zinc-600 dark:text-zinc-300 tabular-nums">
            <Sparkles className="h-3 w-3 shrink-0 text-indigo-600 dark:text-indigo-400" />
            <span className="truncate">{rectificationBadges.join(' · ')}</span>
          </div>
        </div>
      )}

      <div className="relative flex flex-1 min-h-0 flex-col lg:flex-row overflow-hidden">
        {/* Full-Bleed Dot-Grid Document Canvas */}
        <div className="canvas-dot-grid relative flex flex-1 min-h-0 flex-col overflow-hidden">
          {/* Main Interactive Viewport — dynamically fits image to 100% of available space above mobile drawer */}
          <div
            ref={stageViewportRef}
            className={`relative flex flex-1 min-h-0 w-full items-center justify-center select-none ${
              mode === 'enhance' && zoom > 1 ? 'overflow-auto' : 'overflow-hidden'
            } p-2 sm:p-4 lg:pb-20`}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          >
            {mode === 'crop' ? (
              <div
                ref={imgBoxRef}
                style={{
                  width: `${fittedCropBox.width}px`,
                  height: `${fittedCropBox.height}px`,
                  touchAction: 'none',
                }}
                className="relative shrink-0 touch-none select-none"
              >
                {cropOriginalUrl ? (
                  <img
                    ref={originalImgRef}
                    src={cropOriginalUrl}
                    alt={cropAltText}
                    draggable={false}
                    decoding="sync"
                    onLoad={(e) => {
                      const img = e.currentTarget;
                      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                        setCropNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
                      }
                    }}
                    onError={() => {
                      if (cropImgRetryRef.current < 2) {
                        cropImgRetryRef.current += 1;
                        void recoverCropOriginalUrl();
                      }
                    }}
                    className="block h-full w-full rounded bg-white object-contain shadow-md ring-1 ring-black/10 select-none pointer-events-none"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center rounded bg-zinc-200/80 text-xs text-zinc-500 dark:bg-zinc-800">
                    Đang tải ảnh gốc...
                  </div>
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

                {/* 4 Tangent Edge Midpoint Handles (48x48px touch hit area) */}
                {midpoints.map((mid, idx) => (
                  <button
                    key={`edge-${idx}`}
                    type="button"
                    style={{
                      left: `${mid.x * 100}%`,
                      top: `${mid.y * 100}%`,
                      transform: `translate(-50%, -50%) rotate(${mid.angleDeg}deg)`,
                      touchAction: 'none',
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
                          startQuad: cloneQuad(activeCorners),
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

                {/* 4 Corner Handles (48x48px touch hit area >= 44x44px wrapping crisp 24px target) */}
                {activeCorners.map((corner, idx) => {
                  const labels = ['TL', 'TR', 'BR', 'BL'];
                  return (
                    <button
                      key={`corner-${idx}`}
                      type="button"
                      style={{
                        left: `${corner.x * 100}%`,
                        top: `${corner.y * 100}%`,
                        touchAction: 'none',
                      }}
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

                {/* Finger-Offset 2.5x Magnifier Loupe anchored above dragged corner (never obscured by thumb) */}
                {loupePoint && loupePoint.y >= 0.28 && (
                  <div
                    data-testid="corner-loupe"
                    style={{
                      left: `${Math.max(18, Math.min(82, loupePoint.x * 100))}%`,
                      top: `${loupePoint.y * 100}%`,
                      transform: 'translate(-50%, calc(-100% - 90px))',
                    }}
                    className="pointer-events-none absolute z-30 flex flex-col items-center gap-1"
                  >
                    <div className="overflow-hidden rounded-full border-2 border-indigo-600 bg-zinc-950 shadow-xl ring-2 ring-white/80 dark:ring-zinc-900">
                      <canvas ref={loupeCanvasRef} width={124} height={124} className="block" />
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
                  transform: zoom !== 1 ? `scale(${zoom})` : undefined,
                  transformOrigin: 'center center',
                  filter: showOriginalCompare ? undefined : cssPreviewFilter,
                }}
                className="flex h-full w-full items-center justify-center transition-transform duration-150 will-change-transform"
              >
                <BlobImage
                  blob={enhanceDisplay.blob}
                  blobId={enhanceDisplay.blobId}
                  alt={enhanceDisplay.alt}
                  className="max-h-full max-w-full rounded-[3px] bg-white object-contain shadow-md ring-1 ring-black/10 dark:ring-white/10"
                />
              </div>
            )}

            {/* Top-Edge Opposite-Corner Dodge Loupe when dragging near top of image */}
            {mode === 'crop' && loupePoint && loupePoint.y < 0.28 && (
              <div
                data-testid="corner-loupe"
                className={`pointer-events-none absolute ${loupePositionClass} z-30 flex flex-col items-center gap-1 transition-all duration-150`}
              >
                <div className="overflow-hidden rounded-full border-2 border-indigo-600 bg-zinc-950 shadow-xl ring-2 ring-white/80 dark:ring-zinc-900">
                  <canvas ref={loupeCanvasRef} width={124} height={124} className="block" />
                </div>
                <span className="rounded-full bg-zinc-900/85 px-2 py-0.5 text-[10px] font-semibold text-white tabular-nums backdrop-blur-sm">
                  2.5×
                </span>
              </div>
            )}

            {/* Subtle Worker Busy Indicator Pill */}
            {(isProcessing || isDetecting) && (
              <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-20">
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
                  onClick={handleEnterCropMode}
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
                            <span className="font-mono">
                              {activeBrightness > 0 ? `+${activeBrightness}` : activeBrightness}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={-50}
                            max={50}
                            value={activeBrightness}
                            onChange={(e) => handleBrightnessChange(Number(e.target.value))}
                            className="w-full accent-indigo-600"
                          />
                        </div>
                        <div className="space-y-1">
                          <div className="flex justify-between text-[11px] tabular-nums">
                            <span>Tương phản</span>
                            <span className="font-mono">
                              {activeContrast > 0 ? `+${activeContrast}` : activeContrast}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={-50}
                            max={50}
                            value={activeContrast}
                            onChange={(e) => handleContrastChange(Number(e.target.value))}
                            className="w-full accent-indigo-600"
                          />
                        </div>
                        <div className="space-y-1">
                          <div className="flex justify-between text-[11px] tabular-nums">
                            <span>Khử chói (Anti-Glare)</span>
                            <span className="font-mono">{activeAntiGlare}%</span>
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={100}
                            value={activeAntiGlare}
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
            </div>
          </div>

          {/* Vietnamese Error Banner with Interactive Retry Button */}
          {errorMsg && (
            <div
              role="alert"
              className="shrink-0 flex items-center justify-between gap-2 border-t border-rose-500/30 bg-rose-50 px-3 py-2 text-xs text-rose-800 dark:bg-rose-950/70 dark:text-rose-200"
            >
              <span className="flex-1 leading-snug">{errorMsg}</span>
              <div className="flex items-center gap-1 shrink-0">
                {lastRetryActionRef.current && (
                  <button
                    type="button"
                    disabled={isProcessing || isDetecting}
                    onClick={() => void lastRetryActionRef.current?.()}
                    className="inline-flex min-h-[36px] items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                  >
                    <RefreshCw className="h-3 w-3" />
                    Thử lại
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setErrorMsg(null)}
                  className="flex h-8 w-8 items-center justify-center rounded-lg text-rose-500 hover:bg-rose-100 dark:hover:bg-rose-900/50"
                  aria-label="Đóng thông báo lỗi"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Desktop Right Inspector Panel */}
        <aside className="hidden lg:block w-72 shrink-0 border-l border-zinc-200 bg-white overflow-y-auto p-4 dark:border-zinc-800 dark:bg-zinc-950">
          {renderInspectorControls()}
        </aside>

        {/* Mobile Docked Tool Tray (Bộ lọc / Tinh chỉnh / Xoay / 4 Góc actions) */}
        {mobileTrayOpen && (
          <div className="lg:hidden shrink-0 max-h-[38dvh] overflow-y-auto overscroll-contain border-t border-zinc-200 bg-white/95 px-3.5 py-2.5 backdrop-blur-md shadow-xl dark:border-zinc-800 dark:bg-zinc-950/95 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-zinc-900 dark:text-zinc-100 truncate">
                {mobileTab === 'filter'
                  ? isCccdPage && cccdView !== 'sheet'
                    ? `Bộ lọc (${cccdView === 'front' ? 'Mặt trước' : 'Mặt sau'})`
                    : 'Chọn bộ lọc tài liệu'
                  : mobileTab === 'adjust'
                    ? 'Tinh chỉnh Ánh sáng & Khử chói'
                    : mobileTab === 'rotate'
                      ? isCccdPage && cccdView !== 'sheet'
                        ? `Xoay & Căn phẳng (${cccdView === 'front' ? 'Mặt trước' : 'Mặt sau'})`
                        : 'Xoay & Căn phẳng trang'
                      : isCccdPage
                        ? `Chỉnh 4 góc (${cccdView === 'back' ? 'Mặt sau' : 'Mặt trước'})`
                        : 'Công cụ cắt 4 góc'}
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                {isCccdPage && (mobileTab === 'filter' || mobileTab === 'adjust') && (
                  <label className="inline-flex items-center gap-1 rounded-lg bg-zinc-100 px-2 py-1 text-[10px] font-medium text-zinc-700 dark:bg-zinc-900 dark:text-zinc-300">
                    <input
                      type="checkbox"
                      checked={syncCccdFilters}
                      onChange={(e) => setSyncCccdFilters(e.target.checked)}
                      className="h-3.5 w-3.5 accent-indigo-600"
                    />
                    <span>Đồng bộ 2 mặt</span>
                  </label>
                )}
                <button
                  type="button"
                  onClick={() => setMobileTrayOpen(false)}
                  className="flex h-9 w-9 items-center justify-center rounded-xl text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                  aria-label="Thu gọn khay công cụ"
                >
                  <ChevronDown className="h-4 w-4" />
                </button>
              </div>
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
                    handleEnterCropMode();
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
                    setMobileTrayOpen(false);
                    await handleApplyCrop();
                  }}
                  className="min-h-[44px] inline-flex items-center justify-center gap-1 rounded-xl bg-indigo-600 px-2 text-xs font-semibold text-white"
                >
                  <Check className="h-4 w-4" />
                  Áp dụng
                </button>
              </div>
            )}

            {mobileTab === 'filter' && (
              <div className="space-y-2.5">
                <div className="grid grid-cols-2 gap-1.5">
                  {FILTERS.map((item) => {
                    const active = activeFilter === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        disabled={isProcessing}
                        onClick={() => handleSelectFilter(item.id)}
                        className={`min-h-[42px] flex items-center justify-between rounded-xl border px-3 py-1.5 text-left text-xs font-semibold transition ${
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

                <div className="flex items-center gap-2">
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
              <div className="space-y-2.5">
                <div className="space-y-1">
                  <div className="flex justify-between text-xs tabular-nums">
                    <span>Độ sáng</span>
                    <span className="font-mono">
                      {activeBrightness > 0 ? `+${activeBrightness}` : activeBrightness}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-50}
                    max={50}
                    value={activeBrightness}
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
                    <span className="font-mono">
                      {activeContrast > 0 ? `+${activeContrast}` : activeContrast}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-50}
                    max={50}
                    value={activeContrast}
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
                    <span className="font-mono">{activeAntiGlare}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={activeAntiGlare}
                    onPointerDown={() => setIsDraggingTone(true)}
                    onPointerUp={() => commitToneOnRelease()}
                    onPointerCancel={() => commitToneOnRelease()}
                    onTouchEnd={() => commitToneOnRelease()}
                    onChange={(e) => handleAntiGlareChange(Number(e.target.value))}
                    className="w-full h-8 accent-indigo-600"
                  />
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      debouncedToneApply.cancel();
                      updateLocalToneDraft({ brightness: 0, contrast: 0, antiGlare: 50 });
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
                    activeAutoRectify
                      ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                      : 'border-zinc-200 text-zinc-600 dark:border-zinc-800 dark:text-zinc-400'
                  }`}
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {activeAutoRectify ? 'Phẳng: Bật' : 'Phẳng: Tắt'}
                </button>
              </div>
            )}
          </div>
        )}

        {/* Mobile 4-Tab Editor Bottom Bar: 4 Góc | Bộ lọc | Tinh chỉnh | Xoay (>= 44px touch targets + safe-area) */}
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
                      handleEnterCropMode();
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
