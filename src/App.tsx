import React, {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { Toaster, toast } from 'sonner';
import {
  Camera,
  Check,
  CheckCircle2,
  Cpu,
  Crop,
  Download,
  Edit3,
  FileDown,
  FileText,
  FileUp,
  FolderOpen,
  HardDrive,
  LayoutGrid,
  Loader2,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  PenTool,
  Plus,
  RefreshCw,
  ScanText,
  Search,
  Settings,
  Sparkles,
  Sun,
  Trash2,
  Undo2,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import {
  addPage,
  createDocument,
  createId,
  deleteDocument,
  deletePages,
  deleteSignatureAsset,
  duplicatePages,
  getNextPageOrder,
  getStorageStats,
  listPagesForDocument,
  renameDocument,
  reorderPages,
  resolveCccdSideSourceBlob,
  resolvePageSourceBlob,
  restorePages,
  saveExportRecord,
  saveSignatureAsset,
  scannerDb,
  updatePage,
} from './db/scannerDb';
import type {
  CccdPageData,
  FilterMode,
  OcrEngineMode,
  OcrLanguage,
  RotationAngle,
  ScannerDocument,
  ScannerPage,
  SignatureAsset,
  VisionEngineStatus,
} from './types/scanner';
import type { ComposeCccdOutput } from './types/workers';
import type {
  AiVisionConfig,
  AiVisionFriendlyErrorInfo,
} from './core/ocr/aiVisionEngine';

const AI_VISION_STORAGE_KEY_LOCAL = 'ils-ai-vision-ocr-config-v1';
const FALLBACK_AI_VISION_CONFIG: AiVisionConfig = {
  provider: 'gemini',
  geminiApiKey: '',
  geminiModel: 'gemini-2.5-flash',
  openaiBaseUrl: 'http://localhost:11434/v1',
  openaiModel: 'qwen2.5vl:7b',
  openaiApiKey: '',
};
import { useTheme } from './hooks/useTheme';
import { usePwaStatus } from './hooks/usePwaStatus';
import { visionClient } from './services/workers/visionClient';
import { formatVietnameseError } from './utils/errorMessages';
import { cloneToDetachedBlob } from './utils/imageDecode';
import { downloadBlob, formatBytes, formatDateTime } from './utils/format';
import { suggestDocumentTitleFromOcr } from './utils/autoName';
import { FULL_IMAGE_QUAD, cloneQuad } from './utils/geometry';
import type { CapturedCameraItem } from './components/CameraScanner';
import type { OcrJobProgress } from './components/OcrSplitView';
import { PageGrid } from './components/PageGrid';

const QuickLookModal = lazy(() =>
  import('./components/QuickLookModal').then((m) => ({ default: m.QuickLookModal }))
);
const CameraScanner = lazy(() =>
  import('./components/CameraScanner').then((m) => ({ default: m.CameraScanner }))
);
const CropEnhanceEditor = lazy(() =>
  import('./components/CropEnhanceEditor').then((m) => ({ default: m.CropEnhanceEditor }))
);
const PageAnnotateStudio = lazy(() =>
  import('./components/PageAnnotateStudio').then((m) => ({ default: m.PageAnnotateStudio }))
);
const SignaturePadModal = lazy(() =>
  import('./components/SignaturePadModal').then((m) => ({ default: m.SignaturePadModal }))
);
const OcrSplitView = lazy(() =>
  import('./components/OcrSplitView').then((m) => ({ default: m.OcrSplitView }))
);
const ExportStudio = lazy(() =>
  import('./components/ExportStudio').then((m) => ({ default: m.ExportStudio }))
);
const StorageManagerModal = lazy(() =>
  import('./components/StorageManagerModal').then((m) => ({ default: m.StorageManagerModal }))
);

type WorkspaceTab = 'grid' | 'crop' | 'annotate' | 'ocr' | 'export';

interface ProgressState {
  title: string;
  detail: string;
  progress: number;
}

type UndoAction =
  | { kind: 'delete-pages'; pages: ScannerPage[] }
  | { kind: 'reorder-pages'; documentId: string; previousOrder: string[] }
  | { kind: 'update-pages'; previousSnapshots: ScannerPage[] };

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    target.isContentEditable
  );
}

export function App() {
  const { resolvedTheme, toggleTheme } = useTheme();
  const { offlineReady, needRefresh, canInstall, promptInstall, applyUpdate } =
    usePwaStatus();

  const [activeDocId, setActiveDocId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('grid');
  const [primaryPageId, setPrimaryPageId] = useState<string | null>(null);
  const [pendingPrimaryPageId, setPendingPrimaryPageId] = useState<string | null>(null);
  const [selectedPageIds, setSelectedPageIds] = useState<Set<string>>(() => new Set());
  const [selectionAnchorIndex, setSelectionAnchorIndex] = useState<number | null>(null);
  const [quickLookPageId, setQuickLookPageId] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cropInitialMode, setCropInitialMode] = useState<'enhance' | 'crop'>('enhance');
  const [signatureModalOpen, setSignatureModalOpen] = useState(false);
  const [storageModalOpen, setStorageModalOpen] = useState(false);

  const [useOnnx, setUseOnnx] = useState(true);
  const [ocrLanguage, setOcrLanguage] = useState<OcrLanguage>('vie+eng');
  const [ocrEngineMode, setOcrEngineMode] = useState<OcrEngineMode>(() => {
    try {
      const saved = localStorage.getItem('ils-ocr-engine-mode-v1');
      if (saved === 'tesseract' || saved === 'paddle-onnx' || saved === 'ai-vision') {
        return saved;
      }
    } catch {
      // ignore storage access errors
    }
    return 'tesseract';
  });
  const [aiVisionConfig, setAiVisionConfig] = useState<AiVisionConfig>(() => {
    try {
      const raw = localStorage.getItem(AI_VISION_STORAGE_KEY_LOCAL);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<AiVisionConfig>;
        return { ...FALLBACK_AI_VISION_CONFIG, ...parsed };
      }
    } catch {
      // ignore
    }
    return { ...FALLBACK_AI_VISION_CONFIG };
  });
  const [aiVisionSettingsOpen, setAiVisionSettingsOpen] = useState(false);
  const [aiVisionError, setAiVisionError] = useState<AiVisionFriendlyErrorInfo | null>(null);
  const [handwritingVietOcr, setHandwritingVietOcr] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('ils-ocr-vietocr-enabled-v1');
      if (saved === 'false') return false;
    } catch {
      // ignore
    }
    return true;
  });
  const [ocrAutoOrient, setOcrAutoOrient] = useState(true);
  const [visionStatus, setVisionStatus] = useState<VisionEngineStatus>({
    opencvReady: false,
    onnxReady: false,
    onnxModelName: null,
    onnxModelPath: null,
    onnxOutputKind: null,
    onnxThreads: 1,
    crossOriginIsolated: Boolean(window.crossOriginIsolated),
  });

  const [editingDocId, setEditingDocId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');

  const [isDraggingFiles, setIsDraggingFiles] = useState(false);
  const dragDepthRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [pendingSkeletonCount, setPendingSkeletonCount] = useState(0);
  const [progressHud, setProgressHud] = useState<ProgressState | null>(null);
  const [ocrRunning, setOcrRunning] = useState(false);
  const [ocrJob, setOcrJob] = useState<OcrJobProgress | null>(null);
  const [undoStack, setUndoStack] = useState<UndoAction[]>([]);
  const [isOnline, setIsOnline] = useState(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );

  const pushUndo = useCallback((action: UndoAction) => {
    setUndoStack((prev) => [...prev.slice(-19), action]);
  }, []);

  // Network online/offline badge
  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  // Defer Vision Worker warm-up until after first paint for fast 4G cold start
  useEffect(() => {
    let cancelled = false;
    const warmUp = () => {
      if (cancelled) return;
      visionClient
        .init()
        .then((status) => {
          if (!cancelled) setVisionStatus(status);
        })
        .catch((err) => {
          console.error('[App] Vision worker init failed:', err);
        });
    };

    const idleCb = (
      window as Window & {
        requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
        cancelIdleCallback?: (id: number) => void;
      }
    ).requestIdleCallback;

    if (typeof idleCb === 'function') {
      const id = idleCb(warmUp, { timeout: 1200 });
      return () => {
        cancelled = true;
        (window as Window & { cancelIdleCallback?: (h: number) => void }).cancelIdleCallback?.(id);
      };
    }

    const timer = window.setTimeout(warmUp, 450);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  // Reactive Dexie Live Queries
  const documents = useLiveQuery(
    () => scannerDb.documents.orderBy('updatedAt').reverse().toArray(),
    [],
    [] as ScannerDocument[]
  );

  const activeDoc = useMemo(
    () => documents.find((d) => d.id === activeDocId) ?? documents[0] ?? null,
    [documents, activeDocId]
  );

  useEffect(() => {
    if (!activeDocId && documents.length > 0) {
      setActiveDocId(documents[0].id);
    } else if (
      activeDocId &&
      documents.length > 0 &&
      !documents.some((d) => d.id === activeDocId)
    ) {
      setActiveDocId(documents[0].id);
    }
  }, [documents, activeDocId]);

  const activePages = useLiveQuery(
    async () => {
      if (!activeDoc) return [] as ScannerPage[];
      return listPagesForDocument(activeDoc.id);
    },
    [activeDoc?.id],
    [] as ScannerPage[]
  );

  const activeExports = useLiveQuery(
    async () => {
      if (!activeDoc) return [];
      const rows = await scannerDb.exports
        .where('documentId')
        .equals(activeDoc.id)
        .toArray();
      return rows.sort((a, b) => b.createdAt - a.createdAt);
    },
    [activeDoc?.id],
    []
  );

  const signatures = useLiveQuery(
    () => scannerDb.signatures.orderBy('createdAt').reverse().toArray(),
    [],
    [] as SignatureAsset[]
  );

  const storageStats = useLiveQuery(
    () => getStorageStats(),
    [documents.length, activePages.length, activeExports.length, signatures.length],
    { documentCount: 0, pageCount: 0, exportCount: 0, signatureCount: 0, totalBytes: 0 }
  );

  // Reset multi-select when switching active document
  useEffect(() => {
    setSelectedPageIds(new Set());
    setSelectionAnchorIndex(null);
    setQuickLookPageId(null);
    setPendingPrimaryPageId(null);
  }, [activeDoc?.id]);

  // Keep primaryPageId & selectedPageIds pruned against live pages
  useEffect(() => {
    const validIds = new Set(activePages.map((p) => p.id));
    if (pendingPrimaryPageId) {
      if (validIds.has(pendingPrimaryPageId)) {
        setPrimaryPageId(pendingPrimaryPageId);
        setPendingPrimaryPageId(null);
      }
    } else if (activePages.length > 0 && (!primaryPageId || !validIds.has(primaryPageId))) {
      setPrimaryPageId(activePages[0].id);
    } else if (activePages.length === 0) {
      setPrimaryPageId(null);
    }
    setSelectedPageIds((prev) => {
      let changed = false;
      const next = new Set<string>();
      for (const id of prev) {
        if (validIds.has(id)) next.add(id);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [activePages, primaryPageId, pendingPrimaryPageId]);

  const primaryPageIndex = useMemo(() => {
    if (activePages.length === 0) return -1;
    if (pendingPrimaryPageId) {
      const pendingIdx = activePages.findIndex((p) => p.id === pendingPrimaryPageId);
      return pendingIdx;
    }
    const idx = activePages.findIndex((p) => p.id === primaryPageId);
    return idx >= 0 ? idx : 0;
  }, [activePages, primaryPageId, pendingPrimaryPageId]);

  const primaryPage = primaryPageIndex >= 0 ? activePages[primaryPageIndex] : null;

  const filteredDocuments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter((d) => d.title.toLowerCase().includes(q));
  }, [documents, searchQuery]);

  const ensureActiveDocument = useCallback(async (): Promise<ScannerDocument> => {
    if (activeDoc) return activeDoc;
    const created = await createDocument();
    setActiveDocId(created.id);
    return created;
  }, [activeDoc]);

  // ==================== MULTI-SELECT HANDLERS ====================

  const handleCardClick = useCallback(
    (pageId: string, index: number, e: React.MouseEvent) => {
      setPrimaryPageId(pageId);

      if (e.shiftKey && selectionAnchorIndex !== null) {
        const start = Math.min(selectionAnchorIndex, index);
        const end = Math.max(selectionAnchorIndex, index);
        const rangeIds = activePages.slice(start, end + 1).map((p) => p.id);
        setSelectedPageIds((prev) => {
          const next = e.metaKey || e.ctrlKey ? new Set(prev) : new Set<string>();
          for (const id of rangeIds) next.add(id);
          return next;
        });
        return;
      }

      if (e.metaKey || e.ctrlKey) {
        setSelectedPageIds((prev) => {
          const next = new Set(prev);
          if (next.has(pageId)) next.delete(pageId);
          else next.add(pageId);
          return next;
        });
        setSelectionAnchorIndex(index);
        return;
      }

      // Standard click selects this page & sets range anchor
      setSelectedPageIds(new Set([pageId]));
      setSelectionAnchorIndex(index);
    },
    [activePages, selectionAnchorIndex]
  );

  const handleToggleCheckbox = useCallback((pageId: string, index: number) => {
    setPrimaryPageId(pageId);
    setSelectedPageIds((prev) => {
      const next = new Set(prev);
      if (next.has(pageId)) next.delete(pageId);
      else next.add(pageId);
      return next;
    });
    setSelectionAnchorIndex(index);
  }, []);

  const handleClearSelection = useCallback(() => {
    setSelectedPageIds(new Set());
  }, []);

  const handleSelectAll = useCallback(() => {
    setSelectedPageIds(new Set(activePages.map((p) => p.id)));
  }, [activePages]);

  // ==================== UNDO ENGINE (Ctrl/Cmd + Z & Sonner Toast) ====================

  const executeUndoAction = useCallback(async (action: UndoAction) => {
    if (action.kind === 'delete-pages') {
      await restorePages(action.pages);
      toast.success(`Đã hoàn tác khôi phục ${action.pages.length} trang.`);
    } else if (action.kind === 'reorder-pages') {
      await reorderPages(action.documentId, action.previousOrder);
      toast.success('Đã hoàn tác thứ tự trang.');
    } else if (action.kind === 'update-pages') {
      await restorePages(action.previousSnapshots);
      toast.success('Đã hoàn tác thay đổi trang.');
    }
  }, []);

  const handleUndo = useCallback(async () => {
    const last = undoStack[undoStack.length - 1];
    if (!last) return;
    setUndoStack((prev) => prev.slice(0, -1));
    await executeUndoAction(last);
  }, [undoStack, executeUndoAction]);

  // ==================== INGEST IMAGES & MULTI-PAGE PDFs ====================

  const ingestBlobs = useCallback(
    async (
      items: Array<{ blob: Blob; isFromPdf?: boolean; sourceLabel?: string }>,
      targetDoc?: ScannerDocument
    ) => {
      if (items.length === 0) return;
      const doc = targetDoc ?? (await ensureActiveDocument());
      let nextOrder = await getNextPageOrder(doc.id);
      let firstAddedId: string | null = null;
      setPendingSkeletonCount(items.length);

      try {
        for (let i = 0; i < items.length; i++) {
          const item = items[i];
          setProgressHud({
            title: `Đang xử lý trang ${i + 1} / ${items.length}`,
            detail: item.isFromPdf
              ? 'Đang chuẩn hóa & dựng thumbnail 360px...'
              : 'Tự dò 4 góc -> Tỷ lệ 3D -> Cân phẳng & khử nghiêng...',
            progress: (i + 0.35) / items.length,
          });

          const shouldAutoRectify = !item.isFromPdf;
          const processed = await visionClient.ingestAndDetect({
            blob: item.blob,
            useOnnx: item.isFromPdf ? false : useOnnx,
            autoWarp: !item.isFromPdf,
            autoRectify: shouldAutoRectify,
            filter: item.isFromPdf ? 'original' : 'auto-pro',
          });

          const now = Date.now();
          const newPage: ScannerPage = {
            id: createId('pg'),
            documentId: doc.id,
            order: nextOrder++,
            originalBlob: processed.originalBlob,
            processedBlob: processed.processedBlob,
            thumbnailBlob: processed.thumbnailBlob,
            originalWidth: processed.originalWidth,
            originalHeight: processed.originalHeight,
            width: processed.width,
            height: processed.height,
            corners: processed.detection.corners,
            detectionMethod: item.isFromPdf ? 'full-frame' : processed.detection.method,
            detectionConfidence: item.isFromPdf ? 1 : processed.detection.confidence,
            autoRectify: shouldAutoRectify,
            rectification: processed.rectification,
            sourceLabel: item.sourceLabel,
            filter: item.isFromPdf ? 'original' : 'auto-pro',
            brightness: 0,
            contrast: 0,
            antiGlare: 50,
            rotation: 0,
            createdAt: now,
            updatedAt: now,
          };

          await addPage(newPage);
          if (
            !item.isFromPdf &&
            Math.max(processed.originalWidth, processed.originalHeight) < 500
          ) {
            toast.warning(
              `Ảnh tải lên có độ phân giải rất nhỏ (${processed.originalWidth}×${processed.originalHeight}px), có thể là ảnh thu nhỏ — hãy chọn ảnh gốc từ Thư viện để chữ rõ nét nhất.`,
              { duration: 7500 }
            );
          }
          setPendingSkeletonCount((c) => Math.max(0, c - 1));
          if (!firstAddedId) firstAddedId = newPage.id;
        }

        if (firstAddedId) {
          setPendingPrimaryPageId(firstAddedId);
          setPrimaryPageId(firstAddedId);
        }
        const status = await visionClient.getStatus();
        setVisionStatus(status);
        toast.success(`Đã nhập ${items.length} trang vào "${doc.title}".`);
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi xử lý ảnh'));
      } finally {
        setPendingSkeletonCount(0);
        setProgressHud(null);
      }
    },
    [ensureActiveDocument, useOnnx]
  );

  const buildCccdPageFromComposed = useCallback(
    (
      composed: ComposeCccdOutput,
      docId: string,
      order: number,
      filter: FilterMode = 'auto-pro'
    ): ScannerPage => {
      const now = Date.now();
      const cccdData: CccdPageData = {
        front: {
          originalBlobId: createId('blob'),
          originalBlob: composed.frontOriginalBlob,
          processedBlobId: createId('blob'),
          processedBlob: composed.frontProcessedBlob,
          originalWidth: composed.frontMeta.originalWidth,
          originalHeight: composed.frontMeta.originalHeight,
          corners: cloneQuad(composed.frontMeta.corners),
          detectionMethod: composed.frontMeta.detectionMethod,
          detectionConfidence: composed.frontMeta.detectionConfidence,
          rotation: 0,
          filter,
          brightness: 0,
          contrast: 0,
          antiGlare: 50,
          autoRectify: true,
        },
        back: {
          originalBlobId: createId('blob'),
          originalBlob: composed.backOriginalBlob,
          processedBlobId: createId('blob'),
          processedBlob: composed.backProcessedBlob,
          originalWidth: composed.backMeta.originalWidth,
          originalHeight: composed.backMeta.originalHeight,
          corners: cloneQuad(composed.backMeta.corners),
          detectionMethod: composed.backMeta.detectionMethod,
          detectionConfidence: composed.backMeta.detectionConfidence,
          rotation: 0,
          filter,
          brightness: 0,
          contrast: 0,
          antiGlare: 50,
          autoRectify: true,
        },
        layout: {
          pageWidth: composed.width || 1556,
          pageHeight: composed.height || 2200,
          cardAspectRatio: 85.6 / 53.98,
          syncFilters: true,
        },
      };

      return {
        id: createId('pg'),
        documentId: docId,
        order,
        pageKind: 'cccd',
        cccd: cccdData,
        originalBlob: composed.originalBlob,
        processedBlob: composed.processedBlob,
        thumbnailBlob: composed.thumbnailBlob,
        originalWidth: composed.width,
        originalHeight: composed.height,
        width: composed.width,
        height: composed.height,
        corners: cloneQuad(FULL_IMAGE_QUAD),
        detectionMethod: 'full-frame',
        detectionConfidence: 1,
        autoRectify: true,
        sourceLabel: 'CCCD 2 mặt A4',
        rectification: {
          autoRectified: true,
          trueAspectMethod: 'zhang-he',
          realAspectRatio: Number(
            (composed.width / Math.max(1, composed.height)).toFixed(3)
          ),
          snappedPaperLabel: 'A4 dọc',
          dewarped: false,
          dewarpMaxBowPx: 0,
          orientationRotated90: false,
          deskewAngleDeg: 0,
          illuminationFlattened: true,
        },
        filter,
        brightness: 0,
        contrast: 0,
        antiGlare: 50,
        rotation: 0,
        createdAt: now,
        updatedAt: now,
      };
    },
    []
  );

  const handleImportFiles = useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;

      // Immediately copy raw File bytes BEFORE any await (e.g. IndexedDB doc creation),
      // preventing iOS Safari PHPicker temporary sandbox files from vanishing (`NotFoundError`).
      const stagedFiles: Array<{
        name: string;
        isPdf: boolean;
        isImage: boolean;
        shortBase: string;
        detachedBlob: Blob;
      }> = [];

      try {
        for (const file of files) {
          const isPdf =
            file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
          const isImage =
            file.type.startsWith('image/') ||
            /\.(jpe?g|png|webp|bmp|gif|heic|heif)$/i.test(file.name);
          if (!isPdf && !isImage) continue;
          const shortBase = file.name.replace(/\.[^.]+$/, '').slice(0, 18);
          const { blob: detachedBlob } = await cloneToDetachedBlob(
            file,
            isPdf ? 'application/pdf' : file.type || 'image/jpeg'
          );
          stagedFiles.push({ name: file.name, isPdf, isImage, shortBase, detachedBlob });
        }

        if (stagedFiles.length === 0) {
          setPendingSkeletonCount(0);
          setProgressHud(null);
          toast.error('Chỉ hỗ trợ định dạng ảnh (JPG, PNG, WebP) và PDF.');
          return;
        }

        const doc = await ensureActiveDocument();
        const queue: Array<{ blob: Blob; isFromPdf?: boolean; sourceLabel?: string }> = [];

        for (const item of stagedFiles) {
          if (item.isPdf) {
            setPendingSkeletonCount((c) => Math.max(c, 3));
            setProgressHud({
              title: `Đang tách trang PDF: ${item.name}`,
              detail: 'Đang dựng trang bằng pdfjs-dist worker...',
              progress: 0.08,
            });
            const { renderPdfToBlobs } = await import('./services/pdfImport');
            const pdfBlobs = await renderPdfToBlobs(
              item.detachedBlob,
              ({ currentPage, totalPages }) => {
                setPendingSkeletonCount(totalPages);
                setProgressHud({
                  title: `Đang dựng PDF (${currentPage} / ${totalPages})`,
                  detail: item.name,
                  progress: currentPage / Math.max(1, totalPages),
                });
              }
            );
            pdfBlobs.forEach((b, pIdx) => {
              queue.push({
                blob: b,
                isFromPdf: true,
                sourceLabel: `${item.shortBase} p${pIdx + 1}`,
              });
            });
          } else if (item.isImage) {
            queue.push({
              blob: item.detachedBlob,
              isFromPdf: false,
              sourceLabel: item.shortBase,
            });
          }
        }

        await ingestBlobs(queue, doc);
      } catch (err) {
        setPendingSkeletonCount(0);
        setProgressHud(null);
        toast.error(formatVietnameseError(err, 'Không thể đọc tệp'));
      }
    },
    [ensureActiveDocument, ingestBlobs]
  );

  const handleCameraComplete = useCallback(
    async (
      capturedItems: CapturedCameraItem[],
      options?: { openCropEditor?: boolean }
    ) => {
      setCameraOpen(false);
      if (capturedItems.length === 0) return;

      const doc = await ensureActiveDocument();
      const rawItems: Array<{ blob: Blob; isFromPdf?: boolean }> = [];
      let nextOrder = await getNextPageOrder(doc.id);
      let firstAddedId: string | null = null;
      let precomposedCount = 0;

      for (const item of capturedItems) {
        if (item.precomposed) {
          const cccdPage = buildCccdPageFromComposed(
            item.precomposed,
            doc.id,
            nextOrder++,
            'auto-pro'
          );
          await addPage(cccdPage);
          if (!firstAddedId) firstAddedId = cccdPage.id;
          precomposedCount++;
        } else {
          rawItems.push({ blob: item.blob, isFromPdf: false });
        }
      }

      if (rawItems.length > 0) {
        await ingestBlobs(rawItems, doc);
      } else if (precomposedCount > 0) {
        if (firstAddedId) {
          setPendingPrimaryPageId(firstAddedId);
          setPrimaryPageId(firstAddedId);
        }
        toast.success(`Đã lưu ${precomposedCount} trang ghép 2 mặt CCCD.`);
      }

      if (options?.openCropEditor) {
        setCropInitialMode(precomposedCount > 0 ? 'enhance' : 'crop');
        setActiveTab('crop');
      } else {
        setActiveTab('grid');
      }
    },
    [buildCccdPageFromComposed, ensureActiveDocument, ingestBlobs]
  );

  // ==================== GLOBAL DRAG & DROP FILES ====================

  useEffect(() => {
    const isFileDrag = (e: DragEvent) =>
      Array.from(e.dataTransfer?.types ?? []).includes('Files');

    const onDragEnter = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      dragDepthRef.current += 1;
      setIsDraggingFiles(true);
    };

    const onDragOver = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
    };

    const onDragLeave = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
      if (dragDepthRef.current === 0) setIsDraggingFiles(false);
    };

    const onDrop = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      dragDepthRef.current = 0;
      setIsDraggingFiles(false);
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        void handleImportFiles(e.dataTransfer.files);
      }
    };

    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [handleImportFiles]);

  // ==================== PAGE OPERATIONS (ROTATE / DELETE+UNDO / REORDER / OCR) ====================

  const handleSavePageWithUndo = useCallback(
    async (pageId: string, changes: Partial<ScannerPage>) => {
      const existing = activePages.find((p) => p.id === pageId);
      if (existing) {
        pushUndo({ kind: 'update-pages', previousSnapshots: [existing] });
      }
      await updatePage(pageId, changes);
    },
    [activePages, pushUndo]
  );

  const recomposeCccdPageRecord = useCallback(
    async (
      page: ScannerPage,
      overrides: {
        filter?: FilterMode;
        brightness?: number;
        contrast?: number;
        antiGlare?: number;
        rotation?: RotationAngle;
        redetectCorners?: boolean;
      }
    ) => {
      if (!page.cccd) return null;
      const [frontSource, backSource] = await Promise.all([
        resolveCccdSideSourceBlob(page.cccd.front, page),
        resolveCccdSideSourceBlob(page.cccd.back, page),
      ]);

      const nextFrontFilter = overrides.filter ?? page.cccd.front.filter;
      const nextBackFilter = overrides.filter ?? page.cccd.back.filter;
      const nextFrontBrightness = overrides.brightness ?? page.cccd.front.brightness;
      const nextBackBrightness = overrides.brightness ?? page.cccd.back.brightness;
      const nextFrontContrast = overrides.contrast ?? page.cccd.front.contrast;
      const nextBackContrast = overrides.contrast ?? page.cccd.back.contrast;
      const nextFrontAntiGlare = overrides.antiGlare ?? page.cccd.front.antiGlare;
      const nextBackAntiGlare = overrides.antiGlare ?? page.cccd.back.antiGlare;
      const nextPageRotation = overrides.rotation ?? page.rotation;

      const composed = await visionClient.composeCccd({
        front: {
          blob: frontSource,
          corners: overrides.redetectCorners ? undefined : page.cccd.front.corners,
          rotation: page.cccd.front.rotation,
          filter: nextFrontFilter,
          brightness: nextFrontBrightness,
          contrast: nextFrontContrast,
          antiGlare: nextFrontAntiGlare,
          autoRectify: page.cccd.front.autoRectify,
        },
        back: {
          blob: backSource,
          corners: overrides.redetectCorners ? undefined : page.cccd.back.corners,
          rotation: page.cccd.back.rotation,
          filter: nextBackFilter,
          brightness: nextBackBrightness,
          contrast: nextBackContrast,
          antiGlare: nextBackAntiGlare,
          autoRectify: page.cccd.back.autoRectify,
        },
        useOnnx,
        filter: overrides.filter ?? page.filter,
        pageRotation: nextPageRotation,
        pageWidth: page.cccd.layout?.pageWidth || 1556,
        pageHeight: page.cccd.layout?.pageHeight || 2200,
      });

      const nextCccd: CccdPageData = {
        front: {
          ...page.cccd.front,
          originalBlob: composed.frontOriginalBlob,
          processedBlobId: createId('blob'),
          processedBlob: composed.frontProcessedBlob,
          corners: cloneQuad(composed.frontMeta.corners),
          detectionMethod: composed.frontMeta.detectionMethod,
          detectionConfidence: composed.frontMeta.detectionConfidence,
          filter: nextFrontFilter,
          brightness: nextFrontBrightness,
          contrast: nextFrontContrast,
          antiGlare: nextFrontAntiGlare,
        },
        back: {
          ...page.cccd.back,
          originalBlob: composed.backOriginalBlob,
          processedBlobId: createId('blob'),
          processedBlob: composed.backProcessedBlob,
          corners: cloneQuad(composed.backMeta.corners),
          detectionMethod: composed.backMeta.detectionMethod,
          detectionConfidence: composed.backMeta.detectionConfidence,
          filter: nextBackFilter,
          brightness: nextBackBrightness,
          contrast: nextBackContrast,
          antiGlare: nextBackAntiGlare,
        },
        layout: {
          pageWidth: page.cccd.layout?.pageWidth || 1556,
          pageHeight: page.cccd.layout?.pageHeight || 2200,
          cardAspectRatio: page.cccd.layout?.cardAspectRatio || 85.6 / 53.98,
          syncFilters: page.cccd.layout?.syncFilters ?? true,
        },
      };

      await updatePage(page.id, {
        filter: overrides.filter ?? page.filter,
        brightness: overrides.brightness ?? page.brightness,
        contrast: overrides.contrast ?? page.contrast,
        antiGlare: overrides.antiGlare ?? page.antiGlare ?? 50,
        rotation: nextPageRotation,
        processedBlob: composed.processedBlob,
        thumbnailBlob: composed.thumbnailBlob,
        width: composed.width,
        height: composed.height,
        cccd: nextCccd,
      });
      return composed;
    },
    [useOnnx]
  );

  const handleRotatePages = useCallback(
    async (pageIds: string[]) => {
      const targets = activePages.filter((p) => pageIds.includes(p.id));
      if (targets.length === 0) return;

      pushUndo({ kind: 'update-pages', previousSnapshots: targets });

      try {
        for (let i = 0; i < targets.length; i++) {
          const page = targets[i];
          setProgressHud({
            title: `Đang xoay trang ${i + 1} / ${targets.length}`,
            detail: 'Đang xử lý trong OpenCV Worker...',
            progress: (i + 0.5) / targets.length,
          });
          const nextRot = ((page.rotation + 90) % 360) as RotationAngle;
          if (page.pageKind === 'cccd' && page.cccd) {
            await recomposeCccdPageRecord(page, { rotation: nextRot });
            continue;
          }
          const sourceBlob = await resolvePageSourceBlob(page);
          const result = await visionClient.warpAndEnhance({
            originalBlob: sourceBlob,
            corners: page.corners,
            autoRectify: page.autoRectify ?? true,
            filter: page.filter,
            brightness: page.brightness,
            contrast: page.contrast,
            antiGlare: page.antiGlare ?? 50,
            rotation: nextRot,
          });
          await updatePage(page.id, {
            rotation: nextRot,
            processedBlob: result.processedBlob,
            thumbnailBlob: result.thumbnailBlob,
            width: result.width,
            height: result.height,
            rectification: result.rectification,
          });
        }
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi xoay ảnh'));
      } finally {
        setProgressHud(null);
      }
    },
    [activePages, pushUndo, recomposeCccdPageRecord]
  );

  const handleDeletePagesWithUndo = useCallback(
    async (pageIds: string[]) => {
      if (pageIds.length === 0) return;
      const deleted = await deletePages(pageIds);
      if (deleted.length === 0) return;

      const undoAction: UndoAction = { kind: 'delete-pages', pages: deleted };
      pushUndo(undoAction);
      setSelectedPageIds(new Set());

      toast(`Đã xóa ${deleted.length} trang`, {
        action: {
          label: 'Hoàn tác',
          onClick: () => {
            setUndoStack((prev) => prev.filter((item) => item !== undoAction));
            void executeUndoAction(undoAction);
          },
        },
        duration: 6000,
      });
    },
    [pushUndo, executeUndoAction]
  );

  const handleReorderPagesWithUndo = useCallback(
    async (orderedIds: string[]) => {
      if (!activeDoc) return;
      const previousOrder = activePages.map((p) => p.id);
      pushUndo({ kind: 'reorder-pages', documentId: activeDoc.id, previousOrder });
      await reorderPages(activeDoc.id, orderedIds);
    },
    [activeDoc, activePages, pushUndo]
  );

  const handleReprocessPages = useCallback(
    async (pageIds: string[]) => {
      const targets = activePages.filter((p) => pageIds.includes(p.id));
      if (targets.length === 0) return;

      pushUndo({ kind: 'update-pages', previousSnapshots: targets });

      let lowResCount = 0;
      try {
        for (let i = 0; i < targets.length; i++) {
          const page = targets[i];
          const origLong = Math.max(
            page.originalWidth || page.width,
            page.originalHeight || page.height
          );
          if (origLong > 0 && origLong < 500) {
            lowResCount++;
          }
          setProgressHud({
            title: `Xử lý lại trang ${i + 1} / ${targets.length} (Flatbed v4)`,
            detail: 'Single-Pass Homography + Self-Verified Deskew + Flatbed Auto Pro...',
            progress: (i + 0.35) / targets.length,
          });

          if (page.pageKind === 'cccd' && page.cccd) {
            await recomposeCccdPageRecord(page, {
              filter: 'auto-pro',
              brightness: 0,
              contrast: 0,
              antiGlare: 50,
              redetectCorners: true,
            });
            continue;
          }

          const sourceBlob = await resolvePageSourceBlob(page);
          const det = await visionClient.detectCorners(sourceBlob, useOnnx);
          const result = await visionClient.warpAndEnhance({
            originalBlob: sourceBlob,
            corners: det.corners,
            autoRectify: true,
            filter: 'auto-pro',
            brightness: 0,
            contrast: 0,
            antiGlare: 50,
            rotation: page.rotation,
          });

          await updatePage(page.id, {
            corners: det.corners,
            detectionMethod: det.method,
            detectionConfidence: det.confidence,
            autoRectify: true,
            filter: 'auto-pro',
            brightness: 0,
            contrast: 0,
            antiGlare: 50,
            processedBlob: result.processedBlob,
            thumbnailBlob: result.thumbnailBlob,
            width: result.width,
            height: result.height,
            rectification: result.rectification,
          });
        }
        if (lowResCount > 0) {
          toast.warning(
            `Có ${lowResCount} trang cũ có ảnh gốc < 500px trong DB. Hãy tải lại tệp ảnh gốc để đạt độ nét Flatbed 2800px tối đa.`
          );
        } else {
          toast.success(
            `Đã xử lý lại ${targets.length} trang bằng Flatbed Vision Engine v4.`
          );
        }
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi xử lý lại trang'));
      } finally {
        setProgressHud(null);
      }
    },
    [activePages, pushUndo, recomposeCccdPageRecord, useOnnx]
  );

  const handleBatchFilterPages = useCallback(
    async (pageIds: string[], filter: FilterMode) => {
      const targets = activePages.filter((p) => pageIds.includes(p.id));
      if (targets.length === 0) return;
      pushUndo({ kind: 'update-pages', previousSnapshots: targets });

      try {
        for (let i = 0; i < targets.length; i++) {
          const page = targets[i];
          setProgressHud({
            title: `Áp bộ lọc (${i + 1} / ${targets.length})`,
            detail: `Đang xử lý trong OpenCV Worker...`,
            progress: (i + 0.5) / targets.length,
          });
          if (page.pageKind === 'cccd' && page.cccd) {
            await recomposeCccdPageRecord(page, { filter });
            continue;
          }
          const sourceBlob = await resolvePageSourceBlob(page);
          const result = await visionClient.warpAndEnhance({
            originalBlob: sourceBlob,
            corners: page.corners,
            autoRectify: page.autoRectify ?? true,
            filter,
            brightness: page.brightness,
            contrast: page.contrast,
            antiGlare: page.antiGlare ?? 50,
            rotation: page.rotation,
          });
          await updatePage(page.id, {
            filter,
            processedBlob: result.processedBlob,
            thumbnailBlob: result.thumbnailBlob,
            width: result.width,
            height: result.height,
            rectification: result.rectification,
          });
        }
        toast.success(`Đã áp bộ lọc cho ${targets.length} trang.`);
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi áp bộ lọc'));
      } finally {
        setProgressHud(null);
      }
    },
    [activePages, pushUndo, recomposeCccdPageRecord]
  );

  const handleApplyToneAndFilterToAllPages = useCallback(
    async (settings: {
      filter: FilterMode;
      brightness: number;
      contrast: number;
      antiGlare: number;
    }) => {
      if (activePages.length === 0) return;
      pushUndo({ kind: 'update-pages', previousSnapshots: activePages });

      try {
        for (let i = 0; i < activePages.length; i++) {
          const page = activePages[i];
          setProgressHud({
            title: `Áp dụng cho tất cả (${i + 1} / ${activePages.length})`,
            detail: 'Đang đồng bộ bộ lọc & ánh sáng trong OpenCV Worker...',
            progress: (i + 0.5) / activePages.length,
          });
          if (page.pageKind === 'cccd' && page.cccd) {
            await recomposeCccdPageRecord(page, {
              filter: settings.filter,
              brightness: settings.brightness,
              contrast: settings.contrast,
              antiGlare: settings.antiGlare,
            });
            continue;
          }
          const sourceBlob = await resolvePageSourceBlob(page);
          const result = await visionClient.warpAndEnhance({
            originalBlob: sourceBlob,
            corners: page.corners,
            autoRectify: page.autoRectify ?? true,
            filter: settings.filter,
            brightness: settings.brightness,
            contrast: settings.contrast,
            antiGlare: settings.antiGlare,
            rotation: page.rotation,
          });
          await updatePage(page.id, {
            filter: settings.filter,
            brightness: settings.brightness,
            contrast: settings.contrast,
            antiGlare: settings.antiGlare,
            processedBlob: result.processedBlob,
            thumbnailBlob: result.thumbnailBlob,
            width: result.width,
            height: result.height,
            rectification: result.rectification,
          });
        }
        toast.success(`Đã áp dụng thiết lập cho toàn bộ ${activePages.length} trang.`);
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi áp dụng hàng loạt'));
      } finally {
        setProgressHud(null);
      }
    },
    [activePages, pushUndo, recomposeCccdPageRecord]
  );

  const handleDuplicatePages = useCallback(
    async (pageIds: string[]) => {
      const created = await duplicatePages(pageIds);
      if (created.length > 0) {
        toast.success(`Đã nhân bản ${created.length} trang.`);
      }
    },
    []
  );

  const handleExtractSelectedPdf = useCallback(
    async (pageIds: string[]) => {
      if (!activeDoc) return;
      const selected = activePages.filter((p) => pageIds.includes(p.id));
      if (selected.length === 0) return;

      setProgressHud({
        title: `Đang trích xuất ${selected.length} trang sang PDF mới`,
        detail: 'export.worker.ts (@cantoo/pdf-lib)',
        progress: 0.15,
      });

      try {
        const { exportClient } = await import('./services/workers/exportClient');
        const output = await exportClient.exportPdf(
          selected.map((p) => ({
            id: p.id,
            processedBlob: p.processedBlob,
            width: p.width,
            height: p.height,
            ocrResult: p.ocrResult,
            editedText: p.editedText,
            redactions: p.redactions,
            annotations: p.annotations,
          })),
          {
            title: `${activeDoc.title}-trich-${selected.length}-trang`,
            searchable: selected.some((p) => Boolean(p.ocrResult)),
            pageSize: 'a4',
            margin: 'small',
            orientation: 'auto',
            compression: 'balanced',
            watermarkText: '',
            watermarkOpacity: 0.18,
            watermarkTiled: false,
            watermarkColor: '#4f46e5',
            showPageNumbers: true,
            pageNumberPosition: 'bottom-center',
            pageNumberFormat: 'trang-slash',
            pageNumberPrefix: 'Trang',
            pageNumberFontSize: 10,
            pageNumberColor: '#334155',
            skipCoverPage: false,
            headerText: '',
            footerText: '',
            stripMetadata: true,
            userPassword: '',
            ownerPassword: '',
            blockPrinting: false,
            blockCopying: false,
            blockModifying: false,
          },
          signatures.map((s) => ({ id: s.id, blob: s.blob })),
          (ev) =>
            setProgressHud({
              title: 'Đang trích xuất PDF mới',
              detail: ev.status,
              progress: ev.progress,
            })
        );

        await saveExportRecord({
          id: createId('exp'),
          documentId: activeDoc.id,
          format: 'pdf',
          fileName: output.fileName,
          blob: output.blob,
          size: output.blob.size,
          originalSize: output.originalBytes,
          pageCount: selected.length,
          createdAt: Date.now(),
        });
        downloadBlob(output.blob, output.fileName);
        toast.success(
          `Đã trích xuất "${output.fileName}" (${formatBytes(output.blob.size)}).`
        );
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi trích xuất PDF'));
      } finally {
        setProgressHud(null);
      }
    },
    [activeDoc, activePages, signatures]
  );

  const handleComposeCccdBlobs = useCallback(
    async (frontBlob: Blob, backBlob: Blob) => {
      const doc = await ensureActiveDocument();
      setProgressHud({
        title: 'Đang ghép 2 mặt CCCD lên trang A4',
        detail: 'OpenCV cắt phẳng chuẩn ISO 7810 ID-1 (1556×2200)...',
        progress: 0.45,
      });
      try {
        const composed = await visionClient.composeCccd({
          front: { blob: frontBlob, filter: 'auto-pro' },
          back: { blob: backBlob, filter: 'auto-pro' },
          useOnnx,
          filter: 'auto-pro',
          pageWidth: 1556,
          pageHeight: 2200,
        });
        const nextOrder = await getNextPageOrder(doc.id);
        const cccdPage = buildCccdPageFromComposed(composed, doc.id, nextOrder, 'auto-pro');
        await addPage(cccdPage);
        setSelectedPageIds(new Set());
        setPendingPrimaryPageId(cccdPage.id);
        setPrimaryPageId(cccdPage.id);
        setCropInitialMode('enhance');
        setActiveTab('crop');
        toast.success(
          `Đã ghép 2 mặt CCCD lên A4 (${composed.width}×${composed.height}) — Bạn có thể chỉnh riêng 4 góc Mặt trước / Mặt sau.`
        );
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Lỗi ghép 2 mặt CCCD'));
        throw err;
      } finally {
        setProgressHud(null);
      }
    },
    [buildCccdPageFromComposed, ensureActiveDocument, useOnnx]
  );

  const handleComposeCccdSelected = useCallback(
    async ([frontId, backId]: [string, string]) => {
      const front = activePages.find((p) => p.id === frontId);
      const back = activePages.find((p) => p.id === backId);
      if (!front || !back) return;
      try {
        const [frontSource, backSource] = await Promise.all([
          resolvePageSourceBlob(front),
          resolvePageSourceBlob(back),
        ]);
        await handleComposeCccdBlobs(frontSource, backSource);
      } catch (err) {
        toast.error(formatVietnameseError(err, 'Không thể ghép 2 mặt CCCD'));
      }
    },
    [activePages, handleComposeCccdBlobs]
  );

  const maybeSuggestSmartRename = useCallback(
    (doc: ScannerDocument | null, ocrText: string) => {
      if (!doc || !ocrText.trim()) return;
      const suggestion = suggestDocumentTitleFromOcr(ocrText);
      if (!suggestion || suggestion.fileName === doc.title) return;
      // Show a crisp non-intrusive toast with 1-click apply when document still has default title
      if (doc.title.startsWith('Tài liệu quét')) {
        toast(`Gợi ý đặt tên: ${suggestion.fileName}`, {
          action: {
            label: 'Đặt tên',
            onClick: () => {
              void renameDocument(doc.id, suggestion.fileName);
              toast.success(`Đã đổi tên tài liệu thành "${suggestion.fileName}".`);
            },
          },
          duration: 8000,
        });
      }
    },
    []
  );

  const handleChangeOcrEngineMode = useCallback((mode: OcrEngineMode) => {
    setOcrEngineMode(mode);
    setAiVisionError(null);
    try {
      localStorage.setItem('ils-ocr-engine-mode-v1', mode);
    } catch {
      // ignore
    }
  }, []);

  const handleChangeHandwritingVietOcr = useCallback((enabled: boolean) => {
    setHandwritingVietOcr(enabled);
    try {
      localStorage.setItem('ils-ocr-vietocr-enabled-v1', String(enabled));
    } catch {
      // ignore
    }
  }, []);

  const handleSaveAiVisionConfig = useCallback((next: AiVisionConfig) => {
    setAiVisionConfig(next);
    setAiVisionError(null);
    try {
      localStorage.setItem(AI_VISION_STORAGE_KEY_LOCAL, JSON.stringify(next));
    } catch {
      // ignore
    }
    toast.success('Đã lưu cấu hình AI Vision cục bộ trên thiết bị.');
  }, []);

  const handleQuickSwitchToGemini = useCallback(() => {
    const next: AiVisionConfig = { ...aiVisionConfig, provider: 'gemini' };
    setAiVisionConfig(next);
    setAiVisionError(null);
    try {
      localStorage.setItem(AI_VISION_STORAGE_KEY_LOCAL, JSON.stringify(next));
    } catch {
      // ignore
    }
    setAiVisionSettingsOpen(true);
  }, [aiVisionConfig]);

  const handleRunSingleOcr = useCallback(
    async (page: ScannerPage, lang: OcrLanguage, modeOverride?: OcrEngineMode) => {
      const mode = modeOverride ?? ocrEngineMode;
      let aiMod: typeof import('./core/ocr/aiVisionEngine') | null = null;
      if (mode === 'ai-vision') {
        aiMod = await import('./core/ocr/aiVisionEngine');
        if (!aiMod.isAiVisionConfigured(aiVisionConfig)) {
          setAiVisionSettingsOpen(true);
          toast.info('Vui lòng nhập API Key (Gemini) hoặc Base URL (Local VLM) trước khi chạy AI Vision.');
          return;
        }
      }

      setAiVisionError(null);
      setOcrRunning(true);
      setOcrJob({
        stage: mode === 'ai-vision' ? 'initializing' : 'downloading-model',
        status:
          mode === 'ai-vision'
            ? 'Đang chuẩn bị ảnh 2048px sắc nét gửi trực tiếp tới AI Vision...'
            : mode === 'paddle-onnx'
              ? 'Đang kiểm tra bộ nhớ Offline cho Pro ONNX Tiếng Việt...'
              : 'Đang kiểm tra bộ nhớ Offline cho gói ngôn ngữ OCR...',
        progress: 0.04,
        currentPage: 1,
        totalPages: 1,
        engineMode: mode,
      });
      try {
        const onProgress = (ev: {
          stage: OcrJobProgress['stage'];
          status: string;
          progress: number;
          fromCache?: boolean;
          loadedBytes?: number;
          totalBytes?: number;
        }) => {
          setOcrJob({
            stage: ev.stage,
            status: ev.status,
            progress: ev.progress,
            currentPage: 1,
            totalPages: 1,
            engineMode: mode,
            fromCache: ev.fromCache,
            loadedBytes: ev.loadedBytes,
            totalBytes: ev.totalBytes,
          });
        };

        // For AI Vision handwriting: never feed hard B&W binary image; preserve full blue-pen color
        const aiVisionInputBlob =
          page.filter === 'document-bw'
            ? await resolvePageSourceBlob(page)
            : page.processedBlob;

        const output =
          mode === 'ai-vision' && aiMod
            ? await new aiMod.AiVisionOcrEngine(aiVisionConfig).recognize(aiVisionInputBlob, {
                language: lang,
                autoOrient: false,
                onProgress,
              })
            : await (await import('./services/workers/ocrClient')).ocrClient.recognize(
                page.processedBlob,
                lang,
                {
                  engine: mode === 'paddle-onnx' ? 'paddle-onnx' : 'tesseract',
                  autoOrient: ocrAutoOrient,
                  enableHandwritingVietOcr: handwritingVietOcr,
                  onProgress,
                }
              );

        const { result, rotatedBlob, rotatedThumbnailBlob } = output;
        const pageChanges: Partial<ScannerPage> = {
          ocrResult: result,
          editedText: result.fullText,
        };
        if (rotatedBlob && rotatedThumbnailBlob && result.appliedRotationDeg) {
          pageChanges.processedBlob = rotatedBlob;
          pageChanges.thumbnailBlob = rotatedThumbnailBlob;
          pageChanges.width = result.imageWidth;
          pageChanges.height = result.imageHeight;
          pageChanges.rotation = ((page.rotation + result.appliedRotationDeg) %
            360) as RotationAngle;
        }
        await updatePage(page.id, pageChanges);

        const orientNote = result.appliedRotationDeg
          ? ` · Tự xoay +${result.appliedRotationDeg}°`
          : '';
        toast.success(
          `OCR xong (${result.engineName}): ${result.words.length} từ · Tin cậy ${Math.round(result.confidence)}%${orientNote}`
        );
        maybeSuggestSmartRename(activeDoc, result.suggestedTitle || result.fullText);
      } catch (err) {
        if (aiMod && err instanceof aiMod.AiVisionFriendlyError) {
          setAiVisionError(err.info);
          toast.error(err.info.title);
        } else if (aiMod && err instanceof aiMod.AiVisionNotConfiguredError) {
          setAiVisionSettingsOpen(true);
          toast.info(err.message);
        } else {
          toast.error(formatVietnameseError(err, 'Lỗi nhận diện chữ (OCR)'));
        }
      } finally {
        setOcrRunning(false);
        setOcrJob(null);
      }
    },
    [
      activeDoc,
      aiVisionConfig,
      handwritingVietOcr,
      maybeSuggestSmartRename,
      ocrAutoOrient,
      ocrEngineMode,
    ]
  );

  const handleRunBatchOcr = useCallback(
    async (
      langOverride?: OcrLanguage,
      targetPageIds?: string[],
      modeOverride?: OcrEngineMode
    ) => {
      const targets =
        targetPageIds && targetPageIds.length > 0
          ? activePages.filter((p) => targetPageIds.includes(p.id))
          : activePages;
      if (targets.length === 0) return;

      const lang = langOverride ?? ocrLanguage;
      const mode = modeOverride ?? ocrEngineMode;
      let aiMod: typeof import('./core/ocr/aiVisionEngine') | null = null;
      if (mode === 'ai-vision') {
        aiMod = await import('./core/ocr/aiVisionEngine');
        if (!aiMod.isAiVisionConfigured(aiVisionConfig)) {
          setAiVisionSettingsOpen(true);
          toast.info('Vui lòng cấu hình AI Vision trước khi chạy nhận diện chữ viết tay.');
          return;
        }
      }

      setOcrRunning(true);
      let firstRecognizedTitleSource = '';
      const aiEngine = aiMod ? new aiMod.AiVisionOcrEngine(aiVisionConfig) : null;

      try {
        for (let i = 0; i < targets.length; i++) {
          const p = targets[i];
          setOcrJob({
            stage: i === 0 ? 'downloading-model' : 'auto-orienting',
            status: `Trang ${i + 1}/${targets.length}: Đang chuẩn bị nhận diện OCR (${lang})...`,
            progress: i / targets.length,
            currentPage: i + 1,
            totalPages: targets.length,
            engineMode: mode,
          });
          setProgressHud({
            title: `Đang OCR trang ${i + 1} / ${targets.length}`,
            detail:
              mode === 'ai-vision'
                ? 'AI Vision (Direct Client Fetch)'
                : `Ngôn ngữ ${lang} · ocr.worker.ts`,
            progress: i / targets.length,
          });

          const onProgress = (ev: {
            stage: OcrJobProgress['stage'];
            status: string;
            progress: number;
            fromCache?: boolean;
            loadedBytes?: number;
            totalBytes?: number;
          }) => {
            const totalProg = (i + ev.progress) / targets.length;
            setOcrJob({
              stage: ev.stage,
              status: ev.status,
              progress: totalProg,
              currentPage: i + 1,
              totalPages: targets.length,
              engineMode: mode,
              fromCache: ev.fromCache,
              loadedBytes: ev.loadedBytes,
              totalBytes: ev.totalBytes,
            });
            setProgressHud({
              title: `Đang OCR trang ${i + 1} / ${targets.length}`,
              detail: ev.status,
              progress: totalProg,
            });
          };

          const batchAiBlob =
            p.filter === 'document-bw' ? await resolvePageSourceBlob(p) : p.processedBlob;
          const output =
            aiEngine !== null
              ? await aiEngine.recognize(batchAiBlob, {
                  language: lang,
                  autoOrient: false,
                  onProgress,
                })
              : await (await import('./services/workers/ocrClient')).ocrClient.recognize(
                  p.processedBlob,
                  lang,
                  {
                    engine: mode === 'paddle-onnx' ? 'paddle-onnx' : 'tesseract',
                    autoOrient: ocrAutoOrient,
                    enableHandwritingVietOcr: handwritingVietOcr,
                    onProgress,
                  }
                );

          const { result, rotatedBlob, rotatedThumbnailBlob } = output;
          const pageChanges: Partial<ScannerPage> = {
            ocrResult: result,
            editedText: result.fullText,
          };
          if (rotatedBlob && rotatedThumbnailBlob && result.appliedRotationDeg) {
            pageChanges.processedBlob = rotatedBlob;
            pageChanges.thumbnailBlob = rotatedThumbnailBlob;
            pageChanges.width = result.imageWidth;
            pageChanges.height = result.imageHeight;
            pageChanges.rotation = ((p.rotation + result.appliedRotationDeg) %
              360) as RotationAngle;
          }
          await updatePage(p.id, pageChanges);
          if (!firstRecognizedTitleSource && (result.suggestedTitle || result.fullText.trim())) {
            firstRecognizedTitleSource = result.suggestedTitle || result.fullText;
          }
        }
        toast.success(`Đã nhận diện OCR cho ${targets.length} trang.`);
        maybeSuggestSmartRename(activeDoc, firstRecognizedTitleSource);
      } catch (err) {
        if (aiMod && err instanceof aiMod.AiVisionFriendlyError) {
          setAiVisionError(err.info);
          toast.error(err.info.title);
        } else if (aiMod && err instanceof aiMod.AiVisionNotConfiguredError) {
          setAiVisionSettingsOpen(true);
        } else {
          toast.error(formatVietnameseError(err, 'Lỗi nhận diện OCR hàng loạt'));
        }
      } finally {
        setOcrRunning(false);
        setOcrJob(null);
        setProgressHud(null);
      }
    },
    [
      activeDoc,
      activePages,
      aiVisionConfig,
      handwritingVietOcr,
      maybeSuggestSmartRename,
      ocrAutoOrient,
      ocrEngineMode,
      ocrLanguage,
    ]
  );

  const handleQuickExportWordFromOcr = useCallback(async () => {
    if (!activeDoc || activePages.length === 0) return;
    setProgressHud({
      title: 'Đang xuất Microsoft Word (.docx)',
      detail: 'Chuyển đổi văn bản, Heading & bảng Markdown...',
      progress: 0.15,
    });
    try {
      const { exportClient } = await import('./services/workers/exportClient');
      const output = await exportClient.exportDocx(
        activePages.map((p) => ({
          id: p.id,
          processedBlob: p.processedBlob,
          width: p.width,
          height: p.height,
          ocrResult: p.ocrResult,
          editedText: p.editedText,
          redactions: p.redactions,
          annotations: p.annotations,
        })),
        {
          title: activeDoc.title,
          mode: 'text-and-images',
          includeHeaderFooter: true,
        },
        signatures.map((s) => ({ id: s.id, blob: s.blob })),
        (ev) =>
          setProgressHud({
            title: 'Đang xuất Microsoft Word (.docx)',
            detail: ev.status,
            progress: ev.progress,
          })
      );
      await saveExportRecord({
        id: createId('exp'),
        documentId: activeDoc.id,
        format: 'docx',
        fileName: output.fileName,
        blob: output.blob,
        size: output.blob.size,
        pageCount: activePages.length,
        createdAt: Date.now(),
      });
      downloadBlob(output.blob, output.fileName);
      toast.success(`Đã xuất "${output.fileName}" (${formatBytes(output.blob.size)}).`);
    } catch (err) {
      toast.error(formatVietnameseError(err, 'Lỗi xuất Word'));
    } finally {
      setProgressHud(null);
    }
  }, [activeDoc, activePages, signatures]);

  const handleQuickExportSearchablePdfFromOcr = useCallback(async () => {
    if (!activeDoc || activePages.length === 0) return;
    setProgressHud({
      title: 'Đang tạo Searchable PDF (Tiếng Việt)',
      detail: 'Nhúng lớp chữ tìm kiếm ẩn Roboto-Regular.ttf...',
      progress: 0.15,
    });
    try {
      const { exportClient } = await import('./services/workers/exportClient');
      const output = await exportClient.exportPdf(
        activePages.map((p) => ({
          id: p.id,
          processedBlob: p.processedBlob,
          width: p.width,
          height: p.height,
          ocrResult: p.ocrResult,
          editedText: p.editedText,
          redactions: p.redactions,
          annotations: p.annotations,
        })),
        {
          title: activeDoc.title,
          searchable: true,
          pageSize: 'a4',
          margin: 'small',
          orientation: 'auto',
          compression: 'balanced',
          watermarkText: '',
          watermarkOpacity: 0.18,
          watermarkTiled: false,
          watermarkColor: '#4f46e5',
          showPageNumbers: true,
          pageNumberPosition: 'bottom-center',
          pageNumberFormat: 'trang-slash',
          pageNumberPrefix: 'Trang',
          pageNumberFontSize: 10,
          pageNumberColor: '#334155',
          skipCoverPage: false,
          headerText: '',
          footerText: '',
          stripMetadata: true,
          userPassword: '',
          ownerPassword: '',
          blockPrinting: false,
          blockCopying: false,
          blockModifying: false,
        },
        signatures.map((s) => ({ id: s.id, blob: s.blob })),
        (ev) =>
          setProgressHud({
            title: 'Đang tạo Searchable PDF (Tiếng Việt)',
            detail: ev.status,
            progress: ev.progress,
          })
      );
      await saveExportRecord({
        id: createId('exp'),
        documentId: activeDoc.id,
        format: 'searchable-pdf',
        fileName: output.fileName,
        blob: output.blob,
        size: output.blob.size,
        originalSize: output.originalBytes,
        pageCount: activePages.length,
        createdAt: Date.now(),
      });
      downloadBlob(output.blob, output.fileName);
      toast.success(
        `Đã xuất Searchable PDF "${output.fileName}" (${formatBytes(output.blob.size)}).`
      );
    } catch (err) {
      toast.error(formatVietnameseError(err, 'Lỗi xuất Searchable PDF'));
    } finally {
      setProgressHud(null);
    }
  }, [activeDoc, activePages, signatures]);

  // ==================== DESKTOP KEYBOARD SHORTCUTS ====================
  // Ctrl/Cmd+Z (Undo), Ctrl/Cmd+A (Select All), Delete (Delete selected),
  // R (Rotate 90°), Space (Quick Look Fullscreen), Escape (Clear selection)

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (cameraOpen || quickLookPageId) return;
      if (isEditableElement(e.target)) return;

      const mod = e.ctrlKey || e.metaKey;

      // Ctrl/Cmd + Z -> Undo
      if (mod && !e.shiftKey && e.key.toLowerCase() === 'z') {
        if (undoStack.length > 0) {
          e.preventDefault();
          void handleUndo();
        }
        return;
      }

      // Ctrl/Cmd + A -> Select all pages in Grid
      if (mod && e.key.toLowerCase() === 'a' && activeTab === 'grid' && activePages.length > 0) {
        e.preventDefault();
        handleSelectAll();
        return;
      }

      // Escape -> Clear multi-select
      if (e.key === 'Escape' && selectedPageIds.size > 0) {
        e.preventDefault();
        handleClearSelection();
        return;
      }

      const targetIds =
        selectedPageIds.size > 0
          ? Array.from(selectedPageIds)
          : primaryPage
            ? [primaryPage.id]
            : [];

      // Delete / Backspace -> Delete selected page(s) in Grid
      if ((e.key === 'Delete' || e.key === 'Backspace') && activeTab === 'grid' && targetIds.length > 0) {
        e.preventDefault();
        void handleDeletePagesWithUndo(targetIds);
        return;
      }

      // R -> Rotate selected page(s) 90° clockwise
      if (!mod && (e.key === 'r' || e.key === 'R') && (activeTab === 'grid' || activeTab === 'crop') && targetIds.length > 0) {
        e.preventDefault();
        void handleRotatePages(targetIds);
        return;
      }

      // Space -> Quick Look Fullscreen Preview
      if (!mod && e.code === 'Space' && activeTab === 'grid' && targetIds.length > 0) {
        e.preventDefault();
        setQuickLookPageId(targetIds[0]);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    cameraOpen,
    quickLookPageId,
    undoStack.length,
    handleUndo,
    activeTab,
    activePages.length,
    handleSelectAll,
    selectedPageIds,
    handleClearSelection,
    primaryPage,
    handleDeletePagesWithUndo,
    handleRotatePages,
  ]);

  const handleNavigatePage = (delta: number) => {
    if (activePages.length === 0) return;
    const nextIdx = Math.max(
      0,
      Math.min(activePages.length - 1, primaryPageIndex + delta)
    );
    setPrimaryPageId(activePages[nextIdx].id);
  };

  const handleCreateNewDoc = async () => {
    const doc = await createDocument();
    setActiveDocId(doc.id);
    setPrimaryPageId(null);
    setActiveTab('grid');
    setMobileDrawerOpen(false);
    toast.success(`Đã tạo "${doc.title}".`);
  };

  const handleCommitRename = async (docId: string) => {
    if (editingTitle.trim()) {
      await renameDocument(docId, editingTitle.trim());
    }
    setEditingDocId(null);
  };

  const handleDeleteDoc = async (doc: ScannerDocument) => {
    await deleteDocument(doc.id);
    if (activeDocId === doc.id) {
      setActiveDocId(null);
      setPrimaryPageId(null);
    }
    toast(`Đã xóa tài liệu "${doc.title}".`);
  };

  // ==================== SIDEBAR (COLLAPSIBLE DESKTOP & MOBILE DRAWER) ====================

  const renderSidebarContent = () => (
    <div className="flex h-full w-full flex-col bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* Brand Header */}
      <div className="flex items-center justify-between border-b border-zinc-200 px-3.5 py-3 dark:border-zinc-800">
        <div className="flex items-center gap-2.5 min-w-0">
          <img
            src="/favicon.svg"
            alt="I Love Scan"
            className="h-8 w-8 shrink-0 rounded-lg"
          />
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold tracking-tight">
              I Love Scan
            </div>
            <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
              Document Studio
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setMobileDrawerOpen(false)}
          className="lg:hidden rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-200/70 dark:hover:bg-zinc-800"
          aria-label="Đóng menu"
        >
          <X className="h-4 w-4" />
        </button>

        <button
          type="button"
          onClick={() => setSidebarCollapsed(true)}
          className="hidden lg:flex rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-200/70 hover:text-zinc-700 dark:hover:bg-zinc-800 dark:hover:text-zinc-200 transition"
          title="Thu gọn thanh bên"
          aria-label="Thu gọn thanh bên"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      {/* New Doc + Search */}
      <div className="p-3 space-y-2 border-b border-zinc-200/80 dark:border-zinc-800/80">
        <button
          type="button"
          onClick={() => void handleCreateNewDoc()}
          className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-700 transition"
        >
          <Plus className="h-4 w-4" />
          Tài liệu mới
        </button>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Tìm tài liệu..."
            className="w-full rounded-lg border border-zinc-200 bg-white pl-8 pr-3 py-1.5 text-xs text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-600 focus:outline-none dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100"
          />
        </div>
      </div>

      {/* Document Library List */}
      <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
        <div className="px-2 pb-1 pt-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-400 tabular-nums">
          Thư viện ({documents.length})
        </div>

        {filteredDocuments.length === 0 ? (
          <div className="rounded-xl border border-dashed border-zinc-200 p-4 text-center text-xs text-zinc-400 dark:border-zinc-800">
            Chưa có tài liệu nào.
          </div>
        ) : (
          filteredDocuments.map((doc) => {
            const isActive = activeDoc?.id === doc.id;
            const isEditing = editingDocId === doc.id;
            return (
              <div
                key={doc.id}
                onClick={() => {
                  setActiveDocId(doc.id);
                  setMobileDrawerOpen(false);
                }}
                className={`group flex items-center justify-between gap-2 rounded-lg px-2.5 py-2 cursor-pointer transition ${
                  isActive
                    ? 'bg-indigo-600/10 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-200'
                    : 'text-zinc-700 hover:bg-zinc-200/60 dark:text-zinc-300 dark:hover:bg-zinc-900'
                }`}
              >
                <div className="min-w-0 flex-1">
                  {isEditing ? (
                    <div
                      className="flex items-center gap-1"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="text"
                        autoFocus
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') void handleCommitRename(doc.id);
                          if (e.key === 'Escape') setEditingDocId(null);
                        }}
                        className="w-full rounded border border-indigo-600 bg-white px-2 py-0.5 text-xs text-zinc-900 focus:outline-none dark:bg-zinc-950 dark:text-white"
                      />
                      <button
                        type="button"
                        onClick={() => void handleCommitRename(doc.id)}
                        className="rounded p-1 text-indigo-600 hover:bg-zinc-200 dark:text-indigo-400 dark:hover:bg-zinc-800"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="flex items-center gap-2">
                        <FileText
                          className={`h-3.5 w-3.5 shrink-0 ${
                            isActive
                              ? 'text-indigo-600 dark:text-indigo-400'
                              : 'text-zinc-400'
                          }`}
                        />
                        <span className="truncate text-xs font-medium">{doc.title}</span>
                      </div>
                      <div className="mt-0.5 pl-5 text-[10px] text-zinc-400 tabular-nums">
                        {formatDateTime(doc.updatedAt)}
                      </div>
                    </>
                  )}
                </div>

                {!isEditing && (
                  <div className="flex items-center gap-0.5 opacity-100 lg:opacity-0 lg:group-hover:opacity-100 transition">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingDocId(doc.id);
                        setEditingTitle(doc.title);
                      }}
                      className="rounded p-1 text-zinc-400 hover:bg-zinc-200/80 hover:text-zinc-900 dark:hover:bg-zinc-800 dark:hover:text-white"
                      title="Đổi tên"
                    >
                      <Edit3 className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeleteDoc(doc);
                      }}
                      className="rounded p-1 text-zinc-400 hover:bg-rose-100 hover:text-rose-600 dark:hover:bg-rose-500/20 dark:hover:text-rose-400"
                      title="Xóa tài liệu"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Minimal Engine & Offline Telemetry Footer */}
      <div className="border-t border-zinc-200 p-3 space-y-2 text-[11px] dark:border-zinc-800">
        <label className="flex items-center justify-between rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 cursor-pointer dark:border-zinc-800 dark:bg-zinc-900">
          <span className="inline-flex items-center gap-1.5 font-medium text-zinc-700 dark:text-zinc-300">
            <Sparkles className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            AI ONNX Dò 4 góc
          </span>
          <input
            type="checkbox"
            checked={useOnnx}
            onChange={(e) => setUseOnnx(e.target.checked)}
            className="h-3.5 w-3.5 accent-indigo-600"
          />
        </label>

        <div className="rounded-lg border border-zinc-200 bg-white px-2.5 py-2 space-y-1 dark:border-zinc-800 dark:bg-zinc-900 tabular-nums">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-zinc-500">
              <Cpu className="h-3 w-3" />
              Vision Worker
            </span>
            <span className="font-medium text-zinc-800 dark:text-zinc-200">
              {visionStatus.opencvReady ? 'OpenCV ✓' : 'Đang nạp...'}
              {visionStatus.onnxReady
                ? visionStatus.onnxOutputKind === 'segmentation'
                  ? ' · ONNX Seg'
                  : ' · ONNX'
                : visionStatus.opencvReady
                  ? ' · CV'
                  : ''}
            </span>
          </div>
          <div className="flex items-center justify-between text-[10px] text-zinc-500">
            <span>
              {visionStatus.onnxThreads} threads ·{' '}
              {visionStatus.crossOriginIsolated ? 'COOP/COEP' : 'Single'}
            </span>
            <span className="inline-flex items-center gap-1">
              {isOnline ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
              {isOnline ? 'Online' : 'Offline'}
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={() => {
            setStorageModalOpen(true);
            setMobileDrawerOpen(false);
          }}
          className="w-full flex items-center justify-between rounded-lg px-2 py-1.5 text-zinc-500 hover:bg-zinc-200/70 hover:text-zinc-900 dark:hover:bg-zinc-900 dark:hover:text-zinc-100 transition tabular-nums"
          title="Mở trung tâm Quản lý dung lượng Offline & Sao lưu"
        >
          <span className="inline-flex items-center gap-1.5">
            <HardDrive className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            Bộ nhớ Offline
          </span>
          <span className="font-medium text-zinc-700 dark:text-zinc-300">
            {storageStats.pageCount} trang · {formatBytes(storageStats.totalBytes)}
          </span>
        </button>
      </div>
    </div>
  );

  return (
    <div className="flex h-[100dvh] min-h-[100dvh] w-full overflow-hidden bg-white text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* Sonner Toast Container (Top-Center so it never obscures Mobile Bottom Navigation) */}
      <Toaster
        position="top-center"
        theme={resolvedTheme}
        toastOptions={{
          className: 'font-sans text-xs',
        }}
      />

      {/* Collapsible Desktop Left Sidebar (Hidden below md / 768px) */}
      {!sidebarCollapsed && (
        <aside className="hidden md:flex w-64 shrink-0 border-r border-zinc-200 dark:border-zinc-800">
          {renderSidebarContent()}
        </aside>
      )}

      {/* Mobile Slide-Over Drawer (< 768px) */}
      {mobileDrawerOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <div
            className="fixed inset-0 bg-zinc-950/50 backdrop-blur-xs"
            onClick={() => setMobileDrawerOpen(false)}
          />
          <div className="relative z-10 w-72 max-w-[85vw] shadow-xl">
            {renderSidebarContent()}
          </div>
        </div>
      )}

      {/* Main Studio Workspace */}
      <div className="flex flex-1 flex-col min-w-0 overflow-hidden">
        {/* Minimal Linear / Apple Preview Top Bar */}
        <header className="pt-safe flex items-center justify-between gap-2 border-b border-zinc-200 bg-white px-3 lg:px-4 py-2 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setMobileDrawerOpen(true)}
              className="md:hidden flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-zinc-200 text-zinc-700 hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-900"
              aria-label="Mở thư viện tài liệu"
            >
              <Menu className="h-5 w-5" />
            </button>

            {sidebarCollapsed && (
              <button
                type="button"
                onClick={() => setSidebarCollapsed(false)}
                className="hidden md:flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-200 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100 transition"
                title="Mở thanh bên"
                aria-label="Mở thanh bên"
              >
                <PanelLeftOpen className="h-4 w-4" />
              </button>
            )}

            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="truncate text-sm font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                  {activeDoc ? activeDoc.title : 'I Love Scan'}
                </h1>

                {/* Header Offline-Ready Status Indicator */}
                <span
                  className={`hidden md:inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                    !isOnline
                      ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                      : offlineReady
                        ? 'bg-emerald-500/12 text-emerald-700 dark:text-emerald-300'
                        : 'bg-zinc-100 text-zinc-500 dark:bg-zinc-900 dark:text-zinc-400'
                  }`}
                  title={
                    offlineReady
                      ? 'Ứng dụng, font tiếng Việt & WASM đã được lưu đệm Workbox — hoạt động 100% không cần mạng'
                      : 'Tất cả xử lý chạy cục bộ trên trình duyệt'
                  }
                >
                  {!isOnline ? (
                    <>
                      <WifiOff className="h-2.5 w-2.5" />
                      Đang ngoại tuyến
                    </>
                  ) : offlineReady ? (
                    <>
                      <CheckCircle2 className="h-2.5 w-2.5" />
                      Sẵn sàng ngoại tuyến
                    </>
                  ) : (
                    <>
                      <span className="h-1.5 w-1.5 rounded-full bg-indigo-500" />
                      Cục bộ 100%
                    </>
                  )}
                </span>
              </div>
              <div className="flex items-center gap-1.5 text-[11px] text-zinc-500 tabular-nums">
                <span>{activePages.length} trang</span>
                <span className="hidden sm:inline">·</span>
                <span className="hidden sm:inline">Offline Studio</span>
              </div>
            </div>
          </div>

          {/* Tablet & Desktop Center Segmented Navigation (>= 768px) */}
          <nav className="hidden md:flex items-center gap-0.5 rounded-xl border border-zinc-200 bg-zinc-100/80 p-0.5 dark:border-zinc-800 dark:bg-zinc-900">
            {[
              { id: 'grid' as const, label: 'Lưới trang', icon: LayoutGrid },
              { id: 'crop' as const, label: 'Chỉnh sửa', icon: Crop },
              { id: 'annotate' as const, label: 'Che mờ & Ký', icon: PenTool },
              { id: 'ocr' as const, label: 'OCR Chia đôi', icon: ScanText },
              { id: 'export' as const, label: 'Pro PDF Studio', icon: FileDown },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  title={tab.label}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 lg:px-3 py-1.5 text-xs font-medium transition ${
                    isActive
                      ? 'bg-white text-zinc-950 shadow-sm dark:bg-zinc-800 dark:text-white'
                      : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100'
                  }`}
                >
                  <Icon
                    className={`h-3.5 w-3.5 ${
                      isActive ? 'text-indigo-600 dark:text-indigo-400' : ''
                    }`}
                  />
                  <span className="hidden lg:inline">{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Right Quick Actions: PWA Install/Update, Undo, Storage Settings, Light/Dark, Import, Camera */}
          <div className="flex items-center gap-1.5 shrink-0">
            {needRefresh && (
              <button
                type="button"
                onClick={() => void applyUpdate()}
                className="inline-flex h-8 items-center gap-1 rounded-lg border border-indigo-300 bg-indigo-50 px-2 text-xs font-medium text-indigo-700 hover:bg-indigo-100 dark:border-indigo-500/40 dark:bg-indigo-950/40 dark:text-indigo-300 transition"
                title="Có phiên bản Offline mới — nhấn để cập nhật"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span className="hidden xl:inline">Cập nhật</span>
              </button>
            )}

            {canInstall && (
              <button
                type="button"
                onClick={async () => {
                  const outcome = await promptInstall();
                  if (outcome === 'accepted') {
                    toast.success('Đã cài đặt I Love Scan thành ứng dụng PWA.');
                  }
                }}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50/80 px-2.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 dark:border-indigo-500/30 dark:bg-indigo-950/40 dark:text-indigo-300 transition"
                title="Cài đặt ứng dụng PWA để mở nhanh và dùng ngoại tuyến"
              >
                <Download className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Cài đặt PWA</span>
              </button>
            )}

            {undoStack.length > 0 && (
              <button
                type="button"
                onClick={() => void handleUndo()}
                className="inline-flex h-8 items-center gap-1 rounded-lg border border-zinc-200 px-2 text-xs font-medium text-zinc-700 hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-900 transition"
                title="Hoàn tác (Ctrl+Z)"
              >
                <Undo2 className="h-3.5 w-3.5" />
                <span className="hidden xl:inline">Hoàn tác</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setStorageModalOpen(true)}
              className="flex h-11 w-11 md:h-8 md:w-8 items-center justify-center rounded-xl md:rounded-lg border border-zinc-200 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100 transition"
              title="Cài đặt & Quản lý dung lượng Offline"
              aria-label="Quản lý dung lượng Offline"
            >
              <Settings className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              className="flex h-11 w-11 md:h-8 md:w-8 items-center justify-center rounded-xl md:rounded-lg border border-zinc-200 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100 transition"
              title={
                resolvedTheme === 'dark'
                  ? 'Chuyển sang Giao diện Sáng (Light Mode)'
                  : 'Chuyển sang Giao diện Tối (Dark Mode)'
              }
              aria-label="Chuyển chế độ Sáng/Tối"
            >
              {resolvedTheme === 'dark' ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>

            {activePages.length > 0 && activeTab === 'grid' && (
              <button
                type="button"
                onClick={() => setActiveTab('export')}
                className="md:hidden inline-flex h-11 items-center gap-1 rounded-xl bg-emerald-600 px-3 text-xs font-semibold text-white hover:bg-emerald-700 transition"
                title="Hoàn thành & Xuất nhanh PDF"
              >
                <Check className="h-4 w-4" />
                <span>Xuất</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="hidden sm:inline-flex h-11 md:h-8 items-center gap-1.5 rounded-xl md:rounded-lg border border-zinc-200 bg-white px-2.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
            >
              <FileUp className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
              <span>Nhập</span>
            </button>

            <button
              type="button"
              onClick={() => setCameraOpen(true)}
              className="hidden md:inline-flex h-8 items-center gap-1.5 rounded-lg bg-indigo-600 px-3 text-xs font-medium text-white hover:bg-indigo-700 transition"
            >
              <Camera className="h-3.5 w-3.5" />
              Camera
            </button>
          </div>
        </header>

        {/* Active Workspace View */}
        <main className="relative flex flex-1 min-h-0 flex-col overflow-hidden">
          {activeTab === 'grid' && (
            <PageGrid
              pages={activePages}
              selectedPageIds={selectedPageIds}
              primaryPageId={primaryPage?.id ?? null}
              pendingSkeletonCount={pendingSkeletonCount}
              onCardClick={handleCardClick}
              onToggleCheckbox={handleToggleCheckbox}
              onClearSelection={handleClearSelection}
              onSelectAll={handleSelectAll}
              onOpenQuickLook={(id) => setQuickLookPageId(id)}
              onOpenCropEditor={(id) => {
                setPrimaryPageId(id);
                setCropInitialMode('enhance');
                setActiveTab('crop');
              }}
              onOpenAnnotateStudio={(id) => {
                setPrimaryPageId(id);
                setActiveTab('annotate');
              }}
              onOpenOcrSplit={(id) => {
                setPrimaryPageId(id);
                setActiveTab('ocr');
              }}
              onRotatePages={(ids) => void handleRotatePages(ids)}
              onReprocessPages={(ids) => void handleReprocessPages(ids)}
              onBatchFilterPages={(ids, filter) => void handleBatchFilterPages(ids, filter)}
              onExtractSelectedPdf={(ids) => void handleExtractSelectedPdf(ids)}
              onDuplicatePages={(ids) => void handleDuplicatePages(ids)}
              onComposeCccdSelected={(pair) => void handleComposeCccdSelected(pair)}
              onDeletePages={(ids) => void handleDeletePagesWithUndo(ids)}
              onOcrPages={(ids) => void handleRunBatchOcr(ocrLanguage, ids)}
              onReorderPages={(orderedIds) => void handleReorderPagesWithUndo(orderedIds)}
              onUploadClick={() => fileInputRef.current?.click()}
              onOpenCamera={() => setCameraOpen(true)}
              batchOcrRunning={ocrRunning}
            />
          )}

          {activeTab === 'crop' &&
            (primaryPage ? (
              <Suspense fallback={<LazyViewFallback label="Đang mở trình chỉnh sửa..." />}>
                <CropEnhanceEditor
                  page={primaryPage}
                  pageNumber={primaryPageIndex + 1}
                  totalPages={activePages.length}
                  useOnnx={useOnnx}
                  initialMode={cropInitialMode}
                  onSavePage={handleSavePageWithUndo}
                  onApplyToAllPages={handleApplyToneAndFilterToAllPages}
                  onDone={() => {
                    setCropInitialMode('enhance');
                    setActiveTab('grid');
                  }}
                  onCancel={() => {
                    setCropInitialMode('enhance');
                    setActiveTab('grid');
                  }}
                  onNavigatePage={handleNavigatePage}
                />
              </Suspense>
            ) : (
              <EmptyPagePrompt
                title="Chưa có trang để chỉnh sửa"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {activeTab === 'annotate' &&
            (primaryPage ? (
              <Suspense fallback={<LazyViewFallback label="Đang mở công cụ Che mờ & Ký..." />}>
                <PageAnnotateStudio
                  page={primaryPage}
                  pageNumber={primaryPageIndex + 1}
                  totalPages={activePages.length}
                  signatures={signatures}
                  onUpdatePage={handleSavePageWithUndo}
                  onOpenSignatureModal={() => setSignatureModalOpen(true)}
                  onDeleteSignature={async (sigId) => {
                    await deleteSignatureAsset(sigId);
                    toast('Đã xóa chữ ký khỏi kho.');
                  }}
                  onDone={() => {
                    toast.success('Đã làm phẳng vĩnh viễn vùng che mờ & chữ ký vào trang.');
                    setActiveTab('grid');
                  }}
                  onCancel={() => setActiveTab('grid')}
                  onNavigatePage={handleNavigatePage}
                />
              </Suspense>
            ) : (
              <EmptyPagePrompt
                title="Chưa có trang để che mờ hoặc chèn chữ ký"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {activeTab === 'ocr' &&
            (primaryPage ? (
              <Suspense fallback={<LazyViewFallback label="Đang mở giao diện đối chiếu OCR..." />}>
                <OcrSplitView
                  documentTitle={activeDoc?.title ?? ''}
                  page={primaryPage}
                  pageNumber={primaryPageIndex + 1}
                  totalPages={activePages.length}
                  language={ocrLanguage}
                  engineMode={ocrEngineMode}
                  autoOrient={ocrAutoOrient}
                  handwritingVietOcr={handwritingVietOcr}
                  aiVisionConfig={aiVisionConfig}
                  aiVisionSettingsOpen={aiVisionSettingsOpen}
                  aiVisionError={aiVisionError}
                  onChangeLanguage={setOcrLanguage}
                  onChangeEngineMode={handleChangeOcrEngineMode}
                  onChangeAutoOrient={setOcrAutoOrient}
                  onChangeHandwritingVietOcr={handleChangeHandwritingVietOcr}
                  onSaveAiVisionConfig={handleSaveAiVisionConfig}
                  onSetAiVisionSettingsOpen={setAiVisionSettingsOpen}
                  onClearAiVisionError={() => setAiVisionError(null)}
                  onQuickSwitchToGemini={handleQuickSwitchToGemini}
                  onRunPageOcr={handleRunSingleOcr}
                  onRunBatchOcr={(lang, mode) => handleRunBatchOcr(lang, undefined, mode)}
                  onUpdateEditedText={async (pageId, text) => {
                    await updatePage(pageId, { editedText: text });
                  }}
                  onApplyDocumentTitle={async (nextTitle) => {
                    if (!activeDoc) return;
                    await renameDocument(activeDoc.id, nextTitle);
                    toast.success(`Đã đổi tên tài liệu thành "${nextTitle}".`);
                  }}
                  onQuickExportWord={handleQuickExportWordFromOcr}
                  onQuickExportSearchablePdf={handleQuickExportSearchablePdfFromOcr}
                  onNavigatePage={handleNavigatePage}
                  ocrRunning={ocrRunning}
                  ocrJob={ocrJob}
                />
              </Suspense>
            ) : (
              <EmptyPagePrompt
                title="Chưa có trang để nhận diện OCR"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {activeTab === 'export' &&
            (activeDoc ? (
              <Suspense fallback={<LazyViewFallback label="Đang mở Pro PDF Studio..." />}>
                <ExportStudio
                  document={activeDoc}
                  pages={activePages}
                  signatures={signatures}
                  exportHistory={activeExports}
                  onRunBatchOcr={() => handleRunBatchOcr()}
                  onImportMoreFiles={() => fileInputRef.current?.click()}
                  onComposeCccdBlobs={handleComposeCccdBlobs}
                  batchOcrRunning={ocrRunning}
                  onNotify={(msg) => toast.success(msg)}
                />
              </Suspense>
            ) : (
              <EmptyPagePrompt
                title="Hãy tạo hoặc nhập tài liệu trước khi xuất PDF / Word"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {/* Non-Blocking Floating Real Progress Bar */}
          {progressHud && (
            <div className="pointer-events-none fixed top-14 right-4 z-40 w-80 max-w-[calc(100vw-2rem)]">
              <div className="studio-glass p-3.5 shadow-lg space-y-2">
                <div className="flex items-center justify-between gap-2 text-xs tabular-nums">
                  <span className="inline-flex items-center gap-2 font-semibold text-zinc-900 dark:text-zinc-100 truncate">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600 dark:text-indigo-400 shrink-0" />
                    <span className="truncate">{progressHud.title}</span>
                  </span>
                  <span className="font-mono text-[11px] text-zinc-500">
                    {Math.round(progressHud.progress * 100)}%
                  </span>
                </div>
                <div className="truncate text-[11px] text-zinc-500 dark:text-zinc-400">
                  {progressHud.detail}
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                  <div
                    className="h-full rounded-full bg-indigo-600 transition-all duration-150"
                    style={{
                      width: `${Math.max(6, Math.round(progressHud.progress * 100))}%`,
                    }}
                  />
                </div>
              </div>
            </div>
          )}
        </main>

        {/* Mobile Sticky Bottom Navigation (< 768px: 4 clean items — Thư viện, Camera, PDF Studio, OCR) */}
        {activeTab !== 'crop' && (
          <nav className="md:hidden pb-safe border-t border-zinc-200 bg-white/95 backdrop-blur-md px-2 pt-1.5 dark:border-zinc-800 dark:bg-zinc-950/95">
            <div className="grid grid-cols-4 items-end">
              <button
                type="button"
                onClick={() => setActiveTab('grid')}
                className={`flex min-h-[48px] flex-col items-center justify-center gap-0.5 py-1 text-[11px] font-medium tabular-nums ${
                  activeTab === 'grid'
                    ? 'text-indigo-600 dark:text-indigo-400'
                    : 'text-zinc-500 dark:text-zinc-400'
                }`}
              >
                <FolderOpen className="h-5 w-5" />
                <span>Thư viện ({activePages.length})</span>
              </button>

              {/* Prominent Center Camera CTA */}
              <div className="flex flex-col items-center -mt-3">
                <button
                  type="button"
                  onClick={() => setCameraOpen(true)}
                  className="flex h-13 w-13 min-h-[52px] min-w-[52px] items-center justify-center rounded-2xl bg-indigo-600 text-white shadow-md ring-4 ring-white active:scale-95 hover:bg-indigo-700 transition dark:ring-zinc-950"
                  aria-label="Mở Camera AI"
                >
                  <Camera className="h-5 w-5" />
                </button>
                <span className="mt-0.5 text-[10px] font-semibold text-indigo-600 dark:text-indigo-400">
                  Camera
                </span>
              </div>

              <button
                type="button"
                onClick={() => setActiveTab('export')}
                className={`flex min-h-[48px] flex-col items-center justify-center gap-0.5 py-1 text-[11px] font-medium ${
                  activeTab === 'export'
                    ? 'text-indigo-600 dark:text-indigo-400'
                    : 'text-zinc-500 dark:text-zinc-400'
                }`}
              >
                <FileDown className="h-5 w-5" />
                <span>PDF Studio</span>
              </button>

              <button
                type="button"
                onClick={() => setActiveTab('ocr')}
                className={`flex min-h-[48px] flex-col items-center justify-center gap-0.5 py-1 text-[11px] font-medium ${
                  activeTab === 'ocr'
                    ? 'text-indigo-600 dark:text-indigo-400'
                    : 'text-zinc-500 dark:text-zinc-400'
                }`}
              >
                <ScanText className="h-5 w-5" />
                <span>OCR</span>
              </button>
            </div>
          </nav>
        )}
      </div>

      {/* Multi-File Input (Images + PDFs) */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,application/pdf,.pdf"
        multiple
        className="hidden"
        onChange={(e) => {
          const inputEl = e.currentTarget;
          const picked = inputEl.files ? Array.from(inputEl.files) : [];
          if (picked.length > 0) {
            void handleImportFiles(picked).finally(() => {
              inputEl.value = '';
            });
          } else {
            inputEl.value = '';
          }
        }}
      />

      {/* Fullscreen AI Camera */}
      {cameraOpen && (
        <Suspense fallback={<LazyModalFallback />}>
          <CameraScanner
            useOnnx={useOnnx}
            onComplete={(items, opts) => void handleCameraComplete(items, opts)}
            onClose={() => setCameraOpen(false)}
          />
        </Suspense>
      )}

      {/* Signature / Stamp Creator Modal */}
      {signatureModalOpen && (
        <Suspense fallback={<LazyModalFallback />}>
          <SignaturePadModal
            onSave={async (asset) => {
              await saveSignatureAsset(asset);
              toast.success(`Đã lưu "${asset.name}" vào kho chữ ký.`);
            }}
            onClose={() => setSignatureModalOpen(false)}
          />
        </Suspense>
      )}

      {/* Offline Storage & Backup/Restore Center */}
      {storageModalOpen && (
        <Suspense fallback={<LazyModalFallback />}>
          <StorageManagerModal
            offlineReady={offlineReady}
            onClose={() => setStorageModalOpen(false)}
            onNotify={(msg) => toast.success(msg)}
            onError={(msg) => toast.error(msg)}
          />
        </Suspense>
      )}

      {/* Apple Preview Quick Look Fullscreen Modal (Space) */}
      {quickLookPageId && activePages.length > 0 && (
        <Suspense fallback={null}>
          <QuickLookModal
            pages={activePages}
            activePageId={quickLookPageId}
            onChangePage={(id) => {
              setQuickLookPageId(id);
              setPrimaryPageId(id);
            }}
            onClose={() => setQuickLookPageId(null)}
            onRotate={(p) => void handleRotatePages([p.id])}
            onReprocess={(p) => void handleReprocessPages([p.id])}
            onOpenCrop={(id) => {
              setPrimaryPageId(id);
              setActiveTab('crop');
            }}
            onOpenOcr={(id) => {
              setPrimaryPageId(id);
              setActiveTab('ocr');
            }}
          />
        </Suspense>
      )}

      {/* Global Desktop Drag & Drop Overlay */}
      {isDraggingFiles && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/60 backdrop-blur-xs p-6">
          <div className="rounded-2xl border-2 border-dashed border-indigo-500 bg-white px-10 py-8 text-center shadow-xl dark:bg-zinc-900">
            <FileUp className="mx-auto mb-3 h-10 w-10 text-indigo-600 dark:text-indigo-400" />
            <div className="text-base font-semibold text-zinc-900 dark:text-white">
              Thả ảnh hoặc PDF nhiều trang vào đây
            </div>
            <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
              Tự động tách trang PDF · Chuẩn hóa ≤ 2400px · Dò 4 góc ONNX + OpenCV
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

const LazyViewFallback: React.FC<{ label: string }> = ({ label }) => (
  <div className="canvas-dot-grid flex h-full items-center justify-center gap-2 text-xs text-zinc-500">
    <Loader2 className="h-4 w-4 animate-spin text-indigo-600 dark:text-indigo-400" />
    <span>{label}</span>
  </div>
);

const LazyModalFallback: React.FC = () => (
  <div className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/50 backdrop-blur-xs">
    <div className="studio-glass flex items-center gap-2 px-4 py-2.5 text-xs font-medium text-zinc-800 dark:text-zinc-200">
      <Loader2 className="h-4 w-4 animate-spin text-indigo-600 dark:text-indigo-400" />
      <span>Đang tải...</span>
    </div>
  </div>
);

const EmptyPagePrompt: React.FC<{
  title: string;
  onOpenCamera: () => void;
  onUploadClick: () => void;
}> = ({ title, onOpenCamera, onUploadClick }) => (
  <div className="canvas-dot-grid flex h-full flex-col items-center justify-center p-6 text-center space-y-4">
    <p className="text-sm font-medium text-zinc-500 dark:text-zinc-400">{title}</p>
    <div className="flex items-center gap-2.5">
      <button
        type="button"
        onClick={onOpenCamera}
        className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 transition"
      >
        <Camera className="h-4 w-4" />
        Chụp ảnh
      </button>
      <button
        type="button"
        onClick={onUploadClick}
        className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-4 py-2 text-xs font-medium text-zinc-800 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
      >
        <FileUp className="h-4 w-4" />
        Nhập ảnh / PDF
      </button>
    </div>
  </div>
);

export default App;
