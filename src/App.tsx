import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { Toaster, toast } from 'sonner';
import {
  Camera,
  Check,
  Cpu,
  Crop,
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
  Plus,
  ScanText,
  Search,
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
  getNextPageOrder,
  getStorageStats,
  renameDocument,
  reorderPages,
  restorePages,
  scannerDb,
  updatePage,
} from './db/scannerDb';
import type {
  OcrLanguage,
  RotationAngle,
  ScannerDocument,
  ScannerPage,
  VisionEngineStatus,
} from './types/scanner';
import { useTheme } from './hooks/useTheme';
import { visionClient } from './services/workers/visionClient';
import { ocrClient } from './services/workers/ocrClient';
import { renderPdfToBlobs } from './services/pdfImport';
import { formatBytes, formatDateTime } from './utils/format';
import { FULL_IMAGE_QUAD, cloneQuad } from './utils/geometry';
import { CameraScanner, type CapturedCameraItem } from './components/CameraScanner';
import { PageGrid } from './components/PageGrid';
import { CropEnhanceEditor } from './components/CropEnhanceEditor';
import { OcrSplitView } from './components/OcrSplitView';
import { ExportStudio } from './components/ExportStudio';
import { QuickLookModal } from './components/QuickLookModal';

type WorkspaceTab = 'grid' | 'crop' | 'ocr' | 'export';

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

  const [activeDocId, setActiveDocId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('grid');
  const [primaryPageId, setPrimaryPageId] = useState<string | null>(null);
  const [selectedPageIds, setSelectedPageIds] = useState<Set<string>>(() => new Set());
  const [selectionAnchorIndex, setSelectionAnchorIndex] = useState<number | null>(null);
  const [quickLookPageId, setQuickLookPageId] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);

  const [useOnnx, setUseOnnx] = useState(true);
  const [ocrLanguage, setOcrLanguage] = useState<OcrLanguage>('vie+eng');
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
  const [ocrStatusText, setOcrStatusText] = useState('');
  const [ocrProgress, setOcrProgress] = useState(0);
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

  // Warm up OpenCV.js + ONNX inside vision.worker.ts
  useEffect(() => {
    let cancelled = false;
    visionClient
      .init()
      .then((status) => {
        if (!cancelled) setVisionStatus(status);
      })
      .catch((err) => {
        console.error('[App] Vision worker init failed:', err);
      });
    return () => {
      cancelled = true;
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
      return scannerDb.pages.where('documentId').equals(activeDoc.id).sortBy('order');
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

  const storageStats = useLiveQuery(
    () => getStorageStats(),
    [documents.length, activePages.length, activeExports.length],
    { documentCount: 0, pageCount: 0, exportCount: 0, totalBytes: 0 }
  );

  // Reset multi-select when switching active document
  useEffect(() => {
    setSelectedPageIds(new Set());
    setSelectionAnchorIndex(null);
    setQuickLookPageId(null);
  }, [activeDoc?.id]);

  // Keep primaryPageId & selectedPageIds pruned against live pages
  useEffect(() => {
    const validIds = new Set(activePages.map((p) => p.id));
    if (activePages.length > 0 && (!primaryPageId || !validIds.has(primaryPageId))) {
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
  }, [activePages, primaryPageId]);

  const primaryPageIndex = useMemo(() => {
    if (activePages.length === 0) return -1;
    const idx = activePages.findIndex((p) => p.id === primaryPageId);
    return idx >= 0 ? idx : 0;
  }, [activePages, primaryPageId]);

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
      items: Array<{ blob: Blob; isFromPdf?: boolean }>,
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
              : 'Đang dò 4 góc ONNX + OpenCV & cắt phối cảnh...',
            progress: (i + 0.35) / items.length,
          });

          const processed = await visionClient.ingestAndDetect({
            blob: item.blob,
            useOnnx: item.isFromPdf ? false : useOnnx,
            autoWarp: !item.isFromPdf,
            filter: item.isFromPdf ? 'original' : 'magic-color',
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
            filter: item.isFromPdf ? 'original' : 'magic-color',
            brightness: 0,
            contrast: 0,
            rotation: 0,
            createdAt: now,
            updatedAt: now,
          };

          await addPage(newPage);
          setPendingSkeletonCount((c) => Math.max(0, c - 1));
          if (!firstAddedId) firstAddedId = newPage.id;
        }

        if (firstAddedId) setPrimaryPageId(firstAddedId);
        const status = await visionClient.getStatus();
        setVisionStatus(status);
        toast.success(`Đã nhập ${items.length} trang vào "${doc.title}".`);
      } catch (err) {
        toast.error(
          `Lỗi xử lý ảnh: ${err instanceof Error ? err.message : 'Không xác định'}`
        );
      } finally {
        setPendingSkeletonCount(0);
        setProgressHud(null);
      }
    },
    [ensureActiveDocument, useOnnx]
  );

  const handleImportFiles = useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;

      const doc = await ensureActiveDocument();
      const queue: Array<{ blob: Blob; isFromPdf?: boolean }> = [];

      try {
        for (const file of files) {
          const isPdf =
            file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
          const isImage =
            file.type.startsWith('image/') ||
            /\.(jpe?g|png|webp|bmp|gif)$/i.test(file.name);

          if (isPdf) {
            setPendingSkeletonCount((c) => Math.max(c, 3));
            setProgressHud({
              title: `Đang tách trang PDF: ${file.name}`,
              detail: 'Đang dựng trang bằng pdfjs-dist worker...',
              progress: 0.08,
            });
            const pdfBlobs = await renderPdfToBlobs(file, ({ currentPage, totalPages }) => {
              setPendingSkeletonCount(totalPages);
              setProgressHud({
                title: `Đang dựng PDF (${currentPage} / ${totalPages})`,
                detail: file.name,
                progress: currentPage / Math.max(1, totalPages),
              });
            });
            for (const b of pdfBlobs) {
              queue.push({ blob: b, isFromPdf: true });
            }
          } else if (isImage) {
            queue.push({ blob: file, isFromPdf: false });
          }
        }

        if (queue.length === 0) {
          setPendingSkeletonCount(0);
          setProgressHud(null);
          toast.error('Chỉ hỗ trợ định dạng ảnh (JPG, PNG, WebP) và PDF.');
          return;
        }

        await ingestBlobs(queue, doc);
      } catch (err) {
        setPendingSkeletonCount(0);
        setProgressHud(null);
        toast.error(
          `Không thể đọc tệp: ${err instanceof Error ? err.message : 'Lỗi không xác định'}`
        );
      }
    },
    [ensureActiveDocument, ingestBlobs]
  );

  const handleCameraComplete = useCallback(
    async (capturedItems: CapturedCameraItem[]) => {
      setCameraOpen(false);
      if (capturedItems.length === 0) return;

      const doc = await ensureActiveDocument();
      const rawItems: Array<{ blob: Blob; isFromPdf?: boolean }> = [];
      let nextOrder = await getNextPageOrder(doc.id);
      let firstAddedId: string | null = null;
      let precomposedCount = 0;

      for (const item of capturedItems) {
        if (item.precomposed) {
          const now = Date.now();
          const cccdPage: ScannerPage = {
            id: createId('pg'),
            documentId: doc.id,
            order: nextOrder++,
            originalBlob: item.precomposed.originalBlob,
            processedBlob: item.precomposed.processedBlob,
            thumbnailBlob: item.precomposed.thumbnailBlob,
            originalWidth: item.precomposed.width,
            originalHeight: item.precomposed.height,
            width: item.precomposed.width,
            height: item.precomposed.height,
            corners: cloneQuad(FULL_IMAGE_QUAD),
            detectionMethod: 'full-frame',
            detectionConfidence: 1,
            filter: 'magic-color',
            brightness: 0,
            contrast: 0,
            rotation: 0,
            createdAt: now,
            updatedAt: now,
          };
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
        if (firstAddedId) setPrimaryPageId(firstAddedId);
        toast.success(`Đã lưu ${precomposedCount} trang ghép 2 mặt CCCD.`);
      }

      setActiveTab('grid');
    },
    [ensureActiveDocument, ingestBlobs]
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
          const result = await visionClient.warpAndEnhance({
            originalBlob: page.originalBlob,
            corners: page.corners,
            filter: page.filter,
            brightness: page.brightness,
            contrast: page.contrast,
            rotation: nextRot,
          });
          await updatePage(page.id, {
            rotation: nextRot,
            processedBlob: result.processedBlob,
            thumbnailBlob: result.thumbnailBlob,
            width: result.width,
            height: result.height,
          });
        }
      } catch (err) {
        toast.error(`Lỗi xoay ảnh: ${err instanceof Error ? err.message : ''}`);
      } finally {
        setProgressHud(null);
      }
    },
    [activePages, pushUndo]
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

  const handleRunSingleOcr = useCallback(
    async (page: ScannerPage, lang: OcrLanguage) => {
      setOcrRunning(true);
      setOcrStatusText('Đang khởi chạy Tesseract.js trong ocr.worker.ts...');
      setOcrProgress(0.05);
      try {
        const result = await ocrClient.recognize(page.processedBlob, lang, (ev) => {
          setOcrStatusText(ev.status);
          setOcrProgress(ev.progress);
        });
        await updatePage(page.id, {
          ocrResult: result,
          editedText: result.fullText,
        });
        toast.success(
          `OCR xong: ${result.words.length} từ · Tin cậy ${Math.round(result.confidence)}%`
        );
      } catch (err) {
        toast.error(`Lỗi OCR: ${err instanceof Error ? err.message : 'Không xác định'}`);
      } finally {
        setOcrRunning(false);
        setOcrStatusText('');
        setOcrProgress(0);
      }
    },
    []
  );

  const handleRunBatchOcr = useCallback(
    async (langOverride?: OcrLanguage, targetPageIds?: string[]) => {
      const targets =
        targetPageIds && targetPageIds.length > 0
          ? activePages.filter((p) => targetPageIds.includes(p.id))
          : activePages;
      if (targets.length === 0) return;

      const lang = langOverride ?? ocrLanguage;
      setOcrRunning(true);
      try {
        for (let i = 0; i < targets.length; i++) {
          const p = targets[i];
          setOcrStatusText(`Trang ${i + 1}/${targets.length}: Đang nhận diện OCR (${lang})...`);
          setOcrProgress(i / targets.length);
          setProgressHud({
            title: `Đang OCR trang ${i + 1} / ${targets.length}`,
            detail: `Ngôn ngữ ${lang} · ocr.worker.ts`,
            progress: i / targets.length,
          });
          const result = await ocrClient.recognize(p.processedBlob, lang, (ev) => {
            setOcrStatusText(`Trang ${i + 1}/${targets.length}: ${ev.status}`);
            const totalProg = (i + ev.progress) / targets.length;
            setOcrProgress(totalProg);
            setProgressHud({
              title: `Đang OCR trang ${i + 1} / ${targets.length}`,
              detail: ev.status,
              progress: totalProg,
            });
          });
          await updatePage(p.id, {
            ocrResult: result,
            editedText: result.fullText,
          });
        }
        toast.success(`Đã nhận diện OCR cho ${targets.length} trang.`);
      } catch (err) {
        toast.error(`Lỗi OCR hàng loạt: ${err instanceof Error ? err.message : ''}`);
      } finally {
        setOcrRunning(false);
        setOcrStatusText('');
        setOcrProgress(0);
        setProgressHud(null);
      }
    },
    [activePages, ocrLanguage]
  );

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

        <div className="flex items-center justify-between px-1 text-zinc-500 tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <HardDrive className="h-3.5 w-3.5" />
            IndexedDB Blob
          </span>
          <span className="font-medium text-zinc-700 dark:text-zinc-300">
            {storageStats.pageCount} trang · {formatBytes(storageStats.totalBytes)}
          </span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-full w-full overflow-hidden bg-white text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* Sonner Toast Container (Theme-Aware Light/Dark + Undo Action) */}
      <Toaster
        position="bottom-right"
        theme={resolvedTheme}
        toastOptions={{
          className: 'font-sans text-xs',
        }}
      />

      {/* Collapsible Desktop Left Sidebar */}
      {!sidebarCollapsed && (
        <aside className="hidden lg:flex w-64 shrink-0 border-r border-zinc-200 dark:border-zinc-800">
          {renderSidebarContent()}
        </aside>
      )}

      {/* Mobile Slide-Over Drawer */}
      {mobileDrawerOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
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
              className="lg:hidden flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-200 text-zinc-700 hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-900"
              aria-label="Mở thư viện tài liệu"
            >
              <Menu className="h-4 w-4" />
            </button>

            {sidebarCollapsed && (
              <button
                type="button"
                onClick={() => setSidebarCollapsed(false)}
                className="hidden lg:flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-200 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100 transition"
                title="Mở thanh bên"
                aria-label="Mở thanh bên"
              >
                <PanelLeftOpen className="h-4 w-4" />
              </button>
            )}

            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                {activeDoc ? activeDoc.title : 'I Love Scan'}
              </h1>
              <div className="flex items-center gap-1.5 text-[11px] text-zinc-500 tabular-nums">
                <span>{activePages.length} trang</span>
                <span className="hidden sm:inline">·</span>
                <span className="hidden sm:inline">Offline Studio</span>
              </div>
            </div>
          </div>

          {/* Desktop Center Segmented Navigation */}
          <nav className="hidden lg:flex items-center gap-0.5 rounded-xl border border-zinc-200 bg-zinc-100/80 p-0.5 dark:border-zinc-800 dark:bg-zinc-900">
            {[
              { id: 'grid' as const, label: 'Lưới trang', icon: LayoutGrid },
              { id: 'crop' as const, label: 'Chỉnh sửa', icon: Crop },
              { id: 'ocr' as const, label: 'OCR Chia đôi', icon: ScanText },
              { id: 'export' as const, label: 'Xuất tệp', icon: FileDown },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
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
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Right Quick Actions: Undo, Light/Dark Toggle, Import, Camera */}
          <div className="flex items-center gap-1.5 shrink-0">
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
              onClick={toggleTheme}
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-200 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100 transition"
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

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
            >
              <FileUp className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
              <span className="hidden sm:inline">Nhập</span>
            </button>

            <button
              type="button"
              onClick={() => setCameraOpen(true)}
              className="hidden lg:inline-flex h-8 items-center gap-1.5 rounded-lg bg-indigo-600 px-3 text-xs font-medium text-white hover:bg-indigo-700 transition"
            >
              <Camera className="h-3.5 w-3.5" />
              Camera
            </button>
          </div>
        </header>

        {/* Active Workspace View */}
        <main className="relative flex-1 overflow-hidden">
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
                setActiveTab('crop');
              }}
              onOpenOcrSplit={(id) => {
                setPrimaryPageId(id);
                setActiveTab('ocr');
              }}
              onRotatePages={(ids) => void handleRotatePages(ids)}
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
              <CropEnhanceEditor
                page={primaryPage}
                pageNumber={primaryPageIndex + 1}
                totalPages={activePages.length}
                useOnnx={useOnnx}
                onSavePage={handleSavePageWithUndo}
                onNavigatePage={handleNavigatePage}
              />
            ) : (
              <EmptyPagePrompt
                title="Chưa có trang để chỉnh sửa"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {activeTab === 'ocr' &&
            (primaryPage ? (
              <OcrSplitView
                page={primaryPage}
                pageNumber={primaryPageIndex + 1}
                totalPages={activePages.length}
                language={ocrLanguage}
                onChangeLanguage={setOcrLanguage}
                onRunPageOcr={handleRunSingleOcr}
                onRunBatchOcr={(lang) => handleRunBatchOcr(lang)}
                onUpdateEditedText={async (pageId, text) => {
                  await updatePage(pageId, { editedText: text });
                }}
                onNavigatePage={handleNavigatePage}
                ocrRunning={ocrRunning}
                ocrStatusText={ocrStatusText}
                ocrProgress={ocrProgress}
              />
            ) : (
              <EmptyPagePrompt
                title="Chưa có trang để nhận diện OCR"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {activeTab === 'export' &&
            (activeDoc ? (
              <ExportStudio
                document={activeDoc}
                pages={activePages}
                exportHistory={activeExports}
                onRunBatchOcr={() => handleRunBatchOcr()}
                batchOcrRunning={ocrRunning}
                onNotify={(msg) => toast.success(msg)}
              />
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

        {/* Mobile Sticky Bottom Navigation (Minimalist Studio, Solid Indigo Primary CTA) */}
        <nav className="lg:hidden pb-safe border-t border-zinc-200 bg-white/95 backdrop-blur-md px-2 pt-1.5 dark:border-zinc-800 dark:bg-zinc-950/95">
          <div className="grid grid-cols-5 items-end">
            <button
              type="button"
              onClick={() => setActiveTab('grid')}
              className={`flex flex-col items-center gap-0.5 py-1 text-[10px] font-medium tabular-nums ${
                activeTab === 'grid'
                  ? 'text-indigo-600 dark:text-indigo-400'
                  : 'text-zinc-500 dark:text-zinc-400'
              }`}
            >
              <FolderOpen className="h-5 w-5" />
              <span>Trang ({activePages.length})</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('crop')}
              className={`flex flex-col items-center gap-0.5 py-1 text-[10px] font-medium ${
                activeTab === 'crop'
                  ? 'text-indigo-600 dark:text-indigo-400'
                  : 'text-zinc-500 dark:text-zinc-400'
              }`}
            >
              <Crop className="h-5 w-5" />
              <span>Chỉnh sửa</span>
            </button>

            {/* Primary Camera FAB (Solid Indigo-600, Zero Gaudy Gradients) */}
            <div className="flex flex-col items-center -mt-4">
              <button
                type="button"
                onClick={() => setCameraOpen(true)}
                className="flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-600 text-white shadow-md ring-4 ring-white active:scale-95 hover:bg-indigo-700 transition dark:ring-zinc-950"
                aria-label="Mở Camera AI"
              >
                <Camera className="h-5 w-5" />
              </button>
              <span className="mt-0.5 text-[10px] font-semibold text-indigo-600 dark:text-indigo-400">
                Chụp
              </span>
            </div>

            <button
              type="button"
              onClick={() => setActiveTab('ocr')}
              className={`flex flex-col items-center gap-0.5 py-1 text-[10px] font-medium ${
                activeTab === 'ocr'
                  ? 'text-indigo-600 dark:text-indigo-400'
                  : 'text-zinc-500 dark:text-zinc-400'
              }`}
            >
              <ScanText className="h-5 w-5" />
              <span>OCR</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('export')}
              className={`flex flex-col items-center gap-0.5 py-1 text-[10px] font-medium ${
                activeTab === 'export'
                  ? 'text-indigo-600 dark:text-indigo-400'
                  : 'text-zinc-500 dark:text-zinc-400'
              }`}
            >
              <FileDown className="h-5 w-5" />
              <span>Xuất tệp</span>
            </button>
          </div>
        </nav>
      </div>

      {/* Multi-File Input (Images + PDFs) */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,application/pdf,.pdf"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files) void handleImportFiles(e.target.files);
          e.target.value = '';
        }}
      />

      {/* Fullscreen AI Camera */}
      {cameraOpen && (
        <CameraScanner
          useOnnx={useOnnx}
          onComplete={(items) => void handleCameraComplete(items)}
          onClose={() => setCameraOpen(false)}
        />
      )}

      {/* Apple Preview Quick Look Fullscreen Modal (Space) */}
      {quickLookPageId && activePages.length > 0 && (
        <QuickLookModal
          pages={activePages}
          activePageId={quickLookPageId}
          onChangePage={(id) => {
            setQuickLookPageId(id);
            setPrimaryPageId(id);
          }}
          onClose={() => setQuickLookPageId(null)}
          onRotate={(p) => void handleRotatePages([p.id])}
          onOpenCrop={(id) => {
            setPrimaryPageId(id);
            setActiveTab('crop');
          }}
          onOpenOcr={(id) => {
            setPrimaryPageId(id);
            setActiveTab('ocr');
          }}
        />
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
