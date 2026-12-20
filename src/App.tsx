import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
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
  Plus,
  ScanText,
  Search,
  Sparkles,
  Trash2,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import {
  addPage,
  createDocument,
  createId,
  deleteDocument,
  deletePage,
  getNextPageOrder,
  getStorageStats,
  renameDocument,
  reorderPages,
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

type WorkspaceTab = 'grid' | 'crop' | 'ocr' | 'export';

interface BusyHudState {
  title: string;
  detail: string;
  progress: number;
}

export function App() {
  const [activeDocId, setActiveDocId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('grid');
  const [selectedPageId, setSelectedPageId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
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

  const [busyHud, setBusyHud] = useState<BusyHudState | null>(null);
  const [ocrRunning, setOcrRunning] = useState(false);
  const [ocrStatusText, setOcrStatusText] = useState('');
  const [ocrProgress, setOcrProgress] = useState(0);
  const [toast, setToast] = useState<string | null>(null);
  const [isOnline, setIsOnline] = useState(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );

  const notify = useCallback((message: string) => {
    setToast(message);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 4200);
    return () => window.clearTimeout(id);
  }, [toast]);

  // Monitor network connectivity for Offline-First badge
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

  // Warm up OpenCV.js + DocAligner ONNX inside vision.worker.ts on startup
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

  // Live IndexedDB queries (Dexie)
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
    } else if (activeDocId && documents.length > 0 && !documents.some((d) => d.id === activeDocId)) {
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

  const selectedPageIndex = useMemo(() => {
    if (activePages.length === 0) return -1;
    const idx = activePages.findIndex((p) => p.id === selectedPageId);
    return idx >= 0 ? idx : 0;
  }, [activePages, selectedPageId]);

  const selectedPage =
    selectedPageIndex >= 0 ? activePages[selectedPageIndex] : null;

  useEffect(() => {
    if (activePages.length > 0 && (!selectedPageId || !activePages.some((p) => p.id === selectedPageId))) {
      setSelectedPageId(activePages[0].id);
    }
  }, [activePages, selectedPageId]);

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

      try {
        for (let i = 0; i < items.length; i++) {
          const item = items[i];
          setBusyHud({
            title: `Đang xử lý trang ${i + 1} / ${items.length}`,
            detail: item.isFromPdf
              ? 'Đang tối ưu độ phân giải & bộ lọc trong Vision Worker...'
              : 'Đang dò 4 góc bằng ONNX AI + OpenCV & cắt phối cảnh...',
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
          if (!firstAddedId) firstAddedId = newPage.id;
        }

        if (firstAddedId) {
          setSelectedPageId(firstAddedId);
        }
        const status = await visionClient.getStatus();
        setVisionStatus(status);
        notify(`Đã nhập & xử lý thành công ${items.length} trang vào "${doc.title}".`);
      } catch (err) {
        notify(
          `Lỗi xử lý ảnh: ${err instanceof Error ? err.message : 'Không xác định'}`
        );
      } finally {
        setBusyHud(null);
      }
    },
    [ensureActiveDocument, useOnnx, notify]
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
            setBusyHud({
              title: `Đang tách trang PDF: ${file.name}`,
              detail: 'Đang dựng trang bằng pdfjs-dist worker...',
              progress: 0.1,
            });
            const pdfBlobs = await renderPdfToBlobs(file, ({ currentPage, totalPages }) => {
              setBusyHud({
                title: `Đang đọc PDF (${currentPage}/${totalPages})`,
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
          setBusyHud(null);
          notify('Chỉ hỗ trợ định dạng ảnh (JPG, PNG, WebP) và PDF.');
          return;
        }

        await ingestBlobs(queue, doc);
      } catch (err) {
        setBusyHud(null);
        notify(
          `Không thể đọc tệp: ${err instanceof Error ? err.message : 'Lỗi không xác định'}`
        );
      }
    },
    [ensureActiveDocument, ingestBlobs, notify]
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
        if (firstAddedId) setSelectedPageId(firstAddedId);
        notify(`Đã lưu ${precomposedCount} trang ghép 2 mặt CCCD vào "${doc.title}".`);
      }

      setActiveTab('grid');
    },
    [ensureActiveDocument, ingestBlobs, notify]
  );

  // ==================== GLOBAL DESKTOP DRAG & DROP ====================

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
      if (dragDepthRef.current === 0) {
        setIsDraggingFiles(false);
      }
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

  // ==================== PAGE OPERATIONS & OCR ====================

  const handleRotatePageQuick = async (page: ScannerPage) => {
    const nextRot = ((page.rotation + 90) % 360) as RotationAngle;
    setBusyHud({
      title: 'Đang xoay trang 90°',
      detail: 'Đang xử lý trong OpenCV Worker...',
      progress: 0.5,
    });
    try {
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
    } catch (err) {
      notify(`Lỗi xoay ảnh: ${err instanceof Error ? err.message : ''}`);
    } finally {
      setBusyHud(null);
    }
  };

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
        notify(
          `OCR hoàn tất: ${result.words.length} từ • Tin cậy ${Math.round(result.confidence)}% (${(result.durationMs / 1000).toFixed(1)}s).`
        );
      } catch (err) {
        notify(`Lỗi OCR: ${err instanceof Error ? err.message : 'Không xác định'}`);
      } finally {
        setOcrRunning(false);
        setOcrStatusText('');
        setOcrProgress(0);
      }
    },
    [notify]
  );

  const handleRunBatchOcr = useCallback(
    async (langOverride?: OcrLanguage) => {
      if (activePages.length === 0) return;
      const lang = langOverride ?? ocrLanguage;
      setOcrRunning(true);
      try {
        let recognized = 0;
        for (let i = 0; i < activePages.length; i++) {
          const p = activePages[i];
          setOcrStatusText(`Trang ${i + 1}/${activePages.length}: Đang nhận diện OCR (${lang})...`);
          setOcrProgress(i / activePages.length);
          const result = await ocrClient.recognize(p.processedBlob, lang, (ev) => {
            setOcrStatusText(`Trang ${i + 1}/${activePages.length}: ${ev.status}`);
            setOcrProgress((i + ev.progress) / activePages.length);
          });
          await updatePage(p.id, {
            ocrResult: result,
            editedText: result.fullText,
          });
          recognized++;
        }
        notify(`Đã chạy OCR hoàn tất cho ${recognized} trang.`);
      } catch (err) {
        notify(`Lỗi OCR hàng loạt: ${err instanceof Error ? err.message : ''}`);
      } finally {
        setOcrRunning(false);
        setOcrStatusText('');
        setOcrProgress(0);
      }
    },
    [activePages, ocrLanguage, notify]
  );

  const handleNavigatePage = (delta: number) => {
    if (activePages.length === 0) return;
    const nextIdx = Math.max(
      0,
      Math.min(activePages.length - 1, selectedPageIndex + delta)
    );
    setSelectedPageId(activePages[nextIdx].id);
  };

  const handleCreateNewDoc = async () => {
    const doc = await createDocument();
    setActiveDocId(doc.id);
    setSelectedPageId(null);
    setActiveTab('grid');
    setMobileDrawerOpen(false);
    notify(`Đã tạo tài liệu mới "${doc.title}".`);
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
      setSelectedPageId(null);
    }
    notify(`Đã xóa tài liệu "${doc.title}".`);
  };

  // ==================== SIDEBAR CONTENT (DESKTOP & MOBILE DRAWER) ====================

  const renderSidebarContent = () => (
    <div className="flex h-full flex-col bg-slate-900 text-slate-100">
      {/* Brand Header */}
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3.5">
        <div className="flex items-center gap-2.5">
          <img
            src="/favicon.svg"
            alt="I Love Scan"
            className="h-9 w-9 rounded-xl shadow-md"
          />
          <div>
            <div className="text-sm font-bold tracking-tight text-white">
              I Love Scan
            </div>
            <div className="text-[11px] text-slate-400">Offline-First PWA</div>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setMobileDrawerOpen(false)}
          className="lg:hidden rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          aria-label="Đóng menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* New Document + Search */}
      <div className="p-3 space-y-2.5 border-b border-slate-800/80">
        <button
          type="button"
          onClick={() => void handleCreateNewDoc()}
          className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-3.5 py-2.5 text-xs font-semibold text-white shadow-md shadow-indigo-950/60 hover:bg-indigo-500 transition"
        >
          <Plus className="h-4 w-4" />
          Tạo tài liệu mới
        </button>

        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Tìm tài liệu..."
            className="w-full rounded-xl border border-slate-800 bg-slate-950 pl-8 pr-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Document Library List */}
      <div className="flex-1 overflow-y-auto p-2.5 space-y-1">
        <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
          Thư viện tài liệu ({documents.length})
        </div>

        {filteredDocuments.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
            Chưa có tài liệu nào. Hãy chụp hoặc kéo thả ảnh/PDF!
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
                className={`group flex items-center justify-between gap-2 rounded-xl px-3 py-2.5 cursor-pointer transition ${
                  isActive
                    ? 'bg-indigo-600/20 text-white ring-1 ring-indigo-500/40'
                    : 'text-slate-300 hover:bg-slate-800/70'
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
                        className="w-full rounded bg-slate-950 px-2 py-0.5 text-xs text-white ring-1 ring-indigo-500 focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => void handleCommitRename(doc.id)}
                        className="rounded p-1 text-emerald-400 hover:bg-slate-800"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="flex items-center gap-2">
                        <FileText
                          className={`h-3.5 w-3.5 shrink-0 ${
                            isActive ? 'text-indigo-400' : 'text-slate-500'
                          }`}
                        />
                        <span className="truncate text-xs font-semibold">
                          {doc.title}
                        </span>
                      </div>
                      <div className="mt-0.5 pl-5 text-[10px] text-slate-500">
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
                      className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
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
                      className="rounded p-1 text-slate-400 hover:bg-rose-600/20 hover:text-rose-400"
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

      {/* Engine & Offline Storage Telemetry Footer */}
      <div className="border-t border-slate-800 p-3 space-y-2.5 text-[11px]">
        {/* ONNX AI Toggle */}
        <label className="flex items-center justify-between rounded-xl bg-slate-950/70 px-3 py-2 ring-1 ring-slate-800 cursor-pointer">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            AI ONNX Dò 4 góc
          </span>
          <input
            type="checkbox"
            checked={useOnnx}
            onChange={(e) => setUseOnnx(e.target.checked)}
            className="h-4 w-4 accent-cyan-500"
          />
        </label>

        {/* WASM & Worker Status */}
        <div className="rounded-xl bg-slate-950/70 p-2.5 ring-1 ring-slate-800 space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-slate-400">
              <Cpu className="h-3.5 w-3.5 text-indigo-400" />
              Vision Worker
            </span>
            <span
              className={`font-semibold ${
                visionStatus.opencvReady ? 'text-emerald-400' : 'text-amber-400'
              }`}
            >
              {visionStatus.opencvReady ? 'OpenCV ✓' : 'Đang nạp...'}
              {visionStatus.onnxReady
                ? visionStatus.onnxOutputKind === 'segmentation'
                  ? ' • ONNX Seg ✓'
                  : ' • ONNX AI ✓'
                : visionStatus.opencvReady
                  ? ' • CV Fallback'
                  : ''}
            </span>
          </div>
          <div className="flex items-center justify-between text-[10px] text-slate-500">
            <span>
              WASM Threads: {visionStatus.onnxThreads} (
              {visionStatus.crossOriginIsolated ? 'COOP/COEP ✓' : 'Single'})
            </span>
            <span
              className={`inline-flex items-center gap-1 ${
                isOnline ? 'text-emerald-400' : 'text-amber-400'
              }`}
            >
              {isOnline ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
              {isOnline ? 'Online' : 'Offline'}
            </span>
          </div>
        </div>

        {/* IndexedDB Blob Storage */}
        <div className="flex items-center justify-between px-1 text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <HardDrive className="h-3.5 w-3.5 text-slate-500" />
            IndexedDB (Blob)
          </span>
          <span className="font-mono text-slate-300">
            {storageStats.pageCount} trang • {formatBytes(storageStats.totalBytes)}
          </span>
        </div>
      </div>
    </div>
  );

  // ==================== MAIN LAYOUT ====================

  return (
    <div className="flex h-full w-full overflow-hidden bg-slate-950 text-slate-100">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:flex w-72 shrink-0 border-r border-slate-800">
        {renderSidebarContent()}
      </aside>

      {/* Mobile Slide-Over Document Drawer */}
      {mobileDrawerOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/65 backdrop-blur-xs"
            onClick={() => setMobileDrawerOpen(false)}
          />
          <div className="relative z-10 w-80 max-w-[85vw] shadow-2xl">
            {renderSidebarContent()}
          </div>
        </div>
      )}

      {/* Main Content Workspace */}
      <div className="flex flex-1 flex-col min-w-0 overflow-hidden">
        {/* Top Bar */}
        <header className="pt-safe flex items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/80 px-3 lg:px-5 py-2.5 backdrop-blur-md">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileDrawerOpen(true)}
              className="lg:hidden flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-slate-800 text-slate-200 hover:bg-slate-700"
              aria-label="Mở thư viện tài liệu"
            >
              <Menu className="h-5 w-5" />
            </button>

            <div className="min-w-0">
              <h1 className="truncate text-sm lg:text-base font-bold text-white">
                {activeDoc ? activeDoc.title : 'I Love Scan'}
              </h1>
              <div className="flex items-center gap-2 text-[11px] text-slate-400">
                <span>{activePages.length} trang</span>
                <span className="hidden sm:inline">•</span>
                <span className="hidden sm:inline">
                  100% Client-Side • Zero Backend
                </span>
              </div>
            </div>
          </div>

          {/* Desktop Center Navigation Tabs */}
          <nav className="hidden lg:flex items-center gap-1 rounded-xl bg-slate-950 p-1 ring-1 ring-slate-800">
            {[
              { id: 'grid' as const, label: 'Lưới trang', icon: LayoutGrid },
              { id: 'crop' as const, label: 'Cắt & Lọc', icon: Crop },
              { id: 'ocr' as const, label: 'OCR Chia đôi', icon: ScanText },
              { id: 'export' as const, label: 'Xuất PDF / Word', icon: FileDown },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    isActive
                      ? 'bg-indigo-600 text-white shadow'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Top Right Quick Actions */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-100 ring-1 ring-slate-700 hover:bg-slate-700 transition"
            >
              <FileUp className="h-4 w-4 text-cyan-400" />
              <span className="hidden sm:inline">Nhập ảnh / PDF</span>
            </button>

            <button
              type="button"
              onClick={() => setCameraOpen(true)}
              className="hidden lg:inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-md shadow-indigo-950/50 hover:bg-indigo-500 transition"
            >
              <Camera className="h-4 w-4" />
              Camera
            </button>
          </div>
        </header>

        {/* Active View Body */}
        <main className="relative flex-1 overflow-hidden">
          {activeTab === 'grid' && (
            <PageGrid
              pages={activePages}
              selectedPageId={selectedPage?.id ?? null}
              onSelectPage={(id) => setSelectedPageId(id)}
              onOpenCropEditor={(id) => {
                setSelectedPageId(id);
                setActiveTab('crop');
              }}
              onOpenOcrSplit={(id) => {
                setSelectedPageId(id);
                setActiveTab('ocr');
              }}
              onRotatePage={(p) => void handleRotatePageQuick(p)}
              onDeletePage={(id) => void deletePage(id)}
              onReorderPages={(orderedIds) => {
                if (activeDoc) void reorderPages(activeDoc.id, orderedIds);
              }}
              onUploadClick={() => fileInputRef.current?.click()}
              onOpenCamera={() => setCameraOpen(true)}
              onBatchOcr={() => void handleRunBatchOcr()}
              batchOcrRunning={ocrRunning}
            />
          )}

          {activeTab === 'crop' &&
            (selectedPage ? (
              <CropEnhanceEditor
                page={selectedPage}
                pageNumber={selectedPageIndex + 1}
                totalPages={activePages.length}
                useOnnx={useOnnx}
                onSavePage={updatePage}
                onNavigatePage={handleNavigatePage}
              />
            ) : (
              <EmptyPagePrompt
                title="Chưa có trang để cắt phối cảnh"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}

          {activeTab === 'ocr' &&
            (selectedPage ? (
              <OcrSplitView
                page={selectedPage}
                pageNumber={selectedPageIndex + 1}
                totalPages={activePages.length}
                language={ocrLanguage}
                onChangeLanguage={setOcrLanguage}
                onRunPageOcr={handleRunSingleOcr}
                onRunBatchOcr={handleRunBatchOcr}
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
                onNotify={notify}
              />
            ) : (
              <EmptyPagePrompt
                title="Hãy tạo hoặc nhập tài liệu trước khi xuất PDF / Word"
                onOpenCamera={() => setCameraOpen(true)}
                onUploadClick={() => fileInputRef.current?.click()}
              />
            ))}
        </main>

        {/* Mobile Sticky Bottom Navigation (Prioritizes Batch Camera FAB & Web Share Export) */}
        <nav className="lg:hidden border-t border-slate-800 bg-slate-900/95 backdrop-blur-md px-2 pt-1.5 pb-2">
          <div className="grid grid-cols-5 items-end">
            <button
              type="button"
              onClick={() => setActiveTab('grid')}
              className={`flex flex-col items-center gap-0.5 py-1.5 text-[10px] font-medium ${
                activeTab === 'grid' ? 'text-indigo-400' : 'text-slate-400'
              }`}
            >
              <FolderOpen className="h-5 w-5" />
              <span>Trang ({activePages.length})</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('crop')}
              className={`flex flex-col items-center gap-0.5 py-1.5 text-[10px] font-medium ${
                activeTab === 'crop' ? 'text-indigo-400' : 'text-slate-400'
              }`}
            >
              <Crop className="h-5 w-5" />
              <span>Cắt & Lọc</span>
            </button>

            {/* Center Elevated Batch Camera FAB */}
            <div className="flex flex-col items-center -mt-5">
              <button
                type="button"
                onClick={() => setCameraOpen(true)}
                className="flex h-14 w-14 items-center justify-center rounded-full bg-gradient-to-tr from-indigo-600 to-cyan-500 text-white shadow-xl shadow-indigo-950/80 ring-4 ring-slate-900 active:scale-95 transition"
                aria-label="Mở Camera chụp hàng loạt"
              >
                <Camera className="h-6 w-6" />
              </button>
              <span className="mt-0.5 text-[10px] font-semibold text-cyan-300">
                Chụp
              </span>
            </div>

            <button
              type="button"
              onClick={() => setActiveTab('ocr')}
              className={`flex flex-col items-center gap-0.5 py-1.5 text-[10px] font-medium ${
                activeTab === 'ocr' ? 'text-indigo-400' : 'text-slate-400'
              }`}
            >
              <ScanText className="h-5 w-5" />
              <span>OCR</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('export')}
              className={`flex flex-col items-center gap-0.5 py-1.5 text-[10px] font-medium ${
                activeTab === 'export' ? 'text-indigo-400' : 'text-slate-400'
              }`}
            >
              <FileDown className="h-5 w-5" />
              <span>Xuất & Share</span>
            </button>
          </div>
        </nav>

        <footer className="pb-safe shrink-0 border-t border-slate-800 bg-slate-900 px-3 pt-2 text-center text-xs text-slate-400">
          Được thiết kế và thực hiện bởi{' '}
          <a
            href="https://www.nguyentrithuong.cv"
            target="_blank"
            rel="noopener noreferrer"
            className="font-medium text-slate-200 hover:underline focus-visible:underline"
          >
            Cheese Thuong
          </a>
        </footer>
      </div>

      {/* Hidden Multi-File Input (Images + PDFs) */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,application/pdf,.pdf"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files) {
            void handleImportFiles(e.target.files);
          }
          e.target.value = '';
        }}
      />

      {/* Fullscreen Batch Camera Scanner Modal */}
      {cameraOpen && (
        <CameraScanner
          useOnnx={useOnnx}
          onComplete={(items) => void handleCameraComplete(items)}
          onClose={() => setCameraOpen(false)}
        />
      )}

      {/* Global Desktop Drag & Drop Overlay */}
      {isDraggingFiles && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-indigo-950/75 backdrop-blur-sm p-6">
          <div className="rounded-3xl border-2 border-dashed border-cyan-400 bg-slate-900/90 px-10 py-8 text-center shadow-2xl">
            <FileUp className="mx-auto mb-3 h-12 w-12 text-cyan-400" />
            <div className="text-lg font-bold text-white">
              Thả ảnh hoặc PDF nhiều trang vào đây
            </div>
            <p className="mt-1 text-sm text-slate-300">
              Tự động tách trang PDF, chuẩn hóa ≤ 2400px, dò 4 góc AI ONNX + OpenCV
            </p>
          </div>
        </div>
      )}

      {/* Non-blocking Worker Progress HUD */}
      {busyHud && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 backdrop-blur-xs p-4">
          <div className="w-full max-w-sm rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-2xl space-y-3">
            <div className="flex items-center gap-3">
              <Loader2 className="h-5 w-5 animate-spin text-cyan-400 shrink-0" />
              <div className="min-w-0">
                <div className="truncate text-sm font-bold text-white">
                  {busyHud.title}
                </div>
                <div className="truncate text-xs text-slate-400">{busyHud.detail}</div>
              </div>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-200"
                style={{ width: `${Math.max(8, Math.round(busyHud.progress * 100))}%` }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Toast Notification */}
      {toast && (
        <div className="fixed bottom-20 lg:bottom-5 right-4 z-40 max-w-md rounded-2xl border border-slate-700 bg-slate-900/95 px-4 py-3 text-xs font-medium text-slate-100 shadow-2xl backdrop-blur-md">
          {toast}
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
  <div className="flex h-full flex-col items-center justify-center p-6 text-center space-y-4">
    <p className="text-sm font-medium text-slate-400">{title}</p>
    <div className="flex items-center gap-3">
      <button
        type="button"
        onClick={onOpenCamera}
        className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-indigo-500"
      >
        <Camera className="h-4 w-4" />
        Chụp ảnh
      </button>
      <button
        type="button"
        onClick={onUploadClick}
        className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-4 py-2.5 text-xs font-semibold text-slate-200 ring-1 ring-slate-700 hover:bg-slate-700"
      >
        <FileUp className="h-4 w-4" />
        Nhập ảnh / PDF
      </button>
    </div>
  </div>
);

export default App;

