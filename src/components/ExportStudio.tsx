import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CreditCard,
  Download,
  FileCheck2,
  FileImage,
  FileLock2,
  FilePlus2,
  FileSpreadsheet,
  FileText,
  Gauge,
  Grid,
  Loader2,
  ScanText,
  Scissors,
  Share2,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react';
import type {
  DocxContentMode,
  ExportFormat,
  ExportRecord,
  PageNumberFormat,
  PageNumberPosition,
  PdfCompressionPreset,
  PdfExportOptions,
  PdfMarginPreset,
  PdfOrientationMode,
  PdfPageSize,
  PdfSplitMode,
  ScannerDocument,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';
import { useDebouncedRafCallback } from '../hooks/useDebouncedCallback';
import { useVisualViewportOffset } from '../hooks/useVisualViewportOffset';
import { exportClient } from '../services/workers/exportClient';
import {
  createId,
  deleteExportRecord,
  resolvePageSourceBlob,
  saveExportRecord,
} from '../db/scannerDb';
import { formatVietnameseError } from '../utils/errorMessages';
import { cloneToDetachedBlob } from '../utils/imageDecode';
import { buildSplitPlan } from '../utils/pageRanges';
import {
  canUseWebShareFiles,
  downloadBlob,
  formatBytes,
  formatDateTime,
  shareOrDownloadBlob,
} from '../utils/format';
import { BlobImage } from './BlobImage';
import { MobileBottomSheet } from './MobileBottomSheet';

type StudioSection = 'pdf' | 'split' | 'convert' | 'cccd';

const PAGE_NUM_POSITIONS: Array<{ id: PageNumberPosition; label: string }> = [
  { id: 'top-left', label: 'Trên trái' },
  { id: 'top-center', label: 'Trên giữa' },
  { id: 'top-right', label: 'Trên phải' },
  { id: 'bottom-left', label: 'Dưới trái' },
  { id: 'bottom-center', label: 'Dưới giữa' },
  { id: 'bottom-right', label: 'Dưới phải' },
];

const TEXT_SWATCHES = ['#334155', '#09090b', '#4f46e5', '#dc2626', '#71717a'];

interface ExportStudioProps {
  document: ScannerDocument;
  pages: ScannerPage[];
  signatures: SignatureAsset[];
  exportHistory: ExportRecord[];
  onRunBatchOcr: () => Promise<void>;
  onImportMoreFiles: () => void;
  onComposeCccdBlobs: (front: Blob, back: Blob) => Promise<void>;
  batchOcrRunning: boolean;
  onNotify: (message: string) => void;
}

export const ExportStudio: React.FC<ExportStudioProps> = ({
  document: activeDoc,
  pages,
  signatures,
  exportHistory,
  onRunBatchOcr,
  onImportMoreFiles,
  onComposeCccdBlobs,
  batchOcrRunning,
  onNotify,
}) => {
  const [section, setSection] = useState<StudioSection>('pdf');

  // Pro PDF Options
  const [searchable, setSearchable] = useState(true);
  const [title, setTitle] = useState(activeDoc.title);
  const [pageSize, setPageSize] = useState<PdfPageSize>('a4');
  const [margin, setMargin] = useState<PdfMarginPreset>('small');
  const [orientation, setOrientation] = useState<PdfOrientationMode>('auto');
  const [compression, setCompression] = useState<PdfCompressionPreset>('balanced');
  const [targetMaxMb, setTargetMaxMb] = useState<number>(2);

  // Watermark
  const [watermarkText, setWatermarkText] = useState('');
  const [watermarkOpacityDraft, setWatermarkOpacityDraft] = useState(0.18);
  const [watermarkOpacity, setWatermarkOpacity] = useState(0.18);
  const [watermarkTiled, setWatermarkTiled] = useState(false);
  const [watermarkColor, setWatermarkColor] = useState('#4f46e5');

  // Vietnamese Page Numbers & Header/Footer
  const [showPageNumbers, setShowPageNumbers] = useState(true);
  const [pageNumberPosition, setPageNumberPosition] =
    useState<PageNumberPosition>('bottom-center');
  const [pageNumberFormat, setPageNumberFormat] =
    useState<PageNumberFormat>('trang-slash');
  const [pageNumberPrefix, setPageNumberPrefix] = useState('Trang');
  const [pageNumberFontSize, setPageNumberFontSize] = useState(10);
  const [pageNumberColor, setPageNumberColor] = useState('#334155');
  const [skipCoverPage, setSkipCoverPage] = useState(false);
  const [headerText, setHeaderText] = useState('');
  const [footerText, setFooterText] = useState('');

  // Privacy & Security (@cantoo/pdf-lib AES-256)
  const [stripMetadata, setStripMetadata] = useState(true);
  const [userPassword, setUserPassword] = useState('');
  const [ownerPassword, setOwnerPassword] = useState('');
  const [blockPrinting, setBlockPrinting] = useState(false);
  const [blockCopying, setBlockCopying] = useState(false);
  const [blockModifying, setBlockModifying] = useState(false);

  // Split PDF state
  const [splitMode, setSplitMode] = useState<PdfSplitMode>('ranges');
  const [rangesText, setRangesText] = useState('1-2, 3');
  const [everyN, setEveryN] = useState(2);

  // Convert (Images / Word) state
  const [imgFormat, setImgFormat] = useState<'jpg' | 'png'>('jpg');
  const [imgQuality, setImgQuality] = useState(0.92);
  const [imgAsZip, setImgAsZip] = useState(true);
  const [docxMode, setDocxMode] = useState<DocxContentMode>('text-and-images');
  const [docxHeaderFooter, setDocxHeaderFooter] = useState(true);

  // 2-Side CCCD to A4 state (detached Blobs so iOS Safari File handles never expire)
  const [cccdFrontPageId, setCccdFrontPageId] = useState<string>(pages[0]?.id ?? '');
  const [cccdBackPageId, setCccdBackPageId] = useState<string>(pages[1]?.id ?? '');
  const [cccdFrontFile, setCccdFrontFile] = useState<Blob | null>(null);
  const [cccdBackFile, setCccdBackFile] = useState<Blob | null>(null);
  const [composingCccd, setComposingCccd] = useState(false);
  const frontInputRef = useRef<HTMLInputElement | null>(null);
  const backInputRef = useRef<HTMLInputElement | null>(null);

  // Runtime job state
  const [exporting, setExporting] = useState(false);
  const [progressText, setProgressText] = useState('');
  const [progressValue, setProgressValue] = useState(0);
  const [latestExport, setLatestExport] = useState<ExportRecord | null>(null);
  const [compressionSummary, setCompressionSummary] = useState<{
    originalBytes: number;
    finalBytes: number;
    appliedMaxEdge?: number;
    appliedQuality?: number;
  } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [mobileAdvancedSheetOpen, setMobileAdvancedSheetOpen] = useState(false);
  const { keyboardHeight, isKeyboardOpen } = useVisualViewportOffset();

  const resetAdvancedPdfOptions = () => {
    setShowPageNumbers(true);
    setPageNumberPosition('bottom-center');
    setPageNumberFormat('trang-slash');
    setPageNumberPrefix('Trang');
    setPageNumberFontSize(10);
    setPageNumberColor('#334155');
    setSkipCoverPage(false);
    setHeaderText('');
    setFooterText('');
    setWatermarkText('');
    setWatermarkOpacityDraft(0.18);
    setWatermarkOpacity(0.18);
    setWatermarkTiled(false);
    setWatermarkColor('#4f46e5');
    setStripMetadata(true);
    setUserPassword('');
    setOwnerPassword('');
    setBlockPrinting(false);
    setBlockCopying(false);
    setBlockModifying(false);
  };

  useEffect(() => {
    setTitle(activeDoc.title);
  }, [activeDoc.id, activeDoc.title]);

  useEffect(() => {
    if (pages.length > 0 && !pages.some((p) => p.id === cccdFrontPageId)) {
      setCccdFrontPageId(pages[0].id);
    }
    if (pages.length > 1 && !pages.some((p) => p.id === cccdBackPageId)) {
      setCccdBackPageId(pages[1].id);
    }
  }, [pages, cccdFrontPageId, cccdBackPageId]);

  useEffect(() => {
    if (pages.length >= 2) {
      setRangesText(`1-${Math.ceil(pages.length / 2)}, ${Math.ceil(pages.length / 2) + 1}-${pages.length}`);
    } else if (pages.length === 1) {
      setRangesText('1');
    }
  }, [pages.length]);

  const debouncedWatermark = useDebouncedRafCallback((val: number) => {
    setWatermarkOpacity(val);
  }, 120);

  const ocrPageCount = pages.filter((p) => p.ocrResult || p.editedText?.trim()).length;
  const totalRedactionCount = pages.reduce((acc, p) => acc + (p.redactions?.length ?? 0), 0);
  const totalSignatureCount = pages.reduce((acc, p) => acc + (p.annotations?.length ?? 0), 0);
  const rawPagesTotalBytes = useMemo(
    () => pages.reduce((sum, p) => sum + p.processedBlob.size, 0),
    [pages]
  );

  const estimatedPdfBytes = useMemo(() => {
    if (pages.length === 0) return 0;
    const factor =
      compression === 'print'
        ? 1.0
        : compression === 'balanced'
          ? 0.52
          : compression === 'email'
            ? 0.28
            : Math.min(1, (targetMaxMb * 1024 * 1024) / Math.max(1, rawPagesTotalBytes));
    return Math.round(rawPagesTotalBytes * factor + 290_000);
  }, [pages.length, rawPagesTotalBytes, compression, targetMaxMb]);

  const splitPlan = useMemo(
    () => buildSplitPlan(splitMode, pages.length, { rangesText, everyN }),
    [splitMode, pages.length, rangesText, everyN]
  );

  const webShareAvailable = canUseWebShareFiles();

  const buildPdfOptions = (): PdfExportOptions => ({
    title: title.trim() || activeDoc.title,
    searchable,
    pageSize,
    margin,
    orientation,
    compression,
    targetMaxMb: compression === 'target-size' ? targetMaxMb : undefined,
    watermarkText,
    watermarkOpacity,
    watermarkTiled,
    watermarkColor,
    showPageNumbers,
    pageNumberPosition,
    pageNumberFormat,
    pageNumberPrefix,
    pageNumberFontSize,
    pageNumberColor,
    skipCoverPage,
    headerText,
    footerText,
    stripMetadata,
    userPassword,
    ownerPassword,
    blockPrinting,
    blockCopying,
    blockModifying,
  });

  const buildWorkerInputs = () => ({
    exportPages: pages.map((p) => ({
      id: p.id,
      processedBlob: p.processedBlob,
      width: p.width,
      height: p.height,
      ocrResult: p.ocrResult,
      editedText: p.editedText,
      redactions: p.redactions,
      annotations: p.annotations,
    })),
    exportSigs: signatures.map((s) => ({ id: s.id, blob: s.blob })),
  });

  const commitExportRecord = async (
    format: ExportFormat,
    output: { blob: Blob; fileName: string; durationMs: number; originalBytes?: number }
  ) => {
    const record: ExportRecord = {
      id: createId('exp'),
      documentId: activeDoc.id,
      format,
      fileName: output.fileName,
      blob: output.blob,
      size: output.blob.size,
      originalSize: output.originalBytes,
      pageCount: pages.length,
      createdAt: Date.now(),
    };
    await saveExportRecord(record);
    setLatestExport(record);
    onNotify(
      `Đã tạo "${record.fileName}" (${formatBytes(record.size)}) trong ${output.durationMs}ms.`
    );
  };

  const handleExportPdf = async () => {
    if (pages.length === 0) return;
    setExporting(true);
    setErrorMsg(null);
    setCompressionSummary(null);
    setProgressValue(0.05);
    setProgressText('Đang khởi chạy export.worker.ts...');

    try {
      const { exportPages, exportSigs } = buildWorkerInputs();
      const output = await exportClient.exportPdf(
        exportPages,
        buildPdfOptions(),
        exportSigs,
        (ev) => {
          setProgressText(ev.status);
          setProgressValue(ev.progress);
        }
      );

      if (output.originalBytes && output.finalBytes) {
        setCompressionSummary({
          originalBytes: output.originalBytes,
          finalBytes: output.finalBytes,
          appliedMaxEdge: output.appliedMaxEdge,
          appliedQuality: output.appliedQuality,
        });
      }

      await commitExportRecord(searchable ? 'searchable-pdf' : 'pdf', output);
    } catch (err) {
      setErrorMsg(formatVietnameseError(err, 'Lỗi xuất PDF'));
    } finally {
      setExporting(false);
      setProgressText('');
      setProgressValue(0);
    }
  };

  const handleSplitPdf = async () => {
    if (pages.length === 0 || splitPlan.error) return;
    setExporting(true);
    setErrorMsg(null);
    setProgressValue(0.05);
    setProgressText('Đang tách PDF trong export.worker.ts...');

    try {
      const { exportPages, exportSigs } = buildWorkerInputs();
      const output = await exportClient.splitPdf(
        exportPages,
        {
          mode: splitMode,
          rangesText,
          everyN,
          pdfOptions: buildPdfOptions(),
        },
        exportSigs,
        (ev) => {
          setProgressText(ev.status);
          setProgressValue(ev.progress);
        }
      );

      await commitExportRecord(
        (output.partCount ?? 1) > 1 ? 'split-zip' : 'pdf',
        output
      );
    } catch (err) {
      setErrorMsg(formatVietnameseError(err, 'Lỗi tách PDF'));
    } finally {
      setExporting(false);
      setProgressText('');
      setProgressValue(0);
    }
  };

  const handleExportImages = async () => {
    if (pages.length === 0) return;
    setExporting(true);
    setErrorMsg(null);
    setProgressValue(0.05);
    setProgressText('Đang xuất ảnh chất lượng cao...');

    try {
      const { exportPages, exportSigs } = buildWorkerInputs();
      const output = await exportClient.exportImages(
        exportPages,
        {
          title: title.trim() || activeDoc.title,
          format: imgFormat,
          quality: imgQuality,
          asZip: pages.length > 1 ? true : imgAsZip,
        },
        exportSigs,
        (ev) => {
          setProgressText(ev.status);
          setProgressValue(ev.progress);
        }
      );

      await commitExportRecord(
        output.fileName.endsWith('.zip') ? 'images-zip' : 'image',
        output
      );
    } catch (err) {
      setErrorMsg(formatVietnameseError(err, 'Lỗi xuất ảnh'));
    } finally {
      setExporting(false);
      setProgressText('');
      setProgressValue(0);
    }
  };

  const handleExportDocx = async () => {
    if (pages.length === 0) return;
    setExporting(true);
    setErrorMsg(null);
    setProgressValue(0.05);
    setProgressText('Đang tạo tài liệu Word (.docx)...');

    try {
      const { exportPages, exportSigs } = buildWorkerInputs();
      const output = await exportClient.exportDocx(
        exportPages,
        {
          title: title.trim() || activeDoc.title,
          mode: docxMode,
          includeHeaderFooter: docxHeaderFooter,
        },
        exportSigs,
        (ev) => {
          setProgressText(ev.status);
          setProgressValue(ev.progress);
        }
      );

      await commitExportRecord('docx', output);
    } catch (err) {
      setErrorMsg(formatVietnameseError(err, 'Lỗi xuất Word'));
    } finally {
      setExporting(false);
      setProgressText('');
      setProgressValue(0);
    }
  };

  const handleRunCccdCompose = async () => {
    setComposingCccd(true);
    setErrorMsg(null);
    try {
      const frontPage = pages.find((p) => p.id === cccdFrontPageId);
      const backPage = pages.find((p) => p.id === cccdBackPageId);
      const frontBlob =
        cccdFrontFile ?? (frontPage ? await resolvePageSourceBlob(frontPage) : null);
      const backBlob =
        cccdBackFile ?? (backPage ? await resolvePageSourceBlob(backPage) : null);
      if (!frontBlob || !backBlob) {
        setErrorMsg('Vui lòng chọn đủ ảnh Mặt trước và Mặt sau CCCD.');
        return;
      }
      await onComposeCccdBlobs(frontBlob, backBlob);
      setCccdFrontFile(null);
      setCccdBackFile(null);
    } catch (err) {
      setErrorMsg(formatVietnameseError(err, 'Lỗi ghép 2 mặt CCCD'));
    } finally {
      setComposingCccd(false);
    }
  };

  const handleShareRecord = async (record: ExportRecord) => {
    const res = await shareOrDownloadBlob(record.blob, record.fileName, activeDoc.title);
    if (res === 'shared') {
      onNotify(`Đã chia sẻ "${record.fileName}" qua Web Share API.`);
    } else if (res === 'downloaded') {
      onNotify(`Đã tải xuống "${record.fileName}".`);
    }
  };

  const savingsPct =
    compressionSummary && compressionSummary.originalBytes > 0
      ? Math.round(
          ((compressionSummary.originalBytes - compressionSummary.finalBytes) /
            compressionSummary.originalBytes) *
            1000
        ) / 10
      : null;

  return (
    <div className="canvas-dot-grid h-full overflow-y-auto p-4 lg:p-6">
      <div className="mx-auto max-w-4xl space-y-5 pb-12">
        {/* Top Studio Section Switcher + Smart Merge Shortcut */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap items-center gap-1 rounded-2xl border border-zinc-200 bg-white/90 p-1 shadow-xs backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-900/80">
            {[
              { id: 'pdf' as const, label: 'Xuất & Nén PDF', icon: FileCheck2 },
              { id: 'split' as const, label: 'Tách & Cắt PDF', icon: Scissors },
              { id: 'convert' as const, label: 'Word (.docx) & Ảnh', icon: FileImage },
              { id: 'cccd' as const, label: 'Ghép 2 mặt CCCD', icon: CreditCard },
            ].map((item) => {
              const Icon = item.icon;
              const active = section === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setSection(item.id);
                    setErrorMsg(null);
                  }}
                  className={`min-h-[44px] md:min-h-0 inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? 'bg-indigo-600 text-white shadow-xs'
                      : 'text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onImportMoreFiles}
            className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-3 py-2 text-xs font-medium text-zinc-800 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800 transition"
            title="Smart Merge: Nạp thêm tệp PDF khác hoặc ảnh để trộn trang rồi gộp"
          >
            <FilePlus2 className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            Gộp thêm PDF / Ảnh
          </button>
        </div>

        {/* Active Document Integrity Summary Strip */}
        {(totalRedactionCount > 0 || totalSignatureCount > 0) && (
          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-indigo-200/80 bg-indigo-50/70 px-3.5 py-2 text-xs text-indigo-900 dark:border-indigo-500/30 dark:bg-indigo-950/30 dark:text-indigo-200 tabular-nums">
            <ShieldCheck className="h-4 w-4 text-indigo-600 dark:text-indigo-400 shrink-0" />
            <span>
              Tài liệu có <strong>{totalRedactionCount}</strong> vùng che mờ vĩnh viễn (sẽ
              xóa phẳng pixel gốc & lớp chữ OCR khi xuất) và{' '}
              <strong>{totalSignatureCount}</strong> chữ ký/con dấu.
            </span>
          </div>
        )}

        {/* ==================== SECTION 1: PRO PDF & SMART COMPRESS ==================== */}
        {section === 'pdf' && (
          <div className="space-y-4">
            {/* OCR Readiness Prompt */}
            {searchable && pages.length > 0 && ocrPageCount < pages.length && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300/70 bg-amber-50 px-4 py-2.5 text-xs text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/30 dark:text-amber-200">
                <div className="flex items-center gap-2 tabular-nums">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
                  <span>
                    Có <strong>{ocrPageCount}/{pages.length}</strong> trang đã chạy OCR cho
                    lớp chữ ẩn Searchable PDF.
                  </span>
                </div>
                <button
                  type="button"
                  disabled={batchOcrRunning}
                  onClick={() => void onRunBatchOcr()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-700 disabled:opacity-50"
                >
                  <ScanText className="h-3.5 w-3.5" />
                  {batchOcrRunning ? 'Đang OCR...' : 'Chạy OCR toàn bộ'}
                </button>
              </div>
            )}

            <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-5 dark:border-zinc-800 dark:bg-zinc-900/80">
              {/* Basic File & Page Layout */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div className="sm:col-span-2">
                  <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
                    Tên tệp PDF
                  </label>
                  <input
                    type="text"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
                    Khổ giấy
                  </label>
                  <select
                    value={pageSize}
                    onChange={(e) => setPageSize(e.target.value as PdfPageSize)}
                    className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-900 focus:border-indigo-600 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                  >
                    <option value="a4">Chuẩn A4</option>
                    <option value="letter">US Letter</option>
                    <option value="fit">Vừa khít ảnh</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
                    Lề trang & Hướng
                  </label>
                  <div className="grid grid-cols-2 gap-1.5">
                    <select
                      value={margin}
                      onChange={(e) => setMargin(e.target.value as PdfMarginPreset)}
                      className="rounded-xl border border-zinc-200 bg-zinc-50 px-2 py-2 text-xs text-zinc-900 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                    >
                      <option value="none">Không lề</option>
                      <option value="small">Lề nhỏ</option>
                      <option value="standard">Lề chuẩn</option>
                    </select>
                    <select
                      value={orientation}
                      onChange={(e) => setOrientation(e.target.value as PdfOrientationMode)}
                      className="rounded-xl border border-zinc-200 bg-zinc-50 px-2 py-2 text-xs text-zinc-900 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                    >
                      <option value="auto">Tự xoay</option>
                      <option value="portrait">Dọc</option>
                      <option value="landscape">Ngang</option>
                    </select>
                  </div>
                </div>
              </div>

              <label className="inline-flex items-center gap-2 text-xs font-medium text-zinc-800 dark:text-zinc-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={searchable}
                  onChange={(e) => setSearchable(e.target.checked)}
                  className="h-4 w-4 rounded accent-indigo-600"
                />
                Nhúng lớp chữ ẩn Searchable PDF (Roboto-Regular.ttf · hỗ trợ tìm kiếm Ctrl+F tiếng Việt)
              </label>

              {/* Smart PDF Compression */}
              <div className="border-t border-zinc-200/80 pt-4 space-y-3 dark:border-zinc-800">
                <div className="flex flex-wrap items-center justify-between gap-2 tabular-nums">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                    <Gauge className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                    Nén PDF thông minh
                  </span>
                  <span className="text-[11px] text-zinc-500">
                    Gốc ~{formatBytes(rawPagesTotalBytes + 290_000)} → Ước tính ~
                    <strong className="text-zinc-800 dark:text-zinc-200">
                      {formatBytes(estimatedPdfBytes)}
                    </strong>
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                  {[
                    { id: 'email' as const, label: 'Nhẹ Email / DVC', desc: '~110 DPI · Nhỏ gọn' },
                    { id: 'balanced' as const, label: 'Cân bằng', desc: '~150 DPI · Phổ thông' },
                    { id: 'print' as const, label: 'Giữ nét in ấn', desc: '~240 DPI · Sắc nét' },
                    { id: 'target-size' as const, label: 'Giới hạn MB', desc: 'Tự dò DPI & JPEG' },
                  ].map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setCompression(item.id)}
                      className={`rounded-xl border p-2.5 text-left transition ${
                        compression === item.id
                          ? 'border-indigo-600 bg-indigo-600/[0.06] text-indigo-700 dark:border-indigo-500 dark:bg-indigo-500/15 dark:text-indigo-200'
                          : 'border-zinc-200 text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-800/50'
                      }`}
                    >
                      <div className="text-xs font-semibold">{item.label}</div>
                      <div className="text-[10px] text-zinc-500 dark:text-zinc-400">{item.desc}</div>
                    </button>
                  ))}
                </div>

                {compression === 'target-size' && (
                  <div className="flex flex-wrap items-center gap-3 rounded-xl bg-zinc-50 px-3.5 py-2.5 text-xs dark:bg-zinc-950/70 tabular-nums">
                    <span className="font-medium text-zinc-700 dark:text-zinc-300">
                      Giới hạn tối đa:
                    </span>
                    <input
                      type="number"
                      min={0.5}
                      max={50}
                      step={0.5}
                      value={targetMaxMb}
                      onChange={(e) =>
                        setTargetMaxMb(Math.max(0.5, Number(e.target.value) || 2))
                      }
                      className="w-20 rounded-lg border border-zinc-300 bg-white px-2.5 py-1 text-xs font-semibold text-zinc-900 dark:border-zinc-700 dark:bg-zinc-900 dark:text-white"
                    />
                    <span className="text-zinc-500">MB (VD: ≤ 2 MB cho cổng dịch vụ công)</span>
                  </div>
                )}
              </div>

              {/* Mobile Bottom Sheet Trigger for Advanced PDF Inspector (Watermark, Page Numbers, Security) */}
              <div className="md:hidden border-t border-zinc-200/80 pt-3 dark:border-zinc-800">
                <button
                  type="button"
                  onClick={() => setMobileAdvancedSheetOpen(true)}
                  className="w-full min-h-[48px] flex items-center justify-between rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2.5 text-xs font-medium text-zinc-800 active:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-200"
                >
                  <span className="inline-flex items-center gap-2">
                    <SlidersHorizontal className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                    Số trang · Watermark · Bảo mật AES-256
                  </span>
                  <span className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400">
                    Tùy chỉnh
                  </span>
                </button>
              </div>

              {/* Mobile Drag-Dismissible 3-Part Bottom Sheet for Advanced PDF Options */}
              <MobileBottomSheet
                open={mobileAdvancedSheetOpen}
                title="Tùy chọn PDF nâng cao"
                subtitle="Số trang tiếng Việt · Watermark · Bảo mật AES-256"
                onClose={() => setMobileAdvancedSheetOpen(false)}
                footer={
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={resetAdvancedPdfOptions}
                      className="min-h-[44px] rounded-xl border border-zinc-200 px-3.5 text-xs font-semibold text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-200"
                    >
                      Đặt lại
                    </button>
                    <button
                      type="button"
                      onClick={() => setMobileAdvancedSheetOpen(false)}
                      className="flex-1 min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white hover:bg-indigo-700"
                    >
                      <Check className="h-4 w-4" />
                      Áp dụng
                    </button>
                  </div>
                }
              >
                <div className="space-y-4">
                  <div className="space-y-2.5">
                    <label className="inline-flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      <input
                        type="checkbox"
                        checked={showPageNumbers}
                        onChange={(e) => setShowPageNumbers(e.target.checked)}
                        className="h-4 w-4 rounded accent-indigo-600"
                      />
                      Đánh số trang tiếng Việt (Roboto-Regular.ttf)
                    </label>
                    {showPageNumbers && (
                      <div className="grid grid-cols-3 gap-1.5">
                        {PAGE_NUM_POSITIONS.map((pos) => (
                          <button
                            key={pos.id}
                            type="button"
                            onClick={() => setPageNumberPosition(pos.id)}
                            className={`min-h-[40px] rounded-lg border px-2 py-1.5 text-[11px] font-medium ${
                              pageNumberPosition === pos.id
                                ? 'border-indigo-600 bg-indigo-600 text-white'
                                : 'border-zinc-200 text-zinc-600 dark:border-zinc-800 dark:text-zinc-400'
                            }`}
                          >
                            {pos.label}
                          </button>
                        ))}
                      </div>
                    )}
                    <input
                      type="text"
                      value={headerText}
                      onChange={(e) => setHeaderText(e.target.value)}
                      placeholder="Header đầu trang (tùy chọn)"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                    />
                    <input
                      type="text"
                      value={footerText}
                      onChange={(e) => setFooterText(e.target.value)}
                      placeholder="Footer chân trang (tùy chọn)"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                    />
                  </div>

                  <div className="border-t border-zinc-200 pt-3 space-y-2.5 dark:border-zinc-800">
                    <span className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      Watermark tiếng Việt
                    </span>
                    <input
                      type="text"
                      value={watermarkText}
                      onChange={(e) => setWatermarkText(e.target.value)}
                      placeholder="VD: CHỈ DÙNG ĐỂ ĐỐI CHIẾU HỒ SƠ"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                    />
                    <label className="inline-flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400">
                      <input
                        type="checkbox"
                        checked={watermarkTiled}
                        onChange={(e) => setWatermarkTiled(e.target.checked)}
                        className="h-4 w-4 rounded accent-indigo-600"
                      />
                      Lặp lưới chéo toàn trang (bản sao CCCD)
                    </label>
                  </div>

                  <div className="border-t border-zinc-200 pt-3 space-y-2.5 dark:border-zinc-800">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      <FileLock2 className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                      Bảo mật AES-256 & Xóa Metadata
                    </span>
                    <label className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400">
                      <input
                        type="checkbox"
                        checked={stripMetadata}
                        onChange={(e) => setStripMetadata(e.target.checked)}
                        className="h-4 w-4 rounded accent-indigo-600"
                      />
                      Xóa sạch Metadata ẩn (Author, Creator)
                    </label>
                    <input
                      type="password"
                      value={userPassword}
                      onChange={(e) => setUserPassword(e.target.value)}
                      placeholder="Mật khẩu mở file (tùy chọn)"
                      autoComplete="new-password"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                    />
                    <div className="flex flex-wrap gap-3 text-xs text-zinc-600 dark:text-zinc-400">
                      <label className="inline-flex items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={blockPrinting}
                          onChange={(e) => setBlockPrinting(e.target.checked)}
                          className="h-4 w-4 rounded accent-indigo-600"
                        />
                        Chặn in
                      </label>
                      <label className="inline-flex items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={blockCopying}
                          onChange={(e) => setBlockCopying(e.target.checked)}
                          className="h-4 w-4 rounded accent-indigo-600"
                        />
                        Chặn sao chép
                      </label>
                    </div>
                  </div>
                </div>
              </MobileBottomSheet>

              {/* Desktop Inline Advanced PDF Options (>= 768px) */}
              <div className="hidden md:block space-y-4">
              <div>

              {/* Vietnamese Page Numbers (6 Positions) & Header/Footer */}
              <div className="border-t border-zinc-200/80 pt-4 space-y-3 dark:border-zinc-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="inline-flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showPageNumbers}
                      onChange={(e) => setShowPageNumbers(e.target.checked)}
                      className="h-4 w-4 rounded accent-indigo-600"
                    />
                    Đánh số trang & Header/Footer tiếng Việt (Roboto-Regular.ttf)
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={skipCoverPage}
                      onChange={(e) => setSkipCoverPage(e.target.checked)}
                      className="h-3.5 w-3.5 rounded accent-indigo-600"
                    />
                    Bỏ qua trang bìa (Trang 1)
                  </label>
                </div>

                {showPageNumbers && (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div className="space-y-1.5">
                      <span className="text-[11px] font-medium text-zinc-500">
                        Vị trí số trang (6 góc)
                      </span>
                      <div className="grid grid-cols-3 gap-1.5">
                        {PAGE_NUM_POSITIONS.map((pos) => (
                          <button
                            key={pos.id}
                            type="button"
                            onClick={() => setPageNumberPosition(pos.id)}
                            className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium transition ${
                              pageNumberPosition === pos.id
                                ? 'border-indigo-600 bg-indigo-600 text-white'
                                : 'border-zinc-200 text-zinc-600 hover:bg-zinc-50 dark:border-zinc-800 dark:text-zinc-400'
                            }`}
                          >
                            {pos.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-2">
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-[11px] text-zinc-500">Định dạng</span>
                          <select
                            value={pageNumberFormat}
                            onChange={(e) =>
                              setPageNumberFormat(e.target.value as PageNumberFormat)
                            }
                            className="mt-1 w-full rounded-lg border border-zinc-200 bg-zinc-50 px-2 py-1.5 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                          >
                            <option value="trang-slash">Trang 1/10</option>
                            <option value="slash">1 / 10</option>
                            <option value="dash">1 - 10</option>
                            <option value="trang-only">Trang 1</option>
                          </select>
                        </div>
                        <div>
                          <span className="text-[11px] text-zinc-500">Cỡ chữ (pt)</span>
                          <input
                            type="number"
                            min={8}
                            max={18}
                            value={pageNumberFontSize}
                            onChange={(e) => setPageNumberFontSize(Number(e.target.value) || 10)}
                            className="mt-1 w-full rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1.5 text-xs tabular-nums dark:border-zinc-800 dark:bg-zinc-950"
                          />
                        </div>
                      </div>

                      <div className="flex items-center justify-between gap-2">
                        <input
                          type="text"
                          value={pageNumberPrefix}
                          onChange={(e) => setPageNumberPrefix(e.target.value)}
                          placeholder="Tiền tố (Trang)"
                          className="w-28 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                        />
                        <div className="flex items-center gap-1.5">
                          {TEXT_SWATCHES.map((hex) => (
                            <button
                              key={hex}
                              type="button"
                              onClick={() => setPageNumberColor(hex)}
                              style={{ backgroundColor: hex }}
                              className={`h-5 w-5 rounded-full border-2 ${
                                pageNumberColor === hex
                                  ? 'border-indigo-600 scale-110'
                                  : 'border-white dark:border-zinc-900'
                              }`}
                            />
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <input
                    type="text"
                    value={headerText}
                    onChange={(e) => setHeaderText(e.target.value)}
                    placeholder="Tiêu đề đầu trang (Header tiếng Việt — tùy chọn)"
                    className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                  />
                  <input
                    type="text"
                    value={footerText}
                    onChange={(e) => setFooterText(e.target.value)}
                    placeholder="Chân trang (Footer tiếng Việt — tùy chọn)"
                    className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                  />
                </div>
              </div>

              {/* Watermark (Single or Full-Page Tiled Grid) */}
              <div className="border-t border-zinc-200/80 pt-4 space-y-2.5 dark:border-zinc-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                    Watermark tiếng Việt
                  </span>
                  <label className="inline-flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={watermarkTiled}
                      onChange={(e) => setWatermarkTiled(e.target.checked)}
                      className="h-3.5 w-3.5 rounded accent-indigo-600"
                    />
                    <Grid className="h-3.5 w-3.5" />
                    Lặp lưới chéo toàn trang (bản sao CCCD)
                  </label>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
                  <input
                    type="text"
                    value={watermarkText}
                    onChange={(e) => setWatermarkText(e.target.value)}
                    placeholder="VD: CHỈ DÙNG ĐỂ ĐỐI CHIẾU HỒ SƠ"
                    className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-900 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                  />
                  {watermarkText.trim() && (
                    <div className="flex items-center gap-2.5 text-xs text-zinc-500 tabular-nums">
                      <span>Mờ:</span>
                      <input
                        type="range"
                        min={0.06}
                        max={0.55}
                        step={0.02}
                        value={watermarkOpacityDraft}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setWatermarkOpacityDraft(v);
                          debouncedWatermark.trigger(v);
                        }}
                        className="flex-1 accent-indigo-600"
                      />
                      <span className="w-9 text-right font-mono">
                        {Math.round(watermarkOpacityDraft * 100)}%
                      </span>
                      <div className="flex items-center gap-1">
                        {TEXT_SWATCHES.slice(0, 4).map((hex) => (
                          <button
                            key={hex}
                            type="button"
                            onClick={() => setWatermarkColor(hex)}
                            style={{ backgroundColor: hex }}
                            className={`h-4 w-4 rounded-full border ${
                              watermarkColor === hex ? 'border-indigo-600 scale-110' : 'border-white'
                            }`}
                          />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Privacy & AES-256 PDF Security (@cantoo/pdf-lib) */}
              <div className="border-t border-zinc-200/80 pt-4 space-y-3 dark:border-zinc-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                    <FileLock2 className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                    Bảo mật AES-256 & Dọn siêu dữ liệu (@cantoo/pdf-lib)
                  </span>
                  <label className="inline-flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={stripMetadata}
                      onChange={(e) => setStripMetadata(e.target.checked)}
                      className="h-3.5 w-3.5 rounded accent-indigo-600"
                    />
                    Xóa sạch Metadata ẩn (Author, Creator, Software)
                  </label>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <input
                    type="password"
                    value={userPassword}
                    onChange={(e) => setUserPassword(e.target.value)}
                    placeholder="Mật khẩu mở file (để trống nếu không khóa)"
                    autoComplete="new-password"
                    className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                  />
                  <input
                    type="password"
                    value={ownerPassword}
                    onChange={(e) => setOwnerPassword(e.target.value)}
                    placeholder="Mật khẩu chủ sở hữu (quyền in/sửa — tùy chọn)"
                    autoComplete="new-password"
                    className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                  />
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-600 dark:text-zinc-400">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={blockPrinting}
                      onChange={(e) => setBlockPrinting(e.target.checked)}
                      className="h-3.5 w-3.5 rounded accent-indigo-600"
                    />
                    Chặn in ấn
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={blockCopying}
                      onChange={(e) => setBlockCopying(e.target.checked)}
                      className="h-3.5 w-3.5 rounded accent-indigo-600"
                    />
                    Chặn sao chép chữ
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={blockModifying}
                      onChange={(e) => setBlockModifying(e.target.checked)}
                      className="h-3.5 w-3.5 rounded accent-indigo-600"
                    />
                    Chặn chỉnh sửa
                  </label>
                </div>
              </div>
                </div>
              </div>

              {/* Before / After Compression Comparison Readout */}
              {compressionSummary && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-300/60 bg-emerald-50/70 px-4 py-2.5 text-xs text-emerald-900 dark:border-emerald-500/30 dark:bg-emerald-950/30 dark:text-emerald-200 tabular-nums">
                  <div className="flex items-center gap-2 font-medium">
                    <span>Trước: {formatBytes(compressionSummary.originalBytes)}</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                    <span className="font-bold">
                      Sau: {formatBytes(compressionSummary.finalBytes)}
                    </span>
                    {savingsPct !== null && savingsPct > 0 && (
                      <span className="rounded-md bg-emerald-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
                        -{savingsPct}%
                      </span>
                    )}
                  </div>
                  {compressionSummary.appliedMaxEdge && (
                    <span className="text-[11px] opacity-80">
                      {compressionSummary.appliedMaxEdge}px · JPEG{' '}
                      {Math.round((compressionSummary.appliedQuality ?? 0.8) * 100)}%
                    </span>
                  )}
                </div>
              )}

              {/* Primary Export Button (>= 44px touch targets) */}
              <div className="border-t border-zinc-200/80 pt-4 flex flex-wrap items-center gap-2.5 dark:border-zinc-800">
                <button
                  type="button"
                  disabled={exporting || pages.length === 0}
                  onClick={() => void handleExportPdf()}
                  className="flex-1 sm:flex-none min-h-[48px] inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-40 transition tabular-nums"
                >
                  {exporting ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <FileCheck2 className="h-4 w-4" />
                  )}
                  {searchable
                    ? `Xuất Searchable PDF (${pages.length} trang)`
                    : `Xuất PDF (${pages.length} trang)`}
                </button>

                {latestExport && (
                  <>
                    <button
                      type="button"
                      onClick={() => void handleShareRecord(latestExport)}
                      className="min-h-[48px] inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-700 transition md:bg-white md:border md:border-zinc-200 md:text-zinc-700 md:hover:bg-zinc-50 md:dark:border-zinc-700 md:dark:bg-zinc-800 md:dark:text-zinc-200"
                    >
                      <Share2 className="h-4 w-4" />
                      {webShareAvailable
                        ? 'Chia sẻ nhanh (Zalo / Lưu Tệp)'
                        : 'Chia sẻ / Lưu tệp'}
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadBlob(latestExport.blob, latestExport.fileName)}
                      className="min-h-[48px] inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-4 py-2.5 text-sm font-medium text-zinc-900 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100"
                    >
                      <Download className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                      Tải xuống
                    </button>
                  </>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ==================== SECTION 2: ADVANCED PDF SPLIT ==================== */}
        {section === 'split' && (
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-4 dark:border-zinc-800 dark:bg-zinc-900/80">
            <div>
              <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                Tách & Cắt PDF đa chế độ (đóng gói ZIP tự động bằng JSZip)
              </h3>
              <p className="text-xs text-zinc-500 mt-0.5 tabular-nums">
                Tài liệu hiện có {pages.length} trang. Áp dụng sẵn toàn bộ cấu hình che mờ, chữ
                ký, đánh số trang và bảo mật.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {[
                { id: 'ranges' as const, label: 'Khoảng trang tùy chọn', desc: 'VD: 1-3, 5, 8-12' },
                { id: 'every-n' as const, label: 'Mỗi N trang / tệp', desc: 'Cứ 2 trang tách 1 PDF' },
                { id: 'single-pages' as const, label: 'Từng trang đơn lẻ', desc: 'Mỗi trang 1 file (ZIP)' },
              ].map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSplitMode(m.id)}
                  className={`rounded-xl border p-3 text-left transition ${
                    splitMode === m.id
                      ? 'border-indigo-600 bg-indigo-600/[0.06] text-indigo-700 dark:border-indigo-500 dark:bg-indigo-500/15 dark:text-indigo-200'
                      : 'border-zinc-200 text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:text-zinc-300'
                  }`}
                >
                  <div className="text-xs font-semibold">{m.label}</div>
                  <div className="text-[10px] text-zinc-500">{m.desc}</div>
                </button>
              ))}
            </div>

            {splitMode === 'ranges' && (
              <div>
                <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
                  Nhập các khoảng trang (phân tách bằng dấu phẩy)
                </label>
                <input
                  type="text"
                  value={rangesText}
                  onChange={(e) => setRangesText(e.target.value)}
                  placeholder="VD: 1-3, 5, 8-12"
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2 text-sm tabular-nums dark:border-zinc-800 dark:bg-zinc-950"
                />
              </div>
            )}

            {splitMode === 'every-n' && (
              <div className="flex items-center gap-3 text-xs tabular-nums">
                <span className="font-medium text-zinc-700 dark:text-zinc-300">
                  Số trang mỗi tệp PDF:
                </span>
                <input
                  type="number"
                  min={1}
                  max={Math.max(1, pages.length)}
                  value={everyN}
                  onChange={(e) => setEveryN(Math.max(1, Number(e.target.value) || 1))}
                  className="w-24 rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-sm font-semibold dark:border-zinc-800 dark:bg-zinc-950"
                />
              </div>
            )}

            {/* Live Split Preview Chips */}
            {splitPlan.error ? (
              <div className="rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-2 text-xs text-rose-700 dark:border-rose-500/30 dark:bg-rose-950/40 dark:text-rose-200">
                {splitPlan.error}
              </div>
            ) : (
              <div className="space-y-1.5">
                <span className="text-[11px] font-medium text-zinc-500 tabular-nums">
                  Sẽ tạo {splitPlan.parts.length} tệp PDF
                  {splitPlan.parts.length > 1 ? ' (đóng gói thành 1 tệp .zip)' : ''}:
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {splitPlan.parts.slice(0, 24).map((part, idx) => (
                    <span
                      key={idx}
                      className="rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] font-medium text-zinc-700 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300 tabular-nums"
                    >
                      #{idx + 1}: {part.label}
                    </span>
                  ))}
                  {splitPlan.parts.length > 24 && (
                    <span className="text-xs text-zinc-400">
                      +{splitPlan.parts.length - 24} tệp khác
                    </span>
                  )}
                </div>
              </div>
            )}

            <button
              type="button"
              disabled={exporting || pages.length === 0 || Boolean(splitPlan.error)}
              onClick={() => void handleSplitPdf()}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-40 transition tabular-nums"
            >
              {exporting ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Scissors className="h-4 w-4" />
              )}
              Tách thành {splitPlan.parts.length} tệp{' '}
              {splitPlan.parts.length > 1 ? '(ZIP)' : '(PDF)'}
            </button>
          </div>
        )}

        {/* ==================== SECTION 3: CONVERT (IMAGES JPG/PNG + WORD DOCX) ==================== */}
        {section === 'convert' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* PDF / Pages -> Batch Images */}
            <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-4 dark:border-zinc-800 dark:bg-zinc-900/80">
              <div className="flex items-center gap-2">
                <FileImage className="h-5 w-5 text-indigo-600 dark:text-indigo-400" />
                <div>
                  <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                    Xuất ngược sang ảnh JPG / PNG
                  </h3>
                  <p className="text-[11px] text-zinc-500">
                    Gồm cả vùng che mờ thật & chữ ký đã chèn
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setImgFormat('jpg')}
                  className={`rounded-xl border py-2 text-xs font-semibold ${
                    imgFormat === 'jpg'
                      ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                      : 'border-zinc-200 text-zinc-600 dark:border-zinc-800 dark:text-zinc-400'
                  }`}
                >
                  JPG (Nhẹ, sắc nét)
                </button>
                <button
                  type="button"
                  onClick={() => setImgFormat('png')}
                  className={`rounded-xl border py-2 text-xs font-semibold ${
                    imgFormat === 'png'
                      ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                      : 'border-zinc-200 text-zinc-600 dark:border-zinc-800 dark:text-zinc-400'
                  }`}
                >
                  PNG (Không nén mất mát)
                </button>
              </div>

              {imgFormat === 'jpg' && (
                <div className="flex items-center gap-3 text-xs text-zinc-600 dark:text-zinc-400 tabular-nums">
                  <span>Chất lượng:</span>
                  <input
                    type="range"
                    min={0.6}
                    max={0.98}
                    step={0.02}
                    value={imgQuality}
                    onChange={(e) => setImgQuality(Number(e.target.value))}
                    className="flex-1 accent-indigo-600"
                  />
                  <span className="font-mono w-10 text-right">
                    {Math.round(imgQuality * 100)}%
                  </span>
                </div>
              )}

              {pages.length === 1 && (
                <label className="inline-flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={imgAsZip}
                    onChange={(e) => setImgAsZip(e.target.checked)}
                    className="h-3.5 w-3.5 rounded accent-indigo-600"
                  />
                  Đóng gói thành tệp ZIP
                </label>
              )}

              <button
                type="button"
                disabled={exporting || pages.length === 0}
                onClick={() => void handleExportImages()}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-40 transition tabular-nums"
              >
                <Download className="h-4 w-4" />
                Xuất {pages.length} ảnh {imgFormat.toUpperCase()}
                {pages.length > 1 || imgAsZip ? ' (ZIP)' : ''}
              </button>
            </div>

            {/* Export Word (.docx) */}
            <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-4 dark:border-zinc-800 dark:bg-zinc-900/80">
              <div className="flex items-center gap-2">
                <FileSpreadsheet className="h-5 w-5 text-indigo-600 dark:text-indigo-400" />
                <div>
                  <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                    Xuất Microsoft Word (.docx)
                  </h3>
                  <p className="text-[11px] text-zinc-500">
                    Giữ phân đoạn gọn gàng, ngắt trang khớp từng trang scan
                  </p>
                </div>
              </div>

              <div className="space-y-1.5">
                {[
                  {
                    id: 'text-and-images' as const,
                    label: 'Chèn kèm ảnh gốc trên đầu mỗi trang',
                    desc: 'Ảnh scan rõ nét ở đầu trang + phân đoạn văn bản OCR bên dưới',
                  },
                  {
                    id: 'text-only' as const,
                    label: 'Chỉ xuất văn bản',
                    desc: 'Tệp .docx siêu nhẹ, thuần văn bản để biên tập trực tiếp',
                  },
                  {
                    id: 'images-only' as const,
                    label: 'Chỉ xuất ảnh quét',
                    desc: 'Mỗi trang Word chứa 1 ảnh scan đã xử lý phẳng',
                  },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setDocxMode(opt.id)}
                    className={`w-full rounded-xl border p-2.5 text-left transition ${
                      docxMode === opt.id
                        ? 'border-indigo-600 bg-indigo-600/[0.06] text-indigo-700 dark:border-indigo-500 dark:bg-indigo-500/15 dark:text-indigo-200'
                        : 'border-zinc-200 text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-800/50'
                    }`}
                  >
                    <div className="text-xs font-semibold">{opt.label}</div>
                    <div className="text-[10px] text-zinc-500 dark:text-zinc-400">
                      {opt.desc}
                    </div>
                  </button>
                ))}
              </div>

              {docxMode !== 'images-only' && pages.length > 0 && ocrPageCount < pages.length && (
                <div className="flex items-center justify-between gap-2 rounded-xl border border-amber-300/60 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/30 dark:text-amber-200 tabular-nums">
                  <span>
                    Đã OCR {ocrPageCount}/{pages.length} trang
                  </span>
                  <button
                    type="button"
                    disabled={batchOcrRunning}
                    onClick={() => void onRunBatchOcr()}
                    className="rounded-md bg-amber-600 px-2 py-1 font-medium text-white hover:bg-amber-700 disabled:opacity-50"
                  >
                    {batchOcrRunning ? 'Đang OCR...' : 'OCR ngay'}
                  </button>
                </div>
              )}

              <label className="inline-flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={docxHeaderFooter}
                  onChange={(e) => setDocxHeaderFooter(e.target.checked)}
                  className="h-3.5 w-3.5 rounded accent-indigo-600"
                />
                Thêm Header tên tài liệu & đánh số trang Footer
              </label>

              <button
                type="button"
                disabled={exporting || pages.length === 0}
                onClick={() => void handleExportDocx()}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-40 transition tabular-nums"
              >
                <FileText className="h-4 w-4" />
                Tạo tệp Word .docx ({pages.length} trang)
              </button>
            </div>
          </div>
        )}

        {/* ==================== SECTION 4: 2-SIDE CCCD / ID CARD TO A4 ==================== */}
        {section === 'cccd' && (
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-4 dark:border-zinc-800 dark:bg-zinc-900/80">
            <div>
              <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                Ghép 2 mặt CCCD / Giấy tờ tùy thân lên 1 trang A4 chuẩn in
              </h3>
              <p className="text-xs text-zinc-500 mt-0.5">
                Tự động cắt phẳng phối cảnh cả 2 mặt theo tỷ lệ chuẩn ISO 7810 ID-1 (85.6 × 53.98
                mm), căn giữa trên giấy A4 trắng (200 DPI) và lưu vào tài liệu.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Front Card */}
              <div className="rounded-xl border border-zinc-200 p-3 space-y-2.5 dark:border-zinc-800">
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span>Mặt trước CCCD</span>
                  <button
                    type="button"
                    onClick={() => frontInputRef.current?.click()}
                    className="text-indigo-600 hover:underline dark:text-indigo-400"
                  >
                    Tải ảnh riêng
                  </button>
                </div>
                {pages.length > 0 && !cccdFrontFile && (
                  <select
                    value={cccdFrontPageId}
                    onChange={(e) => setCccdFrontPageId(e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1.5 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                  >
                    {pages.map((p, idx) => (
                      <option key={p.id} value={p.id}>
                        Trang {idx + 1} ({p.width}×{p.height})
                      </option>
                    ))}
                  </select>
                )}
                <div className="flex h-28 items-center justify-center overflow-hidden rounded-lg bg-zinc-100 dark:bg-zinc-950 p-2">
                  <BlobImage
                    blob={
                      cccdFrontFile ??
                      pages.find((p) => p.id === cccdFrontPageId)?.thumbnailBlob ??
                      null
                    }
                    blobId={
                      cccdFrontFile
                        ? null
                        : pages.find((p) => p.id === cccdFrontPageId)?.thumbnailBlobId
                    }
                    alt="Mặt trước"
                    className="max-h-full max-w-full rounded object-contain"
                    fallback={<span className="text-xs text-zinc-400">Chưa chọn ảnh</span>}
                  />
                </div>
                <input
                  ref={frontInputRef}
                  type="file"
                  accept="image/*"
                  aria-label="Tải ảnh mặt trước CCCD"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    e.target.value = '';
                    if (f) {
                      void cloneToDetachedBlob(f, f.type || 'image/jpeg')
                        .then(({ blob }) => setCccdFrontFile(blob))
                        .catch((err) => setErrorMsg(formatVietnameseError(err, 'Lỗi đọc ảnh mặt trước')));
                    }
                  }}
                />
              </div>

              {/* Back Card */}
              <div className="rounded-xl border border-zinc-200 p-3 space-y-2.5 dark:border-zinc-800">
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span>Mặt sau CCCD</span>
                  <button
                    type="button"
                    onClick={() => backInputRef.current?.click()}
                    className="text-indigo-600 hover:underline dark:text-indigo-400"
                  >
                    Tải ảnh riêng
                  </button>
                </div>
                {pages.length > 0 && !cccdBackFile && (
                  <select
                    value={cccdBackPageId}
                    onChange={(e) => setCccdBackPageId(e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1.5 text-xs dark:border-zinc-800 dark:bg-zinc-950"
                  >
                    {pages.map((p, idx) => (
                      <option key={p.id} value={p.id}>
                        Trang {idx + 1} ({p.width}×{p.height})
                      </option>
                    ))}
                  </select>
                )}
                <div className="flex h-28 items-center justify-center overflow-hidden rounded-lg bg-zinc-100 dark:bg-zinc-950 p-2">
                  <BlobImage
                    blob={
                      cccdBackFile ??
                      pages.find((p) => p.id === cccdBackPageId)?.thumbnailBlob ??
                      null
                    }
                    blobId={
                      cccdBackFile
                        ? null
                        : pages.find((p) => p.id === cccdBackPageId)?.thumbnailBlobId
                    }
                    alt="Mặt sau"
                    className="max-h-full max-w-full rounded object-contain"
                    fallback={<span className="text-xs text-zinc-400">Chưa chọn ảnh</span>}
                  />
                </div>
                <input
                  ref={backInputRef}
                  type="file"
                  accept="image/*"
                  aria-label="Tải ảnh mặt sau CCCD"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    e.target.value = '';
                    if (f) {
                      void cloneToDetachedBlob(f, f.type || 'image/jpeg')
                        .then(({ blob }) => setCccdBackFile(blob))
                        .catch((err) => setErrorMsg(formatVietnameseError(err, 'Lỗi đọc ảnh mặt sau')));
                    }
                  }}
                />
              </div>
            </div>

            <button
              type="button"
              disabled={composingCccd}
              onClick={() => void handleRunCccdCompose()}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-40 transition"
            >
              {composingCccd ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <CreditCard className="h-4 w-4" />
              )}
              {composingCccd ? 'Đang cắt phẳng & ghép lên A4...' : 'Ghép 2 mặt lên 1 trang A4'}
            </button>
          </div>
        )}

        {/* Shared Real Progress Bar & Error Alert */}
        {exporting && (
          <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-2 dark:border-zinc-800 dark:bg-zinc-900">
            <div className="flex items-center justify-between text-xs text-zinc-700 dark:text-zinc-300 tabular-nums">
              <span className="inline-flex items-center gap-2 font-medium">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600" />
                {progressText}
              </span>
              <span className="font-semibold">{Math.round(progressValue * 100)}%</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
              <div
                className="h-full rounded-full bg-indigo-600 transition-all duration-150"
                style={{ width: `${Math.max(8, Math.round(progressValue * 100))}%` }}
              />
            </div>
          </div>
        )}

        {errorMsg && (
          <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-2.5 text-xs text-rose-700 dark:border-rose-500/30 dark:bg-rose-950/60 dark:text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* Saved Export History (IndexedDB Blob) */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-3 dark:border-zinc-800 dark:bg-zinc-900/80">
          <div className="flex items-center justify-between tabular-nums">
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              Tệp đã xuất (IndexedDB Blob)
            </h3>
            <span className="text-xs text-zinc-500">{exportHistory.length} tệp</span>
          </div>

          {exportHistory.length === 0 ? (
            <p className="text-xs text-zinc-500 py-2">
              Chưa có tệp nào được xuất cho tài liệu này.
            </p>
          ) : (
            <div className="divide-y divide-zinc-200/80 dark:divide-zinc-800">
              {exportHistory.map((rec) => (
                <div
                  key={rec.id}
                  className="flex flex-wrap items-center justify-between gap-2 py-3"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="rounded-md bg-zinc-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                        {rec.format === 'searchable-pdf'
                          ? 'Searchable PDF'
                          : rec.format === 'split-zip'
                            ? 'Split ZIP'
                            : rec.format === 'images-zip'
                              ? 'Images ZIP'
                              : rec.format.toUpperCase()}
                      </span>
                      <span className="truncate text-sm font-medium text-zinc-900 dark:text-zinc-100">
                        {rec.fileName}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-zinc-500 tabular-nums">
                      {rec.pageCount} trang · {formatBytes(rec.size)}
                      {rec.originalSize && rec.originalSize > rec.size
                        ? ` (nén từ ${formatBytes(rec.originalSize)})`
                        : ''}{' '}
                      · {formatDateTime(rec.createdAt)}
                    </div>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => void handleShareRecord(rec)}
                      className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 transition"
                    >
                      <Share2 className="h-3.5 w-3.5" />
                      <span className="hidden sm:inline">Chia sẻ</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadBlob(rec.blob, rec.fileName)}
                      className="inline-flex items-center gap-1 rounded-lg bg-indigo-600/10 px-2.5 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-600/20 dark:bg-indigo-500/20 dark:text-indigo-300 transition"
                    >
                      <Download className="h-3.5 w-3.5" />
                      <span className="hidden sm:inline">Tải</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void deleteExportRecord(rec.id)}
                      className="rounded-lg p-1.5 text-zinc-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-500/15 dark:hover:text-rose-400 transition"
                      aria-label="Xóa tệp đã xuất"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
      {/* Mobile Virtual Keyboard Accessory Bar (lifted directly above keyboard via visualViewport) */}
      {isKeyboardOpen && !mobileAdvancedSheetOpen && (
        <div
          style={{ bottom: `${keyboardHeight}px` }}
          className="md:hidden fixed inset-x-0 z-40 flex items-center justify-between border-t border-zinc-200 bg-white/95 px-4 py-2 backdrop-blur-md shadow-lg dark:border-zinc-800 dark:bg-zinc-900/95"
        >
          <span className="text-xs text-zinc-500">Đang nhập thông tin xuất tệp</span>
          <button
            type="button"
            onClick={() => (document.activeElement as HTMLElement | null)?.blur?.()}
            className="min-h-[40px] inline-flex items-center gap-1 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white"
          >
            <Check className="h-4 w-4" />
            Xong
          </button>
        </div>
      )}
    </div>
  );
};
