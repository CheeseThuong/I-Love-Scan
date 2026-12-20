import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Download,
  FileCheck2,
  FileSpreadsheet,
  FileText,
  Loader2,
  ScanText,
  Share2,
  Trash2,
} from 'lucide-react';
import type {
  DocxContentMode,
  ExportRecord,
  PdfPageSize,
  ScannerDocument,
  ScannerPage,
} from '../types/scanner';
import { useDebouncedRafCallback } from '../hooks/useDebouncedCallback';
import { exportClient } from '../services/workers/exportClient';
import { createId, deleteExportRecord, saveExportRecord } from '../db/scannerDb';
import {
  canUseWebShareFiles,
  downloadBlob,
  formatBytes,
  formatDateTime,
  shareOrDownloadBlob,
} from '../utils/format';

interface ExportStudioProps {
  document: ScannerDocument;
  pages: ScannerPage[];
  exportHistory: ExportRecord[];
  onRunBatchOcr: () => Promise<void>;
  batchOcrRunning: boolean;
  onNotify: (message: string) => void;
}

export const ExportStudio: React.FC<ExportStudioProps> = ({
  document: activeDoc,
  pages,
  exportHistory,
  onRunBatchOcr,
  batchOcrRunning,
  onNotify,
}) => {
  const [exportKind, setExportKind] = useState<'searchable-pdf' | 'pdf' | 'docx'>(
    'searchable-pdf'
  );
  const [title, setTitle] = useState(activeDoc.title);
  const [pageSize, setPageSize] = useState<PdfPageSize>('a4');
  const [watermarkText, setWatermarkText] = useState('');
  const [watermarkOpacityDraft, setWatermarkOpacityDraft] = useState(0.18);
  const [watermarkOpacity, setWatermarkOpacity] = useState(0.18);
  const [showPageNumbers, setShowPageNumbers] = useState(true);
  const [pageNumberPrefix, setPageNumberPrefix] = useState('Trang');
  const [docxMode, setDocxMode] = useState<DocxContentMode>('text-and-images');
  const [docxHeaderFooter, setDocxHeaderFooter] = useState(true);

  const [exporting, setExporting] = useState(false);
  const [progressText, setProgressText] = useState('');
  const [progressValue, setProgressValue] = useState(0);
  const [latestExport, setLatestExport] = useState<ExportRecord | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    setTitle(activeDoc.title);
  }, [activeDoc.id, activeDoc.title]);

  // Performance Guardrail: 120ms debounce + rAF for watermark opacity slider
  const debouncedWatermark = useDebouncedRafCallback((val: number) => {
    setWatermarkOpacity(val);
  }, 120);

  const ocrPageCount = pages.filter((p) => p.ocrResult || p.editedText?.trim()).length;
  const webShareAvailable = canUseWebShareFiles();

  const handleExport = async () => {
    if (pages.length === 0) return;
    setExporting(true);
    setErrorMsg(null);
    setProgressValue(0.05);
    setProgressText('Đang gửi dữ liệu sang export.worker.ts...');

    try {
      const exportPages = pages.map((p) => ({
        id: p.id,
        processedBlob: p.processedBlob,
        width: p.width,
        height: p.height,
        ocrResult: p.ocrResult,
        editedText: p.editedText,
      }));

      let output: { blob: Blob; fileName: string; durationMs: number };

      if (exportKind === 'docx') {
        output = await exportClient.exportDocx(
          exportPages,
          {
            title: title.trim() || activeDoc.title,
            mode: docxMode,
            includeHeaderFooter: docxHeaderFooter,
          },
          (ev) => {
            setProgressText(ev.status);
            setProgressValue(ev.progress);
          }
        );
      } else {
        output = await exportClient.exportPdf(
          exportPages,
          {
            title: title.trim() || activeDoc.title,
            searchable: exportKind === 'searchable-pdf',
            pageSize,
            watermarkText,
            watermarkOpacity,
            showPageNumbers,
            pageNumberPrefix,
          },
          (ev) => {
            setProgressText(ev.status);
            setProgressValue(ev.progress);
          }
        );
      }

      const record: ExportRecord = {
        id: createId('exp'),
        documentId: activeDoc.id,
        format: exportKind,
        fileName: output.fileName,
        blob: output.blob,
        size: output.blob.size,
        pageCount: pages.length,
        createdAt: Date.now(),
      };
      await saveExportRecord(record);
      setLatestExport(record);
      onNotify(
        `Đã xuất "${record.fileName}" (${formatBytes(record.size)}) trong ${output.durationMs}ms.`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Lỗi xuất tệp trong Export Worker.');
    } finally {
      setExporting(false);
      setProgressText('');
      setProgressValue(0);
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

  return (
    <div className="canvas-dot-grid h-full overflow-y-auto p-4 lg:p-6">
      <div className="mx-auto max-w-4xl space-y-5 pb-10">
        {/* Format Selector Cards (Clean Studio Style, Single Accent) */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {[
            {
              id: 'searchable-pdf' as const,
              title: 'Searchable PDF',
              badge: 'Khuyên dùng',
              desc: 'Nhúng lớp chữ ẩn Unicode (Roboto TTF) cho phép Ctrl+F & bôi đen chọn chữ.',
              icon: FileCheck2,
            },
            {
              id: 'pdf' as const,
              title: 'PDF Chuẩn',
              badge: null,
              desc: 'Đóng gói nhiều trang quét sắc nét kèm Watermark tiếng Việt & số trang.',
              icon: FileText,
            },
            {
              id: 'docx' as const,
              title: 'Word (.docx)',
              badge: null,
              desc: 'Xuất văn bản OCR chỉnh sửa được trong Microsoft Word / Google Docs.',
              icon: FileSpreadsheet,
            },
          ].map((card) => {
            const Icon = card.icon;
            const active = exportKind === card.id;
            return (
              <button
                key={card.id}
                type="button"
                onClick={() => setExportKind(card.id)}
                className={`flex flex-col items-start gap-2 rounded-2xl border p-4 text-left transition ${
                  active
                    ? 'border-indigo-600 bg-white ring-2 ring-indigo-600/20 dark:border-indigo-500 dark:bg-zinc-900 dark:ring-indigo-500/25'
                    : 'border-zinc-200/90 bg-white/80 hover:border-zinc-300 dark:border-zinc-800 dark:bg-zinc-900/60 dark:hover:border-zinc-700'
                }`}
              >
                <div className="flex w-full items-center justify-between">
                  <Icon
                    className={`h-5 w-5 ${
                      active
                        ? 'text-indigo-600 dark:text-indigo-400'
                        : 'text-zinc-500 dark:text-zinc-400'
                    }`}
                  />
                  {card.badge && (
                    <span className="rounded-md bg-indigo-600/10 px-2 py-0.5 text-[10px] font-semibold text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300">
                      {card.badge}
                    </span>
                  )}
                </div>
                <div>
                  <div className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                    {card.title}
                  </div>
                  <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed">
                    {card.desc}
                  </p>
                </div>
              </button>
            );
          })}
        </div>

        {/* OCR Readiness Notice */}
        {(exportKind === 'searchable-pdf' || exportKind === 'docx') &&
          pages.length > 0 &&
          ocrPageCount < pages.length && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300/70 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/30 dark:text-amber-200">
              <div className="flex items-center gap-2.5 tabular-nums">
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
                <span>
                  Hiện có <strong>{ocrPageCount}/{pages.length}</strong> trang đã chạy OCR.
                  Chạy OCR trước để nhúng đầy đủ lớp chữ tìm kiếm / văn bản Word.
                </span>
              </div>
              <button
                type="button"
                disabled={batchOcrRunning}
                onClick={() => void onRunBatchOcr()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-700 disabled:opacity-50 transition"
              >
                <ScanText className="h-3.5 w-3.5" />
                {batchOcrRunning ? 'Đang chạy OCR...' : 'Chạy OCR toàn bộ'}
              </button>
            </div>
          )}

        {/* Export Configuration Form */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-4 dark:border-zinc-800 dark:bg-zinc-900/80">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1.5">
                Tên tệp / Tiêu đề tài liệu
              </label>
              <input
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Nhập tên tài liệu..."
                className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
              />
            </div>

            {exportKind !== 'docx' ? (
              <div>
                <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1.5">
                  Khổ trang PDF
                </label>
                <select
                  value={pageSize}
                  onChange={(e) => setPageSize(e.target.value as PdfPageSize)}
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                >
                  <option value="a4">Chuẩn A4 (210 × 297 mm)</option>
                  <option value="letter">US Letter (8.5 × 11 in)</option>
                  <option value="fit">Vừa khít kích thước ảnh</option>
                </select>
              </div>
            ) : (
              <div>
                <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1.5">
                  Nội dung trong tệp Word (.docx)
                </label>
                <select
                  value={docxMode}
                  onChange={(e) => setDocxMode(e.target.value as DocxContentMode)}
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                >
                  <option value="text-and-images">Ảnh quét + Văn bản OCR</option>
                  <option value="text-only">Chỉ văn bản OCR (dễ biên tập)</option>
                  <option value="images-only">Chỉ ảnh quét đã cắt phẳng</option>
                </select>
              </div>
            )}
          </div>

          {exportKind !== 'docx' ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 border-t border-zinc-200/80 pt-4 dark:border-zinc-800">
              <div className="space-y-2">
                <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300">
                  Watermark chéo (Tiếng Việt Unicode)
                </label>
                <input
                  type="text"
                  value={watermarkText}
                  onChange={(e) => setWatermarkText(e.target.value)}
                  placeholder="VD: BẢN SAO LƯU — NỘI BỘ"
                  className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                />
                {watermarkText.trim() && (
                  <div className="space-y-2">
                    <div className="flex items-center gap-3 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
                      <span>Độ mờ:</span>
                      <input
                        type="range"
                        min={0.06}
                        max={0.5}
                        step={0.02}
                        value={watermarkOpacityDraft}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setWatermarkOpacityDraft(v);
                          debouncedWatermark.trigger(v);
                        }}
                        className="flex-1 accent-indigo-600"
                      />
                      <span className="font-mono w-9 text-right">
                        {Math.round(watermarkOpacityDraft * 100)}%
                      </span>
                    </div>
                    <div className="relative h-10 overflow-hidden rounded-lg border border-zinc-200 bg-white flex items-center justify-center dark:border-zinc-800">
                      <span
                        style={{ opacity: watermarkOpacityDraft }}
                        className="text-xs font-bold tracking-wider text-zinc-800 -rotate-6 select-none"
                      >
                        {watermarkText}
                      </span>
                    </div>
                  </div>
                )}
              </div>

              <div className="space-y-2">
                <label className="flex items-center gap-2 text-xs font-medium text-zinc-700 dark:text-zinc-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showPageNumbers}
                    onChange={(e) => setShowPageNumbers(e.target.checked)}
                    className="h-4 w-4 rounded accent-indigo-600"
                  />
                  Đánh số trang chân PDF (Roboto-Regular.ttf)
                </label>
                {showPageNumbers && (
                  <input
                    type="text"
                    value={pageNumberPrefix}
                    onChange={(e) => setPageNumberPrefix(e.target.value)}
                    placeholder="Trang"
                    className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
                  />
                )}
              </div>
            </div>
          ) : (
            <div className="border-t border-zinc-200/80 pt-4 dark:border-zinc-800">
              <label className="flex items-center gap-2 text-xs font-medium text-zinc-700 dark:text-zinc-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={docxHeaderFooter}
                  onChange={(e) => setDocxHeaderFooter(e.target.checked)}
                  className="h-4 w-4 rounded accent-indigo-600"
                />
                Thêm tiêu đề đầu trang (Header) & đánh số trang cuối trang (Footer)
              </label>
            </div>
          )}

          {/* Export CTA & Real Progress */}
          <div className="border-t border-zinc-200/80 pt-4 space-y-3 dark:border-zinc-800">
            {exporting && (
              <div>
                <div className="flex items-center justify-between text-xs text-zinc-700 dark:text-zinc-300 mb-1.5 tabular-nums">
                  <span>{progressText}</span>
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
              <div className="rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-2 text-xs text-rose-700 dark:border-rose-500/30 dark:bg-rose-950/60 dark:text-rose-200">
                {errorMsg}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                disabled={exporting || pages.length === 0}
                onClick={() => void handleExport()}
                className="flex-1 sm:flex-none inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-40 transition tabular-nums"
              >
                {exporting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <FileCheck2 className="h-4 w-4" />
                )}
                {exportKind === 'searchable-pdf'
                  ? `Tạo Searchable PDF (${pages.length} trang)`
                  : exportKind === 'pdf'
                    ? `Tạo PDF (${pages.length} trang)`
                    : `Tạo Word .docx (${pages.length} trang)`}
              </button>

              {latestExport && (
                <>
                  <button
                    type="button"
                    onClick={() => downloadBlob(latestExport.blob, latestExport.fileName)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-4 py-2.5 text-sm font-medium text-zinc-900 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700 transition"
                  >
                    <Download className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                    Tải xuống
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleShareRecord(latestExport)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-4 py-2.5 text-sm font-medium text-zinc-700 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700 transition"
                  >
                    <Share2 className="h-4 w-4" />
                    {webShareAvailable ? 'Chia sẻ' : 'Chia sẻ / Tải'}
                  </button>
                </>
              )}
            </div>
          </div>
        </div>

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
                          : rec.format === 'docx'
                            ? 'DOCX'
                            : 'PDF'}
                      </span>
                      <span className="truncate text-sm font-medium text-zinc-900 dark:text-zinc-100">
                        {rec.fileName}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-zinc-500 tabular-nums">
                      {rec.pageCount} trang · {formatBytes(rec.size)} ·{' '}
                      {formatDateTime(rec.createdAt)}
                    </div>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => void handleShareRecord(rec)}
                      className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 transition"
                      title="Chia sẻ qua Web Share API"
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
    </div>
  );
};
