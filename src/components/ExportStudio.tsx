import React, { useState } from 'react';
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
    <div className="h-full overflow-y-auto bg-slate-950 p-4 lg:p-6">
      <div className="mx-auto max-w-4xl space-y-6">
        {/* Format Cards */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <button
            type="button"
            onClick={() => setExportKind('searchable-pdf')}
            className={`flex flex-col items-start gap-2 rounded-2xl border p-4 text-left transition ${
              exportKind === 'searchable-pdf'
                ? 'border-indigo-500 bg-indigo-600/15 ring-2 ring-indigo-500/30'
                : 'border-slate-800 bg-slate-900/70 hover:border-slate-700'
            }`}
          >
            <div className="flex w-full items-center justify-between">
              <FileCheck2 className="h-5 w-5 text-cyan-400" />
              <span className="rounded-full bg-cyan-500/20 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                Khuyên dùng
              </span>
            </div>
            <div>
              <div className="text-sm font-bold text-white">Searchable PDF</div>
              <p className="mt-0.5 text-xs text-slate-400">
                Nhúng lớp chữ ẩn Unicode (Roboto TTF) cho phép Ctrl+F & bôi đen chọn chữ.
              </p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => setExportKind('pdf')}
            className={`flex flex-col items-start gap-2 rounded-2xl border p-4 text-left transition ${
              exportKind === 'pdf'
                ? 'border-indigo-500 bg-indigo-600/15 ring-2 ring-indigo-500/30'
                : 'border-slate-800 bg-slate-900/70 hover:border-slate-700'
            }`}
          >
            <FileText className="h-5 w-5 text-indigo-400" />
            <div>
              <div className="text-sm font-bold text-white">PDF Chuẩn</div>
              <p className="mt-0.5 text-xs text-slate-400">
                Đóng gói nhiều trang quét sắc nét kèm Watermark tiếng Việt & số trang.
              </p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => setExportKind('docx')}
            className={`flex flex-col items-start gap-2 rounded-2xl border p-4 text-left transition ${
              exportKind === 'docx'
                ? 'border-indigo-500 bg-indigo-600/15 ring-2 ring-indigo-500/30'
                : 'border-slate-800 bg-slate-900/70 hover:border-slate-700'
            }`}
          >
            <FileSpreadsheet className="h-5 w-5 text-emerald-400" />
            <div>
              <div className="text-sm font-bold text-white">Word (.docx)</div>
              <p className="mt-0.5 text-xs text-slate-400">
                Xuất văn bản OCR chỉnh sửa được trong Microsoft Word / Google Docs.
              </p>
            </div>
          </button>
        </div>

        {/* OCR readiness notice for Searchable PDF / Word */}
        {(exportKind === 'searchable-pdf' || exportKind === 'docx') &&
          pages.length > 0 &&
          ocrPageCount < pages.length && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-500/30 bg-amber-950/30 px-4 py-3 text-xs text-amber-200">
              <div className="flex items-center gap-2.5">
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                <span>
                  Hiện có <strong>{ocrPageCount}/{pages.length}</strong> trang đã chạy OCR.
                  Chạy OCR trước sẽ giúp lớp chữ ẩn Searchable PDF / nội dung Word đầy đủ.
                </span>
              </div>
              <button
                type="button"
                disabled={batchOcrRunning}
                onClick={() => void onRunBatchOcr()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-50"
              >
                <ScanText className="h-3.5 w-3.5" />
                {batchOcrRunning ? 'Đang chạy OCR...' : 'Chạy OCR toàn bộ ngay'}
              </button>
            </div>
          )}

        {/* Export Configuration Form */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                Tên tệp / Tiêu đề tài liệu
              </label>
              <input
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Nhập tên tài liệu..."
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
            </div>

            {exportKind !== 'docx' ? (
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                  Khổ trang PDF
                </label>
                <select
                  value={pageSize}
                  onChange={(e) => setPageSize(e.target.value as PdfPageSize)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value="a4">Chuẩn A4 (210 × 297 mm)</option>
                  <option value="letter">US Letter (8.5 × 11 in)</option>
                  <option value="fit">Vừa khít kích thước ảnh</option>
                </select>
              </div>
            ) : (
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                  Nội dung trong tệp Word (.docx)
                </label>
                <select
                  value={docxMode}
                  onChange={(e) => setDocxMode(e.target.value as DocxContentMode)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value="text-and-images">Ảnh quét + Văn bản OCR</option>
                  <option value="text-only">Chỉ văn bản OCR (dễ biên tập)</option>
                  <option value="images-only">Chỉ ảnh quét đã cắt phẳng</option>
                </select>
              </div>
            )}
          </div>

          {exportKind !== 'docx' ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 border-t border-slate-800 pt-4">
              <div className="space-y-2">
                <label className="block text-xs font-semibold text-slate-300">
                  Watermark chéo (Hỗ trợ đầy đủ tiếng Việt Unicode)
                </label>
                <input
                  type="text"
                  value={watermarkText}
                  onChange={(e) => setWatermarkText(e.target.value)}
                  placeholder="VD: BẢN SAO LƯU — NỘI BỘ"
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
                />
                {watermarkText.trim() && (
                  <div className="flex items-center gap-3 text-xs text-slate-400">
                    <span>Độ đậm:</span>
                    <input
                      type="range"
                      min={0.06}
                      max={0.5}
                      step={0.02}
                      value={watermarkOpacity}
                      onChange={(e) => setWatermarkOpacity(Number(e.target.value))}
                      className="flex-1 accent-indigo-500"
                    />
                    <span className="font-mono">{Math.round(watermarkOpacity * 100)}%</span>
                  </div>
                )}
              </div>

              <div className="space-y-2">
                <label className="flex items-center gap-2 text-xs font-semibold text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showPageNumbers}
                    onChange={(e) => setShowPageNumbers(e.target.checked)}
                    className="h-4 w-4 rounded accent-indigo-500"
                  />
                  Đánh số trang chân PDF (Font Roboto-Regular.ttf)
                </label>
                {showPageNumbers && (
                  <input
                    type="text"
                    value={pageNumberPrefix}
                    onChange={(e) => setPageNumberPrefix(e.target.value)}
                    placeholder="Trang"
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                  />
                )}
              </div>
            </div>
          ) : (
            <div className="border-t border-slate-800 pt-4">
              <label className="flex items-center gap-2 text-xs font-semibold text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={docxHeaderFooter}
                  onChange={(e) => setDocxHeaderFooter(e.target.checked)}
                  className="h-4 w-4 rounded accent-indigo-500"
                />
                Thêm tiêu đề đầu trang (Header) & đánh số trang cuối trang (Footer)
              </label>
            </div>
          )}

          {/* Export CTA & Progress */}
          <div className="border-t border-slate-800 pt-4 space-y-3">
            {exporting && (
              <div>
                <div className="flex items-center justify-between text-xs text-indigo-300 mb-1">
                  <span>{progressText}</span>
                  <span className="font-mono">{Math.round(progressValue * 100)}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all"
                    style={{ width: `${Math.max(8, Math.round(progressValue * 100))}%` }}
                  />
                </div>
              </div>
            )}

            {errorMsg && (
              <div className="rounded-xl bg-rose-950/60 border border-rose-500/30 px-3.5 py-2 text-xs text-rose-200">
                {errorMsg}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={exporting || pages.length === 0}
                onClick={() => void handleExport()}
                className="flex-1 sm:flex-none inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-950/60 hover:bg-indigo-500 disabled:opacity-40 transition"
              >
                {exporting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <FileCheck2 className="h-4 w-4" />
                )}
                {exportKind === 'searchable-pdf'
                  ? `Tạo Searchable PDF (${pages.length} trang)`
                  : exportKind === 'pdf'
                    ? `Tạo tệp PDF (${pages.length} trang)`
                    : `Tạo tệp Word .docx (${pages.length} trang)`}
              </button>

              {latestExport && (
                <>
                  <button
                    type="button"
                    onClick={() => downloadBlob(latestExport.blob, latestExport.fileName)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-3 text-sm font-semibold text-white hover:bg-emerald-500 transition"
                  >
                    <Download className="h-4 w-4" />
                    Tải xuống ngay
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleShareRecord(latestExport)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-4 py-3 text-sm font-semibold text-slate-100 ring-1 ring-slate-700 hover:bg-slate-700 transition"
                  >
                    <Share2 className="h-4 w-4 text-cyan-400" />
                    {webShareAvailable ? 'Chia sẻ (Web Share)' : 'Chia sẻ / Tải'}
                  </button>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Saved Export Blobs History (IndexedDB) */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-white">
              Tệp đã xuất (Lưu cục bộ dạng Blob trong IndexedDB)
            </h3>
            <span className="text-xs text-slate-400">{exportHistory.length} tệp</span>
          </div>

          {exportHistory.length === 0 ? (
            <p className="text-xs text-slate-500 py-2">
              Chưa có tệp nào được xuất cho tài liệu này.
            </p>
          ) : (
            <div className="divide-y divide-slate-800/80">
              {exportHistory.map((rec) => (
                <div
                  key={rec.id}
                  className="flex flex-wrap items-center justify-between gap-2 py-3"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-md px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                          rec.format === 'searchable-pdf'
                            ? 'bg-cyan-500/20 text-cyan-300'
                            : rec.format === 'docx'
                              ? 'bg-emerald-500/20 text-emerald-300'
                              : 'bg-indigo-500/20 text-indigo-300'
                        }`}
                      >
                        {rec.format === 'searchable-pdf'
                          ? 'Searchable PDF'
                          : rec.format === 'docx'
                            ? 'DOCX'
                            : 'PDF'}
                      </span>
                      <span className="truncate text-sm font-medium text-slate-100">
                        {rec.fileName}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-400">
                      {rec.pageCount} trang • {formatBytes(rec.size)} •{' '}
                      {formatDateTime(rec.createdAt)}
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => void handleShareRecord(rec)}
                      className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-cyan-300 hover:bg-slate-700"
                      title="Chia sẻ qua Web Share API"
                    >
                      <Share2 className="h-3.5 w-3.5" />
                      <span className="hidden sm:inline">Chia sẻ</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadBlob(rec.blob, rec.fileName)}
                      className="inline-flex items-center gap-1 rounded-lg bg-indigo-600/20 px-2.5 py-1.5 text-xs font-medium text-indigo-300 hover:bg-indigo-600/30"
                    >
                      <Download className="h-3.5 w-3.5" />
                      <span className="hidden sm:inline">Tải</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void deleteExportRecord(rec.id)}
                      className="rounded-lg p-1.5 text-rose-400 hover:bg-rose-600/20"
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

