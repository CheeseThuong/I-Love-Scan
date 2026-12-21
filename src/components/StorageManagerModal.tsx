import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Archive,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  HardDrive,
  Image as ImageIcon,
  Languages,
  Loader2,
  MemoryStick,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { ProcessedOutputFormat } from '../types/scanner';
import { getDeviceProfile } from '../core/deviceProfile';
import {
  getOutputFormatPreference,
  setOutputFormatPreference,
  visionClient,
} from '../services/workers/visionClient';
import { ocrClient } from '../services/workers/ocrClient';
import { exportClient } from '../services/workers/exportClient';
import {
  clearExportHistoryCache,
  clearOcrLanguageCache,
  createOfflineBackupZip,
  getDetailedStorageReport,
  restoreOfflineBackupZip,
  type OfflineStorageReport,
} from '../services/offlineStorage';
import { downloadBlob, formatBytes } from '../utils/format';

interface StorageManagerModalProps {
  offlineReady: boolean;
  onClose: () => void;
  onNotify: (message: string) => void;
  onError: (message: string) => void;
}

export const StorageManagerModal: React.FC<StorageManagerModalProps> = ({
  offlineReady,
  onClose,
  onNotify,
  onError,
}) => {
  const [report, setReport] = useState<OfflineStorageReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [busyProgress, setBusyProgress] = useState(0);
  const [outputFormat, setOutputFormat] = useState<ProcessedOutputFormat>(() =>
    getOutputFormatPreference()
  );
  const [workerState, setWorkerState] = useState(() => ({
    vision: visionClient.isWorkerAlive,
    ocr: ocrClient.isWorkerAlive,
    export: exportClient.isWorkerAlive,
  }));
  const deviceProfile = getDeviceProfile();
  const restoreInputRef = useRef<HTMLInputElement | null>(null);

  const syncWorkerState = useCallback(() => {
    setWorkerState({
      vision: visionClient.isWorkerAlive,
      ocr: ocrClient.isWorkerAlive,
      export: exportClient.isWorkerAlive,
    });
  }, []);

  const handleReleaseTempRam = async () => {
    setBusyLabel('Đang giải phóng RAM WASM & dừng các Worker rảnh...');
    setBusyProgress(0.45);
    try {
      visionClient.terminate();
      ocrClient.terminate();
      exportClient.terminate();
      syncWorkerState();
      await refreshReport();
      onNotify(
        'Đã giải phóng RAM tạm (dừng Vision, OCR và Export Workers). Hệ thống sẽ tự khởi tạo lại mượt mà khi cần.'
      );
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Không thể giải phóng RAM tạm.');
    } finally {
      setBusyLabel(null);
      setBusyProgress(0);
    }
  };

  const refreshReport = useCallback(async () => {
    setLoading(true);
    try {
      const next = await getDetailedStorageReport();
      setReport(next);
      syncWorkerState();
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Không thể đọc thông số bộ nhớ.');
    } finally {
      setLoading(false);
    }
  }, [onError, syncWorkerState]);

  useEffect(() => {
    void refreshReport();
  }, [refreshReport]);

  const handleClearExports = async () => {
    setBusyLabel('Đang dọn tệp xuất tạm trong IndexedDB...');
    setBusyProgress(0.5);
    try {
      const { deletedExports, freedBytes } = await clearExportHistoryCache();
      await refreshReport();
      onNotify(
        deletedExports > 0
          ? `Đã dọn ${deletedExports} tệp xuất cũ, giải phóng ${formatBytes(freedBytes)}.`
          : 'Không có tệp xuất tạm nào cần dọn.'
      );
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Lỗi xóa cache tạm.');
    } finally {
      setBusyLabel(null);
      setBusyProgress(0);
    }
  };

  const handleClearOcrCache = async () => {
    setBusyLabel('Đang xóa cache gói ngôn ngữ OCR...');
    setBusyProgress(0.5);
    try {
      const deleted = await clearOcrLanguageCache();
      await refreshReport();
      onNotify(
        deleted
          ? 'Đã xóa cache gói ngôn ngữ OCR (vie/eng). Ứng dụng sẽ tự tải lại khi bạn dùng OCR.'
          : 'Cache ngôn ngữ OCR đang trống.'
      );
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Lỗi xóa cache OCR.');
    } finally {
      setBusyLabel(null);
      setBusyProgress(0);
    }
  };

  const handleBackup = async () => {
    setBusyLabel('Đang chuẩn bị bản sao lưu...');
    setBusyProgress(0.05);
    try {
      const backup = await createOfflineBackupZip((status, prog) => {
        setBusyLabel(status);
        setBusyProgress(prog);
      });
      downloadBlob(backup.blob, backup.fileName);
      onNotify(
        `Đã sao lưu ${backup.documentCount} tài liệu (${backup.pageCount} trang) ra tệp "${backup.fileName}" (${formatBytes(backup.blob.size)}).`
      );
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Lỗi tạo tệp sao lưu.');
    } finally {
      setBusyLabel(null);
      setBusyProgress(0);
    }
  };

  const handleRestoreFile = async (file: File) => {
    setBusyLabel('Đang đọc tệp sao lưu...');
    setBusyProgress(0.05);
    try {
      const restored = await restoreOfflineBackupZip(file, (status, prog) => {
        setBusyLabel(status);
        setBusyProgress(prog);
      });
      await refreshReport();
      onNotify(
        `Đã khôi phục ${restored.documentCount} tài liệu, ${restored.pageCount} trang và ${restored.signatureCount} chữ ký.`
      );
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Lỗi khôi phục bản sao lưu.');
    } finally {
      setBusyLabel(null);
      setBusyProgress(0);
    }
  };

  const quotaPct =
    report?.browserUsageBytes != null &&
    report.browserQuotaBytes != null &&
    report.browserQuotaBytes > 0
      ? Math.min(100, (report.browserUsageBytes / report.browserQuotaBytes) * 100)
      : null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/60 backdrop-blur-xs p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[90dvh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-zinc-200 bg-white shadow-2xl dark:border-zinc-800 dark:bg-zinc-900"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3.5 dark:border-zinc-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:bg-indigo-500/20 dark:text-indigo-400">
              <HardDrive className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                Quản lý dung lượng Offline & Sao lưu
              </h2>
              <p className="text-[11px] text-zinc-500">
                100% lưu trữ cục bộ bằng IndexedDB Blob & Cache Storage (không Base64, không máy chủ)
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={loading || Boolean(busyLabel)}
              onClick={() => void refreshReport()}
              className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
              title="Làm mới số liệu"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
              aria-label="Đóng"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {/* Busy Progress Banner */}
          {busyLabel && (
            <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-3.5 space-y-2 dark:border-indigo-500/30 dark:bg-indigo-950/40">
              <div className="flex items-center justify-between text-xs text-indigo-900 dark:text-indigo-200 tabular-nums">
                <span className="inline-flex items-center gap-2 font-medium">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600 dark:text-indigo-400" />
                  {busyLabel}
                </span>
                <span className="font-mono font-semibold">
                  {Math.round(busyProgress * 100)}%
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-indigo-200/70 dark:bg-zinc-800">
                <div
                  className="h-full rounded-full bg-indigo-600 transition-all duration-150"
                  style={{ width: `${Math.max(8, Math.round(busyProgress * 100))}%` }}
                />
              </div>
            </div>
          )}

          {loading && !report ? (
            <div className="flex items-center justify-center py-12 text-xs text-zinc-500 gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
              Đang đo dung lượng IndexedDB & Cache Storage...
            </div>
          ) : (
            report && (
              <>
                {/* 1. Browser Storage Quota Bar */}
                <div className="rounded-xl border border-zinc-200 bg-zinc-50/70 p-4 space-y-2.5 dark:border-zinc-800 dark:bg-zinc-950/60 tabular-nums">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      <Database className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                      Tổng dung lượng trình duyệt cấp cho I Love Scan
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        offlineReady
                          ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                          : 'bg-zinc-200/80 text-zinc-600 dark:bg-zinc-800 dark:text-zinc-400'
                      }`}
                    >
                      <ShieldCheck className="h-3 w-3" />
                      {offlineReady ? 'PWA Sẵn sàng ngoại tuyến' : 'Chế độ cục bộ'}
                    </span>
                  </div>

                  <div className="flex items-baseline justify-between text-xs text-zinc-600 dark:text-zinc-400">
                    <span>
                      Đang dùng:{' '}
                      <strong className="text-zinc-900 dark:text-zinc-100">
                        {formatBytes(
                          report.browserUsageBytes ??
                            report.indexedDbTotalBytes +
                              report.appCacheBytes +
                              report.ocrCacheBytes
                        )}
                      </strong>
                    </span>
                    {report.browserQuotaBytes != null && (
                      <span>Hạn mức: {formatBytes(report.browserQuotaBytes)}</span>
                    )}
                  </div>

                  <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full bg-indigo-600 transition-all"
                      style={{
                        width: `${Math.max(2, Math.round((quotaPct ?? 4) * 10) / 10)}%`,
                      }}
                    />
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px]">
                    <div className="rounded-lg border border-zinc-200/80 bg-white p-2.5 dark:border-zinc-800 dark:bg-zinc-900">
                      <div className="text-zinc-500">Trang quét (Blob)</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {formatBytes(report.pagesBytes)}
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        {report.documentCount} hồ sơ · {report.pageCount} trang
                      </div>
                    </div>

                    <div className="rounded-lg border border-zinc-200/80 bg-white p-2.5 dark:border-zinc-800 dark:bg-zinc-900">
                      <div className="text-zinc-500">Tệp xuất tạm</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {formatBytes(report.exportsBytes)}
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        {report.exportCount} PDF / DOCX / ZIP
                      </div>
                    </div>

                    <div className="rounded-lg border border-zinc-200/80 bg-white p-2.5 dark:border-zinc-800 dark:bg-zinc-900">
                      <div className="text-zinc-500">App & WASM Cache</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {formatBytes(report.appCacheBytes)}
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        OpenCV · ONNX · Font
                      </div>
                    </div>

                    <div className="rounded-lg border border-zinc-200/80 bg-white p-2.5 dark:border-zinc-800 dark:bg-zinc-900">
                      <div className="text-zinc-500">Gói ngôn ngữ OCR</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {formatBytes(report.ocrCacheBytes)}
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        {report.ocrPacks.filter((p) => p.cached).length}/2 gói đã lưu
                      </div>
                    </div>
                  </div>
                </div>

                {/* 2. Device Diagnostics & Temporary RAM Release (Mobile Anti-OOM) */}
                <div className="rounded-xl border border-zinc-200 p-4 space-y-3 dark:border-zinc-800 tabular-nums">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Activity className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                      <div>
                        <h3 className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                          Chẩn đoán thiết bị & Bộ nhớ RAM tạm
                        </h3>
                        <p className="text-[11px] text-zinc-500">
                          Tự động phân tầng độ phân giải & số luồng WASM chống tràn RAM
                        </p>
                      </div>
                    </div>

                    <button
                      type="button"
                      disabled={Boolean(busyLabel)}
                      onClick={() => void handleReleaseTempRam()}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50/80 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-40 dark:border-indigo-500/30 dark:bg-indigo-950/40 dark:text-indigo-300 dark:hover:bg-indigo-950/70 transition"
                    >
                      <MemoryStick className="h-3.5 w-3.5" />
                      Giải phóng RAM tạm
                    </button>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                    <div className="rounded-lg border border-zinc-200/80 bg-zinc-50/80 p-2.5 dark:border-zinc-800 dark:bg-zinc-950/60">
                      <div className="text-zinc-500">Hồ sơ thiết bị</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {deviceProfile.tierLabel}
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        {deviceProfile.isIOS ? 'Safari iOS Guard' : deviceProfile.isMobile ? 'Mobile Guard' : 'Full Power'}
                      </div>
                    </div>

                    <div className="rounded-lg border border-zinc-200/80 bg-zinc-50/80 p-2.5 dark:border-zinc-800 dark:bg-zinc-950/60">
                      <div className="text-zinc-500">Độ phân giải mục tiêu</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {deviceProfile.maxOutputSide} px
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        Batch: {deviceProfile.batchConcurrency} trang/lần
                      </div>
                    </div>

                    <div className="rounded-lg border border-zinc-200/80 bg-zinc-50/80 p-2.5 dark:border-zinc-800 dark:bg-zinc-950/60">
                      <div className="text-zinc-500">Số luồng Worker</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100 inline-flex items-center gap-1">
                        <Cpu className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
                        {deviceProfile.wasmThreads} luồng
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        Idle GC: {deviceProfile.workerIdleTerminateMs > 0 ? `${Math.round(deviceProfile.workerIdleTerminateMs / 1000)}s` : 'Desktop'}
                      </div>
                    </div>

                    <div className="rounded-lg border border-zinc-200/80 bg-zinc-50/80 p-2.5 dark:border-zinc-800 dark:bg-zinc-950/60">
                      <div className="text-zinc-500">IndexedDB đang dùng</div>
                      <div className="mt-0.5 font-semibold text-zinc-900 dark:text-zinc-100">
                        {formatBytes(report.indexedDbTotalBytes)}
                      </div>
                      <div className="text-[10px] text-zinc-400">
                        Workers: {[workerState.vision && 'Vision', workerState.ocr && 'OCR', workerState.export && 'Export'].filter(Boolean).join(', ') || 'Đang nghỉ'}
                      </div>
                    </div>
                  </div>
                </div>

                {/* 3. Flatbed Vision v4 Image Encoding Quality Setting */}
                <div className="rounded-xl border border-zinc-200 p-4 space-y-3 dark:border-zinc-800">
                  <div className="flex items-center gap-2">
                    <ImageIcon className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                    <div>
                      <h3 className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                        Chất lượng xuất ảnh quét Flatbed v4 (tối đa 2800px · Giữ 100% ảnh gốc)
                      </h3>
                      <p className="text-[11px] text-zinc-500">
                        Chọn định dạng lưu trữ `processedBlob` để chữ nhỏ & dấu tiếng Việt sắc nét tuyệt đối.
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                    {[
                      {
                        id: 'jpeg' as const,
                        label: 'JPEG Chất lượng cao (0.94)',
                        desc: 'Mặc định · Sắc nét chữ nhỏ, tương thích 100% thiết bị',
                      },
                      {
                        id: 'webp' as const,
                        label: 'WebP Siêu nét (0.95)',
                        desc: 'Giữ nét biên chữ & con dấu đỏ tối đa, nhẹ hơn ~25%',
                      },
                    ].map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setOutputFormat(opt.id);
                          setOutputFormatPreference(opt.id);
                          onNotify(
                            `Đã chuyển định dạng ảnh xử lý sang ${opt.id === 'webp' ? 'WebP 0.95' : 'JPEG 0.94'}.`
                          );
                        }}
                        className={`rounded-xl border p-2.5 text-left transition ${
                          outputFormat === opt.id
                            ? 'border-indigo-600 bg-indigo-600/[0.06] text-indigo-700 dark:border-indigo-500 dark:bg-indigo-500/15 dark:text-indigo-200'
                            : 'border-zinc-200 text-zinc-700 hover:bg-zinc-50 dark:border-zinc-800 dark:text-zinc-300'
                        }`}
                      >
                        <div className="font-semibold">{opt.label}</div>
                        <div className="mt-0.5 text-[10px] text-zinc-500 dark:text-zinc-400">
                          {opt.desc}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* 3. OCR Offline Language Packs Status & Cache Cleanup */}
                <div className="rounded-xl border border-zinc-200 p-4 space-y-3 dark:border-zinc-800">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      <Languages className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                      Gói dữ liệu OCR ngoại tuyến (Lazy-Load Cache)
                    </span>
                    <button
                      type="button"
                      disabled={Boolean(busyLabel) || report.ocrCacheBytes === 0}
                      onClick={() => void handleClearOcrCache()}
                      className="inline-flex items-center gap-1 rounded-lg border border-zinc-200 px-2.5 py-1 text-[11px] font-medium text-zinc-600 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                    >
                      <Trash2 className="h-3 w-3" />
                      Xóa cache OCR
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs tabular-nums">
                    {report.ocrPacks.map((pack) => (
                      <div
                        key={pack.code}
                        className="flex items-center justify-between rounded-lg border border-zinc-200/80 bg-zinc-50 px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950/60"
                      >
                        <div className="min-w-0">
                          <div className="font-medium text-zinc-800 dark:text-zinc-200">
                            {pack.code === 'vie' ? 'Tiếng Việt (vie)' : 'English (eng)'}
                          </div>
                          <div className="text-[10px] text-zinc-500">
                            {pack.cached
                              ? `Đã lưu Offline · ${formatBytes(pack.bytes)}`
                              : 'Chưa tải — tự động tải khi chạy OCR'}
                          </div>
                        </div>
                        {pack.cached ? (
                          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
                        ) : (
                          <span className="rounded-md bg-zinc-200/80 px-1.5 py-0.5 text-[10px] text-zinc-600 dark:bg-zinc-800 dark:text-zinc-400">
                            Lazy
                          </span>
                        )}
                      </div>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-200/80 pt-3 dark:border-zinc-800">
                    <div className="text-[11px] text-zinc-500 tabular-nums">
                      Dọn <strong>{report.exportCount}</strong> tệp PDF/DOCX/ZIP đã xuất tạm (
                      {formatBytes(report.exportsBytes)}) — giữ nguyên toàn bộ tài liệu gốc.
                    </div>
                    <button
                      type="button"
                      disabled={Boolean(busyLabel) || report.exportCount === 0}
                      onClick={() => void handleClearExports()}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-200"
                    >
                      <Trash2 className="h-3.5 w-3.5 text-rose-500" />
                      Xóa tệp xuất tạm
                    </button>
                  </div>
                </div>

                {/* 3. Full Offline Backup & Restore (.zip Binary Blobs) */}
                <div className="rounded-xl border border-zinc-200 p-4 space-y-3 dark:border-zinc-800">
                  <div className="flex items-center gap-2">
                    <Archive className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                    <div>
                      <h3 className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                        Sao lưu & Khôi phục toàn bộ tài liệu (.zip)
                      </h3>
                      <p className="text-[11px] text-zinc-500">
                        Đóng gói toàn bộ hồ sơ, ảnh Blob gốc/đã xử lý, kết quả OCR và chữ ký để
                        chuyển sang thiết bị khác hoặc lưu dự phòng ngoại tuyến.
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <button
                      type="button"
                      disabled={Boolean(busyLabel) || report.documentCount === 0}
                      onClick={() => void handleBackup()}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-40 transition"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Sao lưu toàn bộ (.zip)
                    </button>

                    <button
                      type="button"
                      disabled={Boolean(busyLabel)}
                      onClick={() => restoreInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-4 py-2 text-xs font-medium text-zinc-800 hover:bg-zinc-50 disabled:opacity-40 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100"
                    >
                      <Upload className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
                      Khôi phục từ tệp .zip
                    </button>

                    <input
                      ref={restoreInputRef}
                      type="file"
                      accept=".zip,application/zip"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void handleRestoreFile(f);
                        e.target.value = '';
                      }}
                    />
                  </div>
                </div>
              </>
            )
          )}
        </div>
      </div>
    </div>
  );
};

