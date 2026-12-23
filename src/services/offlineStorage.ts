import {
  getAllHydratedPages,
  restorePages,
  saveSignatureAsset,
  scannerDb,
} from '../db/scannerDb';
import type {
  CccdPageData,
  ScannerDocument,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';

export const OCR_TESSDATA_CACHE_NAME = 'scanner-ocr-tessdata-v1';
export const OCR_ONNX_CACHE_NAME = 'scanner-ocr-onnx-v1';

export interface OcrPackCacheStatus {
  code: 'vie' | 'eng' | 'paddle-onnx';
  label: string;
  cached: boolean;
  bytes: number;
}

export interface OfflineStorageReport {
  browserUsageBytes: number | null;
  browserQuotaBytes: number | null;
  documentCount: number;
  pageCount: number;
  pagesBytes: number;
  exportCount: number;
  exportsBytes: number;
  signatureCount: number;
  signaturesBytes: number;
  indexedDbTotalBytes: number;
  cacheNames: Array<{ name: string; entries: number; bytes: number }>;
  appCacheBytes: number;
  ocrCacheBytes: number;
  ocrPacks: OcrPackCacheStatus[];
}

interface BackupManifestCccdSide extends Omit<CccdPageData['front'], 'originalBlob' | 'processedBlob'> {
  originalPath: string;
  originalType: string;
  processedPath?: string;
  processedType?: string;
}

interface BackupManifestPage extends Omit<
  ScannerPage,
  'originalBlob' | 'processedBlob' | 'thumbnailBlob' | 'cccd'
> {
  originalPath: string;
  originalType: string;
  processedPath: string;
  processedType: string;
  thumbnailPath: string;
  thumbnailType: string;
  cccd?: {
    front: BackupManifestCccdSide;
    back: BackupManifestCccdSide;
    layout: CccdPageData['layout'];
  };
}

interface BackupManifestSignature extends Omit<SignatureAsset, 'blob'> {
  blobPath: string;
  blobType: string;
}

interface BackupManifest {
  format: 'i-love-scan-backup';
  schemaVersion: 1;
  exportedAt: number;
  documents: ScannerDocument[];
  pages: BackupManifestPage[];
  signatures: BackupManifestSignature[];
}

async function estimateCacheEntryBytes(res: Response): Promise<number> {
  const lenHeader = res.headers.get('content-length');
  if (lenHeader) {
    const parsed = Number(lenHeader);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  try {
    const blob = await res.clone().blob();
    return blob.size;
  } catch {
    return 0;
  }
}

export async function getDetailedStorageReport(): Promise<OfflineStorageReport> {
  const [estimate, documents, pageCount, blobsList, exportsList, signatures] = await Promise.all([
    typeof navigator !== 'undefined' && navigator.storage?.estimate
      ? navigator.storage.estimate().catch(() => null)
      : Promise.resolve(null),
    scannerDb.documents.count(),
    scannerDb.pages.count(),
    scannerDb.blobs.toArray(),
    scannerDb.exports.toArray(),
    scannerDb.signatures.toArray(),
  ]);

  let pagesBytes = 0;
  for (const b of blobsList) {
    pagesBytes += b.size ?? b.bytes?.byteLength ?? 0;
  }

  let exportsBytes = 0;
  for (const e of exportsList) {
    exportsBytes += e.blob?.size ?? 0;
  }

  let signaturesBytes = 0;
  for (const s of signatures) {
    signaturesBytes += s.blob?.size ?? 0;
  }

  const ocrPacks: OcrPackCacheStatus[] = [
    { code: 'vie', label: 'Tiếng Việt (vie.traineddata.gz)', cached: false, bytes: 0 },
    { code: 'eng', label: 'English (eng.traineddata.gz)', cached: false, bytes: 0 },
    { code: 'paddle-onnx', label: 'Pro ONNX Tiếng Việt (det + rec INT8)', cached: false, bytes: 0 },
  ];

  const cacheNames: Array<{ name: string; entries: number; bytes: number }> = [];
  let appCacheBytes = 0;
  let ocrCacheBytes = 0;

  if (typeof caches !== 'undefined') {
    const keys = await caches.keys();
    for (const name of keys) {
      const cache = await caches.open(name);
      const reqs = await cache.keys();
      let bucketBytes = 0;

      for (const req of reqs) {
        const res = await cache.match(req);
        if (!res) continue;
        const sz = await estimateCacheEntryBytes(res);
        bucketBytes += sz;

        if (name === OCR_TESSDATA_CACHE_NAME || req.url.includes('/tessdata/')) {
          for (const pack of ocrPacks) {
            if (pack.code !== 'paddle-onnx' && req.url.includes(`${pack.code}.traineddata.gz`)) {
              pack.cached = true;
              pack.bytes = sz;
            }
          }
        } else if (name === OCR_ONNX_CACHE_NAME || req.url.includes('/models/ocr/')) {
          const onnxPack = ocrPacks.find((p) => p.code === 'paddle-onnx');
          if (onnxPack) {
            onnxPack.cached = true;
            onnxPack.bytes += sz;
          }
        }
      }

      cacheNames.push({ name, entries: reqs.length, bytes: bucketBytes });
      if (name === OCR_TESSDATA_CACHE_NAME || name === OCR_ONNX_CACHE_NAME) {
        ocrCacheBytes += bucketBytes;
      } else {
        appCacheBytes += bucketBytes;
      }
    }
  }

  return {
    browserUsageBytes: typeof estimate?.usage === 'number' ? estimate.usage : null,
    browserQuotaBytes: typeof estimate?.quota === 'number' ? estimate.quota : null,
    documentCount: documents,
    pageCount,
    pagesBytes,
    exportCount: exportsList.length,
    exportsBytes,
    signatureCount: signatures.length,
    signaturesBytes,
    indexedDbTotalBytes: pagesBytes + exportsBytes + signaturesBytes,
    cacheNames,
    appCacheBytes,
    ocrCacheBytes,
    ocrPacks,
  };
}

/**
 * Clears cached export outputs (generated PDFs/DOCX/ZIPs in IndexedDB) without
 * touching scanned documents, pages, or saved signatures.
 */
export async function clearExportHistoryCache(): Promise<{
  deletedExports: number;
  freedBytes: number;
}> {
  const allExports = await scannerDb.exports.toArray();
  const freedBytes = allExports.reduce((sum, item) => sum + (item.blob?.size ?? 0), 0);
  await scannerDb.exports.clear();
  return { deletedExports: allExports.length, freedBytes };
}

/**
 * Clears lazy-loaded OCR language packs (`scanner-ocr-tessdata-v1` & `scanner-ocr-onnx-v1`).
 * Packs will automatically re-download and cache on the next OCR run.
 */
export async function clearOcrLanguageCache(): Promise<boolean> {
  if (typeof caches === 'undefined') return false;
  const [delTess, delOnnx] = await Promise.all([
    caches.delete(OCR_TESSDATA_CACHE_NAME),
    caches.delete(OCR_ONNX_CACHE_NAME),
  ]);
  return delTess || delOnnx;
}

function extForMime(mime: string): string {
  if (mime.includes('png')) return 'png';
  if (mime.includes('webp')) return 'webp';
  return 'jpg';
}

/**
 * Exports all IndexedDB documents, pages (native binary Blobs — ZERO Base64),
 * dual-side CCCD originals, and signature PNGs into a portable offline backup .zip archive.
 */
export async function createOfflineBackupZip(
  onProgress?: (status: string, progress: number) => void
): Promise<{ blob: Blob; fileName: string; documentCount: number; pageCount: number }> {
  onProgress?.('Đang đọc dữ liệu tài liệu từ IndexedDB...', 0.05);
  const [documents, pages, signatures] = await Promise.all([
    scannerDb.documents.toArray(),
    getAllHydratedPages(),
    scannerDb.signatures.toArray(),
  ]);

  const { default: JSZip } = await import('jszip');
  const zip = new JSZip();

  const manifestPages: BackupManifestPage[] = [];
  const totalItems = Math.max(1, pages.length + signatures.length);
  let done = 0;

  for (const page of pages) {
    const origExt = extForMime(page.originalBlob.type);
    const procExt = extForMime(page.processedBlob.type);
    const thumbExt = extForMime(page.thumbnailBlob.type);

    const originalPath = `blobs/pages/${page.id}-orig.${origExt}`;
    const processedPath = `blobs/pages/${page.id}-proc.${procExt}`;
    const thumbnailPath = `blobs/pages/${page.id}-thumb.${thumbExt}`;

    zip.file(originalPath, page.originalBlob);
    zip.file(processedPath, page.processedBlob);
    zip.file(thumbnailPath, page.thumbnailBlob);

    let manifestCccd: BackupManifestPage['cccd'];
    if (page.cccd) {
      const packSide = (
        sideKey: 'front' | 'back',
        side: CccdPageData['front']
      ): BackupManifestCccdSide => {
        const sOrigExt = extForMime(side.originalBlob.type);
        const sOrigPath = `blobs/pages/${page.id}-cccd-${sideKey}-orig.${sOrigExt}`;
        zip.file(sOrigPath, side.originalBlob);

        let sProcPath: string | undefined;
        let sProcType: string | undefined;
        if (side.processedBlob && side.processedBlob.size > 0) {
          const sProcExt = extForMime(side.processedBlob.type);
          sProcPath = `blobs/pages/${page.id}-cccd-${sideKey}-proc.${sProcExt}`;
          sProcType = side.processedBlob.type || 'image/jpeg';
          zip.file(sProcPath, side.processedBlob);
        }

        const { originalBlob: _so, processedBlob: _sp, ...sideMeta } = side;
        return {
          ...sideMeta,
          originalPath: sOrigPath,
          originalType: side.originalBlob.type || 'image/jpeg',
          processedPath: sProcPath,
          processedType: sProcType,
        };
      };

      manifestCccd = {
        front: packSide('front', page.cccd.front),
        back: packSide('back', page.cccd.back),
        layout: page.cccd.layout,
      };
    }

    const { originalBlob, processedBlob, thumbnailBlob, cccd: _cccd, ...meta } = page;
    manifestPages.push({
      ...meta,
      originalPath,
      originalType: originalBlob.type || 'image/jpeg',
      processedPath,
      processedType: processedBlob.type || 'image/jpeg',
      thumbnailPath,
      thumbnailType: thumbnailBlob.type || 'image/jpeg',
      cccd: manifestCccd,
    });

    done++;
    onProgress?.(
      `Đang đóng gói trang ${done}/${pages.length}...`,
      0.1 + (done / totalItems) * 0.55
    );
  }

  const manifestSignatures: BackupManifestSignature[] = [];
  for (const sig of signatures) {
    const ext = extForMime(sig.blob.type);
    const blobPath = `blobs/signatures/${sig.id}.${ext}`;
    zip.file(blobPath, sig.blob);

    const { blob, ...meta } = sig;
    manifestSignatures.push({
      ...meta,
      blobPath,
      blobType: blob.type || 'image/png',
    });

    done++;
    onProgress?.('Đang đóng gói chữ ký & con dấu...', 0.1 + (done / totalItems) * 0.55);
  }

  const manifest: BackupManifest = {
    format: 'i-love-scan-backup',
    schemaVersion: 1,
    exportedAt: Date.now(),
    documents,
    pages: manifestPages,
    signatures: manifestSignatures,
  };
  zip.file('manifest.json', JSON.stringify(manifest, null, 2));

  onProgress?.('Đang nén tệp sao lưu .zip...', 0.72);
  const blob = await zip.generateAsync(
    {
      type: 'blob',
      compression: 'DEFLATE',
      compressionOptions: { level: 5 },
    },
    (meta) => {
      onProgress?.(
        `Đang nén tệp sao lưu (${Math.round(meta.percent)}%)...`,
        0.72 + (meta.percent / 100) * 0.26
      );
    }
  );

  const now = new Date();
  const stamp = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
  return {
    blob,
    fileName: `i-love-scan-backup-${stamp}.zip`,
    documentCount: documents.length,
    pageCount: pages.length,
  };
}

/**
 * Restores documents, native binary page Blobs, dual-side CCCD originals, and signatures
 * from an I Love Scan `.zip` backup archive into Dexie IndexedDB (v3 immutable blobs store).
 */
export async function restoreOfflineBackupZip(
  file: Blob,
  onProgress?: (status: string, progress: number) => void
): Promise<{ documentCount: number; pageCount: number; signatureCount: number }> {
  onProgress?.('Đang giải nén tệp sao lưu...', 0.08);
  const { default: JSZip } = await import('jszip');
  const zip = await JSZip.loadAsync(file);

  const manifestFile = zip.file('manifest.json');
  if (!manifestFile) {
    throw new Error('Tệp .zip không phải bản sao lưu hợp lệ của I Love Scan (thiếu manifest.json).');
  }

  const manifest = JSON.parse(await manifestFile.async('string')) as BackupManifest;
  if (manifest.format !== 'i-love-scan-backup') {
    throw new Error('Định dạng tệp sao lưu không tương thích.');
  }

  const restoredPages: ScannerPage[] = [];
  const total = Math.max(1, manifest.pages.length + manifest.signatures.length);
  let idx = 0;

  for (const p of manifest.pages) {
    const origEntry = zip.file(p.originalPath);
    const procEntry = zip.file(p.processedPath);
    const thumbEntry = zip.file(p.thumbnailPath);
    if (!origEntry || !procEntry || !thumbEntry) {
      throw new Error(`Thiếu dữ liệu ảnh nhị phân cho trang ${p.id} trong bản sao lưu.`);
    }

    const [origBuf, procBuf, thumbBuf] = await Promise.all([
      origEntry.async('arraybuffer'),
      procEntry.async('arraybuffer'),
      thumbEntry.async('arraybuffer'),
    ]);

    let restoredCccd: CccdPageData | undefined;
    if (p.cccd?.front && p.cccd?.back) {
      const unpackSide = async (
        side: BackupManifestCccdSide
      ): Promise<CccdPageData['front']> => {
        const sOrigEntry = zip.file(side.originalPath);
        const sOrigBuf = sOrigEntry ? await sOrigEntry.async('arraybuffer') : origBuf;
        const sProcEntry = side.processedPath ? zip.file(side.processedPath) : null;
        const sProcBuf = sProcEntry ? await sProcEntry.async('arraybuffer') : null;
        const {
          originalPath: _sop,
          originalType: sOrigType,
          processedPath: _spp,
          processedType: sProcType,
          ...sideRest
        } = side;
        return {
          ...sideRest,
          originalBlob: new Blob([sOrigBuf], { type: sOrigType || 'image/jpeg' }),
          processedBlob: sProcBuf
            ? new Blob([sProcBuf], { type: sProcType || 'image/jpeg' })
            : undefined,
        };
      };

      restoredCccd = {
        front: await unpackSide(p.cccd.front),
        back: await unpackSide(p.cccd.back),
        layout: p.cccd.layout,
      };
    }

    const {
      originalPath: _op,
      originalType,
      processedPath: _pp,
      processedType,
      thumbnailPath: _tp,
      thumbnailType,
      cccd: _mc,
      ...rest
    } = p;

    restoredPages.push({
      ...rest,
      originalBlob: new Blob([origBuf], { type: originalType || 'image/jpeg' }),
      processedBlob: new Blob([procBuf], { type: processedType || 'image/jpeg' }),
      thumbnailBlob: new Blob([thumbBuf], { type: thumbnailType || 'image/jpeg' }),
      cccd: restoredCccd,
    });

    idx++;
    onProgress?.(
      `Đang khôi phục trang ${idx}/${manifest.pages.length}...`,
      0.15 + (idx / total) * 0.65
    );
  }

  const restoredSignatures: SignatureAsset[] = [];
  for (const s of manifest.signatures ?? []) {
    const entry = zip.file(s.blobPath);
    if (!entry) continue;
    const buf = await entry.async('arraybuffer');
    const { blobPath: _bp, blobType, ...rest } = s;
    restoredSignatures.push({
      ...rest,
      blob: new Blob([buf], { type: blobType || 'image/png' }),
    });
    idx++;
  }

  onProgress?.('Đang lưu vào IndexedDB (Blob)...', 0.88);
  if (manifest.documents.length > 0) {
    await scannerDb.documents.bulkPut(manifest.documents);
  }
  if (restoredPages.length > 0) {
    await restorePages(restoredPages);
  }
  for (const sig of restoredSignatures) {
    await saveSignatureAsset(sig);
  }

  onProgress?.('Khôi phục hoàn tất!', 1);
  return {
    documentCount: manifest.documents.length,
    pageCount: restoredPages.length,
    signatureCount: restoredSignatures.length,
  };
}

