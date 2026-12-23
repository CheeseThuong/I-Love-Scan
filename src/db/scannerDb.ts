import Dexie, { type EntityTable } from 'dexie';
import type {
  CccdPageData,
  CccdSideState,
  ExportRecord,
  ScannerDocument,
  ScannerPage,
  SignatureAsset,
  StoredBlobRecord,
} from '../types/scanner';
import { blobManager } from '../services/blobManager';
import { isBlobNotFoundError } from '../utils/errorMessages';
import { cloneToDetachedBlob } from '../utils/imageDecode';

/**
 * Runtime invariant guard: enforces Engineering Rule — ALL binary media
 * passed to IndexedDB MUST be native Blob objects, NEVER Base64 strings.
 */
function assertBlobOnly(value: unknown, fieldName: string): asserts value is Blob {
  if (!(value instanceof Blob)) {
    throw new TypeError(
      `[ScannerDB] Integrity violation: "${fieldName}" must be a Blob, received ${typeof value}. Base64 storage is strictly forbidden.`
    );
  }
}

interface PackedBinaryBlob {
  __ilsBin: true;
  bytes: Uint8Array;
  type: string;
}

function isPackedBinaryBlob(v: unknown): v is PackedBinaryBlob {
  return (
    typeof v === 'object' &&
    v !== null &&
    (v as PackedBinaryBlob).__ilsBin === true &&
    (v as PackedBinaryBlob).bytes instanceof Uint8Array
  );
}

function unpackMaybeBlob(v: unknown): Blob | null {
  if (v instanceof Blob) return v;
  if (isPackedBinaryBlob(v)) {
    const copy = new Uint8Array(v.bytes.byteLength);
    copy.set(v.bytes);
    return new Blob([copy], { type: v.type || 'image/jpeg' });
  }
  return null;
}

async function packBlobToBinary(
  blob: Blob,
  fallbackMime = 'application/octet-stream'
): Promise<PackedBinaryBlob> {
  const { bytes, type } = await cloneToDetachedBlob(blob, fallbackMime);
  return {
    __ilsBin: true,
    bytes,
    type,
  };
}

/**
 * Persisted shape of CccdSideState inside `pages` table (stores immutable blobIds,
 * never raw WebKit native Blobs).
 */
interface StoredCccdSide {
  originalBlobId: string;
  processedBlobId?: string;
  originalWidth: number;
  originalHeight: number;
  corners: CccdSideState['corners'];
  detectionMethod: CccdSideState['detectionMethod'];
  detectionConfidence: CccdSideState['detectionConfidence'];
  rotation: CccdSideState['rotation'];
  filter: CccdSideState['filter'];
  brightness: number;
  contrast: number;
  antiGlare: number;
  autoRectify: boolean;
}

interface StoredCccdPageData {
  front: StoredCccdSide;
  back: StoredCccdSide;
  layout: CccdPageData['layout'];
}

/**
 * Persisted row in `pages` store (v3).
 * Binary image bytes live exclusively in the immutable `blobs` table keyed by `blobId`,
 * preventing iOS Safari / WebKit IDB native Blob garbage-collection `NotFoundError`
 * during Dexie read-modify-write `.update()` calls.
 * Legacy v1/v2 inline fields may still exist on pre-upgrade rows and are safely hydrated/migrated.
 */
interface StoredPageRow
  extends Omit<ScannerPage, 'originalBlob' | 'processedBlob' | 'thumbnailBlob' | 'cccd'> {
  originalBlob?: Blob | PackedBinaryBlob;
  processedBlob?: Blob | PackedBinaryBlob;
  thumbnailBlob?: Blob | PackedBinaryBlob;
  cccd?: StoredCccdPageData | CccdPageData;
}

class ScannerDatabase extends Dexie {
  documents!: EntityTable<ScannerDocument, 'id'>;
  pages!: EntityTable<StoredPageRow, 'id'>;
  exports!: EntityTable<ExportRecord, 'id'>;
  signatures!: EntityTable<SignatureAsset, 'id'>;
  blobs!: EntityTable<StoredBlobRecord, 'id'>;

  constructor() {
    super('ILoveScanOfflineDB');
    this.version(1).stores({
      documents: 'id, updatedAt, createdAt, title',
      pages: 'id, documentId, order, [documentId+order], createdAt',
      exports: 'id, documentId, format, createdAt',
    });
    this.version(2).stores({
      documents: 'id, updatedAt, createdAt, title',
      pages: 'id, documentId, order, [documentId+order], createdAt',
      exports: 'id, documentId, format, createdAt',
      signatures: 'id, createdAt, kind',
    });
    this.version(3).stores({
      documents: 'id, updatedAt, createdAt, title',
      pages: 'id, documentId, order, [documentId+order], createdAt',
      exports: 'id, documentId, format, createdAt',
      signatures: 'id, createdAt, kind',
      blobs: 'id, createdAt',
    });

    // Transparently rehydrate binary-packed Blobs for exports & signatures
    this.exports.hook('reading', (obj: ExportRecord) => {
      if (obj && isPackedBinaryBlob(obj.blob)) {
        const unpacked = unpackMaybeBlob(obj.blob);
        if (unpacked) obj.blob = unpacked;
      }
      return obj;
    });
    this.signatures.hook('reading', (obj: SignatureAsset) => {
      if (obj && isPackedBinaryBlob(obj.blob)) {
        const unpacked = unpackMaybeBlob(obj.blob);
        if (unpacked) obj.blob = unpacked;
      }
      return obj;
    });
  }
}

export const scannerDb = new ScannerDatabase();

export function createId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

/**
 * Loads an immutable binary blob record from the `blobs` store by `blobId`,
 * returning an independent memory-backed Blob registered with `blobManager`.
 */
export async function loadBlobById(
  blobId: string | null | undefined,
  options?: { bypassCache?: boolean }
): Promise<Blob | null> {
  if (!blobId) return null;
  if (!options?.bypassCache) {
    const cached = blobManager.getCachedBlob(blobId);
    if (cached && cached.size > 0) return cached;
  }

  const record = await scannerDb.blobs.get(blobId);
  if (!record || !(record.bytes instanceof Uint8Array) || record.bytes.byteLength === 0) {
    return null;
  }

  const copy = new Uint8Array(record.bytes.byteLength);
  copy.set(record.bytes);
  const blob = new Blob([copy], { type: record.type || 'image/jpeg' });
  return blobManager.registerBlob(blobId, blob);
}

// Wire BlobManager automatic onError recovery directly to IndexedDB `blobs` store
blobManager.setPersistentLoader((blobId) => loadBlobById(blobId, { bypassCache: true }));

interface PreparedBlobEntry {
  record: StoredBlobRecord;
  blob: Blob;
}

async function prepareBlobEntry(
  blob: Blob,
  existingId?: string,
  fallbackMime = 'image/jpeg'
): Promise<PreparedBlobEntry> {
  assertBlobOnly(blob, 'blob');
  const { blob: detached, bytes, type } = await cloneToDetachedBlob(blob, fallbackMime);
  const id = existingId || createId('blob');
  blobManager.registerBlob(id, detached);
  return {
    record: {
      id,
      bytes,
      type,
      size: bytes.byteLength,
      createdAt: Date.now(),
    },
    blob: detached,
  };
}

function collectRowBlobIds(row: StoredPageRow): string[] {
  const ids: string[] = [];
  if (row.originalBlobId) ids.push(row.originalBlobId);
  if (row.processedBlobId) ids.push(row.processedBlobId);
  if (row.thumbnailBlobId) ids.push(row.thumbnailBlobId);
  if (row.cccd) {
    if (row.cccd.front?.originalBlobId) ids.push(row.cccd.front.originalBlobId);
    if (row.cccd.front?.processedBlobId) ids.push(row.cccd.front.processedBlobId);
    if (row.cccd.back?.originalBlobId) ids.push(row.cccd.back.originalBlobId);
    if (row.cccd.back?.processedBlobId) ids.push(row.cccd.back.processedBlobId);
  }
  return ids;
}

async function readInlineLegacyBlobSafely(raw: unknown): Promise<Blob | null> {
  const candidate = unpackMaybeBlob(raw);
  if (!candidate) return null;
  try {
    const { blob } = await cloneToDetachedBlob(candidate, candidate.type || 'image/jpeg');
    return blob;
  } catch (err) {
    if (isBlobNotFoundError(err)) {
      return null;
    }
    return null;
  }
}

/**
 * Hydrates a StoredPageRow (from `pages` store) into a live `ScannerPage`
 * with guaranteed readable, detached in-memory Blobs registered under their `blobId`s.
 *
 * Legacy resilience: if an older record is missing `originalBlobId` or its legacy
 * `originalBlob` fails to read on iOS WebKit, it automatically falls back to
 * `processedBlobId` / `processedBlob` instead of throwing `NotFoundError`.
 */
async function hydrateStoredPageRow(
  row: StoredPageRow,
  preloadedBlobs?: Map<string, Blob>
): Promise<ScannerPage> {
  const resolveById = async (blobId?: string): Promise<Blob | null> => {
    if (!blobId) return null;
    const pre = preloadedBlobs?.get(blobId);
    if (pre && pre.size > 0) return blobManager.registerBlob(blobId, pre);
    return loadBlobById(blobId);
  };

  let processedBlob =
    (await resolveById(row.processedBlobId)) ??
    (await readInlineLegacyBlobSafely(row.processedBlob));

  let originalBlob =
    (await resolveById(row.originalBlobId)) ??
    (await readInlineLegacyBlobSafely(row.originalBlob));

  let thumbnailBlob =
    (await resolveById(row.thumbnailBlobId)) ??
    (await readInlineLegacyBlobSafely(row.thumbnailBlob));

  // Automatic WebKit/legacy fallback: never throw when originalBlob is missing/evicted
  if (!originalBlob && processedBlob) {
    originalBlob = processedBlob;
  }
  if (!processedBlob && originalBlob) {
    processedBlob = originalBlob;
  }
  if (!thumbnailBlob) {
    thumbnailBlob = processedBlob ?? originalBlob;
  }

  // Last-resort valid 1x1 empty placeholder guard only if record is completely empty
  const fallbackEmpty = new Blob([new Uint8Array(0)], { type: 'image/jpeg' });
  const finalOriginal = originalBlob ?? fallbackEmpty;
  const finalProcessed = processedBlob ?? finalOriginal;
  const finalThumbnail = thumbnailBlob ?? finalProcessed;

  const originalBlobId = row.originalBlobId || (row.processedBlobId ?? undefined);
  const processedBlobId = row.processedBlobId;
  const thumbnailBlobId = row.thumbnailBlobId;

  if (originalBlobId && finalOriginal.size > 0) {
    blobManager.registerBlob(originalBlobId, finalOriginal);
  }
  if (processedBlobId && finalProcessed.size > 0) {
    blobManager.registerBlob(processedBlobId, finalProcessed);
  }
  if (thumbnailBlobId && finalThumbnail.size > 0) {
    blobManager.registerBlob(thumbnailBlobId, finalThumbnail);
  }

  let hydratedCccd: CccdPageData | undefined;
  if (row.cccd && row.cccd.front && row.cccd.back) {
    const hydrateSide = async (side: StoredCccdSide | CccdSideState): Promise<CccdSideState> => {
      const sideRaw = side as Partial<CccdSideState>;
      let sideOrig =
        (await resolveById(side.originalBlobId)) ??
        (sideRaw.originalBlob ? await readInlineLegacyBlobSafely(sideRaw.originalBlob) : null);
      let sideProc =
        (await resolveById(side.processedBlobId)) ??
        (sideRaw.processedBlob ? await readInlineLegacyBlobSafely(sideRaw.processedBlob) : null);

      if (!sideOrig) {
        sideOrig = sideProc ?? finalOriginal;
      }
      if (side.originalBlobId && sideOrig.size > 0) {
        blobManager.registerBlob(side.originalBlobId, sideOrig);
      }
      if (side.processedBlobId && sideProc && sideProc.size > 0) {
        blobManager.registerBlob(side.processedBlobId, sideProc);
      }

      return {
        originalBlobId: side.originalBlobId,
        originalBlob: sideOrig,
        processedBlobId: side.processedBlobId,
        processedBlob: sideProc ?? undefined,
        originalWidth: side.originalWidth,
        originalHeight: side.originalHeight,
        corners: [
          { ...side.corners[0] },
          { ...side.corners[1] },
          { ...side.corners[2] },
          { ...side.corners[3] },
        ],
        detectionMethod: side.detectionMethod,
        detectionConfidence: side.detectionConfidence,
        rotation: side.rotation,
        filter: side.filter,
        brightness: side.brightness,
        contrast: side.contrast,
        antiGlare: side.antiGlare,
        autoRectify: side.autoRectify,
      };
    };

    hydratedCccd = {
      front: await hydrateSide(row.cccd.front),
      back: await hydrateSide(row.cccd.back),
      layout: {
        pageWidth: row.cccd.layout?.pageWidth || 1556,
        pageHeight: row.cccd.layout?.pageHeight || 2200,
        cardAspectRatio: row.cccd.layout?.cardAspectRatio || 85.6 / 53.98,
        syncFilters: row.cccd.layout?.syncFilters ?? true,
      },
    };
  }

  const {
    originalBlob: _legacyO,
    processedBlob: _legacyP,
    thumbnailBlob: _legacyT,
    cccd: _legacyCccd,
    ...meta
  } = row;

  return {
    ...meta,
    originalBlobId,
    processedBlobId,
    thumbnailBlobId,
    originalBlob: finalOriginal,
    processedBlob: finalProcessed,
    thumbnailBlob: finalThumbnail,
    cccd: hydratedCccd,
  };
}

async function hydrateStoredPageRows(rows: StoredPageRow[]): Promise<ScannerPage[]> {
  if (rows.length === 0) return [];

  // Batch-fetch only blobIds missing from the in-memory BlobManager cache
  const missingIds = new Set<string>();
  for (const row of rows) {
    for (const id of collectRowBlobIds(row)) {
      if (!blobManager.getCachedBlob(id)) {
        missingIds.add(id);
      }
    }
  }

  const preloaded = new Map<string, Blob>();
  if (missingIds.size > 0) {
    const idsList = Array.from(missingIds);
    const records = await scannerDb.blobs.bulkGet(idsList);
    for (let i = 0; i < idsList.length; i++) {
      const rec = records[i];
      if (rec && rec.bytes instanceof Uint8Array && rec.bytes.byteLength > 0) {
        const copy = new Uint8Array(rec.bytes.byteLength);
        copy.set(rec.bytes);
        const blob = new Blob([copy], { type: rec.type || 'image/jpeg' });
        blobManager.registerBlob(rec.id, blob);
        preloaded.set(rec.id, blob);
      }
    }
  }

  return Promise.all(rows.map((row) => hydrateStoredPageRow(row, preloaded)));
}

/**
 * Resolves a guaranteed readable, detached source Blob for processing operations
 * (filters, rotate, deskew, 4-corner warp, batch apply-all).
 *
 * Priority:
 *  1. `page.originalBlobId` from IndexedDB `blobs` store / BlobManager cache
 *  2. `page.originalBlob` detached in memory
 *  3. Fallback to `page.processedBlobId` (handles legacy records missing `originalBlobId`)
 *  4. Fallback to `page.processedBlob`
 */
export async function resolvePageSourceBlob(page: ScannerPage): Promise<Blob> {
  const tryRead = async (candidate: Blob | null | undefined): Promise<Blob | null> => {
    if (!candidate || candidate.size === 0) return null;
    try {
      const { blob } = await cloneToDetachedBlob(candidate, candidate.type || 'image/jpeg');
      return blob;
    } catch {
      return null;
    }
  };

  if (page.originalBlobId) {
    const fromStore = await tryRead(await loadBlobById(page.originalBlobId));
    if (fromStore) return fromStore;
  }

  const fromOrigProp = await tryRead(page.originalBlob);
  if (fromOrigProp) return fromOrigProp;

  if (page.processedBlobId) {
    const fromProcStore = await tryRead(await loadBlobById(page.processedBlobId));
    if (fromProcStore) return fromProcStore;
  }

  const fromProcProp = await tryRead(page.processedBlob);
  if (fromProcProp) return fromProcProp;

  throw new Error(
    'Không tìm thấy dữ liệu ảnh gốc hoặc bản quét của trang này. Vui lòng nhập lại ảnh.'
  );
}

/**
 * Resolves a guaranteed readable, detached source Blob for one side (front/back) of a CCCD page.
 */
export async function resolveCccdSideSourceBlob(
  side: CccdSideState,
  pageFallback?: ScannerPage
): Promise<Blob> {
  const tryRead = async (candidate: Blob | null | undefined): Promise<Blob | null> => {
    if (!candidate || candidate.size === 0) return null;
    try {
      const { blob } = await cloneToDetachedBlob(candidate, candidate.type || 'image/jpeg');
      return blob;
    } catch {
      return null;
    }
  };

  if (side.originalBlobId) {
    const fromStore = await tryRead(await loadBlobById(side.originalBlobId));
    if (fromStore) return fromStore;
  }

  const fromProp = await tryRead(side.originalBlob);
  if (fromProp) return fromProp;

  if (side.processedBlobId) {
    const fromProcStore = await tryRead(await loadBlobById(side.processedBlobId));
    if (fromProcStore) return fromProcStore;
  }

  const fromProcProp = await tryRead(side.processedBlob);
  if (fromProcProp) return fromProcProp;

  if (pageFallback) {
    return resolvePageSourceBlob(pageFallback);
  }

  throw new Error('Không tìm thấy ảnh gốc của mặt CCCD. Vui lòng chụp hoặc tải lại ảnh.');
}

async function prepareCccdForStore(
  cccd: CccdPageData,
  existing?: StoredCccdPageData | CccdPageData
): Promise<{ stored: StoredCccdPageData; blobs: StoredBlobRecord[]; hydrated: CccdPageData }> {
  const blobRecords: StoredBlobRecord[] = [];

  const packSide = async (
    side: CccdSideState,
    prevSide?: StoredCccdSide | CccdSideState
  ): Promise<{ stored: StoredCccdSide; hydrated: CccdSideState }> => {
    let origId = side.originalBlobId;
    let origBlob = side.originalBlob;

    if (!origId || !prevSide || prevSide.originalBlobId !== origId || !(await scannerDb.blobs.get(origId))) {
      const entry = await prepareBlobEntry(side.originalBlob, origId || createId('blob'));
      origId = entry.record.id;
      origBlob = entry.blob;
      blobRecords.push(entry.record);
    } else {
      const cached = blobManager.getCachedBlob(origId);
      if (cached) origBlob = cached;
      else blobManager.registerBlob(origId, origBlob);
    }

    let procId = side.processedBlobId;
    let procBlob = side.processedBlob;
    if (procBlob && procBlob.size > 0) {
      if (!procId || !prevSide || prevSide.processedBlobId !== procId || !(await scannerDb.blobs.get(procId))) {
        const entry = await prepareBlobEntry(procBlob, procId || createId('blob'));
        procId = entry.record.id;
        procBlob = entry.blob;
        blobRecords.push(entry.record);
      } else {
        blobManager.registerBlob(procId, procBlob);
      }
    }

    const stored: StoredCccdSide = {
      originalBlobId: origId,
      processedBlobId: procId,
      originalWidth: side.originalWidth,
      originalHeight: side.originalHeight,
      corners: [
        { ...side.corners[0] },
        { ...side.corners[1] },
        { ...side.corners[2] },
        { ...side.corners[3] },
      ],
      detectionMethod: side.detectionMethod,
      detectionConfidence: side.detectionConfidence,
      rotation: side.rotation,
      filter: side.filter,
      brightness: side.brightness,
      contrast: side.contrast,
      antiGlare: side.antiGlare,
      autoRectify: side.autoRectify,
    };

    const hydrated: CccdSideState = {
      ...stored,
      originalBlob: origBlob,
      processedBlob: procBlob,
    };

    return { stored, hydrated };
  };

  const frontRes = await packSide(cccd.front, existing?.front);
  const backRes = await packSide(cccd.back, existing?.back);

  const layout = {
    pageWidth: cccd.layout?.pageWidth || 1556,
    pageHeight: cccd.layout?.pageHeight || 2200,
    cardAspectRatio: cccd.layout?.cardAspectRatio || 85.6 / 53.98,
    syncFilters: cccd.layout?.syncFilters ?? true,
  };

  return {
    stored: {
      front: frontRes.stored,
      back: backRes.stored,
      layout,
    },
    hydrated: {
      front: frontRes.hydrated,
      back: backRes.hydrated,
      layout,
    },
    blobs: blobRecords,
  };
}

async function prepareFullPageForStore(
  page: ScannerPage
): Promise<{ row: StoredPageRow; blobs: StoredBlobRecord[]; hydrated: ScannerPage }> {
  assertBlobOnly(page.originalBlob, 'page.originalBlob');
  assertBlobOnly(page.processedBlob, 'page.processedBlob');
  assertBlobOnly(page.thumbnailBlob, 'page.thumbnailBlob');

  const blobRecords: StoredBlobRecord[] = [];

  // Always clone into independent blobIds (never alias originalBlobId === processedBlobId!)
  const origEntry = await prepareBlobEntry(page.originalBlob, page.originalBlobId || createId('blob'));
  const procIdCandidate =
    page.processedBlobId && page.processedBlobId !== origEntry.record.id
      ? page.processedBlobId
      : createId('blob');
  const procEntry = await prepareBlobEntry(page.processedBlob, procIdCandidate);
  const thumbIdCandidate =
    page.thumbnailBlobId &&
    page.thumbnailBlobId !== origEntry.record.id &&
    page.thumbnailBlobId !== procEntry.record.id
      ? page.thumbnailBlobId
      : createId('blob');
  const thumbEntry = await prepareBlobEntry(page.thumbnailBlob, thumbIdCandidate);

  blobRecords.push(origEntry.record, procEntry.record, thumbEntry.record);

  let storedCccd: StoredCccdPageData | undefined;
  let hydratedCccd: CccdPageData | undefined;
  if (page.cccd) {
    const cccdRes = await prepareCccdForStore(page.cccd);
    storedCccd = cccdRes.stored;
    hydratedCccd = cccdRes.hydrated;
    blobRecords.push(...cccdRes.blobs);
  }

  const {
    originalBlob: _o,
    processedBlob: _p,
    thumbnailBlob: _t,
    cccd: _c,
    ...meta
  } = page;

  const row: StoredPageRow = {
    ...meta,
    originalBlobId: origEntry.record.id,
    processedBlobId: procEntry.record.id,
    thumbnailBlobId: thumbEntry.record.id,
    cccd: storedCccd,
  };

  const hydrated: ScannerPage = {
    ...meta,
    originalBlobId: origEntry.record.id,
    processedBlobId: procEntry.record.id,
    thumbnailBlobId: thumbEntry.record.id,
    originalBlob: origEntry.blob,
    processedBlob: procEntry.blob,
    thumbnailBlob: thumbEntry.blob,
    cccd: hydratedCccd,
  };

  return { row, blobs: blobRecords, hydrated };
}

/**
 * Deletes `candidateBlobIds` from `scannerDb.blobs` and revokes their ObjectURLs
 * ONLY when no remaining page row still references them.
 */
async function garbageCollectUnreferencedBlobIds(
  candidateBlobIds: Iterable<string>,
  options?: { revokeUrls?: boolean }
): Promise<void> {
  const uniqueCandidates = new Set(Array.from(candidateBlobIds).filter(Boolean));
  if (uniqueCandidates.size === 0) return;

  const remainingRows = await scannerDb.pages.toArray();
  const stillReferenced = new Set<string>();
  for (const row of remainingRows) {
    for (const id of collectRowBlobIds(row)) {
      stillReferenced.add(id);
    }
  }

  const toDelete: string[] = [];
  for (const id of uniqueCandidates) {
    if (!stillReferenced.has(id)) {
      toDelete.push(id);
    }
  }

  if (toDelete.length === 0) return;
  await scannerDb.blobs.bulkDelete(toDelete);
  if (options?.revokeUrls) {
    blobManager.revokeBlobIds(toDelete);
  }
}

// ==================== PUBLIC QUERY HELPERS ====================

export async function listPagesForDocument(documentId: string): Promise<ScannerPage[]> {
  const rows = await scannerDb.pages.where('documentId').equals(documentId).sortBy('order');
  return hydrateStoredPageRows(rows);
}

export async function getAllHydratedPages(): Promise<ScannerPage[]> {
  const rows = await scannerDb.pages.toArray();
  return hydrateStoredPageRows(rows);
}

export async function getHydratedPage(pageId: string): Promise<ScannerPage | null> {
  const row = await scannerDb.pages.get(pageId);
  if (!row) return null;
  return hydrateStoredPageRow(row);
}

// ==================== DOCUMENT & PAGE MUTATIONS ====================

export async function createDocument(title?: string): Promise<ScannerDocument> {
  const now = Date.now();
  const formatted = new Intl.DateTimeFormat('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(now);
  const doc: ScannerDocument = {
    id: createId('doc'),
    title: title?.trim() || `Tài liệu quét ${formatted}`,
    createdAt: now,
    updatedAt: now,
  };
  await scannerDb.documents.add(doc);
  return doc;
}

export async function renameDocument(documentId: string, title: string): Promise<void> {
  const trimmed = title.trim();
  if (!trimmed) return;
  await scannerDb.documents.update(documentId, {
    title: trimmed,
    updatedAt: Date.now(),
  });
}

export async function deleteDocument(documentId: string): Promise<void> {
  const existingRows = await scannerDb.pages.where('documentId').equals(documentId).toArray();
  const deletedBlobIds = existingRows.flatMap((row) => collectRowBlobIds(row));

  await scannerDb.transaction(
    'rw',
    scannerDb.documents,
    scannerDb.pages,
    scannerDb.exports,
    async () => {
      await scannerDb.pages.where('documentId').equals(documentId).delete();
      await scannerDb.exports.where('documentId').equals(documentId).delete();
      await scannerDb.documents.delete(documentId);
    }
  );

  await garbageCollectUnreferencedBlobIds(deletedBlobIds, { revokeUrls: true });
}

export async function addPage(page: ScannerPage): Promise<ScannerPage> {
  const { row, blobs, hydrated } = await prepareFullPageForStore(page);

  await scannerDb.transaction(
    'rw',
    scannerDb.blobs,
    scannerDb.pages,
    scannerDb.documents,
    async () => {
      if (blobs.length > 0) {
        await scannerDb.blobs.bulkPut(blobs);
      }
      await scannerDb.pages.add(row);
      await scannerDb.documents.update(page.documentId, { updatedAt: Date.now() });
    }
  );
  return hydrated;
}

export async function updatePage(
  pageId: string,
  changes: Partial<ScannerPage>
): Promise<void> {
  if (changes.originalBlob !== undefined) {
    assertBlobOnly(changes.originalBlob, 'changes.originalBlob');
  }
  if (changes.processedBlob !== undefined) {
    assertBlobOnly(changes.processedBlob, 'changes.processedBlob');
  }
  if (changes.thumbnailBlob !== undefined) {
    assertBlobOnly(changes.thumbnailBlob, 'changes.thumbnailBlob');
  }

  const existing = await scannerDb.pages.get(pageId);
  if (!existing) return;

  const newBlobRecords: StoredBlobRecord[] = [];
  const replacedPreviewBlobIds: string[] = [];

  const {
    originalBlob,
    processedBlob,
    thumbnailBlob,
    cccd,
    ...restChanges
  } = changes;

  const nextPatch: Partial<StoredPageRow> = { ...restChanges };

  if (originalBlob !== undefined) {
    const entry = await prepareBlobEntry(originalBlob, createId('blob'));
    newBlobRecords.push(entry.record);
    nextPatch.originalBlobId = entry.record.id;
    nextPatch.originalBlob = undefined;
  }

  if (processedBlob !== undefined) {
    const entry = await prepareBlobEntry(processedBlob, createId('blob'));
    newBlobRecords.push(entry.record);
    if (existing.processedBlobId && existing.processedBlobId !== existing.originalBlobId) {
      replacedPreviewBlobIds.push(existing.processedBlobId);
    }
    nextPatch.processedBlobId = entry.record.id;
    nextPatch.processedBlob = undefined;
  }

  if (thumbnailBlob !== undefined) {
    const entry = await prepareBlobEntry(thumbnailBlob, createId('blob'));
    newBlobRecords.push(entry.record);
    if (
      existing.thumbnailBlobId &&
      existing.thumbnailBlobId !== existing.originalBlobId &&
      existing.thumbnailBlobId !== existing.processedBlobId
    ) {
      replacedPreviewBlobIds.push(existing.thumbnailBlobId);
    }
    nextPatch.thumbnailBlobId = entry.record.id;
    nextPatch.thumbnailBlob = undefined;
  }

  if (cccd !== undefined) {
    const cccdRes = await prepareCccdForStore(cccd, existing.cccd);
    newBlobRecords.push(...cccdRes.blobs);
    if (
      existing.cccd?.front?.processedBlobId &&
      existing.cccd.front.processedBlobId !== cccdRes.stored.front.processedBlobId &&
      existing.cccd.front.processedBlobId !== existing.cccd.front.originalBlobId
    ) {
      replacedPreviewBlobIds.push(existing.cccd.front.processedBlobId);
    }
    if (
      existing.cccd?.back?.processedBlobId &&
      existing.cccd.back.processedBlobId !== cccdRes.stored.back.processedBlobId &&
      existing.cccd.back.processedBlobId !== existing.cccd.back.originalBlobId
    ) {
      replacedPreviewBlobIds.push(existing.cccd.back.processedBlobId);
    }
    nextPatch.cccd = cccdRes.stored;
  }

  const now = Date.now();
  await scannerDb.transaction(
    'rw',
    scannerDb.blobs,
    scannerDb.pages,
    scannerDb.documents,
    async () => {
      if (newBlobRecords.length > 0) {
        await scannerDb.blobs.bulkPut(newBlobRecords);
      }
      await scannerDb.pages.update(pageId, { ...nextPatch, updatedAt: now });
      await scannerDb.documents.update(existing.documentId, { updatedAt: now });
    }
  );

  // Clean up replaced preview bytes in IndexedDB (without revoking active tab URLs prematurely)
  if (replacedPreviewBlobIds.length > 0) {
    await garbageCollectUnreferencedBlobIds(replacedPreviewBlobIds, { revokeUrls: false });
  }
}

export async function deletePage(pageId: string): Promise<ScannerPage | null> {
  const deleted = await deletePages([pageId]);
  return deleted[0] ?? null;
}

export async function deletePages(pageIds: string[]): Promise<ScannerPage[]> {
  if (pageIds.length === 0) return [];
  const existingRows = (await scannerDb.pages.bulkGet(pageIds)).filter(
    (p): p is StoredPageRow => Boolean(p)
  );
  if (existingRows.length === 0) return [];

  // Hydrate full detached Blobs BEFORE deleting so Undo (`restorePages`) always succeeds!
  const hydratedDeleted = await hydrateStoredPageRows(existingRows);
  const candidateBlobIds = existingRows.flatMap((row) => collectRowBlobIds(row));
  const affectedDocIds = [...new Set(existingRows.map((p) => p.documentId))];

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.bulkDelete(existingRows.map((p) => p.id));
    const now = Date.now();
    for (const docId of affectedDocIds) {
      const remaining = await scannerDb.pages
        .where('documentId')
        .equals(docId)
        .sortBy('order');
      await Promise.all(
        remaining.map((p, idx) =>
          p.order !== idx ? scannerDb.pages.update(p.id, { order: idx }) : Promise.resolve()
        )
      );
      await scannerDb.documents.update(docId, { updatedAt: now });
    }
  });

  // Truly deleted pages -> remove unreferenced blobs from IndexedDB AND revoke their ObjectURLs
  await garbageCollectUnreferencedBlobIds(candidateBlobIds, { revokeUrls: true });

  return hydratedDeleted;
}

export async function duplicatePages(pageIds: string[]): Promise<ScannerPage[]> {
  if (pageIds.length === 0) return [];
  const originalRows = (await scannerDb.pages.bulkGet(pageIds))
    .filter((p): p is StoredPageRow => Boolean(p))
    .sort((a, b) => a.order - b.order);
  if (originalRows.length === 0) return [];

  const docId = originalRows[0].documentId;
  const now = Date.now();

  const allRows = await scannerDb.pages
    .where('documentId')
    .equals(docId)
    .sortBy('order');
  const hydratedAll = await hydrateStoredPageRows(allRows);
  const selectedSet = new Set(pageIds);

  const created: ScannerPage[] = [];
  const rebuiltRows: StoredPageRow[] = [];
  const newBlobs: StoredBlobRecord[] = [];

  for (let i = 0; i < hydratedAll.length; i++) {
    const hydrated = hydratedAll[i];
    const row = allRows[i];
    rebuiltRows.push(row);

    if (selectedSet.has(hydrated.id)) {
      const clonePage: ScannerPage = {
        ...hydrated,
        id: createId('pg'),
        originalBlobId: undefined,
        processedBlobId: undefined,
        thumbnailBlobId: undefined,
        corners: [
          { ...hydrated.corners[0] },
          { ...hydrated.corners[1] },
          { ...hydrated.corners[2] },
          { ...hydrated.corners[3] },
        ],
        cccd: hydrated.cccd
          ? {
              front: {
                ...hydrated.cccd.front,
                originalBlobId: createId('blob'),
                processedBlobId: hydrated.cccd.front.processedBlob ? createId('blob') : undefined,
                corners: [
                  { ...hydrated.cccd.front.corners[0] },
                  { ...hydrated.cccd.front.corners[1] },
                  { ...hydrated.cccd.front.corners[2] },
                  { ...hydrated.cccd.front.corners[3] },
                ],
              },
              back: {
                ...hydrated.cccd.back,
                originalBlobId: createId('blob'),
                processedBlobId: hydrated.cccd.back.processedBlob ? createId('blob') : undefined,
                corners: [
                  { ...hydrated.cccd.back.corners[0] },
                  { ...hydrated.cccd.back.corners[1] },
                  { ...hydrated.cccd.back.corners[2] },
                  { ...hydrated.cccd.back.corners[3] },
                ],
              },
              layout: { ...hydrated.cccd.layout },
            }
          : undefined,
        redactions: hydrated.redactions
          ? hydrated.redactions.map((r) => ({ ...r, id: createId('red') }))
          : undefined,
        annotations: hydrated.annotations
          ? hydrated.annotations.map((a) => ({ ...a, id: createId('ann') }))
          : undefined,
        createdAt: now,
        updatedAt: now,
      };

      const prepared = await prepareFullPageForStore(clonePage);
      newBlobs.push(...prepared.blobs);
      rebuiltRows.push(prepared.row);
      created.push(prepared.hydrated);
    }
  }

  const orderedRows = rebuiltRows.map((r, idx) => ({ ...r, order: idx, updatedAt: now }));

  await scannerDb.transaction(
    'rw',
    scannerDb.blobs,
    scannerDb.pages,
    scannerDb.documents,
    async () => {
      if (newBlobs.length > 0) {
        await scannerDb.blobs.bulkPut(newBlobs);
      }
      await scannerDb.pages.bulkPut(orderedRows);
      await scannerDb.documents.update(docId, { updatedAt: now });
    }
  );

  return created;
}

export async function restorePages(pagesToRestore: ScannerPage[]): Promise<void> {
  if (pagesToRestore.length === 0) return;

  const storableRows: StoredPageRow[] = [];
  const blobRecords: StoredBlobRecord[] = [];
  for (const page of pagesToRestore) {
    const prepared = await prepareFullPageForStore(page);
    storableRows.push(prepared.row);
    blobRecords.push(...prepared.blobs);
  }

  const affectedDocIds = [...new Set(pagesToRestore.map((p) => p.documentId))];
  const now = Date.now();

  await scannerDb.transaction(
    'rw',
    scannerDb.blobs,
    scannerDb.pages,
    scannerDb.documents,
    async () => {
      if (blobRecords.length > 0) {
        await scannerDb.blobs.bulkPut(blobRecords);
      }
      await scannerDb.pages.bulkPut(storableRows);
      for (const docId of affectedDocIds) {
        const allPages = await scannerDb.pages
          .where('documentId')
          .equals(docId)
          .sortBy('order');
        await Promise.all(
          allPages.map((p, idx) =>
            p.order !== idx ? scannerDb.pages.update(p.id, { order: idx }) : Promise.resolve()
          )
        );
        await scannerDb.documents.update(docId, { updatedAt: now });
      }
    }
  );
}

export async function reorderPages(
  documentId: string,
  orderedPageIds: string[]
): Promise<void> {
  const now = Date.now();
  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await Promise.all(
      orderedPageIds.map((id, idx) =>
        scannerDb.pages.update(id, { order: idx, updatedAt: now })
      )
    );
    await scannerDb.documents.update(documentId, { updatedAt: now });
  });
}

export async function saveExportRecord(record: ExportRecord): Promise<ExportRecord> {
  assertBlobOnly(record.blob, 'record.blob');
  const packed = await packBlobToBinary(record.blob, record.blob.type || 'application/pdf');
  await scannerDb.exports.add({ ...record, blob: packed as unknown as Blob });
  return record;
}

export async function deleteExportRecord(exportId: string): Promise<void> {
  await scannerDb.exports.delete(exportId);
}

export async function saveSignatureAsset(asset: SignatureAsset): Promise<SignatureAsset> {
  assertBlobOnly(asset.blob, 'signature.blob');
  const packed = await packBlobToBinary(asset.blob, asset.blob.type || 'image/png');
  await scannerDb.signatures.put({ ...asset, blob: packed as unknown as Blob });
  return asset;
}

export async function deleteSignatureAsset(signatureId: string): Promise<void> {
  await scannerDb.signatures.delete(signatureId);
}

export async function getNextPageOrder(documentId: string): Promise<number> {
  const count = await scannerDb.pages.where('documentId').equals(documentId).count();
  return count;
}

export async function getStorageStats(): Promise<{
  documentCount: number;
  pageCount: number;
  exportCount: number;
  signatureCount: number;
  totalBytes: number;
}> {
  const [documentCount, pages, blobsList, exportsList, signatures] = await Promise.all([
    scannerDb.documents.count(),
    scannerDb.pages.toArray(),
    scannerDb.blobs.toArray(),
    scannerDb.exports.toArray(),
    scannerDb.signatures.toArray(),
  ]);

  let totalBytes = 0;
  for (const b of blobsList) {
    totalBytes += b.size ?? b.bytes?.byteLength ?? 0;
  }
  // Include any legacy inline page blobs not yet migrated into `blobs` store
  for (const p of pages) {
    if (!p.originalBlobId && p.originalBlob) {
      totalBytes +=
        p.originalBlob instanceof Blob
          ? p.originalBlob.size
          : isPackedBinaryBlob(p.originalBlob)
            ? p.originalBlob.bytes.byteLength
            : 0;
    }
    if (!p.processedBlobId && p.processedBlob) {
      totalBytes +=
        p.processedBlob instanceof Blob
          ? p.processedBlob.size
          : isPackedBinaryBlob(p.processedBlob)
            ? p.processedBlob.bytes.byteLength
            : 0;
    }
    if (!p.thumbnailBlobId && p.thumbnailBlob) {
      totalBytes +=
        p.thumbnailBlob instanceof Blob
          ? p.thumbnailBlob.size
          : isPackedBinaryBlob(p.thumbnailBlob)
            ? p.thumbnailBlob.bytes.byteLength
            : 0;
    }
  }
  for (const e of exportsList) {
    totalBytes += e.blob?.size ?? 0;
  }
  for (const s of signatures) {
    totalBytes += s.blob?.size ?? 0;
  }
  return {
    documentCount,
    pageCount: pages.length,
    exportCount: exportsList.length,
    signatureCount: signatures.length,
    totalBytes,
  };
}
