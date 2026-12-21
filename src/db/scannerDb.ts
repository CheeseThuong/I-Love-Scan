import Dexie, { type EntityTable } from 'dexie';
import type {
  ExportRecord,
  ScannerDocument,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';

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

function unpackMaybeBlob(v: unknown): Blob {
  if (v instanceof Blob) return v;
  if (isPackedBinaryBlob(v)) {
    return new Blob([v.bytes as BlobPart], { type: v.type || 'application/octet-stream' });
  }
  return v as Blob;
}

let idbBlobSupportPromise: Promise<boolean> | null = null;

/**
 * Probes whether IndexedDB supports storing Blob objects directly.
 * Standard browsers return true (native Blob storage). WebKit ephemeral / Safari
 * Private Mode rejects Blob puts with `UnknownError: Error preparing Blob/File data`;
 * in that mode we transparently store raw binary `Uint8Array` (zero Base64) and
 * rehydrate back into true `Blob` instances inside Dexie `reading` hooks.
 */
function supportsNativeIdbBlob(): Promise<boolean> {
  if (idbBlobSupportPromise) return idbBlobSupportPromise;
  if (typeof indexedDB === 'undefined') {
    idbBlobSupportPromise = Promise.resolve(true);
    return idbBlobSupportPromise;
  }
  idbBlobSupportPromise = new Promise<boolean>((resolve) => {
    try {
      const req = indexedDB.open('ILoveScanBlobProbe', 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains('p')) {
          req.result.createObjectStore('p');
        }
      };
      req.onerror = () => resolve(false);
      req.onsuccess = () => {
        const db = req.result;
        try {
          const tx = db.transaction('p', 'readwrite');
          const putReq = tx.objectStore('p').put(
            new Blob([new Uint8Array([1, 2, 3, 4])], { type: 'application/octet-stream' }),
            'k'
          );
          tx.oncomplete = () => {
            db.close();
            resolve(true);
          };
          tx.onerror = () => {
            db.close();
            resolve(false);
          };
          putReq.onerror = () => {
            db.close();
            resolve(false);
          };
        } catch {
          db.close();
          resolve(false);
        }
      };
    } catch {
      resolve(false);
    }
  });
  return idbBlobSupportPromise;
}

async function prepareBlobForStore(blob: Blob): Promise<Blob | PackedBinaryBlob> {
  if (await supportsNativeIdbBlob()) return blob;
  const buf = await blob.arrayBuffer();
  return {
    __ilsBin: true,
    bytes: new Uint8Array(buf),
    type: blob.type || 'application/octet-stream',
  };
}

async function preparePageForStore(page: ScannerPage): Promise<ScannerPage> {
  if (await supportsNativeIdbBlob()) return page;
  const [originalBlob, processedBlob, thumbnailBlob] = await Promise.all([
    prepareBlobForStore(page.originalBlob),
    prepareBlobForStore(page.processedBlob),
    prepareBlobForStore(page.thumbnailBlob),
  ]);
  return {
    ...page,
    originalBlob: originalBlob as unknown as Blob,
    processedBlob: processedBlob as unknown as Blob,
    thumbnailBlob: thumbnailBlob as unknown as Blob,
  };
}

async function preparePageChangesForStore(
  changes: Partial<ScannerPage>
): Promise<Partial<ScannerPage>> {
  if (await supportsNativeIdbBlob()) return changes;
  const next: Partial<ScannerPage> = { ...changes };
  if (changes.originalBlob) {
    next.originalBlob = (await prepareBlobForStore(changes.originalBlob)) as unknown as Blob;
  }
  if (changes.processedBlob) {
    next.processedBlob = (await prepareBlobForStore(changes.processedBlob)) as unknown as Blob;
  }
  if (changes.thumbnailBlob) {
    next.thumbnailBlob = (await prepareBlobForStore(changes.thumbnailBlob)) as unknown as Blob;
  }
  return next;
}

class ScannerDatabase extends Dexie {
  documents!: EntityTable<ScannerDocument, 'id'>;
  pages!: EntityTable<ScannerPage, 'id'>;
  exports!: EntityTable<ExportRecord, 'id'>;
  signatures!: EntityTable<SignatureAsset, 'id'>;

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

    // Transparently rehydrate binary-packed Blobs on WebKit Private Mode reads
    this.pages.hook('reading', (obj: ScannerPage) => {
      if (!obj) return obj;
      if (isPackedBinaryBlob(obj.originalBlob)) obj.originalBlob = unpackMaybeBlob(obj.originalBlob);
      if (isPackedBinaryBlob(obj.processedBlob)) obj.processedBlob = unpackMaybeBlob(obj.processedBlob);
      if (isPackedBinaryBlob(obj.thumbnailBlob)) obj.thumbnailBlob = unpackMaybeBlob(obj.thumbnailBlob);
      return obj;
    });
    this.exports.hook('reading', (obj: ExportRecord) => {
      if (obj && isPackedBinaryBlob(obj.blob)) obj.blob = unpackMaybeBlob(obj.blob);
      return obj;
    });
    this.signatures.hook('reading', (obj: SignatureAsset) => {
      if (obj && isPackedBinaryBlob(obj.blob)) obj.blob = unpackMaybeBlob(obj.blob);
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
}

export async function addPage(page: ScannerPage): Promise<ScannerPage> {
  assertBlobOnly(page.originalBlob, 'page.originalBlob');
  assertBlobOnly(page.processedBlob, 'page.processedBlob');
  assertBlobOnly(page.thumbnailBlob, 'page.thumbnailBlob');

  const storable = await preparePageForStore(page);
  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.add(storable);
    await scannerDb.documents.update(page.documentId, { updatedAt: Date.now() });
  });
  return page;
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

  const storableChanges = await preparePageChangesForStore(changes);
  const now = Date.now();
  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.update(pageId, { ...storableChanges, updatedAt: now });
    await scannerDb.documents.update(existing.documentId, { updatedAt: now });
  });
}

export async function deletePage(pageId: string): Promise<ScannerPage | null> {
  const deleted = await deletePages([pageId]);
  return deleted[0] ?? null;
}

export async function deletePages(pageIds: string[]): Promise<ScannerPage[]> {
  if (pageIds.length === 0) return [];
  const existingPages = (await scannerDb.pages.bulkGet(pageIds)).filter(
    (p): p is ScannerPage => Boolean(p)
  );
  if (existingPages.length === 0) return [];

  const affectedDocIds = [...new Set(existingPages.map((p) => p.documentId))];

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.bulkDelete(existingPages.map((p) => p.id));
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

  return existingPages;
}

export async function duplicatePages(pageIds: string[]): Promise<ScannerPage[]> {
  if (pageIds.length === 0) return [];
  const originals = (await scannerDb.pages.bulkGet(pageIds))
    .filter((p): p is ScannerPage => Boolean(p))
    .sort((a, b) => a.order - b.order);
  if (originals.length === 0) return [];

  const docId = originals[0].documentId;
  const created: ScannerPage[] = [];
  const now = Date.now();

  const allPages = await scannerDb.pages
    .where('documentId')
    .equals(docId)
    .sortBy('order');
  const selectedSet = new Set(pageIds);
  const rebuilt: ScannerPage[] = [];

  for (const p of allPages) {
    rebuilt.push(p);
    if (selectedSet.has(p.id)) {
      const clone: ScannerPage = {
        ...p,
        id: createId('pg'),
        corners: [
          { ...p.corners[0] },
          { ...p.corners[1] },
          { ...p.corners[2] },
          { ...p.corners[3] },
        ],
        redactions: p.redactions ? p.redactions.map((r) => ({ ...r, id: createId('red') })) : undefined,
        annotations: p.annotations ? p.annotations.map((a) => ({ ...a, id: createId('ann') })) : undefined,
        createdAt: now,
        updatedAt: now,
      };
      assertBlobOnly(clone.originalBlob, 'duplicate.originalBlob');
      assertBlobOnly(clone.processedBlob, 'duplicate.processedBlob');
      assertBlobOnly(clone.thumbnailBlob, 'duplicate.thumbnailBlob');
      created.push(clone);
      rebuilt.push(clone);
    }
  }

  const storableRebuilt = await Promise.all(
    rebuilt.map((p, idx) => preparePageForStore({ ...p, order: idx, updatedAt: now }))
  );

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.bulkPut(storableRebuilt);
    await scannerDb.documents.update(docId, { updatedAt: now });
  });

  return created;
}

export async function restorePages(pagesToRestore: ScannerPage[]): Promise<void> {
  if (pagesToRestore.length === 0) return;
  for (const page of pagesToRestore) {
    assertBlobOnly(page.originalBlob, 'restore.originalBlob');
    assertBlobOnly(page.processedBlob, 'restore.processedBlob');
    assertBlobOnly(page.thumbnailBlob, 'restore.thumbnailBlob');
  }

  const storablePages = await Promise.all(pagesToRestore.map((p) => preparePageForStore(p)));
  const affectedDocIds = [...new Set(pagesToRestore.map((p) => p.documentId))];
  const now = Date.now();

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.bulkPut(storablePages);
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
  });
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
  const storableBlob = await prepareBlobForStore(record.blob);
  await scannerDb.exports.add({ ...record, blob: storableBlob as unknown as Blob });
  return record;
}

export async function deleteExportRecord(exportId: string): Promise<void> {
  await scannerDb.exports.delete(exportId);
}

export async function saveSignatureAsset(asset: SignatureAsset): Promise<SignatureAsset> {
  assertBlobOnly(asset.blob, 'signature.blob');
  const storableBlob = await prepareBlobForStore(asset.blob);
  await scannerDb.signatures.put({ ...asset, blob: storableBlob as unknown as Blob });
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
  const [documentCount, pages, exportsList, signatures] = await Promise.all([
    scannerDb.documents.count(),
    scannerDb.pages.toArray(),
    scannerDb.exports.toArray(),
    scannerDb.signatures.toArray(),
  ]);
  let totalBytes = 0;
  for (const p of pages) {
    totalBytes +=
      (p.originalBlob?.size ?? 0) +
      (p.processedBlob?.size ?? 0) +
      (p.thumbnailBlob?.size ?? 0);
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
