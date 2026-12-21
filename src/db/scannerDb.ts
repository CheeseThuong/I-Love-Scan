import Dexie, { type EntityTable } from 'dexie';
import type {
  ExportRecord,
  ScannerDocument,
  ScannerPage,
  SignatureAsset,
} from '../types/scanner';

/**
 * Runtime invariant guard: enforces Engineering Rule — ALL binary media
 * in IndexedDB MUST be stored as native Blob objects, NEVER Base64 strings.
 */
function assertBlobOnly(value: unknown, fieldName: string): asserts value is Blob {
  if (!(value instanceof Blob)) {
    throw new TypeError(
      `[ScannerDB] Integrity violation: "${fieldName}" must be a Blob, received ${typeof value}. Base64 storage is strictly forbidden.`
    );
  }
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

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.add(page);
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

  const now = Date.now();
  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.update(pageId, { ...changes, updatedAt: now });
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

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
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

    await scannerDb.pages.bulkPut(
      rebuilt.map((p, idx) => ({ ...p, order: idx, updatedAt: now }))
    );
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

  const affectedDocIds = [...new Set(pagesToRestore.map((p) => p.documentId))];
  const now = Date.now();

  await scannerDb.transaction('rw', scannerDb.pages, scannerDb.documents, async () => {
    await scannerDb.pages.bulkPut(pagesToRestore);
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
  await scannerDb.exports.add(record);
  return record;
}

export async function deleteExportRecord(exportId: string): Promise<void> {
  await scannerDb.exports.delete(exportId);
}

export async function saveSignatureAsset(asset: SignatureAsset): Promise<SignatureAsset> {
  assertBlobOnly(asset.blob, 'signature.blob');
  await scannerDb.signatures.put(asset);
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
