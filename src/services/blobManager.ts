/**
 * Centralized WebKit-Safe Blob & ObjectURL Lifecycle Manager.
 *
 * Solves iOS Safari / WebKit `NotFoundError: The object can not be found here.`
 * and broken `<img>` flashes when switching tabs (`4 Góc` / `Bộ lọc` / `Tinh chỉnh` / `Xoay`)
 * or switching CCCD modes (`Mặt trước` / `Mặt sau` / `Trang ghép A4`):
 *
 *  - Every persisted binary asset has an immutable `blobId`.
 *  - Object URLs are cached strictly by `blobId` and reused across renders and tab switches.
 *  - `URL.revokeObjectURL()` is ONLY called when a page/document is truly deleted,
 *    an orphaned blob is evicted, or the entire session ends — NEVER on tab switch or unmount.
 */

export interface BlobUrlStats {
  cachedBlobs: number;
  activeUrls: number;
  totalCreated: number;
  totalRevoked: number;
}

export class BlobManager {
  private readonly blobById = new Map<string, Blob>();
  private readonly urlByBlobId = new Map<string, string>();
  private readonly idByBlob = new WeakMap<Blob, string>();
  private readonly ephemeralUrls = new Set<string>();
  private totalCreated = 0;
  private totalRevoked = 0;
  private reloadLoader: ((blobId: string) => Promise<Blob | null>) | null = null;

  /** Registers an IndexedDB reload callback used for automatic onError recovery on iOS Safari */
  setPersistentLoader(loader: (blobId: string) => Promise<Blob | null>): void {
    this.reloadLoader = loader;
  }

  /** Associates a detached Blob instance with its immutable blobId */
  registerBlob(blobId: string, blob: Blob): Blob {
    if (!blobId) return blob;
    this.blobById.set(blobId, blob);
    this.idByBlob.set(blob, blobId);
    return blob;
  }

  getBlobId(blob: Blob | null | undefined): string | null {
    if (!blob) return null;
    return this.idByBlob.get(blob) ?? null;
  }

  getCachedBlob(blobId: string | null | undefined): Blob | null {
    if (!blobId) return null;
    return this.blobById.get(blobId) ?? null;
  }

  /**
   * Returns a stable, cached ObjectURL for a `blobId`.
   * Reuses the existing URL across tab switches and re-renders; never revokes on unmount.
   */
  getOrCreateObjectUrl(blobId: string, blob: Blob): string {
    this.registerBlob(blobId, blob);
    const existing = this.urlByBlobId.get(blobId);
    if (existing) return existing;

    const url = URL.createObjectURL(blob);
    this.urlByBlobId.set(blobId, url);
    this.totalCreated += 1;
    return url;
  }

  /**
   * Resolves an ObjectURL for any Blob. If the Blob is registered under a `blobId`
   * (or `explicitBlobId` is passed), returns a persistent cached URL managed by `blobId`.
   * Otherwise returns an untracked ephemeral ObjectURL that the caller owns.
   */
  acquireUrl(
    blob: Blob,
    explicitBlobId?: string | null
  ): { url: string; blobId: string | null; persistent: boolean } {
    const resolvedId = explicitBlobId || this.idByBlob.get(blob) || null;
    if (resolvedId) {
      return {
        url: this.getOrCreateObjectUrl(resolvedId, blob),
        blobId: resolvedId,
        persistent: true,
      };
    }

    const url = URL.createObjectURL(blob);
    this.ephemeralUrls.add(url);
    this.totalCreated += 1;
    return { url, blobId: null, persistent: false };
  }

  /** Revokes an untracked ephemeral URL (never revokes persistent blobId URLs) */
  releaseEphemeralUrl(url: string): void {
    if (!this.ephemeralUrls.has(url)) return;
    this.ephemeralUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
      this.totalRevoked += 1;
    } catch {
      // ignore
    }
  }

  /**
   * Recovers a broken <img> (e.g. after iOS Safari OS background suspension) by
   * re-hydrating fresh Uint8Array bytes from IndexedDB and minting a fresh ObjectURL.
   */
  async recoverObjectUrl(
    blobId: string,
    fallbackBlob?: Blob | null
  ): Promise<string | null> {
    const oldUrl = this.urlByBlobId.get(blobId);
    if (oldUrl) {
      this.urlByBlobId.delete(blobId);
      try {
        URL.revokeObjectURL(oldUrl);
        this.totalRevoked += 1;
      } catch {
        // ignore
      }
    }

    let freshBlob: Blob | null = null;
    if (this.reloadLoader) {
      try {
        freshBlob = await this.reloadLoader(blobId);
      } catch {
        freshBlob = null;
      }
    }
    if (!freshBlob && fallbackBlob) {
      try {
        const buf = await fallbackBlob.arrayBuffer();
        freshBlob = new Blob([new Uint8Array(buf)], {
          type: fallbackBlob.type || 'image/jpeg',
        });
      } catch {
        freshBlob = null;
      }
    }
    if (!freshBlob) return null;

    return this.getOrCreateObjectUrl(blobId, freshBlob);
  }

  /**
   * Permanently revokes a cached ObjectURL and drops its memory reference.
   * Call ONLY when a page/document is truly deleted or a blobId is permanently purged.
   */
  revokeBlobId(blobId: string | null | undefined): void {
    if (!blobId) return;
    const url = this.urlByBlobId.get(blobId);
    if (url) {
      this.urlByBlobId.delete(blobId);
      try {
        URL.revokeObjectURL(url);
        this.totalRevoked += 1;
      } catch {
        // ignore
      }
    }
    this.blobById.delete(blobId);
  }

  revokeBlobIds(blobIds: Iterable<string | null | undefined>): void {
    for (const id of blobIds) {
      this.revokeBlobId(id);
    }
  }

  /** Revokes every active ObjectURL on full session teardown */
  revokeAll(): void {
    for (const url of this.urlByBlobId.values()) {
      try {
        URL.revokeObjectURL(url);
        this.totalRevoked += 1;
      } catch {
        // ignore
      }
    }
    this.urlByBlobId.clear();
    this.blobById.clear();

    for (const url of this.ephemeralUrls) {
      try {
        URL.revokeObjectURL(url);
        this.totalRevoked += 1;
      } catch {
        // ignore
      }
    }
    this.ephemeralUrls.clear();
  }

  getStats(): BlobUrlStats {
    return {
      cachedBlobs: this.blobById.size,
      activeUrls: this.urlByBlobId.size + this.ephemeralUrls.size,
      totalCreated: this.totalCreated,
      totalRevoked: this.totalRevoked,
    };
  }
}

export const blobManager = new BlobManager();

// Tear down all ObjectURLs cleanly when the browser session unloads
if (typeof window !== 'undefined') {
  window.addEventListener('unload', () => {
    blobManager.revokeAll();
  });
}
