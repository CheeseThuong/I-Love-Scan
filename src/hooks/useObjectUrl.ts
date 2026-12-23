import { useCallback, useEffect, useState } from 'react';
import { blobManager } from '../services/blobManager';

/**
 * WebKit-Safe ObjectURL Hook backed by centralized `blobManager`:
 *
 *  - For persisted Blobs associated with an immutable `blobId` (either passed
 *    explicitly or auto-detected via `blobManager.getBlobId(blob)`), reuses the
 *    stable cached `blob:` URL and NEVER revokes it on tab switches (`4 Góc` /
 *    `Bộ lọc` / `Tinh chỉnh` / `Xoay`) or component unmounts — preventing iOS
 *    Safari `NotFoundError` / broken `<img>` icons.
 *  - Truly untracked ephemeral Blobs are still cleanly revoked via
 *    `URL.revokeObjectURL()` when replaced or unmounted.
 */
export function useObjectUrl(
  blob: Blob | null | undefined,
  explicitBlobId?: string | null
): string | null {
  const [url, setUrl] = useState<string | null>(() => {
    if (!blob || blob.size === 0) return null;
    const id = explicitBlobId || blobManager.getBlobId(blob);
    if (id) {
      return blobManager.getOrCreateObjectUrl(id, blob);
    }
    return null;
  });

  useEffect(() => {
    if (!blob || blob.size === 0) {
      setUrl(null);
      return;
    }

    const acquired = blobManager.acquireUrl(blob, explicitBlobId);
    setUrl(acquired.url);

    if (acquired.persistent) {
      // Managed by blobManager by blobId; only revoked on real page delete or session teardown.
      return;
    }

    const ephemeralUrl = acquired.url;
    return () => {
      blobManager.releaseEphemeralUrl(ephemeralUrl);
      // Explicit safety guard for untracked URLs
      try {
        URL.revokeObjectURL(ephemeralUrl);
      } catch {
        // already revoked
      }
    };
  }, [blob, explicitBlobId]);

  return url;
}

/**
 * Companion hook for critical image views (e.g. 4-corner editor / QuickLook) that
 * adds automatic onError recovery from IndexedDB `blobs` if iOS Safari evicts a
 * `blob:` URL after OS background suspension.
 */
export function useResilientObjectUrl(
  blob: Blob | null | undefined,
  explicitBlobId?: string | null
): {
  url: string | null;
  recover: () => Promise<boolean>;
} {
  const baseUrl = useObjectUrl(blob, explicitBlobId);
  const [recoveredUrl, setRecoveredUrl] = useState<string | null>(null);

  useEffect(() => {
    setRecoveredUrl(null);
  }, [baseUrl, blob, explicitBlobId]);

  const recover = useCallback(async (): Promise<boolean> => {
    const id = explicitBlobId || blobManager.getBlobId(blob);
    if (id) {
      const fresh = await blobManager.recoverObjectUrl(id, blob);
      if (fresh) {
        setRecoveredUrl(fresh);
        return true;
      }
    }
    if (blob && blob.size > 0) {
      try {
        const buf = await blob.arrayBuffer();
        const cloned = new Blob([new Uint8Array(buf)], { type: blob.type || 'image/jpeg' });
        const acquired = blobManager.acquireUrl(cloned, id);
        setRecoveredUrl(acquired.url);
        return true;
      } catch {
        return false;
      }
    }
    return false;
  }, [blob, explicitBlobId]);

  return {
    url: recoveredUrl ?? baseUrl,
    recover,
  };
}
