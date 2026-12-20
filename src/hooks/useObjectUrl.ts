import { useEffect, useState } from 'react';

/**
 * Engineering Rule 3 (Memory Management):
 * Safely converts a Blob to an ObjectURL and strictly revokes it via
 * URL.revokeObjectURL() on Blob change or component unmount to prevent
 * Safari iOS / browser RAM leaks.
 */
export function useObjectUrl(blob: Blob | null | undefined): string | null {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!blob) {
      setUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(blob);
    setUrl(objectUrl);

    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [blob]);

  return url;
}

