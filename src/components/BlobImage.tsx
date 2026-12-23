import React, { useEffect, useRef, useState } from 'react';
import { useResilientObjectUrl } from '../hooks/useObjectUrl';

interface BlobImageProps extends Omit<React.ImgHTMLAttributes<HTMLImageElement>, 'src'> {
  blob: Blob | null | undefined;
  /** Optional immutable blobId for persistent WebKit-safe ObjectURL caching */
  blobId?: string | null;
  /**
   * Performance & Anti-OOM Guardrail:
   * Uses IntersectionObserver (default rootMargin: '240px') so thumbnails in long
   * galleries only mount `<img>` elements when approaching the viewport, while
   * stable `blobId` URLs stay safely cached in `blobManager` without premature revocation.
   */
  lazy?: boolean;
  rootMargin?: string;
  fallback?: React.ReactNode;
}

export const BlobImage: React.FC<BlobImageProps> = ({
  blob,
  blobId,
  lazy = false,
  rootMargin = '240px',
  fallback = null,
  alt = '',
  className,
  onError,
  ...rest
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(!lazy);
  const retryCountRef = useRef(0);

  useEffect(() => {
    retryCountRef.current = 0;
  }, [blob, blobId]);

  useEffect(() => {
    if (!lazy) {
      setInView(true);
      return;
    }
    const el = hostRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') {
      setInView(true);
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (entry?.isIntersecting) {
          // Once visible, keep rendered so iOS Safari scrolling never flashes broken thumbnails
          setInView(true);
        }
      },
      { rootMargin }
    );

    observer.observe(el);
    return () => observer.disconnect();
  }, [lazy, rootMargin]);

  const activeBlob = inView ? blob : null;
  const { url: objectUrl, recover } = useResilientObjectUrl(activeBlob, blobId);

  const handleImgError = (e: React.SyntheticEvent<HTMLImageElement, Event>) => {
    if (retryCountRef.current < 2) {
      retryCountRef.current += 1;
      void recover();
      return;
    }
    onError?.(e);
  };

  if (lazy) {
    return (
      <div
        ref={hostRef}
        className="flex h-full w-full items-center justify-center"
      >
        {objectUrl ? (
          <img
            src={objectUrl}
            alt={alt}
            loading="lazy"
            decoding="async"
            onError={handleImgError}
            className={className}
            {...rest}
          />
        ) : (
          fallback ?? (
            <div className="h-full w-full animate-pulse rounded bg-zinc-200/80 dark:bg-zinc-800/80" />
          )
        )}
      </div>
    );
  }

  if (!objectUrl) {
    return <>{fallback}</>;
  }

  return (
    <img
      src={objectUrl}
      alt={alt}
      decoding="sync"
      onError={handleImgError}
      className={className}
      {...rest}
    />
  );
};
