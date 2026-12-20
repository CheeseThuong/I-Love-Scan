import React, { useEffect, useRef, useState } from 'react';
import { useObjectUrl } from '../hooks/useObjectUrl';

interface BlobImageProps extends Omit<React.ImgHTMLAttributes<HTMLImageElement>, 'src'> {
  blob: Blob | null | undefined;
  /**
   * Performance Guardrail:
   * When true, observes visibility via IntersectionObserver so ObjectURLs are ONLY
   * created while the thumbnail is inside/near the viewport and revoked immediately
   * when scrolled away — enabling smooth 60fps scrolling even with 100+ pages.
   */
  lazy?: boolean;
  rootMargin?: string;
  fallback?: React.ReactNode;
}

/**
 * Renders a Blob safely using useObjectUrl(), guaranteeing URL.revokeObjectURL()
 * on unmount, visibility exit (when lazy), or Blob update (Engineering Rule 3).
 */
export const BlobImage: React.FC<BlobImageProps> = ({
  blob,
  lazy = false,
  rootMargin = '280px 0px',
  fallback = null,
  alt = '',
  className,
  ...rest
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(!lazy);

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
        if (entry) {
          setInView(entry.isIntersecting);
        }
      },
      { rootMargin }
    );

    observer.observe(el);
    return () => observer.disconnect();
  }, [lazy, rootMargin]);

  const activeBlob = inView ? blob : null;
  const objectUrl = useObjectUrl(activeBlob);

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
            decoding="async"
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

  return <img src={objectUrl} alt={alt} decoding="async" className={className} {...rest} />;
};
