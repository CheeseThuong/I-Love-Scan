import React from 'react';
import { useObjectUrl } from '../hooks/useObjectUrl';

interface BlobImageProps extends Omit<React.ImgHTMLAttributes<HTMLImageElement>, 'src'> {
  blob: Blob | null | undefined;
  fallback?: React.ReactNode;
}

/**
 * Renders a Blob safely using useObjectUrl(), guaranteeing URL.revokeObjectURL()
 * on unmount or Blob update (Engineering Rule 3).
 */
export const BlobImage: React.FC<BlobImageProps> = ({
  blob,
  fallback = null,
  alt = '',
  ...rest
}) => {
  const objectUrl = useObjectUrl(blob);

  if (!objectUrl) {
    return <>{fallback}</>;
  }

  return <img src={objectUrl} alt={alt} {...rest} />;
};

