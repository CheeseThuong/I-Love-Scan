import type { ProcessedOutputFormat } from '../types/scanner';
import { releaseCanvas } from './canvasMemory.ts';

/**
 * Detects Safari / iOS / WebKit engines (including iPadOS desktop-mode Safari and
 * Playwright WebKit). Used to route image decoding/encoding through main-thread
 * HTMLImageElement + HTMLCanvasElement instead of flaky WebKit Worker OffscreenCanvas
 * or createImageBitmap paths.
 */
export function isWebKitBrowser(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  const isAppleTouch =
    /iPhone|iPad|iPod/i.test(ua) ||
    (/Macintosh/i.test(ua) && (navigator.maxTouchPoints ?? 0) > 1);
  const isSafariEngine =
    /AppleWebKit/i.test(ua) && !/Chrome|Chromium|CriOS|Edg|OPR|Firefox|FxiOS/i.test(ua);
  return isAppleTouch || isSafariEngine;
}

export function supportsReliableWorkerOffscreenCanvas(): boolean {
  if (isWebKitBrowser()) return false;
  return (
    typeof OffscreenCanvas !== 'undefined' &&
    typeof OffscreenCanvas.prototype?.convertToBlob === 'function'
  );
}

/**
 * Reads any Blob/File into an owned ArrayBuffer with FileReader fallback for older WebKit.
 */
export async function readBlobBytes(blob: Blob): Promise<Uint8Array> {
  if (!(blob instanceof Blob)) {
    throw new TypeError('Dữ liệu nguồn không phải là Blob hợp lệ.');
  }
  if (typeof blob.arrayBuffer === 'function') {
    const buf = await blob.arrayBuffer();
    return new Uint8Array(buf);
  }
  const buf = await new Promise<ArrayBuffer>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (reader.result instanceof ArrayBuffer) {
        resolve(reader.result);
      } else {
        reject(new Error('Không thể đọc dữ liệu nhị phân của ảnh.'));
      }
    };
    reader.onerror = () =>
      reject(reader.error ?? new Error('Không thể đọc tệp ảnh từ bộ nhớ thiết bị.'));
    reader.readAsArrayBuffer(blob);
  });
  return new Uint8Array(buf);
}

/**
 * Immediately clones any incoming File or IDB-backed Blob into an independent,
 * memory-backed Blob created from a fresh Uint8Array copy.
 *
 * Prevents iOS Safari / WebKit `NotFoundError: The object can not be found here.`
 * caused by PHPicker temp files disappearing after input reset or WebKit IDB
 * blob-file garbage collection.
 */
export async function cloneToDetachedBlob(
  blob: Blob,
  fallbackMime = 'image/jpeg'
): Promise<{ blob: Blob; bytes: Uint8Array; type: string }> {
  const bytes = await readBlobBytes(blob);
  if (bytes.byteLength === 0) {
    throw new Error('Tệp ảnh rỗng (0 byte) hoặc đã bị hỏng.');
  }
  const ownedBytes = new Uint8Array(bytes.byteLength);
  ownedBytes.set(bytes);
  const type = blob.type || fallbackMime;
  const detached = new Blob([ownedBytes], { type });
  return { blob: detached, bytes: ownedBytes, type };
}

/**
 * Safely decodes a Blob into a fully-loaded HTMLImageElement on the main thread,
 * awaiting both `onload` AND `img.decode()` (when available) and verifying
 * `naturalWidth > 0 && naturalHeight > 0`.
 */
export async function decodeBlobToHtmlImage(blob: Blob): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.decoding = 'sync';
      el.onload = () => resolve(el);
      el.onerror = () =>
        reject(new Error('Không thể giải mã tệp ảnh trên trình duyệt. Vui lòng thử lại.'));
      el.src = url;
    });

    if (typeof img.decode === 'function') {
      try {
        await img.decode();
      } catch {
        // Safari sometimes rejects img.decode() even when onload already completed cleanly
      }
    }

    if (!img.naturalWidth || !img.naturalHeight) {
      throw new Error('Ảnh giải mã không hợp lệ (kích thước 0×0).');
    }
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export interface DecodedRgbaResult {
  bytes: Uint8ClampedArray;
  width: number;
  height: number;
  originalWidth: number;
  originalHeight: number;
}

/**
 * Decodes a Blob into tightly-bounded RGBA pixel bytes on the main thread.
 *
 * Uses HTMLImageElement (onload + decode) as the primary path on WebKit/Safari
 * and automatic fallback if createImageBitmap fails on any browser. Always
 * resets the temporary canvas to 0x0 in `finally` for iOS Safari RAM safety.
 */
export async function decodeBlobToRgba(
  blob: Blob,
  maxLongEdge = 2400
): Promise<DecodedRgbaResult> {
  const canvas = document.createElement('canvas');
  let bitmap: ImageBitmap | null = null;
  try {
    let source: CanvasImageSource;
    let origW = 0;
    let origH = 0;

    const preferHtmlImg = isWebKitBrowser() || typeof createImageBitmap !== 'function';

    if (preferHtmlImg) {
      try {
        const img = await decodeBlobToHtmlImage(blob);
        source = img;
        origW = img.naturalWidth;
        origH = img.naturalHeight;
      } catch (htmlErr) {
        if (typeof createImageBitmap === 'function') {
          bitmap = await createImageBitmap(blob);
          source = bitmap;
          origW = bitmap.width;
          origH = bitmap.height;
        } else {
          throw htmlErr;
        }
      }
    } else {
      try {
        bitmap = await createImageBitmap(blob);
        source = bitmap;
        origW = bitmap.width;
        origH = bitmap.height;
      } catch {
        const img = await decodeBlobToHtmlImage(blob);
        source = img;
        origW = img.naturalWidth;
        origH = img.naturalHeight;
      }
    }

    if (origW <= 0 || origH <= 0) {
      throw new Error('Không thể xác định kích thước ảnh nguồn.');
    }

    const srcLong = Math.max(origW, origH);
    const scale = maxLongEdge > 0 && srcLong > maxLongEdge ? maxLongEdge / srcLong : 1;
    const w = Math.max(16, Math.round(origW * scale));
    const h = Math.max(16, Math.round(origH * scale));

    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Không thể khởi tạo Canvas 2D để giải mã ảnh.');
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, 0, 0, w, h);

    const imgData = ctx.getImageData(0, 0, w, h);
    const rgbaCopy = new Uint8ClampedArray(imgData.data.byteLength);
    rgbaCopy.set(imgData.data);

    return {
      bytes: rgbaCopy,
      width: w,
      height: h,
      originalWidth: origW,
      originalHeight: origH,
    };
  } finally {
    if (bitmap) {
      try {
        bitmap.close();
      } catch {
        // already closed
      }
    }
    releaseCanvas(canvas);
  }
}

/**
 * Encodes raw RGBA pixels on the main thread into a detached JPEG/WebP/PNG Blob,
 * immediately freeing the temporary canvas buffer in `finally`.
 */
export async function encodeRgbaToBlob(
  rgba: Uint8ClampedArray | ArrayBuffer,
  width: number,
  height: number,
  format: ProcessedOutputFormat | 'png' = 'jpeg',
  quality = 0.94
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  try {
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Canvas 2D context không khả dụng.');
    }
    const pixels =
      rgba instanceof Uint8ClampedArray
        ? new Uint8ClampedArray(rgba.buffer as ArrayBuffer, rgba.byteOffset, rgba.byteLength)
        : new Uint8ClampedArray(rgba);
    const copyForImageData = new Uint8ClampedArray(pixels.byteLength);
    copyForImageData.set(pixels);
    ctx.putImageData(new ImageData(copyForImageData, width, height), 0, 0);

    const targetMime =
      format === 'png'
        ? 'image/png'
        : format === 'webp'
          ? 'image/webp'
          : 'image/jpeg';

    const rawBlob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), targetMime, format === 'png' ? undefined : quality)
    );
    const chosen =
      rawBlob && (format !== 'webp' || rawBlob.type === 'image/webp')
        ? rawBlob
        : await new Promise<Blob | null>((resolve) =>
            canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.94)
          );

    if (!chosen) {
      throw new Error('Không thể nén ảnh đầu ra từ Canvas.');
    }
    const { blob: detached } = await cloneToDetachedBlob(
      chosen,
      chosen.type || 'image/jpeg'
    );
    return detached;
  } finally {
    releaseCanvas(canvas);
  }
}
