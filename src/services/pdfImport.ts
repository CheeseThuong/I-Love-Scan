import { MAX_STORAGE_LONG_EDGE } from '../utils/geometry';
import { releaseCanvas } from '../utils/canvasMemory';

let pdfjsModulePromise: Promise<typeof import('pdfjs-dist')> | null = null;

async function loadPdfJs(): Promise<typeof import('pdfjs-dist')> {
  if (!pdfjsModulePromise) {
    pdfjsModulePromise = import('pdfjs-dist').then((mod) => {
      mod.GlobalWorkerOptions.workerSrc = `${window.location.origin}/wasm/pdf.worker.min.mjs`;
      return mod;
    });
  }
  return pdfjsModulePromise;
}

export interface PdfRenderProgress {
  currentPage: number;
  totalPages: number;
}

/**
 * Renders every page of an imported PDF file into normalized (<= 2400px long edge)
 * JPEG Blobs using lazily loaded pdfjs-dist (running its parser in pdf.worker.min.mjs).
 * Never emits Base64 strings.
 */
export async function renderPdfToBlobs(
  pdfFile: Blob,
  onProgress?: (progress: PdfRenderProgress) => void
): Promise<Blob[]> {
  const pdfjsLib = await loadPdfJs();

  const arrayBuffer = await pdfFile.arrayBuffer();
  const loadingTask = pdfjsLib.getDocument({
    data: new Uint8Array(arrayBuffer),
    useSystemFonts: true,
  });

  const pdfDoc = await loadingTask.promise;
  const totalPages = pdfDoc.numPages;
  const blobs: Blob[] = [];

  try {
    for (let pageNum = 1; pageNum <= totalPages; pageNum++) {
      onProgress?.({ currentPage: pageNum, totalPages });
      const page = await pdfDoc.getPage(pageNum);
      try {
        const baseViewport = page.getViewport({ scale: 1 });
        // Render around ~200 DPI (scale ~2.5), strictly capped at MAX_STORAGE_LONG_EDGE (2400px)
        const baseLongEdge = Math.max(baseViewport.width, baseViewport.height);
        const targetLongEdge = Math.min(
          MAX_STORAGE_LONG_EDGE,
          Math.max(1600, baseLongEdge * 2.5)
        );
        const scale = targetLongEdge / Math.max(1, baseLongEdge);
        const viewport = page.getViewport({ scale });

        const width = Math.round(viewport.width);
        const height = Math.round(viewport.height);

        const canvas = document.createElement('canvas');
        try {
          canvas.width = width;
          canvas.height = height;
          const ctx = canvas.getContext('2d', { alpha: false });
          if (!ctx) {
            throw new Error('Không thể khởi tạo Canvas 2D để dựng trang PDF.');
          }

          // Fill crisp white page background
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, width, height);

          await page.render({
            canvasContext: ctx,
            viewport,
          }).promise;

          const rawBlob = await new Promise<Blob>((resolve, reject) => {
            canvas.toBlob(
              (b) =>
                b
                  ? resolve(b)
                  : reject(new Error(`Không thể xuất Blob cho trang PDF ${pageNum}`)),
              'image/jpeg',
              0.92
            );
          });
          const buf = await rawBlob.arrayBuffer();
          blobs.push(new Blob([new Uint8Array(buf)], { type: rawBlob.type || 'image/jpeg' }));
        } finally {
          // Release canvas backing store immediately for Safari iOS RAM safety
          releaseCanvas(canvas);
        }
      } finally {
        page.cleanup();
      }
    }
  } finally {
    await pdfDoc.destroy();
  }

  return blobs;
}
