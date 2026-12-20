import type { QuadPoints } from '../../types/scanner';
import { MatScope, type CvMat, type CvModule } from './cvTypes.ts';

/**
 * Default Laplacian Variance blur threshold evaluated at a normalized 320px ROI long edge.
 * Crisp printed documents typically score 150–1200+; motion-blurred or out-of-focus frames
 * score < 65.
 */
export const DEFAULT_SHARPNESS_THRESHOLD = 85;
const SHARPNESS_WORK_LONG_EDGE = 320;

export interface SharpnessMetrics {
  /** Variance of the Laplacian (sigma^2) computed inside the document ROI */
  laplacianVariance: number;
  /** True when laplacianVariance >= threshold */
  isSharp: boolean;
  /** Threshold used to evaluate isSharp */
  threshold: number;
}

/**
 * Computes real focus/sharpness quality via OpenCV.js Laplacian Variance
 * (Var(Laplacian(I)) = stddev^2) inside the detected document quadrilateral's
 * bounding box (or center 70% frame when no quad is available).
 *
 * Normalizes the ROI long edge to 320px before applying Laplacian so the variance
 * scale stays consistent across 720p, 1080p, and 4K camera feeds.
 * Strictly frees every cv.Mat via MatScope.
 */
export function computeLaplacianSharpness(
  cv: CvModule,
  rgba: CvMat,
  quad?: QuadPoints | null,
  threshold = DEFAULT_SHARPNESS_THRESHOLD
): SharpnessMetrics {
  const scope = new MatScope();
  try {
    const W = rgba.cols;
    const H = rgba.rows;
    if (W < 16 || H < 16) {
      return { laplacianVariance: 0, isSharp: false, threshold };
    }

    // Determine document ROI (bounding box of quad inset slightly to avoid background desk)
    let rx = Math.round(W * 0.15);
    let ry = Math.round(H * 0.15);
    let rw = Math.max(16, Math.round(W * 0.7));
    let rh = Math.max(16, Math.round(H * 0.7));

    if (quad) {
      const xs = quad.map((p) => p.x * W);
      const ys = quad.map((p) => p.y * H);
      const minX = Math.max(0, Math.floor(Math.min(...xs)));
      const maxX = Math.min(W, Math.ceil(Math.max(...xs)));
      const minY = Math.max(0, Math.floor(Math.min(...ys)));
      const maxY = Math.min(H, Math.ceil(Math.max(...ys)));
      const boxW = maxX - minX;
      const boxH = maxY - minY;
      if (boxW >= 24 && boxH >= 24) {
        // Inset by 6% on each side so focus is measured on document content, not desk edge
        const padX = Math.round(boxW * 0.06);
        const padY = Math.round(boxH * 0.06);
        rx = Math.min(W - 16, minX + padX);
        ry = Math.min(H - 16, minY + padY);
        rw = Math.max(16, Math.min(W - rx, boxW - padX * 2));
        rh = Math.max(16, Math.min(H - ry, boxH - padY * 2));
      }
    }

    const roiMat = scope.track(rgba.roi(new cv.Rect(rx, ry, rw, rh)));

    // Normalize ROI size for resolution-independent variance threshold
    const longEdge = Math.max(roiMat.cols, roiMat.rows);
    let scaled = roiMat;
    if (longEdge > SHARPNESS_WORK_LONG_EDGE) {
      const scale = SHARPNESS_WORK_LONG_EDGE / longEdge;
      scaled = scope.track(new cv.Mat());
      cv.resize(
        roiMat,
        scaled,
        new cv.Size(
          Math.max(16, Math.round(roiMat.cols * scale)),
          Math.max(16, Math.round(roiMat.rows * scale))
        ),
        0,
        0,
        cv.INTER_AREA
      );
    }

    const gray = scope.track(new cv.Mat());
    if (scaled.channels() === 4) {
      cv.cvtColor(scaled, gray, cv.COLOR_RGBA2GRAY);
    } else if (scaled.channels() === 3) {
      cv.cvtColor(scaled, gray, cv.COLOR_RGB2GRAY);
    } else {
      scaled.copyTo(gray);
    }

    const lap = scope.track(new cv.Mat());
    cv.Laplacian(gray, lap, cv.CV_64F, 1, 1, 0, cv.BORDER_DEFAULT);

    const meanMat = scope.track(new cv.Mat());
    const stdMat = scope.track(new cv.Mat());
    cv.meanStdDev(lap, meanMat, stdMat);

    const stddev = stdMat.data64F?.[0] ?? 0;
    const variance = Number.isFinite(stddev) ? stddev * stddev : 0;

    return {
      laplacianVariance: Math.round(variance * 10) / 10,
      isSharp: variance >= threshold,
      threshold,
    };
  } finally {
    scope.dispose();
  }
}

