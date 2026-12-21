import type { Point2D, QuadPoints } from '../../types/scanner';
import {
  clampQuad,
  cornerAnglesDeg,
  orderQuadPoints,
  quadArea,
} from '../../utils/geometry.ts';
import { assertNormalizedQuad } from '../../core/geometry.ts';
import { MatScope, type CvMat, type CvModule } from './cvTypes.ts';

export interface SubpixelRefineResult {
  corners: QuadPoints;
  refinedCount: number;
  applied: boolean;
}

interface Line2D {
  /** Unit normal form: a*x + b*y + c = 0 */
  a: number;
  b: number;
  c: number;
  support: number;
}

/**
 * Fits the dominant straight document edge inside a local ROI around a corner,
 * constrained to gradient directions perpendicular to the expected incident edge vector (ux, uy).
 * Uses magnitude-weighted orthogonal least squares (PCA) on Sobel edge pixels.
 */
function fitLocalEdgeLine(
  gxData: Float32Array,
  gyData: Float32Array,
  roiW: number,
  roiH: number,
  expectedUx: number,
  expectedUy: number,
  anchorLocalX: number,
  anchorLocalY: number,
  maxOffsetPx: number
): Line2D | null {
  // Expected edge normal is (-expectedUy, expectedUx)
  const expNx = -expectedUy;
  const expNy = expectedUx;

  // Compute robust magnitude threshold inside ROI
  let maxMag = 0;
  for (let i = 0; i < gxData.length; i++) {
    const m = Math.hypot(gxData[i], gyData[i]);
    if (m > maxMag) maxMag = m;
  }
  if (maxMag < 24) return null;

  const magCut = Math.max(20, maxMag * 0.24);
  const cosAngleTol = Math.cos((20 * Math.PI) / 180); // ±20° gradient alignment

  // Collect strong gradient pixels aligned with the incident document boundary
  // and positioned on the interior side of the incident edge ray
  const xs: number[] = [];
  const ys: number[] = [];
  const ws: number[] = [];
  let sumW = 0;

  for (let y = 1; y < roiH - 1; y++) {
    const rowOff = y * roiW;
    for (let x = 1; x < roiW - 1; x++) {
      const idx = rowOff + x;
      const gx = gxData[idx];
      const gy = gyData[idx];
      const mag = Math.hypot(gx, gy);
      if (mag < magCut) continue;

      // Gradient direction should align with expected edge normal (either polarity)
      const align = Math.abs((gx * expNx + gy * expNy) / mag);
      if (align < cosAngleTol) continue;

      // Check perpendicular distance from initial edge line & forward projection along edge
      const rx = x - anchorLocalX;
      const ry = y - anchorLocalY;
      const perpDist = Math.abs(rx * expNx + ry * expNy);
      const along = rx * expectedUx + ry * expectedUy;
      if (perpDist > maxOffsetPx || along < -maxOffsetPx * 0.35) continue;

      // Peak weight on strong aligned edges near the expected line
      const w = mag * align * align;
      xs.push(x);
      ys.push(y);
      ws.push(w);
      sumW += w;
    }
  }

  if (xs.length < 10 || sumW <= 1e-6) return null;

  // Two-pass trimmed weighted orthogonal least squares (rejects stray text/background edges)
  const fitWeighted = (weights: number[]): { a: number; b: number; c: number; totalW: number } | null => {
    let tw = 0;
    let mx = 0;
    let my = 0;
    for (let i = 0; i < xs.length; i++) {
      const w = weights[i];
      if (w <= 0) continue;
      tw += w;
      mx += xs[i] * w;
      my += ys[i] * w;
    }
    if (tw <= 1e-6) return null;
    mx /= tw;
    my /= tw;

    let sxx = 0;
    let syy = 0;
    let sxy = 0;
    for (let i = 0; i < xs.length; i++) {
      const w = weights[i];
      if (w <= 0) continue;
      const dx = xs[i] - mx;
      const dy = ys[i] - my;
      sxx += w * dx * dx;
      syy += w * dy * dy;
      sxy += w * dx * dy;
    }

    const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const ux = Math.cos(theta);
    const uy = Math.sin(theta);
    // Reject if fitted direction drifted more than 16° from expected edge direction
    if (Math.abs(ux * expectedUx + uy * expectedUy) < Math.cos((16 * Math.PI) / 180)) {
      return null;
    }

    const a = -uy;
    const b = ux;
    const c = -(a * mx + b * my);
    return { a, b, c, totalW: tw };
  };

  const pass1 = fitWeighted(ws);
  if (!pass1) return null;

  // Pass 2: keep only tight inliers within 2.5px of the dominant edge
  const inlierW = ws.map((w, i) => {
    const err = Math.abs(pass1.a * xs[i] + pass1.b * ys[i] + pass1.c);
    return err <= 2.5 ? w : 0;
  });
  const pass2 = fitWeighted(inlierW);
  const best = pass2 ?? pass1;

  return {
    a: best.a,
    b: best.b,
    c: best.c,
    support: best.totalW,
  };
}

function intersectLines(l1: Line2D, l2: Line2D): Point2D | null {
  const det = l1.a * l2.b - l2.a * l1.b;
  if (Math.abs(det) < 0.2) return null; // edges must meet at a clean angle (>= ~12°)
  const x = (l1.b * l2.c - l2.b * l1.c) / det;
  const y = (l2.a * l1.c - l1.a * l2.c) / det;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

/**
 * Vision Engine v3 — Full-Resolution Sub-Pixel Corner Refinement:
 *
 * Maps the normalized [0..1] detection corners onto the full-resolution RGBA Mat,
 * extracts a local ROI (~3% of image edge radius) around each vertex, fits the 2
 * sharpest perpendicular boundary edges entering that corner using gradient-weighted
 * orthogonal least squares, and computes their exact sub-pixel intersection.
 *
 * Eliminates quantization error magnified from 256px/320px detection canvases.
 * All temporary cv.Mats are deterministically freed via MatScope.
 */
export function refineCornersSubPixel(
  cv: CvModule,
  fullResRgba: CvMat,
  normalizedQuad: QuadPoints
): SubpixelRefineResult {
  const safeQuad = assertNormalizedQuad(normalizedQuad, 'refineCornersSubPixel');
  const W = fullResRgba.cols;
  const H = fullResRgba.rows;
  const minDim = Math.min(W, H);
  if (minDim < 320) {
    return { corners: safeQuad, refinedCount: 0, applied: false };
  }

  // Skip refinement when corners sit on the outer full-frame boundary (e.g. PDF / full-frame mode)
  const touchesFullFrame = safeQuad.every(
    (p) => (p.x <= 0.025 || p.x >= 0.975) && (p.y <= 0.025 || p.y >= 0.975)
  );
  if (touchesFullFrame) {
    return { corners: safeQuad, refinedCount: 0, applied: false };
  }

  // Local search radius ~3% of image short edge, bounded safely for speed and accuracy
  const radius = Math.max(18, Math.min(72, Math.round(minDim * 0.03)));
  const maxShiftPx = radius * 0.72;

  const cornersPx: Point2D[] = safeQuad.map((p) => ({ x: p.x * W, y: p.y * H }));
  const refinedPx: Point2D[] = cornersPx.map((p) => ({ ...p }));
  let refinedCount = 0;

  const scope = new MatScope();
  try {
    for (let i = 0; i < 4; i++) {
      const curr = cornersPx[i];
      const prev = cornersPx[(i + 3) % 4];
      const next = cornersPx[(i + 1) % 4];

      // Unit vectors pointing from curr -> prev and curr -> next
      const lPrev = Math.hypot(prev.x - curr.x, prev.y - curr.y);
      const lNext = Math.hypot(next.x - curr.x, next.y - curr.y);
      if (lPrev < radius * 1.5 || lNext < radius * 1.5) continue;

      const uPrevX = (prev.x - curr.x) / lPrev;
      const uPrevY = (prev.y - curr.y) / lPrev;
      const uNextX = (next.x - curr.x) / lNext;
      const uNextY = (next.y - curr.y) / lNext;

      // Crop local ROI around the corner
      const rx0 = Math.max(0, Math.floor(curr.x - radius));
      const ry0 = Math.max(0, Math.floor(curr.y - radius));
      const rx1 = Math.min(W, Math.ceil(curr.x + radius));
      const ry1 = Math.min(H, Math.ceil(curr.y + radius));
      const roiW = rx1 - rx0;
      const roiH = ry1 - ry0;
      if (roiW < 20 || roiH < 20) continue;

      const patchScope = new MatScope();
      try {
        const roi = patchScope.track(
          fullResRgba.roi(new cv.Rect(rx0, ry0, roiW, roiH))
        );
        const gray = patchScope.track(new cv.Mat());
        cv.cvtColor(roi, gray, cv.COLOR_RGBA2GRAY);

        const smooth = patchScope.track(new cv.Mat());
        cv.GaussianBlur(gray, smooth, new cv.Size(3, 3), 0.8);

        const gx = patchScope.track(new cv.Mat());
        const gy = patchScope.track(new cv.Mat());
        cv.Sobel(smooth, gx, cv.CV_32F, 1, 0, 3);
        cv.Sobel(smooth, gy, cv.CV_32F, 0, 1, 3);

        const anchorLocalX = curr.x - rx0;
        const anchorLocalY = curr.y - ry0;

        const line1 = fitLocalEdgeLine(
          gx.data32F,
          gy.data32F,
          roiW,
          roiH,
          uPrevX,
          uPrevY,
          anchorLocalX,
          anchorLocalY,
          maxShiftPx
        );
        const line2 = fitLocalEdgeLine(
          gx.data32F,
          gy.data32F,
          roiW,
          roiH,
          uNextX,
          uNextY,
          anchorLocalX,
          anchorLocalY,
          maxShiftPx
        );

        if (line1 && line2) {
          const hit = intersectLines(line1, line2);
          if (hit) {
            const globalX = rx0 + hit.x;
            const globalY = ry0 + hit.y;
            const shift = Math.hypot(globalX - curr.x, globalY - curr.y);
            if (
              shift <= maxShiftPx &&
              globalX >= 0 &&
              globalX <= W - 1 &&
              globalY >= 0 &&
              globalY <= H - 1
            ) {
              refinedPx[i] = { x: globalX, y: globalY };
              refinedCount++;
            }
          }
        }
      } finally {
        patchScope.dispose();
      }
    }

    if (refinedCount === 0) {
      return { corners: safeQuad, refinedCount: 0, applied: false };
    }

    const candidateNorm = clampQuad(
      orderQuadPoints(refinedPx.map((p) => ({ x: p.x / W, y: p.y / H })))
    );

    // Sanity check: refined quad must remain convex, plausible area & right-ish angles
    const origArea = quadArea(safeQuad);
    const nextArea = quadArea(candidateNorm);
    const angles = cornerAnglesDeg(candidateNorm, W, H);
    const validAngles = angles.every((a) => a >= 48 && a <= 132);
    const validArea =
      nextArea >= 0.04 && nextArea >= origArea * 0.8 && nextArea <= origArea * 1.25;

    if (!validAngles || !validArea) {
      return { corners: safeQuad, refinedCount: 0, applied: false };
    }

    return {
      corners: candidateNorm,
      refinedCount,
      applied: true,
    };
  } finally {
    scope.dispose();
  }
}

