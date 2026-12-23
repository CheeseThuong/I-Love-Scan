import type { QuadPoints } from '../types/scanner';

/**
 * Flatbed Vision Engine v4 — High-Res 3D Geometry & Orientation-Locked Aspect Snap.
 *
 * Key Guarantees:
 *  1. Strict normalized [0.0 .. 1.0] coordinate contract (`assertNormalizedQuad`).
 *  2. Zhang & He (2007) 3D physical aspect ratio recovery with geometric-mean fallback
 *     AND orientation consistency guard (a landscape quad never flips to portrait!).
 *  3. Orientation-Locked Smart Aspect Snap (±5% tolerance): determines `isLandscape`
 *     (`width > height`, i.e. `ratio >= 1.0`) FIRST and only matches same-orientation
 *     standards. Free-form receipts/invoices outside ±5% preserve 100% of `realRatio`.
 *  4. Native Full-Res Pixel Preservation up to `MAX_OUTPUT_SIDE = 2800px` (never forces
 *     a < 2800px document region down to 1200px; never collapses a high-res photo < 600px).
 */

export type PaperStandardId =
  | 'a4-portrait'
  | 'a4-landscape'
  | 'letter-portrait'
  | 'letter-landscape'
  | 'id1-landscape'
  | 'id1-portrait';

export interface PaperStandard {
  id: PaperStandardId;
  label: string;
  /** width / height */
  ratio: number;
  isLandscape: boolean;
  /** Only snapped when explicitly requested (e.g. CCCD 2-sided mode or manual preset) */
  requiresExplicitMode?: boolean;
  /** Per-standard snap tolerance (A4/Letter ±5%) */
  tolerance?: number;
}

export const PAPER_STANDARDS: readonly PaperStandard[] = [
  { id: 'a4-portrait', label: 'A4 dọc', ratio: 1 / Math.SQRT2, isLandscape: false, tolerance: 0.05 },
  { id: 'a4-landscape', label: 'A4 ngang', ratio: Math.SQRT2, isLandscape: true, tolerance: 0.05 },
  { id: 'letter-portrait', label: 'Letter dọc', ratio: 8.5 / 11, isLandscape: false, tolerance: 0.05 },
  { id: 'letter-landscape', label: 'Letter ngang', ratio: 11 / 8.5, isLandscape: true, tolerance: 0.05 },
  {
    id: 'id1-landscape',
    label: 'Thẻ CCCD',
    ratio: 85.6 / 53.98,
    isLandscape: true,
    requiresExplicitMode: true,
    tolerance: 0.04,
  },
  {
    id: 'id1-portrait',
    label: 'Thẻ CCCD dọc',
    ratio: 53.98 / 85.6,
    isLandscape: false,
    requiresExplicitMode: true,
    tolerance: 0.04,
  },
];

/** Tight ±5% tolerance so free-form receipts & custom slips preserve 100% true geometry */
export const ASPECT_SNAP_TOLERANCE = 0.05;

export const MAX_OUTPUT_SIDE = 2800;
export const HARD_GUARD_MIN_LONG_EDGE = 600;
export const HARD_GUARD_SOURCE_THRESHOLD = 1000;

export type AspectMethod = 'zhang-he' | 'geometric-mean' | 'affine-fallback' | 'naive-2d';

export interface TrueAspectEstimate {
  /** Recovered physical width / height */
  ratio: number;
  /** Estimated focal length in pixels (null when near-frontal / fallback) */
  focalPx: number | null;
  method: AspectMethod;
}

type Vec3 = [number, number, number];

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function dist(ax: number, ay: number, bx: number, by: number): number {
  return Math.hypot(ax - bx, ay - by);
}

/**
 * Runtime contract guard: ensures all 4 quadrilateral vertices are strictly expressed in
 * normalized [0.0 .. 1.0] coordinates, NEVER raw detection-canvas pixel coordinates.
 */
export function assertNormalizedQuad(quad: QuadPoints, context = 'geometry'): QuadPoints {
  if (!Array.isArray(quad) || quad.length !== 4) {
    throw new Error(`[${context}] Quadrilateral phải gồm đúng 4 đỉnh [TL, TR, BR, BL].`);
  }
  const normalized: QuadPoints = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ];
  for (let i = 0; i < 4; i++) {
    const pt = quad[i];
    if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) {
      throw new Error(`[${context}] Đỉnh ${i} không hợp lệ (NaN/Infinity).`);
    }
    if (pt.x > 1.05 || pt.y > 1.05 || pt.x < -0.05 || pt.y < -0.05) {
      throw new Error(
        `[${context}] Vi phạm hệ tọa độ chuẩn hóa [0..1]: đỉnh ${i} = (${pt.x.toFixed(2)}, ${pt.y.toFixed(2)}).`
      );
    }
    normalized[i] = {
      x: Math.max(0, Math.min(1, pt.x)),
      y: Math.max(0, Math.min(1, pt.y)),
    };
  }
  return normalized;
}

/**
 * Geometric mean of opposite edges: `sqrt(top * bottom) / sqrt(left * right)`.
 */
export function geometricMeanAspectRatio(
  quad: QuadPoints,
  imgW: number,
  imgH: number
): number {
  const p = quad.map((q) => ({ x: q.x * imgW, y: q.y * imgH }));
  const top = Math.max(1e-4, dist(p[0].x, p[0].y, p[1].x, p[1].y));
  const bottom = Math.max(1e-4, dist(p[3].x, p[3].y, p[2].x, p[2].y));
  const left = Math.max(1e-4, dist(p[0].x, p[0].y, p[3].x, p[3].y));
  const right = Math.max(1e-4, dist(p[1].x, p[1].y, p[2].x, p[2].y));
  return Math.sqrt(top * bottom) / Math.max(1e-6, Math.sqrt(left * right));
}

export function naiveAspectRatio(quad: QuadPoints, imgW: number, imgH: number): number {
  const p = quad.map((q) => ({ x: q.x * imgW, y: q.y * imgH }));
  const top = dist(p[0].x, p[0].y, p[1].x, p[1].y);
  const bottom = dist(p[3].x, p[3].y, p[2].x, p[2].y);
  const left = dist(p[0].x, p[0].y, p[3].x, p[3].y);
  const right = dist(p[1].x, p[1].y, p[2].x, p[2].y);
  return (top + bottom) / Math.max(1e-6, left + right);
}

/**
 * Measures perspective convergence (foreshortening strength) across opposite quad sides.
 * Near-parallel sides (weak convergence) mean the camera is nearly perpendicular to the sheet,
 * where vanishing points lie near infinity and 2D geometric mean is far more stable than f^2.
 */
function hasStrongPerspectiveConvergence(
  quad: QuadPoints,
  imgW: number,
  imgH: number
): boolean {
  const p = quad.map((q) => ({ x: q.x * imgW, y: q.y * imgH }));
  const top = Math.max(1, dist(p[0].x, p[0].y, p[1].x, p[1].y));
  const bottom = Math.max(1, dist(p[3].x, p[3].y, p[2].x, p[2].y));
  const left = Math.max(1, dist(p[0].x, p[0].y, p[3].x, p[3].y));
  const right = Math.max(1, dist(p[1].x, p[1].y, p[2].x, p[2].y));

  const taperH = Math.abs(top - bottom) / Math.max(top, bottom);
  const taperV = Math.abs(left - right) / Math.max(left, right);
  // Require meaningful foreshortening on at least one pair of sides
  return Math.max(taperH, taperV) >= 0.045;
}

/**
 * Zhang & He (2007) true 3D rectangle aspect ratio from a perspective quad,
 * protected by convergence & orientation sanity checks so noisy vanishing points
 * NEVER invert a landscape receipt into a portrait sheet.
 */
export function estimateTrueAspectRatio(
  quad: QuadPoints,
  imgW: number,
  imgH: number
): TrueAspectEstimate {
  const safeQuad = assertNormalizedQuad(quad, 'estimateTrueAspectRatio');
  const geoRatio = geometricMeanAspectRatio(safeQuad, imgW, imgH);

  if (!hasStrongPerspectiveConvergence(safeQuad, imgW, imgH)) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const u0 = imgW / 2;
  const v0 = imgH / 2;
  const toH = (i: number): Vec3 => [safeQuad[i].x * imgW - u0, safeQuad[i].y * imgH - v0, 1];
  const m1 = toH(0); // TL
  const m2 = toH(1); // TR
  const m4 = toH(2); // BR
  const m3 = toH(3); // BL

  const c14 = cross(m1, m4);
  const den2 = dot(cross(m2, m4), m3);
  const den3 = dot(cross(m3, m4), m2);
  if (Math.abs(den2) < 1e-8 || Math.abs(den3) < 1e-8) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const k2 = dot(c14, m3) / den2;
  const k3 = dot(c14, m2) / den3;
  if (!Number.isFinite(k2) || !Number.isFinite(k3)) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const n2: Vec3 = [k2 * m2[0] - m1[0], k2 * m2[1] - m1[1], k2 * m2[2] - m1[2]];
  const n3: Vec3 = [k3 * m3[0] - m1[0], k3 * m3[1] - m1[1], k3 * m3[2] - m1[2]];

  const maxDim = Math.max(imgW, imgH);
  const denomF = n2[2] * n3[2];
  if (Math.abs(denomF) < 1e-6) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const candidateF2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / denomF;
  if (!Number.isFinite(candidateF2) || candidateF2 <= 0) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const focalPx = Math.sqrt(candidateF2);
  if (focalPx < 0.32 * maxDim || focalPx > 5.0 * maxDim) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const num = n2[0] * n2[0] + n2[1] * n2[1] + candidateF2 * n2[2] * n2[2];
  const den = n3[0] * n3[0] + n3[1] * n3[1] + candidateF2 * n3[2] * n3[2];
  if (den <= 1e-9 || num <= 0) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  const ratio = Math.sqrt(num / den);
  if (
    !Number.isFinite(ratio) ||
    ratio <= 0.12 ||
    ratio >= 8.5 ||
    ratio / geoRatio > 1.85 ||
    geoRatio / ratio > 1.85
  ) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  // Orientation lock: clearly landscape 2D quads (geoRatio > 1.15) cannot flip to strong portrait (< 0.85)
  if ((geoRatio > 1.15 && ratio < 0.88) || (geoRatio < 0.85 && ratio > 1.14)) {
    return { ratio: geoRatio, focalPx: null, method: 'geometric-mean' };
  }

  return { ratio, focalPx, method: 'zhang-he' };
}

/**
 * Orientation-Locked Smart Aspect Snap (±5% default):
 * Determines `isLandscape = ratio >= 1.0` FIRST and strictly compares ONLY against
 * paper standards with the matching orientation.
 * NEVER auto-snaps or labels regular documents/menus as `Thẻ CCCD` unless `allowIdCard: true`!
 */
export function snapToPaperStandard(
  ratio: number,
  toleranceOrOptions?: number | { tolerance?: number; allowIdCard?: boolean }
): PaperStandard | null {
  if (!Number.isFinite(ratio) || ratio <= 0) return null;
  const isLandscape = ratio >= 1.0;
  const opts =
    typeof toleranceOrOptions === 'number'
      ? { tolerance: toleranceOrOptions, allowIdCard: false }
      : {
          tolerance: toleranceOrOptions?.tolerance,
          allowIdCard: Boolean(toleranceOrOptions?.allowIdCard),
        };

  let best: PaperStandard | null = null;
  let bestErr = Infinity;
  for (const std of PAPER_STANDARDS) {
    if (std.isLandscape !== isLandscape) continue;
    if (std.requiresExplicitMode && !opts.allowIdCard) continue;
    const allowedTol = opts.tolerance ?? std.tolerance ?? ASPECT_SNAP_TOLERANCE;
    const err = Math.abs(ratio / std.ratio - 1);
    if (err <= allowedTol && err < bestErr) {
      bestErr = err;
      best = std;
    }
  }
  return best;
}

export interface TrueWarpDimensions {
  width: number;
  height: number;
  finalRatio: number;
  realRatio: number;
  naiveRatio: number;
  snappedTo: PaperStandard | null;
  focalPx: number | null;
  method: AspectMethod;
  guardTriggered: boolean;
}

/**
 * Computes full-resolution perspective-warp output dimensions (dstW, dstH) from
 * normalized [0..1] corners on the full-resolution source image (srcW, srcH).
 *
 * Preserves 100% of native document pixel resolution when <= maxLongEdge (default 2800px),
 * caps at maxLongEdge when larger, and activates Hard Guard if a high-res image (>= 1000px)
 * ever produces a collapsed (< 600px) warp.
 */
export function computeTrueWarpDimensions(
  quad: QuadPoints,
  srcW: number,
  srcH: number,
  maxLongEdge = MAX_OUTPUT_SIDE,
  options: { snap?: boolean; allowIdCard?: boolean } = {}
): TrueWarpDimensions {
  const safeQuad = assertNormalizedQuad(quad, 'computeTrueWarpDimensions');
  const cap = Math.min(Math.max(600, maxLongEdge), MAX_OUTPUT_SIDE);

  const p = safeQuad.map((q) => ({ x: q.x * srcW, y: q.y * srcH }));
  const topW = dist(p[0].x, p[0].y, p[1].x, p[1].y);
  const bottomW = dist(p[3].x, p[3].y, p[2].x, p[2].y);
  const leftH = dist(p[0].x, p[0].y, p[3].x, p[3].y);
  const rightH = dist(p[1].x, p[1].y, p[2].x, p[2].y);

  const w2d = Math.max(topW, bottomW);
  const h2d = Math.max(leftH, rightH);
  const longestQuadEdge = Math.max(w2d, h2d);
  const naiveRatio = naiveAspectRatio(safeQuad, srcW, srcH);

  const est = estimateTrueAspectRatio(safeQuad, srcW, srcH);
  const realRatio = est.ratio;
  const method = est.method;
  const focalPx = est.focalPx;

  const snappedTo =
    options.snap === false
      ? null
      : snapToPaperStandard(realRatio, { allowIdCard: options.allowIdCard });
  const finalRatio = snappedTo ? snappedTo.ratio : realRatio;

  // Preserve 100% of the captured pixel density along the un-foreshortened axis
  let outW: number;
  let outH: number;
  if (w2d / Math.max(1, h2d) < finalRatio) {
    outH = h2d;
    outW = h2d * finalRatio;
  } else {
    outW = w2d;
    outH = w2d / finalRatio;
  }

  const currLong = Math.max(outW, outH);
  if (currLong < longestQuadEdge && currLong > 0) {
    const s = longestQuadEdge / currLong;
    outW *= s;
    outH *= s;
  }

  const srcLongEdge = Math.max(srcW, srcH);
  let guardTriggered = false;

  // Hard Guard Assertion: recover collapsed tiny warps on high-res photos (>= 1000px)
  if (srcLongEdge >= HARD_GUARD_SOURCE_THRESHOLD && Math.max(outW, outH) < HARD_GUARD_MIN_LONG_EDGE) {
    guardTriggered = true;
    const targetLong = Math.min(cap, Math.max(1200, Math.round(srcLongEdge * 0.8)));
    console.warn(
      `[Vision Guard] Phát hiện đầu ra warp bất thường (${Math.round(outW)}×${Math.round(outH)}px từ ảnh gốc ${srcW}×${srcH}px). Tự động phục hồi cạnh dài lên ${targetLong}px.`
    );
    if (finalRatio >= 1) {
      outW = targetLong;
      outH = targetLong / finalRatio;
    } else {
      outH = targetLong;
      outW = targetLong * finalRatio;
    }
  }

  // Only scale down if native document resolution exceeds MAX_OUTPUT_SIDE (2800px);
  // NEVER shrink a < 2800px document region!
  const finalLong = Math.max(outW, outH);
  if (finalLong > cap) {
    const s = cap / finalLong;
    outW *= s;
    outH *= s;
  }

  let finalW = Math.max(64, Math.round(outW));
  let finalH = Math.max(64, Math.round(outH));

  // Final orientation consistency assertion: snappedTo orientation MUST match finalW vs finalH
  let verifiedSnap = snappedTo;
  if (verifiedSnap && (finalW > finalH) !== verifiedSnap.isLandscape) {
    verifiedSnap = snapToPaperStandard(finalW / Math.max(1, finalH));
  }

  return {
    width: finalW,
    height: finalH,
    finalRatio,
    realRatio,
    naiveRatio,
    snappedTo: verifiedSnap,
    focalPx,
    method,
    guardTriggered,
  };
}
