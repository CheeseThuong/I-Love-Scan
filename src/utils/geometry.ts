import type { Point2D, QuadPoints } from '../types/scanner';

export const DEFAULT_FULL_FRAME_QUAD: QuadPoints = [
  { x: 0.02, y: 0.02 },
  { x: 0.98, y: 0.02 },
  { x: 0.98, y: 0.98 },
  { x: 0.02, y: 0.98 },
];

/** Exact full image quad (no inset) — used for PDF pages & pre-composed CCCD pages. */
export const FULL_IMAGE_QUAD: QuadPoints = [
  { x: 0, y: 0 },
  { x: 1, y: 0 },
  { x: 1, y: 1 },
  { x: 0, y: 1 },
];

export const MAX_OUTPUT_SIDE = 2800;
export const MAX_STORAGE_LONG_EDGE = 2800;
export const THUMBNAIL_LONG_EDGE = 360;

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

export function distance2D(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Orders 4 arbitrary 2D points strictly into [TL, TR, BR, BL].
 */
export function orderQuadPoints(points: Point2D[]): QuadPoints {
  if (points.length !== 4) {
    return [
      { ...DEFAULT_FULL_FRAME_QUAD[0] },
      { ...DEFAULT_FULL_FRAME_QUAD[1] },
      { ...DEFAULT_FULL_FRAME_QUAD[2] },
      { ...DEFAULT_FULL_FRAME_QUAD[3] },
    ];
  }

  // Sort by centroid angle first, then pick top-left as minimum (x + y)
  const cx = points.reduce((s, p) => s + p.x, 0) / 4;
  const cy = points.reduce((s, p) => s + p.y, 0) / 4;

  // Sort clockwise in image coords (x right, y down): atan2(y - cy, x - cx) ascending goes:
  // -PI..0 (top) -> 0..PI (bottom), specifically TL (-3pi/4) -> TR (-pi/4) -> BR (+pi/4) -> BL (+3pi/4)
  const sorted = [...points].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
  );

  // Rotate array so index 0 has smallest (x + y) -> Top-Left
  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const sum = sorted[i].x + sorted[i].y;
    if (sum < minSum) {
      minSum = sum;
      tlIdx = i;
    }
  }

  const ordered: Point2D[] = [
    sorted[tlIdx % 4],
    sorted[(tlIdx + 1) % 4],
    sorted[(tlIdx + 2) % 4],
    sorted[(tlIdx + 3) % 4],
  ];

  // Ensure clockwise winding (signed area > 0 in screen coords x-right, y-down)
  const area2 =
    (ordered[1].x - ordered[0].x) * (ordered[2].y - ordered[0].y) -
    (ordered[1].y - ordered[0].y) * (ordered[2].x - ordered[0].x);
  if (area2 < 0) {
    const tmp = ordered[1];
    ordered[1] = ordered[3];
    ordered[3] = tmp;
  }

  return [
    { x: ordered[0].x, y: ordered[0].y },
    { x: ordered[1].x, y: ordered[1].y },
    { x: ordered[2].x, y: ordered[2].y },
    { x: ordered[3].x, y: ordered[3].y },
  ];
}

export function quadArea(quad: QuadPoints): number {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const curr = quad[i];
    const next = quad[(i + 1) % 4];
    sum += curr.x * next.y - next.x * curr.y;
  }
  return Math.abs(sum) * 0.5;
}

export function isConvexQuad(quad: QuadPoints): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = quad[i];
    const p1 = quad[(i + 1) % 4];
    const p2 = quad[(i + 2) % 4];
    const cross = (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
    if (Math.abs(cross) < 1e-7) return false;
    const curSign = cross > 0 ? 1 : -1;
    if (sign === 0) {
      sign = curSign;
    } else if (sign !== curSign) {
      return false;
    }
  }
  return true;
}

export function minCornerAngleDeg(quad: QuadPoints): number {
  let minDeg = 180;
  for (let i = 0; i < 4; i++) {
    const prev = quad[(i + 3) % 4];
    const curr = quad[i];
    const next = quad[(i + 1) % 4];
    const v1x = prev.x - curr.x;
    const v1y = prev.y - curr.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const len1 = Math.hypot(v1x, v1y);
    const len2 = Math.hypot(v2x, v2y);
    if (len1 < 1e-6 || len2 < 1e-6) return 0;
    const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (len1 * len2)));
    const deg = (Math.acos(cos) * 180) / Math.PI;
    if (deg < minDeg) minDeg = deg;
  }
  return minDeg;
}

export function validateNormalizedQuad(
  quad: QuadPoints,
  minAreaFraction = 0.05,
  minAngleDeg = 25
): boolean {
  for (const pt of quad) {
    if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) return false;
    if (pt.x < -0.02 || pt.x > 1.02 || pt.y < -0.02 || pt.y > 1.02) return false;
  }
  if (!isConvexQuad(quad)) return false;
  if (quadArea(quad) < minAreaFraction) return false;
  if (minCornerAngleDeg(quad) < minAngleDeg) return false;
  return true;
}

export function cloneQuad(quad: QuadPoints): QuadPoints {
  return [
    { x: quad[0].x, y: quad[0].y },
    { x: quad[1].x, y: quad[1].y },
    { x: quad[2].x, y: quad[2].y },
    { x: quad[3].x, y: quad[3].y },
  ];
}

/** Mean Euclidean displacement of corresponding corners (normalized units). */
export function meanCornerDelta(a: QuadPoints, b: QuadPoints): number {
  let sum = 0;
  for (let i = 0; i < 4; i++) sum += distance2D(a[i], b[i]);
  return sum / 4;
}

/**
 * Largest per-axis corner displacement, expressed as a fraction of the frame
 * width (x) / height (y). 0.02 === "2% of the frame size".
 */
export function maxCornerDelta(a: QuadPoints, b: QuadPoints): number {
  let max = 0;
  for (let i = 0; i < 4; i++) {
    max = Math.max(max, Math.abs(a[i].x - b[i].x), Math.abs(a[i].y - b[i].y));
  }
  return max;
}

/** Interior corner angles (degrees) measured in real pixel space. */
export function cornerAnglesDeg(quad: QuadPoints, width: number, height: number): number[] {
  const pts = quad.map((p) => ({ x: p.x * width, y: p.y * height }));
  const angles: number[] = [];
  for (let i = 0; i < 4; i++) {
    const prev = pts[(i + 3) % 4];
    const curr = pts[i];
    const next = pts[(i + 1) % 4];
    const v1x = prev.x - curr.x;
    const v1y = prev.y - curr.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);
    if (l1 < 1e-6 || l2 < 1e-6) {
      angles.push(0);
      continue;
    }
    const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
    angles.push((Math.acos(cos) * 180) / Math.PI);
  }
  return angles;
}

export function lerpQuad(a: QuadPoints, b: QuadPoints, t: number): QuadPoints {
  return [0, 1, 2, 3].map((i) => ({
    x: a[i].x + (b[i].x - a[i].x) * t,
    y: a[i].y + (b[i].y - a[i].y) * t,
  })) as QuadPoints;
}

export function clampQuad(quad: QuadPoints): QuadPoints {
  return [
    { x: clamp01(quad[0].x), y: clamp01(quad[0].y) },
    { x: clamp01(quad[1].x), y: clamp01(quad[1].y) },
    { x: clamp01(quad[2].x), y: clamp01(quad[2].y) },
    { x: clamp01(quad[3].x), y: clamp01(quad[3].y) },
  ];
}

/**
 * Computes physical perspective-corrected output dimensions from a normalized quad
 * on an image of size (srcWidth, srcHeight), clamping long edge to <= maxLongEdge.
 */
export function computeWarpedDimensions(
  quad: QuadPoints,
  srcWidth: number,
  srcHeight: number,
  maxLongEdge = MAX_STORAGE_LONG_EDGE
): { width: number; height: number } {
  const tl = { x: quad[0].x * srcWidth, y: quad[0].y * srcHeight };
  const tr = { x: quad[1].x * srcWidth, y: quad[1].y * srcHeight };
  const br = { x: quad[2].x * srcWidth, y: quad[2].y * srcHeight };
  const bl = { x: quad[3].x * srcWidth, y: quad[3].y * srcHeight };

  const topWidth = distance2D(tl, tr);
  const bottomWidth = distance2D(bl, br);
  const leftHeight = distance2D(tl, bl);
  const rightHeight = distance2D(tr, br);

  let outW = Math.max(64, Math.round(Math.max(topWidth, bottomWidth)));
  let outH = Math.max(64, Math.round(Math.max(leftHeight, rightHeight)));

  const longEdge = Math.max(outW, outH);
  if (longEdge > maxLongEdge) {
    const scale = maxLongEdge / longEdge;
    outW = Math.max(64, Math.round(outW * scale));
    outH = Math.max(64, Math.round(outH * scale));
  }

  return { width: outW, height: outH };
}

