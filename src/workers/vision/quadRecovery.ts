import type { Point2D, QuadPoints } from '../../types/scanner';
import {
  clampQuad,
  cornerAnglesDeg,
  orderQuadPoints,
  quadArea,
} from '../../utils/geometry.ts';

interface PolygonEdge {
  index: number;
  p1: Point2D;
  p2: Point2D;
  mid: Point2D;
  length: number;
  /** Direction unit vector */
  ux: number;
  uy: number;
  /** Orientation angle in [0, PI) */
  angle: number;
  /** Normal form: a*x + b*y + c = 0 with a^2 + b^2 = 1 */
  a: number;
  b: number;
  c: number;
}

function makeEdge(index: number, p1: Point2D, p2: Point2D): PolygonEdge | null {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const length = Math.hypot(dx, dy);
  if (length < 1e-4) return null;

  const ux = dx / length;
  const uy = dy / length;
  let angle = Math.atan2(dy, dx);
  if (angle < 0) angle += Math.PI;
  if (angle >= Math.PI) angle -= Math.PI;

  // Unit normal (-uy, ux)
  const a = -uy;
  const b = ux;
  const c = -(a * p1.x + b * p1.y);

  return {
    index,
    p1,
    p2,
    mid: { x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5 },
    length,
    ux,
    uy,
    angle,
    a,
    b,
    c,
  };
}

function angleDiffRad(a1: number, a2: number): number {
  const diff = Math.abs(a1 - a2);
  return Math.min(diff, Math.PI - diff);
}

function pointToLineDistance(pt: Point2D, edge: PolygonEdge): number {
  return Math.abs(edge.a * pt.x + edge.b * pt.y + edge.c);
}

/**
 * Fits a single clean line through a collinear cluster of polygon edges using
 * length-weighted Principal Component Analysis (orthogonal total least squares).
 */
function fitLineFromCluster(cluster: PolygonEdge[]): PolygonEdge | null {
  if (cluster.length === 1) return cluster[0];

  // Sample weighted endpoints (weight = edge length)
  let totalW = 0;
  let meanX = 0;
  let meanY = 0;
  for (const e of cluster) {
    const w = e.length;
    totalW += w * 2;
    meanX += (e.p1.x + e.p2.x) * w;
    meanY += (e.p1.y + e.p2.y) * w;
  }
  if (totalW <= 1e-6) return cluster[0];
  meanX /= totalW;
  meanY /= totalW;

  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (const e of cluster) {
    const w = e.length;
    for (const p of [e.p1, e.p2]) {
      const dx = p.x - meanX;
      const dy = p.y - meanY;
      sxx += w * dx * dx;
      syy += w * dy * dy;
      sxy += w * dx * dy;
    }
  }

  // Principal eigenvector angle: 0.5 * atan2(2*sxy, sxx - syy)
  const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const ux = Math.cos(theta);
  const uy = Math.sin(theta);
  const a = -uy;
  const b = ux;
  const c = -(a * meanX + b * meanY);

  let angle = theta;
  while (angle < 0) angle += Math.PI;
  while (angle >= Math.PI) angle -= Math.PI;

  const totalLen = cluster.reduce((acc, e) => acc + e.length, 0);
  const minIndex = Math.min(...cluster.map((e) => e.index));

  return {
    index: minIndex,
    p1: { x: meanX - ux * 50, y: meanY - uy * 50 },
    p2: { x: meanX + ux * 50, y: meanY + uy * 50 },
    mid: { x: meanX, y: meanY },
    length: totalLen,
    ux,
    uy,
    angle,
    a,
    b,
    c,
  };
}

function intersectLines(l1: PolygonEdge, l2: PolygonEdge): Point2D | null {
  const det = l1.a * l2.b - l2.a * l1.b;
  if (Math.abs(det) < 1e-5) return null;
  const x = (l1.b * l2.c - l2.b * l1.c) / det;
  const y = (l2.a * l1.c - l1.a * l2.c) / det;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

/**
 * Recovers an exact sharp 4-corner quadrilateral from a 5+ vertex convex hull polygon
 * (e.g., when a finger occludes 1 corner, paper edge is chipped/folded, or an ONNX
 * segmentation mask produces rounded corners):
 *
 *  1. Builds all perimeter edges in pixel coordinates (W x H).
 *  2. Merges collinear / same-side segments (within 18° and 8% perpendicular offset)
 *     via length-weighted orthogonal line fitting so even broken sides align cleanly.
 *  3. Picks the 4 longest distinct document sides.
 *  4. Orders those 4 sides cyclically around the polygon perimeter and computes the
 *     4 mathematical line-line intersections to reconstruct the true sharp corners.
 */
export function recoverQuadFromPolygon(
  polygonPx: Point2D[],
  W: number,
  H: number
): QuadPoints | null {
  const n = polygonPx.length;
  if (n < 4) return null;

  if (n === 4) {
    const norm = polygonPx.map((p) => ({ x: p.x / W, y: p.y / H }));
    return clampQuad(orderQuadPoints(norm));
  }

  const minDim = Math.min(W, H);
  const edges: PolygonEdge[] = [];
  for (let i = 0; i < n; i++) {
    const e = makeEdge(i, polygonPx[i], polygonPx[(i + 1) % n]);
    if (e && e.length >= Math.max(4, minDim * 0.02)) {
      edges.push(e);
    }
  }
  if (edges.length < 4) return null;

  // Sort longest edges first and cluster collinear same-side segments
  const byLength = [...edges].sort((a, b) => b.length - a.length);
  const angleTolRad = (18 * Math.PI) / 180;
  const distTolPx = minDim * 0.085;

  const sideClusters: PolygonEdge[][] = [];
  for (const edge of byLength) {
    let matchedCluster: PolygonEdge[] | null = null;
    for (const cluster of sideClusters) {
      const rep = cluster[0];
      if (
        angleDiffRad(edge.angle, rep.angle) <= angleTolRad &&
        pointToLineDistance(edge.mid, rep) <= distTolPx
      ) {
        matchedCluster = cluster;
        break;
      }
    }
    if (matchedCluster) {
      matchedCluster.push(edge);
    } else {
      sideClusters.push([edge]);
    }
  }

  if (sideClusters.length < 4) return null;

  // Fit 1 clean line per side cluster, rank by total side length, take the 4 longest sides
  const fittedSides = sideClusters
    .map((cluster) => fitLineFromCluster(cluster))
    .filter((s): s is PolygonEdge => s !== null)
    .sort((a, b) => b.length - a.length);

  if (fittedSides.length < 4) return null;

  // Pick top 4 sides while verifying we don't pick 3 parallel sides (at most 2 near-parallel)
  const chosen: PolygonEdge[] = [];
  const parallelTol = (22 * Math.PI) / 180;
  for (const side of fittedSides) {
    const parallelCount = chosen.filter(
      (c) => angleDiffRad(c.angle, side.angle) < parallelTol
    ).length;
    if (parallelCount >= 2) continue;
    chosen.push(side);
    if (chosen.length === 4) break;
  }
  if (chosen.length < 4) return null;

  // Order the 4 sides cyclically around the polygon centroid by midpoint polar angle
  const cx = chosen.reduce((s, e) => s + e.mid.x, 0) / 4;
  const cy = chosen.reduce((s, e) => s + e.mid.y, 0) / 4;
  chosen.sort(
    (a, b) => Math.atan2(a.mid.y - cy, a.mid.x - cx) - Math.atan2(b.mid.y - cy, b.mid.x - cx)
  );

  // Intersect adjacent cyclic sides to obtain the 4 reconstructed corners
  const cornersPx: Point2D[] = [];
  for (let i = 0; i < 4; i++) {
    const l1 = chosen[i];
    const l2 = chosen[(i + 1) % 4];
    const pt = intersectLines(l1, l2);
    if (!pt) return null;
    // Reject wildly diverging intersections (tolerance: 18% outside image bounds)
    if (
      pt.x < -W * 0.18 ||
      pt.x > W * 1.18 ||
      pt.y < -H * 0.18 ||
      pt.y > H * 1.18
    ) {
      return null;
    }
    cornersPx.push(pt);
  }

  const normQuad = clampQuad(
    orderQuadPoints(cornersPx.map((p) => ({ x: p.x / W, y: p.y / H })))
  );

  // Sanity check recovered quad area & interior angles
  if (quadArea(normQuad) < 0.03) return null;
  const angles = cornerAnglesDeg(normQuad, W, H);
  if (angles.some((a) => a < 45 || a > 135)) return null;

  return normQuad;
}

