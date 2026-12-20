import type { QuadPoints } from '../types/scanner';
import { clampQuad, cloneQuad, lerpQuad, maxCornerDelta } from './geometry.ts';

export interface QuadSmootherOptions {
  /** Base EMA smoothing factor alpha in (0, 1]. Higher = snappier, lower = smoother. */
  alpha?: number;
  /** Snap immediately (bypass EMA lag) when corner jump exceeds this normalized fraction */
  snapThreshold?: number;
  /** Number of consecutive missed detections before clearing the smoothed quad */
  maxMissedFrames?: number;
}

/**
 * Exponential Moving Average (EMA) smoother for real-time 4-corner document polygons.
 * Eliminates high-frequency jitter on live camera previews while snapping cleanly
 * when the user switches to a new document page.
 */
export class QuadEmaSmoother {
  private readonly alpha: number;
  private readonly snapThreshold: number;
  private readonly maxMissedFrames: number;

  private current: QuadPoints | null = null;
  private missedFrames = 0;

  constructor(options: QuadSmootherOptions = {}) {
    this.alpha = options.alpha ?? 0.35;
    this.snapThreshold = options.snapThreshold ?? 0.22;
    this.maxMissedFrames = options.maxMissedFrames ?? 3;
  }

  /**
   * Feeds a newly detected raw quadrilateral (or null if no valid document was found)
   * and returns the EMA-smoothed quadrilateral to render.
   */
  update(rawQuad: QuadPoints | null): QuadPoints | null {
    if (!rawQuad) {
      this.missedFrames += 1;
      if (this.missedFrames > this.maxMissedFrames) {
        this.current = null;
      }
      return this.current ? cloneQuad(this.current) : null;
    }

    this.missedFrames = 0;
    const clamped = clampQuad(rawQuad);

    if (!this.current) {
      this.current = cloneQuad(clamped);
      return cloneQuad(this.current);
    }

    const delta = maxCornerDelta(this.current, clamped);
    if (delta >= this.snapThreshold) {
      // Large scene transition (e.g. swapped page): snap without sluggish lag
      this.current = cloneQuad(clamped);
      return cloneQuad(this.current);
    }

    // Dead-band micro-jitter suppression + adaptive EMA
    const adaptiveAlpha = delta < 0.004 ? this.alpha * 0.45 : this.alpha;
    this.current = clampQuad(lerpQuad(this.current, clamped, adaptiveAlpha));
    return cloneQuad(this.current);
  }

  get value(): QuadPoints | null {
    return this.current ? cloneQuad(this.current) : null;
  }

  reset(): void {
    this.current = null;
    this.missedFrames = 0;
  }
}

