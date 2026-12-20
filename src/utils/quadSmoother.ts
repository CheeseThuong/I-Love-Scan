import type { QuadPoints } from '../types/scanner';
import { clampQuad, cloneQuad, lerpQuad, maxCornerDelta } from './geometry.ts';

export interface QuadSmootherOptions {
  /** Base EMA smoothing factor for normal hand motion (default 0.35) */
  alpha?: number;
  /** Low EMA alpha used when locked-on / stable so the frame sits rock-solid (default 0.14) */
  lockedAlpha?: number;
  /** Responsive high alpha for brisk hand pans (default 0.62) */
  fastAlpha?: number;
  /** Snap immediately (bypass EMA lag) when corner jump exceeds this normalized fraction */
  snapThreshold?: number;
  /** Number of consecutive missed detections before clearing the smoothed quad */
  maxMissedFrames?: number;
}

export interface QuadSmootherUpdateOptions {
  /** True while Auto-Capture is locking onto a stationary, sharp document */
  locked?: boolean;
}

/**
 * Adaptive Exponential Moving Average (EMA) smoother with Lock-On stabilization
 * for real-time 4-corner document overlays:
 *  - Magnetic low-alpha stabilization during Auto-Capture lock-on (zero micro-tremor)
 *  - Smooth mid-alpha tracking during gentle positioning
 *  - High-alpha fast tracking during rapid camera pans
 *  - Instant snap when switching pages (>= snapThreshold)
 */
export class QuadEmaSmoother {
  private readonly alpha: number;
  private readonly lockedAlpha: number;
  private readonly fastAlpha: number;
  private readonly snapThreshold: number;
  private readonly maxMissedFrames: number;

  private current: QuadPoints | null = null;
  private missedFrames = 0;
  private _isLocked = false;

  constructor(options: QuadSmootherOptions = {}) {
    this.alpha = options.alpha ?? 0.35;
    this.lockedAlpha = options.lockedAlpha ?? 0.14;
    this.fastAlpha = options.fastAlpha ?? 0.62;
    this.snapThreshold = options.snapThreshold ?? 0.2;
    this.maxMissedFrames = options.maxMissedFrames ?? 3;
  }

  update(
    rawQuad: QuadPoints | null,
    options?: QuadSmootherUpdateOptions
  ): QuadPoints | null {
    if (!rawQuad) {
      this._isLocked = false;
      this.missedFrames += 1;
      if (this.missedFrames > this.maxMissedFrames) {
        this.current = null;
      }
      return this.current ? cloneQuad(this.current) : null;
    }

    this.missedFrames = 0;
    const clamped = clampQuad(rawQuad);

    if (!this.current) {
      this._isLocked = Boolean(options?.locked);
      this.current = cloneQuad(clamped);
      return cloneQuad(this.current);
    }

    const delta = maxCornerDelta(this.current, clamped);
    if (delta >= this.snapThreshold) {
      this._isLocked = false;
      this.current = cloneQuad(clamped);
      return cloneQuad(this.current);
    }

    const locked = Boolean(options?.locked && delta < 0.025);
    this._isLocked = locked;

    let effectiveAlpha: number;
    if (locked) {
      // Magnetic lock-on damping while counting 1/5 -> 5/5 stable frames
      effectiveAlpha = this.lockedAlpha;
    } else if (delta < 0.006) {
      effectiveAlpha = this.alpha * 0.5;
    } else if (delta >= 0.06) {
      effectiveAlpha = this.fastAlpha;
    } else {
      effectiveAlpha = this.alpha;
    }

    this.current = clampQuad(lerpQuad(this.current, clamped, effectiveAlpha));
    return cloneQuad(this.current);
  }

  get value(): QuadPoints | null {
    return this.current ? cloneQuad(this.current) : null;
  }

  get isLocked(): boolean {
    return this._isLocked;
  }

  reset(): void {
    this.current = null;
    this.missedFrames = 0;
    this._isLocked = false;
  }
}
