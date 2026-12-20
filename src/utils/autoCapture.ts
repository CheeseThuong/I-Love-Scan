import type { QuadPoints } from '../types/scanner';
import { cloneQuad, maxCornerDelta } from './geometry.ts';

export type AutoCapturePhase =
  | 'idle'
  | 'searching'
  | 'unstable'
  | 'blurry'
  | 'locking'
  | 'triggered'
  | 'cooldown';

export interface AutoCaptureConfig {
  /** Number of consecutive stable & sharp frames required before auto-capture triggers (spec: 5) */
  requiredStableFrames: number;
  /** Maximum allowed corner drift per axis as fraction of frame size (spec: < 0.02 = 2%) */
  maxJitterFraction: number;
  /** Minimum OpenCV Laplacian Variance sharpness score required (anti-blur guard) */
  minSharpness: number;
  /** Minimum cooldown (ms) after triggering a capture before another auto-capture can occur */
  cooldownMs: number;
  /** After cooldown in Batch mode, require the page to move/change before auto-capturing again */
  requireSceneChangeAfterCapture: boolean;
}

export interface AutoCaptureFrameInput {
  /** Detected valid 4-corner quad (or null when no document found / full-frame fallback) */
  corners: QuadPoints | null;
  /** OpenCV Laplacian Variance sharpness score for this frame */
  sharpness: number;
  /** Monotonic timestamp in ms (performance.now()) */
  nowMs: number;
}

export interface AutoCaptureSnapshot {
  phase: AutoCapturePhase;
  stableFrames: number;
  requiredFrames: number;
  /** Progress in [0..1] toward auto-capture trigger */
  progress: number;
  /** True on the exact frame that auto-capture fires */
  shouldCapture: boolean;
  /** Max corner drift compared to previous frame (normalized 0..1) */
  lastDelta: number;
  /** Current Laplacian variance sharpness */
  sharpness: number;
  /** True if current frame passes sharpness threshold */
  isSharp: boolean;
  /** Human-readable Vietnamese status hint for camera HUD */
  message: string;
}

export const DEFAULT_AUTO_CAPTURE_CONFIG: AutoCaptureConfig = {
  requiredStableFrames: 5,
  maxJitterFraction: 0.02, // 2% of frame width/height
  minSharpness: 85,
  cooldownMs: 1600,
  requireSceneChangeAfterCapture: true,
};

/**
 * Deterministic Auto-Capture state machine:
 * Fires ONLY when 4 detected corners remain within < 2% frame jitter for 5 consecutive
 * frames AND OpenCV Laplacian Variance exceeds the anti-blur threshold.
 * After firing, enters cooldown and waits for the user to swap/reposition the document
 * so Batch shooting never duplicates the same page twice.
 */
export class AutoCaptureController {
  private readonly cfg: AutoCaptureConfig;
  private stableFrames = 0;
  private prevQuad: QuadPoints | null = null;
  private anchorQuad: QuadPoints | null = null;
  private lastCapturedQuad: QuadPoints | null = null;
  private cooldownUntilMs = 0;
  private waitingForSceneChange = false;

  constructor(config?: Partial<AutoCaptureConfig>) {
    this.cfg = { ...DEFAULT_AUTO_CAPTURE_CONFIG, ...(config ?? {}) };
  }

  get config(): AutoCaptureConfig {
    return this.cfg;
  }

  reset(): void {
    this.stableFrames = 0;
    this.prevQuad = null;
    this.anchorQuad = null;
    this.lastCapturedQuad = null;
    this.cooldownUntilMs = 0;
    this.waitingForSceneChange = false;
  }

  /** Call after a manual capture so auto-capture also respects cooldown cleanly. */
  notifyManualCapture(nowMs: number, currentQuad: QuadPoints | null): void {
    this.stableFrames = 0;
    this.prevQuad = null;
    this.anchorQuad = null;
    this.cooldownUntilMs = nowMs + this.cfg.cooldownMs;
    this.lastCapturedQuad = currentQuad ? cloneQuad(currentQuad) : null;
    this.waitingForSceneChange = Boolean(
      this.cfg.requireSceneChangeAfterCapture && this.lastCapturedQuad
    );
  }

  step(input: AutoCaptureFrameInput): AutoCaptureSnapshot {
    const { corners, sharpness, nowMs } = input;
    const isSharp = sharpness >= this.cfg.minSharpness;

    // 1. Cooldown window immediately after capture
    if (nowMs < this.cooldownUntilMs) {
      return {
        phase: 'cooldown',
        stableFrames: 0,
        requiredFrames: this.cfg.requiredStableFrames,
        progress: 0,
        shouldCapture: false,
        lastDelta: 0,
        sharpness,
        isSharp,
        message: 'Đã lưu vào hàng đợi • Đổi sang trang tiếp theo',
      };
    }

    // 2. If no valid 4-corner document detected
    if (!corners) {
      this.stableFrames = 0;
      this.prevQuad = null;
      this.anchorQuad = null;
      // Moving document out of frame satisfies scene change for next batch page
      this.waitingForSceneChange = false;
      this.lastCapturedQuad = null;
      return {
        phase: 'searching',
        stableFrames: 0,
        requiredFrames: this.cfg.requiredStableFrames,
        progress: 0,
        shouldCapture: false,
        lastDelta: 1,
        sharpness,
        isSharp,
        message: 'Đưa tài liệu vào khung hình',
      };
    }

    // 3. In Batch mode, avoid re-capturing the exact same stationary document
    if (this.waitingForSceneChange && this.lastCapturedQuad) {
      const movedFromLast = maxCornerDelta(corners, this.lastCapturedQuad);
      if (movedFromLast < 0.05) {
        return {
          phase: 'cooldown',
          stableFrames: 0,
          requiredFrames: this.cfg.requiredStableFrames,
          progress: 0,
          shouldCapture: false,
          lastDelta: movedFromLast,
          sharpness,
          isSharp,
          message: 'Đổi trang tiếp theo để tự động chụp',
        };
      }
      this.waitingForSceneChange = false;
      this.lastCapturedQuad = null;
      this.stableFrames = 0;
      this.prevQuad = null;
      this.anchorQuad = null;
    }

    // 4. First valid frame of a potential stability streak
    if (!this.prevQuad || !this.anchorQuad) {
      this.prevQuad = cloneQuad(corners);
      this.anchorQuad = cloneQuad(corners);
      if (!isSharp) {
        this.stableFrames = 0;
        return {
          phase: 'blurry',
          stableFrames: 0,
          requiredFrames: this.cfg.requiredStableFrames,
          progress: 0,
          shouldCapture: false,
          lastDelta: 0,
          sharpness,
          isSharp: false,
          message: `Ảnh đang mờ (độ nét ${Math.round(sharpness)}/${this.cfg.minSharpness}) — Giữ yên máy`,
        };
      }
      this.stableFrames = 1;
      return {
        phase: 'locking',
        stableFrames: 1,
        requiredFrames: this.cfg.requiredStableFrames,
        progress: 1 / this.cfg.requiredStableFrames,
        shouldCapture: false,
        lastDelta: 0,
        sharpness,
        isSharp: true,
        message: `Giữ yên... (1/${this.cfg.requiredStableFrames})`,
      };
    }

    // 5. Evaluate frame-to-frame jitter AND total drift from streak anchor (< 2% of frame)
    const stepDelta = maxCornerDelta(corners, this.prevQuad);
    const anchorDelta = maxCornerDelta(corners, this.anchorQuad);
    const effectiveDelta = Math.max(stepDelta, anchorDelta);
    this.prevQuad = cloneQuad(corners);

    if (effectiveDelta >= this.cfg.maxJitterFraction) {
      // Corner moved >= 2% -> reset stability streak with new anchor
      this.anchorQuad = cloneQuad(corners);
      this.stableFrames = 0;
      return {
        phase: 'unstable',
        stableFrames: 0,
        requiredFrames: this.cfg.requiredStableFrames,
        progress: 0,
        shouldCapture: false,
        lastDelta: effectiveDelta,
        sharpness,
        isSharp,
        message: 'Đang di chuyển — Giữ cố định 4 góc',
      };
    }

    // 6. Corners are stable (< 2%), now enforce anti-blur Laplacian variance threshold
    if (!isSharp) {
      this.stableFrames = 0;
      return {
        phase: 'blurry',
        stableFrames: 0,
        requiredFrames: this.cfg.requiredStableFrames,
        progress: 0,
        shouldCapture: false,
        lastDelta: effectiveDelta,
        sharpness,
        isSharp: false,
        message: `Chưa đủ độ nét (${Math.round(sharpness)}/${this.cfg.minSharpness}) — Lấy nét lại`,
      };
    }

    // 7. Both stability (< 2%) AND sharpness (>= threshold) passed!
    this.stableFrames += 1;
    const progress = Math.min(1, this.stableFrames / this.cfg.requiredStableFrames);

    if (this.stableFrames >= this.cfg.requiredStableFrames) {
      this.stableFrames = 0;
      this.prevQuad = null;
      this.anchorQuad = null;
      this.cooldownUntilMs = nowMs + this.cfg.cooldownMs;
      this.lastCapturedQuad = cloneQuad(corners);
      this.waitingForSceneChange = this.cfg.requireSceneChangeAfterCapture;

      return {
        phase: 'triggered',
        stableFrames: this.cfg.requiredStableFrames,
        requiredFrames: this.cfg.requiredStableFrames,
        progress: 1,
        shouldCapture: true,
        lastDelta: effectiveDelta,
        sharpness,
        isSharp: true,
        message: 'Tự động chụp!',
      };
    }

    return {
      phase: 'locking',
      stableFrames: this.stableFrames,
      requiredFrames: this.cfg.requiredStableFrames,
      progress,
      shouldCapture: false,
      lastDelta: effectiveDelta,
      sharpness,
      isSharp: true,
      message: `Giữ yên... (${this.stableFrames}/${this.cfg.requiredStableFrames})`,
    };
  }
}

