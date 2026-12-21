/**
 * Safari iOS & Mobile GPU Memory Safety Helpers.
 *
 * Explicitly shrinking temporary canvases to 0x0 immediately releases their
 * WebKit/Skia backing textures instead of waiting for unpredictable GC sweeps
 * (preventing the notorious iOS Safari ~384MB canvas memory crash).
 */
export function releaseCanvas(
  canvas: HTMLCanvasElement | OffscreenCanvas | null | undefined
): void {
  if (!canvas) return;
  try {
    canvas.width = 0;
    canvas.height = 0;
  } catch {
    // ignore detached canvas
  }
}

/**
 * Lightweight native-like tactile feedback on touch devices when supported.
 */
export function triggerHaptic(durationMs = 10): void {
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      navigator.vibrate(durationMs);
    }
  } catch {
    // Vibration API unavailable or blocked by user gesture policy
  }
}

