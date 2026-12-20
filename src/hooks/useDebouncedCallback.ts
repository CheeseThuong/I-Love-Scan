import { useCallback, useEffect, useRef } from 'react';

/**
 * Performance Guardrail:
 * Debounces frequent slider events (default 120ms) and schedules the invocation
 * inside requestAnimationFrame so continuous dragging never floods Web Workers
 * or causes main-thread frame drops.
 */
export function useDebouncedRafCallback<Args extends unknown[]>(
  callback: (...args: Args) => void,
  delayMs = 120
) {
  const callbackRef = useRef(callback);
  const timerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);

  callbackRef.current = callback;

  const cancel = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  useEffect(() => cancel, [cancel]);

  const trigger = useCallback(
    (...args: Args) => {
      cancel();
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        rafRef.current = window.requestAnimationFrame(() => {
          rafRef.current = null;
          callbackRef.current(...args);
        });
      }, delayMs);
    },
    [cancel, delayMs]
  );

  return { trigger, cancel };
}

