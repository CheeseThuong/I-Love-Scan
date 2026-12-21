import { useEffect, useState } from 'react';

export interface VisualViewportState {
  /** Estimated on-screen virtual keyboard height in CSS pixels (0 when closed) */
  keyboardHeight: number;
  /** True when mobile software keyboard is likely visible (> 80px viewport shrinkage) */
  isKeyboardOpen: boolean;
}

/**
 * Tracks `window.visualViewport` on iOS Safari & Android Chrome so sticky mobile
 * confirmation bars ("Xong" / "Lưu") stay anchored directly above the virtual keyboard.
 */
export function useVisualViewportOffset(): VisualViewportState {
  const [state, setState] = useState<VisualViewportState>({
    keyboardHeight: 0,
    isKeyboardOpen: false,
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.visualViewport) return;
    const vv = window.visualViewport;

    const sync = () => {
      const layoutHeight = window.innerHeight;
      const visibleBottom = vv.height + vv.offsetTop;
      const rawGap = Math.max(0, Math.round(layoutHeight - visibleBottom));
      const keyboardHeight = rawGap > 80 ? rawGap : 0;
      setState((prev) =>
        prev.keyboardHeight === keyboardHeight &&
        prev.isKeyboardOpen === (keyboardHeight > 0)
          ? prev
          : {
              keyboardHeight,
              isKeyboardOpen: keyboardHeight > 0,
            }
      );
    };

    sync();
    vv.addEventListener('resize', sync);
    vv.addEventListener('scroll', sync);
    window.addEventListener('orientationchange', sync);
    return () => {
      vv.removeEventListener('resize', sync);
      vv.removeEventListener('scroll', sync);
      window.removeEventListener('orientationchange', sync);
    };
  }, []);

  return state;
}

