import { useEffect, useState } from 'react';

interface BeforeInstallPromptEvent extends Event {
  readonly platforms: string[];
  readonly userChoice: Promise<{ outcome: 'accepted' | 'dismissed'; platform: string }>;
  prompt(): Promise<void>;
}

interface PwaSnapshot {
  offlineReady: boolean;
  needRefresh: boolean;
  canInstall: boolean;
  isStandalone: boolean;
}

const listeners = new Set<() => void>();

let deferredPrompt: BeforeInstallPromptEvent | null = null;
let updateSwFn: ((reloadPage?: boolean) => Promise<void>) | null = null;

function detectStandalone(): boolean {
  if (typeof window === 'undefined') return false;
  const mq = window.matchMedia?.('(display-mode: standalone)').matches ?? false;
  const iosStandalone =
    'standalone' in window.navigator &&
    Boolean((window.navigator as unknown as { standalone?: boolean }).standalone);
  return mq || iosStandalone;
}

let snapshot: PwaSnapshot = {
  offlineReady: false,
  needRefresh: false,
  canInstall: false,
  isStandalone: detectStandalone(),
};

function emitChange(): void {
  for (const listener of listeners) listener();
}

export function markPwaOfflineReady(): void {
  if (snapshot.offlineReady) return;
  snapshot = { ...snapshot, offlineReady: true };
  emitChange();
}

export function markPwaNeedRefresh(updateFn: (reloadPage?: boolean) => Promise<void>): void {
  updateSwFn = updateFn;
  snapshot = { ...snapshot, needRefresh: true };
  emitChange();
}

let initializedGlobalListeners = false;

function initGlobalPwaListeners(): void {
  if (initializedGlobalListeners || typeof window === 'undefined') return;
  initializedGlobalListeners = true;

  // Detect already-installed active Service Worker immediately on reload
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.ready
      .then((reg) => {
        if (reg.active) {
          markPwaOfflineReady();
        }
      })
      .catch(() => {
        // SW unavailable in this context
      });
  }

  window.addEventListener('beforeinstallprompt', (e: Event) => {
    e.preventDefault();
    deferredPrompt = e as BeforeInstallPromptEvent;
    snapshot = {
      ...snapshot,
      canInstall: !detectStandalone(),
    };
    emitChange();
  });

  window.addEventListener('appinstalled', () => {
    deferredPrompt = null;
    snapshot = {
      ...snapshot,
      canInstall: false,
      isStandalone: true,
    };
    emitChange();
  });
}

export function usePwaStatus() {
  const [state, setState] = useState<PwaSnapshot>(() => {
    initGlobalPwaListeners();
    return snapshot;
  });

  useEffect(() => {
    initGlobalPwaListeners();
    const sync = () => setState(snapshot);
    listeners.add(sync);
    sync();
    return () => {
      listeners.delete(sync);
    };
  }, []);

  const promptInstall = async (): Promise<'accepted' | 'dismissed' | 'unavailable'> => {
    if (!deferredPrompt) return 'unavailable';
    await deferredPrompt.prompt();
    const choice = await deferredPrompt.userChoice;
    deferredPrompt = null;
    snapshot = { ...snapshot, canInstall: false };
    emitChange();
    return choice.outcome;
  };

  const applyUpdate = async (): Promise<void> => {
    if (updateSwFn) {
      await updateSwFn(true);
    } else {
      window.location.reload();
    }
  };

  return {
    ...state,
    promptInstall,
    applyUpdate,
  };
}

