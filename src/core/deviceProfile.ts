export type DeviceTier = 'desktop' | 'mobile_high' | 'mobile_constrained';

export interface DeviceEnvInput {
  userAgent?: string;
  platform?: string;
  maxTouchPoints?: number;
  coarsePointer?: boolean;
  screenShortSide?: number;
  hardwareConcurrency?: number;
  deviceMemoryGb?: number | null;
}

export interface DeviceProfile {
  tier: DeviceTier;
  tierLabel: string;
  isMobile: boolean;
  isIOS: boolean;
  isAndroid: boolean;
  cores: number;
  deviceMemoryGb: number | null;
  /** Maximum processed output long edge in pixels (2800 / 2200 / 1800) */
  maxOutputSide: number;
  /** Maximum WASM / ONNX worker thread count (1–2 on iOS to avoid pthread RAM bloat) */
  wasmThreads: number;
  /** Maximum concurrent batch processing jobs (strictly 1 on Mobile!) */
  batchConcurrency: number;
  /** Minimum ms between live AI corner detection frames (thermal throttling on Mobile) */
  liveDetectIntervalMs: number;
  /** Idle timeout (ms) before auto-terminating OCR/Export WASM workers on Mobile (0 = keep warm) */
  workerIdleTerminateMs: number;
}

/**
 * Pure, deterministic device tier classifier (testable in Node & browser).
 *
 * Tiers:
 *  - `desktop`:            maxOutputSide = 2800, wasmThreads = min(4, cores), batchConcurrency = 2
 *  - `mobile_high`:        maxOutputSide = 2200 (~260 DPI A4), wasmThreads = 1..2 (iOS safe), batchConcurrency = 1
 *  - `mobile_constrained`: maxOutputSide = 1800 (Android RAM <= 4GB), wasmThreads = 1, batchConcurrency = 1
 */
export function computeDeviceProfile(env: DeviceEnvInput): DeviceProfile {
  const ua = env.userAgent ?? '';
  const platform = env.platform ?? '';
  const touchPoints = env.maxTouchPoints ?? 0;
  const cores = Math.max(1, Math.min(32, Math.round(env.hardwareConcurrency ?? 4)));
  const mem =
    typeof env.deviceMemoryGb === 'number' && Number.isFinite(env.deviceMemoryGb)
      ? env.deviceMemoryGb
      : null;

  // Detect iOS / iPadOS Safari (including modern iPadOS reporting MacIntel + maxTouchPoints > 1)
  const isIOS =
    /iPhone|iPad|iPod/i.test(ua) ||
    (/Macintosh/i.test(ua) && touchPoints > 1) ||
    (/MacIntel/i.test(platform) && touchPoints > 1);

  const isAndroid = /Android/i.test(ua);
  const uaMobile =
    isIOS ||
    isAndroid ||
    /Mobile|webOS|BlackBerry|IEMobile|Opera Mini/i.test(ua);

  const isMobile =
    uaMobile ||
    (Boolean(env.coarsePointer) && (env.screenShortSide ?? 1024) <= 900);

  if (!isMobile) {
    return {
      tier: 'desktop',
      tierLabel: 'Desktop (Hiệu năng tối đa)',
      isMobile: false,
      isIOS: false,
      isAndroid: false,
      cores,
      deviceMemoryGb: mem,
      maxOutputSide: 2800,
      wasmThreads: Math.min(4, Math.max(1, cores)),
      batchConcurrency: 2,
      liveDetectIntervalMs: 45,
      workerIdleTerminateMs: 0,
    };
  }

  // Constrained mobile detection: Android devices reporting <= 4GB RAM, or low-core mobile devices
  const isConstrained =
    (mem !== null && mem <= 4) ||
    (!isIOS && mem === null && cores <= 4);

  if (isConstrained) {
    return {
      tier: 'mobile_constrained',
      tierLabel: isAndroid
        ? 'Mobile Constrained (Android tiết kiệm RAM)'
        : 'Mobile Constrained (Tiết kiệm RAM)',
      isMobile: true,
      isIOS,
      isAndroid,
      cores,
      deviceMemoryGb: mem,
      maxOutputSide: 1800,
      wasmThreads: 1,
      batchConcurrency: 1,
      liveDetectIntervalMs: 125, // ~8 FPS thermal cap
      workerIdleTerminateMs: 20_000,
    };
  }

  // Mobile High (flagship iPhone/iPad & >4GB Android)
  // On iOS Safari, cap WASM pthreads strictly at 1–2 (preferring 1 when <= 4 cores, 2 on 6+ cores)
  const iosSafeThreads = isIOS ? (cores >= 6 ? 2 : 1) : Math.min(2, cores);

  return {
    tier: 'mobile_high',
    tierLabel: isIOS ? 'Mobile High (iOS / iPadOS)' : 'Mobile High (Flagship Android)',
    isMobile: true,
    isIOS,
    isAndroid,
    cores,
    deviceMemoryGb: mem,
    maxOutputSide: 2200,
    wasmThreads: iosSafeThreads,
    batchConcurrency: 1,
    liveDetectIntervalMs: 105, // ~9.5 FPS thermal cap
    workerIdleTerminateMs: 20_000,
  };
}

let cachedProfile: DeviceProfile | null = null;

export function getDeviceProfile(): DeviceProfile {
  if (cachedProfile) return cachedProfile;

  if (typeof navigator === 'undefined') {
    cachedProfile = computeDeviceProfile({});
    return cachedProfile;
  }

  const nav = navigator as Navigator & { deviceMemory?: number };
  const coarsePointer =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(pointer: coarse)').matches
      : false;
  const screenShortSide =
    typeof window !== 'undefined' && window.screen
      ? Math.min(window.screen.width || 1024, window.screen.height || 1024)
      : 1024;

  cachedProfile = computeDeviceProfile({
    userAgent: navigator.userAgent,
    platform: navigator.platform,
    maxTouchPoints: navigator.maxTouchPoints ?? 0,
    coarsePointer,
    screenShortSide,
    hardwareConcurrency: navigator.hardwareConcurrency ?? 4,
    deviceMemoryGb: typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null,
  });
  return cachedProfile;
}

