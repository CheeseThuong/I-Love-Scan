import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Aperture,
  Camera,
  Check,
  CreditCard,
  Crop,
  FileImage,
  Flashlight,
  Focus,
  ImagePlus,
  Layers,
  Loader2,
  RefreshCw,
  RotateCcw,
  Smartphone,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { getDeviceProfile } from '../core/deviceProfile';
import type {
  CameraCaptureMode,
  LiveFrameAnalysis,
  QuadPoints,
} from '../types/scanner';
import type { ComposeCccdOutput } from '../types/workers';
import { visionClient } from '../services/workers/visionClient';
import {
  AutoCaptureController,
  DEFAULT_AUTO_CAPTURE_CONFIG,
  type AutoCaptureSnapshot,
} from '../utils/autoCapture';
import { releaseCanvas, triggerHaptic } from '../utils/canvasMemory';
import { formatVietnameseError } from '../utils/errorMessages';
import { cloneToDetachedBlob } from '../utils/imageDecode';
import { QuadEmaSmoother } from '../utils/quadSmoother';
import { BlobImage } from './BlobImage';

export interface CapturedCameraItem {
  id: string;
  blob: Blob;
  detectedCorners?: QuadPoints;
  /** Set when item is already composed on A4 (e.g. 2-side CCCD merge with independent Front & Back originals) */
  precomposed?: ComposeCccdOutput;
  label?: string;
}

interface CameraScannerProps {
  useOnnx: boolean;
  initialMode?: CameraCaptureMode;
  onComplete: (items: CapturedCameraItem[], options?: { openCropEditor?: boolean }) => void;
  onClose: () => void;
}

interface VideoViewportRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface RearLensOption {
  deviceId: string;
  label: string;
  shortTag: string;
}

const MODE_OPTIONS: Array<{
  id: CameraCaptureMode;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'single', label: 'Chụp đơn', shortLabel: 'Đơn', icon: FileImage },
  { id: 'batch', label: 'Hàng loạt', shortLabel: 'Batch', icon: Layers },
  { id: 'cccd', label: 'Ghép 2 mặt CCCD', shortLabel: 'CCCD 2 mặt', icon: CreditCard },
];

const SPECIALIZED_LENS_RX = /ultra|0\.5x?|wide[\s-]*angle|tele|macro|depth|tof|zoom/i;
const FRONT_CAMERA_RX = /front|user|selfie|trước|facetime/i;
const PREFERRED_MAIN_RX = /camera\s*0|back\s*camera|main|standard|rear|environment/i;

function classifyRearLenses(devices: MediaDeviceInfo[]): RearLensOption[] {
  const videoInputs = devices.filter(
    (d) => d.kind === 'videoinput' && Boolean(d.deviceId)
  );
  const rear = videoInputs.filter((d) => !FRONT_CAMERA_RX.test(d.label || ''));
  const candidates = rear.length > 0 ? rear : videoInputs;

  // Sort so standard primary rear lens comes first, specialized ultra/tele/macro lenses later
  const scored = candidates.map((d, idx) => {
    const label = d.label || `Camera ${idx + 1}`;
    let priority = 50;
    if (SPECIALIZED_LENS_RX.test(label)) priority -= 30;
    if (PREFERRED_MAIN_RX.test(label)) priority += 20;
    const shortTag = /ultra|0\.5/i.test(label)
      ? '0.5×'
      : /tele|2x|3x/i.test(label)
        ? 'Tele'
        : /macro/i.test(label)
          ? 'Macro'
          : `1×`;
    return { deviceId: d.deviceId, label, shortTag, priority };
  });

  scored.sort((a, b) => b.priority - a.priority);
  return scored.map((s, idx) => ({
    deviceId: s.deviceId,
    label: s.label,
    shortTag: scored.length > 1 ? `${s.shortTag}${idx > 0 && s.shortTag === '1×' ? ` #${idx + 1}` : ''}` : s.shortTag,
  }));
}

export const CameraScanner: React.FC<CameraScannerProps> = ({
  useOnnx,
  initialMode = 'batch',
  onComplete,
  onClose,
}) => {
  const deviceProfile = getDeviceProfile();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const galleryInputRef = useRef<HTMLInputElement | null>(null);
  const nativeCameraInputRef = useRef<HTMLInputElement | null>(null);

  const smootherRef = useRef(
    new QuadEmaSmoother({
      alpha: 0.35,
      lockedAlpha: 0.14,
      fastAlpha: 0.62,
      snapThreshold: 0.2,
      maxMissedFrames: 3,
    })
  );
  const autoCapRef = useRef(
    new AutoCaptureController({
      requiredStableFrames: 5,
      maxJitterFraction: 0.02,
      minSharpness: DEFAULT_AUTO_CAPTURE_CONFIG.minSharpness,
      cooldownMs: 1600,
      requireSceneChangeAfterCapture: true,
    })
  );

  const [captureMode, setCaptureMode] = useState<CameraCaptureMode>(initialMode);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [rearLenses, setRearLenses] = useState<RearLensOption[]>([]);
  const [activeLensIndex, setActiveLensIndex] = useState(0);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);

  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraRes, setCameraRes] = useState<{ w: number; h: number } | null>(null);
  const [videoRect, setVideoRect] = useState<VideoViewportRect | null>(null);

  const [torchSupported, setTorchSupported] = useState(false);
  const [torchOn, setTorchOn] = useState(false);
  const [autoCapture, setAutoCapture] = useState(true);
  const [shutterFlash, setShutterFlash] = useState(false);
  const [liveFps, setLiveFps] = useState<number>(0);
  const [focusReticle, setFocusReticle] = useState<{ x: number; y: number; key: number } | null>(null);

  const [smoothedQuad, setSmoothedQuad] = useState<QuadPoints | null>(null);
  const [liveAnalysis, setLiveAnalysis] = useState<LiveFrameAnalysis | null>(null);
  const [autoSnapshot, setAutoSnapshot] = useState<AutoCaptureSnapshot | null>(null);

  const [captured, setCaptured] = useState<CapturedCameraItem[]>([]);
  const [singleReviewItem, setSingleReviewItem] = useState<CapturedCameraItem | null>(null);
  const [cccdFront, setCccdFront] = useState<{ blob: Blob; corners?: QuadPoints } | null>(null);
  const [composingCccd, setComposingCccd] = useState(false);
  const [statusToast, setStatusToast] = useState<string | null>(null);

  const modeRef = useRef<CameraCaptureMode>(captureMode);
  const autoCaptureRef = useRef(autoCapture);
  const useOnnxRef = useRef(useOnnx);
  const cccdFrontRef = useRef(cccdFront);
  const composingRef = useRef(composingCccd);
  const captureBusyRef = useRef(false);
  const isDetectingRef = useRef(false);
  const lastDetectMsRef = useRef(0);
  const isPageVisibleRef = useRef(
    typeof document !== 'undefined' ? !document.hidden : true
  );

  modeRef.current = captureMode;
  autoCaptureRef.current = autoCapture;
  useOnnxRef.current = useOnnx;
  cccdFrontRef.current = cccdFront;
  composingRef.current = composingCccd;

  const flashToast = useCallback((msg: string) => {
    setStatusToast(msg);
  }, []);

  useEffect(() => {
    if (!statusToast) return;
    const id = window.setTimeout(() => setStatusToast(null), 2600);
    return () => window.clearTimeout(id);
  }, [statusToast]);

  const updateVideoViewportRect = useCallback(() => {
    const container = containerRef.current;
    const video = videoRef.current;
    if (!container || !video || !video.videoWidth || !video.videoHeight) {
      return;
    }
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (cw <= 0 || ch <= 0) return;

    const videoAspect = video.videoWidth / video.videoHeight;
    const containerAspect = cw / ch;
    let width = cw;
    let height = ch;
    let left = 0;
    let top = 0;

    if (videoAspect > containerAspect) {
      width = cw;
      height = cw / videoAspect;
      top = (ch - height) / 2;
    } else {
      height = ch;
      width = ch * videoAspect;
      left = (cw - width) / 2;
    }

    setVideoRect({ left, top, width, height });
    setCameraRes({ w: video.videoWidth, h: video.videoHeight });
  }, []);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === 'undefined') return;
    const obs = new ResizeObserver(() => updateVideoViewportRect());
    obs.observe(container);
    return () => obs.disconnect();
  }, [updateVideoViewportRect]);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    isDetectingRef.current = false;
    setCameraReady(false);
    setCameraRes(null);
    setTorchOn(false);
    setTorchSupported(false);
  }, []);

  /**
   * Opens rear primary lens (avoiding ultra-wide/tele/macro when standard rear lens exists)
   * at optimal high resolution, with safe Safari iOS & Android fallback constraints.
   */
  const startCamera = useCallback(
    async (explicitDeviceId?: string | null) => {
      stopStream();
      setCameraError(null);
      smootherRef.current.reset();
      autoCapRef.current.reset();
      setSmoothedQuad(null);
      setAutoSnapshot(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError(
          'Trình duyệt không hỗ trợ Camera trực tiếp (hoặc chưa mở qua HTTPS). Bạn có thể dùng nút "Camera HDR" bên dưới để chụp siêu nét bằng camera gốc.'
        );
        return;
      }

      // Check pre-enumerated devices for primary rear lens when facingMode === 'environment'
      let preferredDeviceId = explicitDeviceId ?? selectedDeviceId;
      if (!preferredDeviceId && facingMode === 'environment' && navigator.mediaDevices.enumerateDevices) {
        try {
          const preDevices = await navigator.mediaDevices.enumerateDevices();
          const lenses = classifyRearLenses(preDevices);
          if (lenses.length > 0 && lenses.some((l) => l.label && !l.label.startsWith('Camera '))) {
            setRearLenses(lenses);
            preferredDeviceId = lenses[0].deviceId;
          }
        } catch {
          // enumerateDevices labels may be empty until permission is granted
        }
      }

      const maxIdealW = deviceProfile.isMobile ? 2560 : 4096;
      const maxIdealH = deviceProfile.isMobile ? 1920 : 2160;
      const baseConstraint: MediaTrackConstraints = preferredDeviceId
        ? { deviceId: { exact: preferredDeviceId } }
        : { facingMode: { ideal: facingMode } };

      const attempts: MediaStreamConstraints[] = [
        {
          video: {
            ...baseConstraint,
            width: { ideal: maxIdealW },
            height: { ideal: maxIdealH },
            frameRate: { ideal: deviceProfile.isMobile ? 24 : 30 },
          },
          audio: false,
        },
        {
          video: {
            ...baseConstraint,
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        },
        {
          video: { facingMode: { ideal: facingMode } },
          audio: false,
        },
      ];

      let stream: MediaStream | null = null;
      let lastErr: unknown = null;
      for (const constraints of attempts) {
        try {
          stream = await navigator.mediaDevices.getUserMedia(constraints);
          break;
        } catch (err) {
          lastErr = err;
        }
      }

      if (!stream) {
        const msg =
          lastErr instanceof Error
            ? lastErr.message
            : 'Không thể truy cập Camera. Vui lòng cấp quyền Camera hoặc dùng nút "Camera HDR".';
        setCameraError(msg);
        return;
      }

      streamRef.current = stream;
      const track = stream.getVideoTracks()[0];

      // Post-permission lens enumeration so user can switch between rear lenses if > 1 exist
      if (facingMode === 'environment' && navigator.mediaDevices.enumerateDevices) {
        navigator.mediaDevices
          .enumerateDevices()
          .then((all) => {
            const lenses = classifyRearLenses(all);
            setRearLenses(lenses);
            const activeId = track?.getSettings().deviceId;
            if (activeId) {
              const foundIdx = lenses.findIndex((l) => l.deviceId === activeId);
              if (foundIdx >= 0) setActiveLensIndex(foundIdx);
            }
          })
          .catch(() => undefined);
      } else {
        setRearLenses([]);
      }

      if (track && typeof track.getCapabilities === 'function') {
        try {
          const caps = track.getCapabilities() as MediaTrackCapabilities & {
            torch?: boolean;
            focusMode?: string[];
            width?: { max?: number };
            height?: { max?: number };
          };
          setTorchSupported(Boolean(caps.torch));

          const settings = track.getSettings();
          const capCeiling = deviceProfile.isMobile ? 2560 : 4096;
          const maxW = caps.width?.max ? Math.min(capCeiling, caps.width.max) : undefined;
          const maxH = caps.height?.max ? Math.min(capCeiling, caps.height.max) : undefined;
          const upgrade: MediaTrackConstraints & { advanced?: MediaTrackConstraintSet[] } = {};
          if (maxW && maxH && ((settings.width ?? 0) < maxW || (settings.height ?? 0) < maxH)) {
            upgrade.width = { ideal: maxW };
            upgrade.height = { ideal: maxH };
          }
          if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
            upgrade.advanced = [{ focusMode: 'continuous' } as MediaTrackConstraintSet];
          }
          if (upgrade.width || upgrade.advanced) {
            await track.applyConstraints(upgrade).catch(() => undefined);
          }
        } catch {
          // Ignore browser-specific capability quirks
        }
      }

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
        updateVideoViewportRect();
        setCameraReady(true);
      }
    },
    [deviceProfile.isMobile, facingMode, selectedDeviceId, stopStream, updateVideoViewportRect]
  );

  useEffect(() => {
    void startCamera();
    return () => stopStream();
  }, [startCamera, stopStream]);

  // Thermal & Battery Protection: pause AI and release camera tracks on background / screen-off
  useEffect(() => {
    const handleVisibility = () => {
      const visible = !document.hidden;
      isPageVisibleRef.current = visible;
      if (!visible) {
        stopStream();
      } else {
        void startCamera();
      }
    };
    const handlePageHide = () => {
      isPageVisibleRef.current = false;
      stopStream();
    };
    document.addEventListener('visibilitychange', handleVisibility);
    window.addEventListener('pagehide', handlePageHide);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener('pagehide', handlePageHide);
    };
  }, [startCamera, stopStream]);

  const handleCycleRearLens = () => {
    if (rearLenses.length < 2) return;
    const nextIdx = (activeLensIndex + 1) % rearLenses.length;
    setActiveLensIndex(nextIdx);
    const nextLens = rearLenses[nextIdx];
    setSelectedDeviceId(nextLens.deviceId);
    flashToast(`Đã chuyển ống kính: ${nextLens.shortTag}`);
  };

  // Tap-to-Focus & exposure metering with animated reticle ring
  const handleTapToFocus = async (e: React.PointerEvent<HTMLDivElement>) => {
    if (!cameraReady || !videoRect) return;
    const container = containerRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    const localX = e.clientX - rect.left;
    const localY = e.clientY - rect.top;

    // Ignore taps outside actual video area
    if (
      localX < videoRect.left ||
      localX > videoRect.left + videoRect.width ||
      localY < videoRect.top ||
      localY > videoRect.top + videoRect.height
    ) {
      return;
    }

    const normX = Math.max(0, Math.min(1, (localX - videoRect.left) / videoRect.width));
    const normY = Math.max(0, Math.min(1, (localY - videoRect.top) / videoRect.height));

    setFocusReticle({ x: localX, y: localY, key: Date.now() });
    triggerHaptic(8);
    window.setTimeout(() => {
      setFocusReticle((prev) => (prev && Date.now() - prev.key >= 950 ? null : prev));
    }, 1050);

    const track = streamRef.current?.getVideoTracks()[0];
    if (!track || typeof track.getCapabilities !== 'function') return;
    try {
      const caps = track.getCapabilities() as MediaTrackCapabilities & {
        focusMode?: string[];
        pointsOfInterest?: boolean;
      };
      const adv: Record<string, unknown> = {};
      if (caps.pointsOfInterest) {
        adv.pointsOfInterest = [{ x: normX, y: normY }];
      }
      if (Array.isArray(caps.focusMode)) {
        if (caps.focusMode.includes('single-shot')) {
          adv.focusMode = 'single-shot';
        } else if (caps.focusMode.includes('continuous')) {
          adv.focusMode = 'continuous';
        }
      }
      if (Object.keys(adv).length > 0) {
        await track.applyConstraints({
          advanced: [adv as MediaTrackConstraintSet],
        });
        // Smoothly re-enable continuous autofocus after lock settles
        if (adv.focusMode === 'single-shot' && caps.focusMode?.includes('continuous')) {
          window.setTimeout(() => {
            track
              .applyConstraints({
                advanced: [{ focusMode: 'continuous' } as MediaTrackConstraintSet],
              })
              .catch(() => undefined);
          }, 2400);
        }
      }
    } catch {
      // Tap focus constraints unsupported on this specific device/browser
    }
  };

  const toggleTorch = async () => {
    const track = streamRef.current?.getVideoTracks()[0];
    if (!track) return;
    try {
      const next = !torchOn;
      await track.applyConstraints({
        advanced: [{ torch: next } as MediaTrackConstraintSet],
      });
      setTorchOn(next);
    } catch {
      flashToast('Thiết bị không cho phép bật đèn Flash ở chế độ này.');
    }
  };

  // Capture a high-resolution frame from the active video stream as a JPEG Blob (0.94)
  const grabFullResFrameBlob = useCallback(async (): Promise<Blob | null> => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) return null;

    const canvas = document.createElement('canvas');
    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d', { alpha: false });
      if (!ctx) return null;

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const rawBlob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.94)
      );
      if (!rawBlob) return null;
      const { blob } = await cloneToDetachedBlob(rawBlob, 'image/jpeg');
      return blob;
    } finally {
      // Immediately release backing buffer for Safari iOS RAM safety
      releaseCanvas(canvas);
    }
  }, []);

  const composeTwoCccdSides = useCallback(
    async (
      front: { blob: Blob; corners?: QuadPoints },
      back: { blob: Blob; corners?: QuadPoints }
    ): Promise<CapturedCameraItem | null> => {
      setComposingCccd(true);
      try {
        const composed = await visionClient.composeCccd({
          front: { blob: front.blob, corners: front.corners, filter: 'auto-pro' },
          back: { blob: back.blob, corners: back.corners, filter: 'auto-pro' },
          useOnnx: useOnnxRef.current,
          filter: 'auto-pro',
          pageWidth: 1556,
          pageHeight: 2200,
        });

        const cccdItem: CapturedCameraItem = {
          id: `cccd_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          blob: composed.processedBlob,
          precomposed: composed,
          label: 'CCCD 2 mặt',
        };

        setCccdFront(null);
        setCaptured((prev) => [...prev, cccdItem]);
        autoCapRef.current.notifyManualCapture(performance.now(), null);
        flashToast(`Đã ghép 2 mặt CCCD lên trang A4 (${composed.durationMs}ms)`);
        return cccdItem;
      } catch (err) {
        flashToast(formatVietnameseError(err, 'Lỗi ghép 2 mặt CCCD'));
        return null;
      } finally {
        setComposingCccd(false);
      }
    },
    [flashToast]
  );

  const handleCapture = useCallback(
    async (triggeredBy: 'manual' | 'auto') => {
      if (captureBusyRef.current || composingRef.current || !cameraReady) return;
      captureBusyRef.current = true;

      try {
        triggerHaptic(12);
        setShutterFlash(true);
        window.setTimeout(() => setShutterFlash(false), 150);

        const blob = await grabFullResFrameBlob();
        if (!blob) return;

        const currentQuad = smootherRef.current.value ?? undefined;
        if (triggeredBy === 'manual') {
          autoCapRef.current.notifyManualCapture(performance.now(), currentQuad ?? null);
        }

        const mode = modeRef.current;

        if (mode === 'single') {
          const singleItem: CapturedCameraItem = {
            id: `cap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
            blob,
            detectedCorners: currentQuad,
          };
          setSingleReviewItem(singleItem);
          return;
        }

        if (mode === 'batch') {
          const batchItem: CapturedCameraItem = {
            id: `cap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
            blob,
            detectedCorners: currentQuad,
          };
          setCaptured((prev) => {
            const next = [...prev, batchItem];
            flashToast(
              triggeredBy === 'auto'
                ? `Tự động chụp trang ${next.length} • Sẵn sàng chụp trang tiếp theo`
                : `Đã thêm trang ${next.length} vào hàng đợi Batch`
            );
            return next;
          });
          return;
        }

        if (mode === 'cccd') {
          const existingFront = cccdFrontRef.current;
          if (!existingFront) {
            setCccdFront({ blob, corners: currentQuad });
            autoCapRef.current.notifyManualCapture(performance.now(), currentQuad ?? null);
            flashToast('Đã chụp MẶT TRƯỚC CCCD — Hãy lật sang MẶT SAU');
            return;
          }

          await composeTwoCccdSides(existingFront, { blob, corners: currentQuad });
        }
      } finally {
        captureBusyRef.current = false;
      }
    },
    [cameraReady, composeTwoCccdSides, grabFullResFrameBlob, flashToast]
  );

  // Decoupled 60fps rAF UI loop + Thermally-Throttled AI Detection (8–10 FPS on Mobile, zero frame backlog!)
  useEffect(() => {
    if (!cameraReady) return;
    let cancelled = false;
    let rafId = 0;
    let frameTimes: number[] = [];
    const minIntervalMs = deviceProfile.liveDetectIntervalMs;

    const triggerDetectionFrame = async (video: HTMLVideoElement, startNow: number) => {
      isDetectingRef.current = true;
      lastDetectMsRef.current = startNow;
      let bitmap: ImageBitmap | null = null;
      try {
        bitmap = await createImageBitmap(video);
        const transferredBitmap = bitmap;
        bitmap = null; // Ownership transferred to Worker (worker closes it in finally)
        const analysis = await visionClient.detectLiveFrame(
          transferredBitmap,
          useOnnxRef.current,
          {
            sharpnessThreshold: DEFAULT_AUTO_CAPTURE_CONFIG.minSharpness,
            minAreaFraction: modeRef.current === 'cccd' ? 0.025 : 0.04,
          }
        );
        if (cancelled || !isPageVisibleRef.current) return;

        const now = performance.now();
        frameTimes.push(now);
        frameTimes = frameTimes.filter((t) => now - t <= 1000);
        setLiveFps(frameTimes.length);

        const rawQuad =
          analysis.detection.method !== 'full-frame' ? analysis.detection.corners : null;

        let snap: AutoCaptureSnapshot | null = null;
        if (autoCaptureRef.current) {
          snap = autoCapRef.current.step({
            corners: rawQuad,
            sharpness: analysis.sharpness,
            nowMs: now,
          });
        }

        const isLockingOn = Boolean(
          snap && (snap.phase === 'locking' || snap.phase === 'triggered')
        );
        const smooth = smootherRef.current.update(rawQuad, { locked: isLockingOn });

        setLiveAnalysis(analysis);
        setSmoothedQuad(smooth);
        setAutoSnapshot(snap);

        if (snap?.shouldCapture) {
          await handleCapture('auto');
        }
      } catch {
        // Skip single transient frame error
      } finally {
        if (bitmap) bitmap.close();
        isDetectingRef.current = false;
      }
    };

    const tick = () => {
      if (cancelled) return;
      const video = videoRef.current;
      const now = performance.now();

      if (
        isPageVisibleRef.current &&
        !isDetectingRef.current &&
        !singleReviewItem &&
        now - lastDetectMsRef.current >= minIntervalMs &&
        video &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        !captureBusyRef.current &&
        !composingRef.current
      ) {
        void triggerDetectionFrame(video, now);
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [cameraReady, deviceProfile.liveDetectIntervalMs, handleCapture, singleReviewItem]);

  const handleSelectMode = (nextMode: CameraCaptureMode) => {
    setCaptureMode(nextMode);
    if (nextMode !== 'cccd') {
      setCccdFront(null);
    }
    autoCapRef.current.reset();
    setAutoSnapshot(null);
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space' && cameraReady) {
        e.preventDefault();
        void handleCapture('manual');
      } else if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cameraReady, handleCapture, onClose]);

  const handleExternalCaptureFiles = async (files: FileList | null, fromNativeHdr = false) => {
    if (!files || files.length === 0) return;
    triggerHaptic(10);

    // Immediately detach all File objects from iOS PHPicker sandbox into standalone memory Blobs
    const detachedBlobs: Blob[] = [];
    for (const file of Array.from(files)) {
      try {
        const { blob } = await cloneToDetachedBlob(file, file.type || 'image/jpeg');
        detachedBlobs.push(blob);
      } catch (err) {
        flashToast(formatVietnameseError(err, 'Không thể đọc ảnh'));
      }
    }
    if (detachedBlobs.length === 0) return;

    // When in 2-side CCCD mode, pair Front + Back seamlessly from gallery or HDR camera!
    if (modeRef.current === 'cccd') {
      let idx = 0;
      let frontPending = cccdFrontRef.current;
      if (!frontPending && detachedBlobs.length > 0) {
        frontPending = { blob: detachedBlobs[0] };
        idx = 1;
      }
      if (frontPending && idx < detachedBlobs.length) {
        const composedItem = await composeTwoCccdSides(frontPending, {
          blob: detachedBlobs[idx],
        });
        if (composedItem && captured.length === 0) {
          onComplete([composedItem], { openCropEditor: true });
        }
        return;
      }
      if (frontPending) {
        setCccdFront(frontPending);
        flashToast('Đã chọn MẶT TRƯỚC CCCD — Chọn tiếp ảnh MẶT SAU để ghép A4');
      }
      return;
    }

    const additions: CapturedCameraItem[] = detachedBlobs.map((blob) => ({
      id: `cap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      blob,
      label: fromNativeHdr ? '12MP HDR' : undefined,
    }));
    // Native 12MP HDR single photo goes straight into Flatbed Auto-Rectify v4 in 1 tap!
    if ((fromNativeHdr || captureMode === 'single') && additions.length === 1 && captured.length === 0) {
      onComplete(additions);
      return;
    }
    setCaptured((prev) => [...prev, ...additions]);
    flashToast(
      fromNativeHdr
        ? `Đã nhận ảnh Camera gốc siêu nét HDR (${additions.length})`
        : `Đã thêm ${additions.length} ảnh từ thư viện`
    );
  };

  const phase = autoSnapshot?.phase ?? 'idle';
  const strokeColor =
    phase === 'locking' || phase === 'triggered'
      ? '#10b981'
      : phase === 'blurry'
        ? '#f59e0b'
        : '#38bdf8';
  const fillColor =
    phase === 'locking' || phase === 'triggered'
      ? 'rgba(16, 185, 129, 0.18)'
      : phase === 'blurry'
        ? 'rgba(245, 158, 11, 0.14)'
        : 'rgba(56, 189, 248, 0.13)';

  const polygonStr = smoothedQuad
    ? smoothedQuad.map((p) => `${p.x * 100},${p.y * 100}`).join(' ')
    : null;

  const polygonCenter = smoothedQuad
    ? {
        x: (smoothedQuad[0].x + smoothedQuad[1].x + smoothedQuad[2].x + smoothedQuad[3].x) / 4,
        y: (smoothedQuad[0].y + smoothedQuad[1].y + smoothedQuad[2].y + smoothedQuad[3].y) / 4,
      }
    : null;

  const detectorBadgeLabel = !liveAnalysis
    ? 'Đang khởi động...'
    : liveAnalysis.detection.method === 'onnx-seg'
      ? 'ONNX Seg'
      : liveAnalysis.detection.method === 'onnx'
        ? 'ONNX AI'
        : liveAnalysis.detection.method === 'onnx+opencv'
          ? 'ONNX+CV'
          : liveAnalysis.detection.method === 'opencv'
            ? 'OpenCV'
            : 'Tìm tài liệu';

  return (
    <div className="fixed inset-0 z-50 flex h-[100dvh] flex-col bg-black text-white select-none">
      {/* Top Camera HUD */}
      <div className="pt-safe z-20 flex items-center justify-between gap-2 bg-gradient-to-b from-black/85 via-black/50 to-transparent px-3.5 py-2.5">
        <button
          type="button"
          onClick={onClose}
          className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-white/10 backdrop-blur-md hover:bg-white/20"
          aria-label="Đóng camera"
        >
          <X className="h-5 w-5" />
        </button>

        {/* Live AI Telemetry & Sharpness Pill */}
        <div className="flex flex-wrap items-center justify-center gap-1.5 tabular-nums">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md ring-1 ${
              smoothedQuad
                ? 'bg-emerald-500/20 text-emerald-200 ring-emerald-400/40'
                : 'bg-white/10 text-zinc-300 ring-white/15'
            }`}
          >
            <Sparkles className="h-3 w-3 text-indigo-300" />
            <span>{detectorBadgeLabel}</span>
            {liveFps > 0 && <span className="text-white/75">· {liveFps} FPS</span>}
            {cameraRes && (
              <span className="hidden sm:inline text-white/60">
                · {cameraRes.w}×{cameraRes.h}
              </span>
            )}
          </span>

          {liveAnalysis && (
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-medium backdrop-blur-md ring-1 ${
                liveAnalysis.isSharp
                  ? 'bg-emerald-500/15 text-emerald-300 ring-emerald-400/30'
                  : 'bg-amber-500/20 text-amber-200 ring-amber-400/40'
              }`}
              title="Điểm độ nét Laplacian Variance (OpenCV)"
            >
              <Focus className="h-3 w-3" />
              <span>
                {liveAnalysis.isSharp ? 'Nét' : 'Mờ'} {Math.round(liveAnalysis.sharpness)}
              </span>
            </span>
          )}
        </div>

        {/* Right Controls: Lens Switcher, Auto-Capture, Torch, Switch Facing (>= 44x44px) */}
        <div className="flex items-center gap-1.5 shrink-0">
          {facingMode === 'environment' && rearLenses.length > 1 && (
            <button
              type="button"
              onClick={handleCycleRearLens}
              className="inline-flex h-11 min-w-[44px] items-center justify-center gap-1 rounded-full bg-white/15 px-2.5 text-[11px] font-semibold text-white backdrop-blur-md hover:bg-white/25 tabular-nums"
              title="Chuyển ống kính sau (chọn ống kính 1× chính để nét nhất)"
            >
              <Aperture className="h-3.5 w-3.5 text-indigo-300" />
              <span>{rearLenses[activeLensIndex]?.shortTag ?? '1×'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              setAutoCapture((v) => {
                const next = !v;
                autoCapRef.current.reset();
                setAutoSnapshot(null);
                return next;
              });
            }}
            className={`inline-flex h-11 min-w-[44px] items-center justify-center gap-1 rounded-full px-3 text-xs font-semibold backdrop-blur-md transition ${
              autoCapture
                ? 'bg-emerald-500 text-slate-950 shadow-lg shadow-emerald-950/50'
                : 'bg-white/10 text-slate-200 hover:bg-white/20'
            }`}
            title="Tự động chụp khi 4 góc ổn định 5 frame (<2% lệch) và đạt độ nét"
          >
            <Zap className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Tự chụp</span>
          </button>

          {torchSupported && (
            <button
              type="button"
              onClick={() => void toggleTorch()}
              className={`flex h-11 w-11 items-center justify-center rounded-full backdrop-blur-md transition ${
                torchOn
                  ? 'bg-amber-400 text-slate-950 shadow-lg shadow-amber-900/50'
                  : 'bg-white/10 text-white hover:bg-white/20'
              }`}
              aria-label={torchOn ? 'Tắt đèn Flash' : 'Bật đèn Flash'}
              title={torchOn ? 'Tắt đèn Flash' : 'Bật đèn Flash'}
            >
              <Flashlight className="h-4 w-4" />
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              setSelectedDeviceId(null);
              setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'));
            }}
            className="flex h-11 w-11 items-center justify-center rounded-full bg-white/10 backdrop-blur-md hover:bg-white/20"
            aria-label="Đổi camera trước/sau"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Fullscreen Viewfinder Stage (supports Tap-to-Focus) */}
      <div
        ref={containerRef}
        onPointerDown={(e) => void handleTapToFocus(e)}
        className="relative flex-1 overflow-hidden bg-slate-950 flex items-center justify-center touch-none"
      >
        {cameraError ? (
          <div className="mx-auto max-w-sm px-6 text-center space-y-4">
            <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl bg-slate-800 text-indigo-400">
              <Camera className="h-8 w-8" />
            </div>
            <h3 className="text-base font-semibold text-white">
              Camera trực tiếp chưa sẵn sàng
            </h3>
            <p className="text-sm text-slate-400">{cameraError}</p>
            <div className="flex flex-col gap-2.5 pt-2">
              <button
                type="button"
                onClick={() => nativeCameraInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-3 text-sm font-semibold text-white hover:bg-indigo-500"
              >
                <Smartphone className="h-4 w-4" />
                Camera hệ thống (Siêu nét HDR)
              </button>
              <button
                type="button"
                onClick={() => galleryInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-slate-800 px-4 py-2.5 text-sm font-medium text-slate-200 hover:bg-slate-700"
              >
                <ImagePlus className="h-4 w-4" />
                Chọn từ thư viện ảnh
              </button>
              <button
                type="button"
                onClick={() => void startCamera()}
                className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
              >
                Thử kết nối lại Camera
              </button>
            </div>
          </div>
        ) : (
          <>
            <video
              ref={videoRef}
              playsInline
              muted
              autoPlay
              onLoadedMetadata={updateVideoViewportRect}
              className="h-full w-full object-contain"
            />

            {/* Tap-to-Focus Animated Reticle */}
            {focusReticle && (
              <div
                key={focusReticle.key}
                style={{ left: focusReticle.x, top: focusReticle.y }}
                className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-1/2"
              >
                <div className="h-16 w-16 rounded-2xl border-2 border-amber-300 shadow-[0_0_12px_rgba(252,211,77,0.6)] animate-ping opacity-70" />
                <div className="absolute inset-1.5 rounded-xl border-2 border-white/95" />
              </div>
            )}

            {/* Exact 1:1 Projected Real-Time EMA Polygon Overlay */}
            {videoRect && polygonStr && (
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                style={{
                  left: videoRect.left,
                  top: videoRect.top,
                  width: videoRect.width,
                  height: videoRect.height,
                }}
                className="pointer-events-none absolute z-10"
              >
                <polygon
                  points={polygonStr}
                  fill={fillColor}
                  stroke={strokeColor}
                  strokeWidth="2.5"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
                {smoothedQuad?.map((pt, i) => (
                  <circle
                    key={i}
                    cx={pt.x * 100}
                    cy={pt.y * 100}
                    r="1.35"
                    fill={strokeColor}
                    stroke="#ffffff"
                    strokeWidth="0.4"
                  />
                ))}
              </svg>
            )}

            {/* Center Circular Auto-Capture Lock-On Progress Ring */}
            {videoRect &&
              polygonCenter &&
              autoCapture &&
              autoSnapshot &&
              (autoSnapshot.phase === 'locking' || autoSnapshot.phase === 'triggered') && (
                <div
                  style={{
                    left: videoRect.left + polygonCenter.x * videoRect.width,
                    top: videoRect.top + polygonCenter.y * videoRect.height,
                  }}
                  className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-1/2 flex flex-col items-center gap-1"
                >
                  <div className="relative flex h-20 w-20 items-center justify-center rounded-full bg-zinc-950/65 backdrop-blur-md ring-1 ring-emerald-400/40 shadow-xl">
                    <svg className="h-20 w-20 -rotate-90" viewBox="0 0 80 80">
                      <circle
                        cx="40"
                        cy="40"
                        r="32"
                        fill="none"
                        stroke="rgba(255,255,255,0.18)"
                        strokeWidth="5"
                      />
                      <circle
                        cx="40"
                        cy="40"
                        r="32"
                        fill="none"
                        stroke="#10b981"
                        strokeWidth="5"
                        strokeLinecap="round"
                        strokeDasharray={2 * Math.PI * 32}
                        strokeDashoffset={
                          2 * Math.PI * 32 * (1 - autoSnapshot.progress)
                        }
                        className="transition-all duration-100"
                      />
                    </svg>
                    <div className="absolute inset-0 flex flex-col items-center justify-center tabular-nums">
                      <span className="text-base font-bold leading-none text-emerald-300">
                        {autoSnapshot.stableFrames}/{autoSnapshot.requiredFrames}
                      </span>
                      <span className="mt-0.5 text-[9px] font-semibold uppercase tracking-wider text-emerald-200/90">
                        {autoSnapshot.phase === 'triggered' ? 'CHỤP!' : 'KHÓA GÓC'}
                      </span>
                    </div>
                  </div>
                </div>
              )}

            {/* ISO-7810 ID-1 Visual Guide when in 2-Side CCCD mode */}
            {captureMode === 'cccd' && (
              <div className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center px-6">
                <div className="w-full max-w-md aspect-[1.586/1] rounded-2xl border-2 border-dashed border-cyan-300/75 shadow-[0_0_0_9999px_rgba(2,6,23,0.42)] flex flex-col items-center justify-between p-3">
                  <span className="rounded-full bg-cyan-500/90 px-3 py-0.5 text-[11px] font-bold uppercase tracking-wide text-slate-950">
                    {cccdFront
                      ? 'Bước 2/2 — Đặt MẶT SAU CCCD vào khung'
                      : 'Bước 1/2 — Đặt MẶT TRƯỚC CCCD vào khung'}
                  </span>
                  <span className="text-[11px] text-cyan-100/90 bg-black/50 rounded-full px-2.5 py-0.5">
                    Tự động cắt phẳng & ghép cả 2 mặt lên 1 trang A4
                  </span>
                </div>
              </div>
            )}

            {/* Live Status Pill */}
            <div className="pointer-events-none absolute bottom-3 inset-x-4 z-20 flex flex-col items-center gap-2">
              {statusToast && (
                <div className="rounded-full bg-indigo-600/95 px-4 py-1.5 text-xs font-semibold text-white shadow-xl backdrop-blur-md">
                  {statusToast}
                </div>
              )}

              {autoCapture && autoSnapshot && (
                <div className="flex items-center gap-2.5 rounded-full bg-black/75 px-3.5 py-1.5 text-xs backdrop-blur-md ring-1 ring-white/15">
                  <div className="flex items-center gap-1">
                    {Array.from({ length: autoSnapshot.requiredFrames }).map((_, i) => (
                      <span
                        key={i}
                        className={`h-2 w-2 rounded-full transition-colors ${
                          i < autoSnapshot.stableFrames
                            ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
                            : autoSnapshot.phase === 'blurry'
                              ? 'bg-amber-400/50'
                              : 'bg-white/25'
                        }`}
                      />
                    ))}
                  </div>
                  <span
                    className={
                      autoSnapshot.phase === 'blurry'
                        ? 'text-amber-300 font-medium'
                        : autoSnapshot.phase === 'locking' || autoSnapshot.phase === 'triggered'
                          ? 'text-emerald-300 font-semibold'
                          : 'text-slate-200'
                    }
                  >
                    {autoSnapshot.message}
                  </span>
                </div>
              )}
            </div>

            {composingCccd && (
              <div className="absolute inset-0 z-30 flex items-center justify-center bg-black/70 backdrop-blur-xs">
                <div className="flex items-center gap-3 rounded-2xl bg-slate-900 px-5 py-3.5 text-sm font-semibold text-white ring-1 ring-slate-700">
                  <Loader2 className="h-5 w-5 animate-spin text-cyan-400" />
                  <span>Đang cắt phẳng & ghép 2 mặt CCCD lên A4...</span>
                </div>
              </div>
            )}

            {shutterFlash && (
              <div className="pointer-events-none absolute inset-0 z-30 bg-white/65 transition-opacity" />
            )}
          </>
        )}
      </div>

      {/* Bottom Mode Switcher, Batch Tray & Shutter Controls (with Native 12MP HDR Camera) */}
      <div className="pb-safe z-20 bg-zinc-950/95 border-t border-white/10 px-4 pt-2.5 pb-4 space-y-3">
        {captureMode === 'cccd' && cccdFront && (
          <div className="flex items-center justify-between gap-3 rounded-xl border border-cyan-500/35 bg-cyan-950/35 px-3 py-2">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="h-11 w-16 shrink-0 overflow-hidden rounded-lg border border-cyan-400/50 bg-black">
                <BlobImage
                  blob={cccdFront.blob}
                  alt="Mặt trước CCCD"
                  className="h-full w-full object-cover"
                />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-bold text-cyan-200">
                  Đã chụp Mặt trước CCCD ✓
                </div>
                <div className="text-[11px] text-slate-300 truncate">
                  Tiếp tục chụp Mặt sau để tự động ghép A4
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => {
                setCccdFront(null);
                autoCapRef.current.reset();
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 shrink-0"
            >
              <RotateCcw className="h-3 w-3" />
              Chụp lại
            </button>
          </div>
        )}

        {captured.length > 0 && (
          <div className="flex items-center gap-2.5 overflow-x-auto pb-0.5">
            {captured.map((item, idx) => (
              <div
                key={item.id}
                className="relative h-16 w-12 shrink-0 overflow-hidden rounded-lg border border-slate-700 bg-slate-900"
              >
                <BlobImage
                  blob={item.precomposed?.thumbnailBlob ?? item.blob}
                  alt={item.label ?? `Trang ${idx + 1}`}
                  className="h-full w-full object-cover"
                />
                <span className="absolute bottom-0.5 left-0.5 rounded bg-black/80 px-1 text-[10px] font-bold text-white">
                  {item.precomposed ? 'CCCD' : idx + 1}
                </span>
                <button
                  type="button"
                  onClick={() =>
                    setCaptured((prev) => prev.filter((c) => c.id !== item.id))
                  }
                  className="absolute right-0.5 top-0.5 flex h-4 w-4 items-center justify-center rounded-full bg-rose-600/90 text-white"
                  aria-label="Xóa ảnh khỏi hàng đợi"
                >
                  <Trash2 className="h-2.5 w-2.5" />
                </button>
              </div>
            ))}
          </div>
        )}

        {/* Capture Mode Selector (>= 44px touch height) */}
        <div className="mx-auto flex max-w-md items-center gap-1 rounded-2xl bg-zinc-900 p-1 ring-1 ring-white/10">
          {MODE_OPTIONS.map((opt) => {
            const Icon = opt.icon;
            const active = captureMode === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => handleSelectMode(opt.id)}
                className={`flex flex-1 min-h-[44px] items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-semibold transition ${
                  active
                    ? 'bg-indigo-600 text-white shadow'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">{opt.shortLabel}</span>
              </button>
            );
          })}
        </div>

        {/* Standardized Mobile Shutter Bar: fits cleanly even on narrow 360px phones */}
        <div className="flex items-center justify-between gap-1 -mx-1.5 sm:mx-0">
          <div className="flex items-center gap-0.5 sm:gap-1 shrink-0">
            <button
              type="button"
              onClick={onClose}
              className="flex min-h-[44px] min-w-[44px] flex-col items-center justify-center rounded-xl px-1.5 text-[11px] font-semibold text-zinc-200 hover:bg-white/10"
            >
              <span>Hủy</span>
            </button>

            <button
              type="button"
              onClick={() => galleryInputRef.current?.click()}
              className="flex min-h-[44px] min-w-[44px] flex-col items-center justify-center gap-0.5 rounded-xl px-1 text-[10px] text-slate-300 hover:bg-white/10"
              title="Chọn ảnh từ thư viện"
            >
              <ImagePlus className="h-4 w-4" />
              <span>Ảnh</span>
            </button>

            <button
              type="button"
              onClick={() => nativeCameraInputRef.current?.click()}
              className="flex min-h-[44px] min-w-[44px] flex-col items-center justify-center gap-0.5 rounded-xl border border-indigo-400/35 bg-indigo-500/15 px-1 text-[10px] font-medium text-indigo-200 hover:bg-indigo-500/25 transition"
              title="Chụp thẳng bằng Camera gốc 12MP HDR của máy rồi tự cân phẳng v4"
            >
              <Smartphone className="h-4 w-4 text-indigo-300" />
              <span>HDR</span>
            </button>
          </div>

          {/* 72x72px Main Shutter Button with Integrated Auto-Capture Progress Ring */}
          <button
            type="button"
            disabled={!cameraReady || composingCccd}
            onClick={() => void handleCapture('manual')}
            className="relative flex h-[72px] w-[72px] shrink-0 items-center justify-center rounded-full bg-white/10 active:scale-95 transition disabled:opacity-40"
            aria-label={
              captureMode === 'cccd'
                ? cccdFront
                  ? 'Chụp mặt sau CCCD'
                  : 'Chụp mặt trước CCCD'
                : 'Chụp trang tài liệu'
            }
          >
            <svg className="pointer-events-none absolute inset-0 h-[72px] w-[72px] -rotate-90" viewBox="0 0 72 72">
              <circle
                cx="36"
                cy="36"
                r="33"
                fill="none"
                stroke="rgba(255,255,255,0.9)"
                strokeWidth="3.5"
              />
              {autoCapture && autoSnapshot && autoSnapshot.progress > 0 && (
                <circle
                  cx="36"
                  cy="36"
                  r="33"
                  fill="none"
                  stroke="#10b981"
                  strokeWidth="4.5"
                  strokeLinecap="round"
                  strokeDasharray={2 * Math.PI * 33}
                  strokeDashoffset={2 * Math.PI * 33 * (1 - autoSnapshot.progress)}
                  className="transition-all duration-100"
                />
              )}
            </svg>
            <span
              className={`h-14 w-14 rounded-full shadow-lg transition-colors ${
                phase === 'locking' ? 'bg-emerald-400' : 'bg-white'
              }`}
            />
          </button>

          {/* Right: Hoàn thành (N) with Thumbnail & Count Badge */}
          <button
            type="button"
            disabled={captured.length === 0 || composingCccd}
            onClick={() =>
              onComplete(captured, {
                openCropEditor: captured.length === 1 && Boolean(captured[0].precomposed),
              })
            }
            className="flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-2.5 sm:px-3 py-2 text-[11px] sm:text-xs font-semibold text-white shadow-lg shadow-indigo-950/50 hover:bg-indigo-500 disabled:opacity-40 disabled:bg-slate-800 tabular-nums transition"
          >
            {captured.length > 0 && (
              <span className="relative h-7 w-5 shrink-0 overflow-hidden rounded border border-white/40 bg-black">
                <BlobImage
                  blob={captured[captured.length - 1].precomposed?.thumbnailBlob ?? captured[captured.length - 1].blob}
                  alt="Trang vừa chụp"
                  className="h-full w-full object-cover"
                />
                <span className="absolute -right-1 -top-1 flex h-3.5 min-w-[14px] items-center justify-center rounded-full bg-emerald-500 px-0.5 text-[8px] font-bold text-slate-950">
                  {captured.length}
                </span>
              </span>
            )}
            <span className="inline-flex items-center gap-0.5 whitespace-nowrap">
              <Check className="h-3.5 w-3.5 shrink-0" />
              Hoàn thành ({captured.length})
            </span>
          </button>
        </div>

        {/* Single-Shot Confirmation Overlay: Chụp lại | Sửa 4 góc | Xong */}
        {singleReviewItem && (
          <div className="fixed inset-0 z-40 flex flex-col bg-black text-white">
            <div className="pt-safe flex items-center justify-between border-b border-white/10 px-4 py-3">
              <span className="text-sm font-semibold">Xem lại trang vừa chụp</span>
              <button
                type="button"
                onClick={() => setSingleReviewItem(null)}
                className="flex h-11 w-11 items-center justify-center rounded-full bg-white/10 text-white"
                aria-label="Đóng xem lại"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="flex-1 flex items-center justify-center overflow-hidden p-4 bg-zinc-950">
              <BlobImage
                blob={singleReviewItem.blob}
                alt="Xem lại trang chụp đơn"
                className="max-h-full max-w-full rounded-lg object-contain shadow-2xl"
              />
            </div>
            <div className="pb-safe grid grid-cols-3 gap-2 border-t border-white/10 bg-zinc-950 px-4 pt-3 pb-4">
              <button
                type="button"
                onClick={() => {
                  setSingleReviewItem(null);
                  autoCapRef.current.reset();
                }}
                className="inline-flex min-h-[48px] items-center justify-center gap-1.5 rounded-xl border border-white/15 bg-white/10 px-3 text-xs font-semibold text-white hover:bg-white/20"
              >
                <RotateCcw className="h-4 w-4" />
                Chụp lại
              </button>
              <button
                type="button"
                onClick={() => {
                  const item = singleReviewItem;
                  setSingleReviewItem(null);
                  onComplete([item], { openCropEditor: true });
                }}
                className="inline-flex min-h-[48px] items-center justify-center gap-1.5 rounded-xl border border-indigo-400/40 bg-indigo-500/20 px-3 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/30"
              >
                <Crop className="h-4 w-4" />
                Sửa 4 góc
              </button>
              <button
                type="button"
                onClick={() => {
                  const item = singleReviewItem;
                  setSingleReviewItem(null);
                  onComplete([item]);
                }}
                className="inline-flex min-h-[48px] items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-3 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                <Check className="h-4 w-4" />
                Xong
              </button>
            </div>
          </div>
        )}

        {/* Gallery File Picker (no capture attribute so user can pick existing photos) */}
        <input
          ref={galleryInputRef}
          type="file"
          accept="image/*"
          multiple={captureMode !== 'single'}
          className="hidden"
          onChange={(e) => {
            void handleExternalCaptureFiles(e.target.files, false);
            e.target.value = '';
          }}
        />

        {/* Native 12MP HDR Camera Input (capture="environment") */}
        <input
          ref={nativeCameraInputRef}
          type="file"
          accept="image/*"
          capture="environment"
          className="hidden"
          onChange={(e) => {
            void handleExternalCaptureFiles(e.target.files, true);
            e.target.value = '';
          }}
        />
      </div>
    </div>
  );
};
