import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  CreditCard,
  FileImage,
  Flashlight,
  Focus,
  ImagePlus,
  Layers,
  Loader2,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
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
import { QuadEmaSmoother } from '../utils/quadSmoother';
import { BlobImage } from './BlobImage';

export interface CapturedCameraItem {
  id: string;
  blob: Blob;
  detectedCorners?: QuadPoints;
  /** Set when item is already composed on A4 (e.g. 2-side CCCD merge) */
  precomposed?: ComposeCccdOutput;
  label?: string;
}

interface CameraScannerProps {
  useOnnx: boolean;
  initialMode?: CameraCaptureMode;
  onComplete: (items: CapturedCameraItem[]) => void;
  onClose: () => void;
}

interface VideoViewportRect {
  left: number;
  top: number;
  width: number;
  height: number;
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

export const CameraScanner: React.FC<CameraScannerProps> = ({
  useOnnx,
  initialMode = 'batch',
  onComplete,
  onClose,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileFallbackRef = useRef<HTMLInputElement | null>(null);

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
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraRes, setCameraRes] = useState<{ w: number; h: number } | null>(null);
  const [videoRect, setVideoRect] = useState<VideoViewportRect | null>(null);

  const [torchSupported, setTorchSupported] = useState(false);
  const [torchOn, setTorchOn] = useState(false);
  const [autoCapture, setAutoCapture] = useState(true);
  const [shutterFlash, setShutterFlash] = useState(false);
  const [liveFps, setLiveFps] = useState<number>(0);

  const [smoothedQuad, setSmoothedQuad] = useState<QuadPoints | null>(null);
  const [liveAnalysis, setLiveAnalysis] = useState<LiveFrameAnalysis | null>(null);
  const [autoSnapshot, setAutoSnapshot] = useState<AutoCaptureSnapshot | null>(null);

  // Batch queue & CCCD front-side staging
  const [captured, setCaptured] = useState<CapturedCameraItem[]>([]);
  const [cccdFront, setCccdFront] = useState<{ blob: Blob; corners?: QuadPoints } | null>(null);
  const [composingCccd, setComposingCccd] = useState(false);
  const [statusToast, setStatusToast] = useState<string | null>(null);

  // Refs synced with latest state so the live frame loop never holds stale closures
  const modeRef = useRef<CameraCaptureMode>(captureMode);
  const autoCaptureRef = useRef(autoCapture);
  const useOnnxRef = useRef(useOnnx);
  const cccdFrontRef = useRef(cccdFront);
  const composingRef = useRef(composingCccd);
  const captureBusyRef = useRef(false);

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

  // Compute exact rendered video rectangle inside container (object-contain 1:1 mapping)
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
    setCameraReady(false);
    setCameraRes(null);
    setTorchOn(false);
    setTorchSupported(false);
  }, []);

  /**
   * Opens rear camera (facingMode: "environment") at the highest resolution supported
   * by the device (requesting up to 4K ideal, then upgrading via track.getCapabilities()).
   */
  const startCamera = useCallback(async () => {
    stopStream();
    setCameraError(null);
    smootherRef.current.reset();
    autoCapRef.current.reset();
    setSmoothedQuad(null);
    setAutoSnapshot(null);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError(
        'Trình duyệt không hỗ trợ Camera trực tiếp (hoặc chưa mở qua HTTPS). Bạn vẫn có thể chụp ảnh bằng Camera hệ thống bên dưới.'
      );
      return;
    }

    const attempts: MediaStreamConstraints[] = [
      {
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 4096 },
          height: { ideal: 2160 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      },
      {
        video: {
          facingMode: { ideal: facingMode },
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
          : 'Không thể truy cập Camera. Vui lòng cấp quyền Camera hoặc dùng nút Thư viện.';
      setCameraError(msg);
      return;
    }

    streamRef.current = stream;
    const track = stream.getVideoTracks()[0];

    if (track && typeof track.getCapabilities === 'function') {
      try {
        const caps = track.getCapabilities() as MediaTrackCapabilities & {
          torch?: boolean;
          focusMode?: string[];
          width?: { max?: number };
          height?: { max?: number };
        };
        setTorchSupported(Boolean(caps.torch));

        // Upgrade to true max device resolution (capped at 4096px for iOS RAM safety)
        const settings = track.getSettings();
        const maxW = caps.width?.max ? Math.min(4096, caps.width.max) : undefined;
        const maxH = caps.height?.max ? Math.min(4096, caps.height.max) : undefined;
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
  }, [facingMode, stopStream, updateVideoViewportRect]);

  useEffect(() => {
    void startCamera();
    return () => stopStream();
  }, [startCamera, stopStream]);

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

  // Capture a high-resolution frame from the active video stream as a JPEG Blob
  const grabFullResFrameBlob = useCallback(async (): Promise<Blob | null> => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) return null;

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) return null;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.94)
    );
    // Immediately release backing buffer for Safari iOS RAM safety
    canvas.width = 0;
    canvas.height = 0;
    return blob;
  }, []);

  const handleCapture = useCallback(
    async (triggeredBy: 'manual' | 'auto') => {
      if (captureBusyRef.current || composingRef.current || !cameraReady) return;
      captureBusyRef.current = true;

      try {
        setShutterFlash(true);
        window.setTimeout(() => setShutterFlash(false), 150);

        const blob = await grabFullResFrameBlob();
        if (!blob) return;

        const currentQuad = smootherRef.current.value ?? undefined;
        if (triggeredBy === 'manual') {
          autoCapRef.current.notifyManualCapture(performance.now(), currentQuad ?? null);
        }

        const mode = modeRef.current;

        // MODE 1: Single shot -> return immediately to editor/grid
        if (mode === 'single') {
          const singleItem: CapturedCameraItem = {
            id: `cap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
            blob,
            detectedCorners: currentQuad,
          };
          onComplete([singleItem]);
          return;
        }

        // MODE 2: Batch continuous capture -> push to queue without exiting camera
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

        // MODE 3: 2-Side CCCD Merge -> Front -> Back -> OpenCV A4 Composition
        if (mode === 'cccd') {
          const existingFront = cccdFrontRef.current;
          if (!existingFront) {
            setCccdFront({ blob, corners: currentQuad });
            autoCapRef.current.notifyManualCapture(performance.now(), currentQuad ?? null);
            flashToast('Đã chụp MẶT TRƯỚC CCCD — Hãy lật sang MẶT SAU');
            return;
          }

          setComposingCccd(true);
          try {
            const composed = await visionClient.composeCccd({
              frontBlob: existingFront.blob,
              frontCorners: existingFront.corners,
              backBlob: blob,
              backCorners: currentQuad,
              useOnnx: useOnnxRef.current,
              filter: 'magic-color',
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
          } catch (err) {
            flashToast(
              `Lỗi ghép 2 mặt CCCD: ${err instanceof Error ? err.message : 'Thử lại'}`
            );
          } finally {
            setComposingCccd(false);
          }
        }
      } finally {
        captureBusyRef.current = false;
      }
    },
    [cameraReady, grabFullResFrameBlob, onComplete, flashToast]
  );

  // High-FPS self-scheduling live inference pipeline (15–30 FPS on 256x256 ONNX / fast OpenCV)
  useEffect(() => {
    if (!cameraReady) return;
    let cancelled = false;
    let rafId = 0;
    let frameTimes: number[] = [];

    const tick = async () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (
        !video ||
        video.readyState < 2 ||
        video.videoWidth === 0 ||
        captureBusyRef.current ||
        composingRef.current
      ) {
        rafId = window.requestAnimationFrame(() => void tick());
        return;
      }

      try {
        const bitmap = await createImageBitmap(video);
        const analysis = await visionClient.detectLiveFrame(bitmap, useOnnxRef.current, {
          sharpnessThreshold: DEFAULT_AUTO_CAPTURE_CONFIG.minSharpness,
          minAreaFraction: modeRef.current === 'cccd' ? 0.025 : 0.04,
        });
        if (cancelled) return;

        // Track live detection FPS over rolling 1s window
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
      }

      if (!cancelled) {
        rafId = window.requestAnimationFrame(() => void tick());
      }
    };

    rafId = window.requestAnimationFrame(() => void tick());
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [cameraReady, handleCapture]);

  // Reset stability & CCCD partial state cleanly when user switches capture mode
  const handleSelectMode = (nextMode: CameraCaptureMode) => {
    setCaptureMode(nextMode);
    if (nextMode !== 'cccd') {
      setCccdFront(null);
    }
    autoCapRef.current.reset();
    setAutoSnapshot(null);
  };

  // Keyboard shortcuts: Space to shoot, Escape to close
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

  const handleNativeCaptureFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const additions: CapturedCameraItem[] = Array.from(files).map((file) => ({
      id: `cap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      blob: file,
    }));
    if (captureMode === 'single' && additions.length === 1) {
      onComplete(additions);
      return;
    }
    setCaptured((prev) => [...prev, ...additions]);
  };

  // Visual styling of live 4-corner polygon according to stability & sharpness state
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
    <div className="fixed inset-0 z-50 flex flex-col bg-black text-white select-none">
      {/* Top Camera HUD */}
      <div className="pt-safe z-20 flex items-center justify-between gap-2 bg-gradient-to-b from-black/85 via-black/50 to-transparent px-3.5 py-2.5">
        <button
          type="button"
          onClick={onClose}
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-white/10 backdrop-blur-md hover:bg-white/20"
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

        {/* Right Controls: Auto-Capture, Torch, Switch Camera */}
        <div className="flex items-center gap-1.5 shrink-0">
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
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1.5 text-xs font-semibold backdrop-blur-md transition ${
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
              className={`flex h-9 w-9 items-center justify-center rounded-full backdrop-blur-md transition ${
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
            onClick={() =>
              setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'))
            }
            className="flex h-9 w-9 items-center justify-center rounded-full bg-white/10 backdrop-blur-md hover:bg-white/20"
            aria-label="Đổi camera trước/sau"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Fullscreen Viewfinder Stage */}
      <div
        ref={containerRef}
        className="relative flex-1 overflow-hidden bg-slate-950 flex items-center justify-center"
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
                onClick={() => fileFallbackRef.current?.click()}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-3 text-sm font-semibold text-white hover:bg-indigo-500"
              >
                <ImagePlus className="h-4 w-4" />
                Mở Camera hệ thống / Chọn ảnh
              </button>
              <button
                type="button"
                onClick={() => void startCamera()}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-slate-800 px-4 py-2.5 text-sm font-medium text-slate-200 hover:bg-slate-700"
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

            {/* Center Circular Auto-Capture Lock-On Progress Ring directly on the scanned quad */}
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

            {/* Live Status Pill (Auto-capture 5-frame progress / blur warning / toast) */}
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

            {/* CCCD Composition Spinner Overlay */}
            {composingCccd && (
              <div className="absolute inset-0 z-30 flex items-center justify-center bg-black/70 backdrop-blur-xs">
                <div className="flex items-center gap-3 rounded-2xl bg-slate-900 px-5 py-3.5 text-sm font-semibold text-white ring-1 ring-slate-700">
                  <Loader2 className="h-5 w-5 animate-spin text-cyan-400" />
                  <span>Đang cắt phẳng & ghép 2 mặt CCCD lên A4...</span>
                </div>
              </div>
            )}

            {/* Shutter Flash */}
            {shutterFlash && (
              <div className="pointer-events-none absolute inset-0 z-30 bg-white/65 transition-opacity" />
            )}
          </>
        )}
      </div>

      {/* Bottom Mode Switcher, Batch / CCCD Tray & Shutter Controls */}
      <div className="pb-safe z-20 bg-zinc-950/95 border-t border-white/10 px-4 pt-2.5 pb-4 space-y-3">
        {/* Staged CCCD Front Preview (when waiting for Back side) */}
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

        {/* Batch Queue Thumbnail Strip */}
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

        {/* Capture Mode Selector: Single / Batch / 2-Side CCCD */}
        <div className="mx-auto flex max-w-md items-center gap-1 rounded-2xl bg-zinc-900 p-1 ring-1 ring-white/10">
          {MODE_OPTIONS.map((opt) => {
            const Icon = opt.icon;
            const active = captureMode === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => handleSelectMode(opt.id)}
                className={`flex flex-1 items-center justify-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold transition ${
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

        {/* Shutter Bar */}
        <div className="flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => fileFallbackRef.current?.click()}
            className="flex flex-col items-center gap-1 rounded-xl px-3 py-1.5 text-xs text-slate-300 hover:bg-white/10"
          >
            <ImagePlus className="h-5 w-5" />
            <span>Thư viện</span>
          </button>

          {/* Main Shutter Button */}
          <button
            type="button"
            disabled={!cameraReady || composingCccd}
            onClick={() => void handleCapture('manual')}
            className="relative flex h-16 w-16 items-center justify-center rounded-full border-4 border-white/95 bg-white/15 active:scale-95 transition disabled:opacity-40"
            aria-label={
              captureMode === 'cccd'
                ? cccdFront
                  ? 'Chụp mặt sau CCCD'
                  : 'Chụp mặt trước CCCD'
                : 'Chụp trang tài liệu'
            }
          >
            <span
              className={`h-12 w-12 rounded-full shadow-lg transition-colors ${
                phase === 'locking' ? 'bg-emerald-400' : 'bg-white'
              }`}
            />
          </button>

          {/* Finish Batch Queue CTA */}
          <button
            type="button"
            disabled={captured.length === 0 || composingCccd}
            onClick={() => onComplete(captured)}
            className="flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-950/50 hover:bg-indigo-500 disabled:opacity-40 disabled:bg-slate-800"
          >
            <Check className="h-4 w-4" />
            <span>Xong ({captured.length})</span>
          </button>
        </div>

        <input
          ref={fileFallbackRef}
          type="file"
          accept="image/*"
          capture="environment"
          multiple={captureMode !== 'single'}
          className="hidden"
          onChange={(e) => {
            handleNativeCaptureFiles(e.target.files);
            e.target.value = '';
          }}
        />
      </div>
    </div>
  );
};
