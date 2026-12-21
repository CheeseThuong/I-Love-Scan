import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Eraser,
  ImagePlus,
  PenTool,
  Stamp,
  Type,
  X,
} from 'lucide-react';
import type { SignatureAsset } from '../types/scanner';
import { createId } from '../db/scannerDb';
import { releaseCanvas } from '../utils/canvasMemory';

type CreatorTab = 'draw' | 'type' | 'upload';

const INK_COLORS = [
  { id: 'black', label: 'Đen mực', value: '#09090b' },
  { id: 'blue', label: 'Xanh bút bi', value: '#1d4ed8' },
  { id: 'red', label: 'Đỏ con dấu', value: '#dc2626' },
];

const SIGNATURE_FONTS = [
  { id: 'script', label: 'Chữ ký tay mềm', css: 'italic 58px "Segoe Script", "Brush Script MT", "Apple Chancery", cursive' },
  { id: 'serif', label: 'Cổ điển thanh lịch', css: 'italic 56px Georgia, "Times New Roman", serif' },
  { id: 'calligraphy', label: 'Nét nghiêng hiện đại', css: 'italic 600 52px "Palatino Linotype", "Book Antiqua", Georgia, serif' },
  { id: 'stamp', label: 'Con dấu in đậm', css: '700 40px Inter, Roboto, system-ui, sans-serif' },
];

interface SignaturePadModalProps {
  onSave: (asset: SignatureAsset) => Promise<void>;
  onClose: () => void;
}

interface DrawPoint {
  x: number;
  y: number;
  t: number;
}

/**
 * Tight-crops a transparent canvas to its non-transparent ink bounding box
 * and exports strictly as a PNG Blob (zero Base64).
 */
async function exportTightPngBlob(
  sourceCanvas: HTMLCanvasElement
): Promise<{ blob: Blob; width: number; height: number } | null> {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const ctx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  const { data } = ctx.getImageData(0, 0, w, h);
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (data[(row + x) * 4 + 3] > 12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) return null;

  const pad = 12;
  const sx = Math.max(0, minX - pad);
  const sy = Math.max(0, minY - pad);
  const sw = Math.min(w - sx, maxX - minX + 1 + pad * 2);
  const sh = Math.min(h - sy, maxY - minY + 1 + pad * 2);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = sw;
  outCanvas.height = sh;
  const outCtx = outCanvas.getContext('2d');
  if (!outCtx) return null;
  outCtx.drawImage(sourceCanvas, sx, sy, sw, sh, 0, 0, sw, sh);

  const blob = await new Promise<Blob | null>((resolve) =>
    outCanvas.toBlob((b) => resolve(b), 'image/png')
  );
  releaseCanvas(outCanvas);
  if (!blob) return null;
  return { blob, width: sw, height: sh };
}

export const SignaturePadModal: React.FC<SignaturePadModalProps> = ({
  onSave,
  onClose,
}) => {
  const [tab, setTab] = useState<CreatorTab>('draw');
  const [kind, setKind] = useState<'signature' | 'stamp'>('signature');
  const [name, setName] = useState('');
  const [inkColor, setInkColor] = useState('#1d4ed8');
  const [hasDrawing, setHasDrawing] = useState(false);

  // Typed signature state
  const [typedText, setTypedText] = useState('Nguyễn Văn A');
  const [fontId, setFontId] = useState('script');

  // Upload paper signature background-removal state
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [bgThreshold, setBgThreshold] = useState(205);
  const [saving, setSaving] = useState(false);

  const drawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const typeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const uploadCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);

  const isDrawingRef = useRef(false);
  const pointsRef = useRef<DrawPoint[]>([]);

  // Clear Bezier drawing canvas
  const clearDrawCanvas = useCallback(() => {
    const canvas = drawCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    setHasDrawing(false);
  }, []);

  // Quadratic Bezier midpoint smoothing for natural ink drawing
  const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>): DrawPoint => {
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / Math.max(1, rect.width)) * canvas.width,
      y: ((e.clientY - rect.top) / Math.max(1, rect.height)) * canvas.height,
      t: performance.now(),
    };
  };

  const handleDrawDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    isDrawingRef.current = true;
    const pt = getCanvasPoint(e);
    pointsRef.current = [pt];
    setHasDrawing(true);

    const ctx = e.currentTarget.getContext('2d');
    if (ctx) {
      ctx.fillStyle = inkColor;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  const handleDrawMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current) return;
    const canvas = e.currentTarget;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const pt = getCanvasPoint(e);
    const pts = pointsRef.current;
    const prev = pts[pts.length - 1];
    if (Math.hypot(pt.x - prev.x, pt.y - prev.y) < 1.5) return;

    pts.push(pt);
    const dt = Math.max(1, pt.t - prev.t);
    const velocity = Math.hypot(pt.x - prev.x, pt.y - prev.y) / dt;
    // Velocity-sensitive calligraphy width (thinner on fast sweeps, richer on slow curves)
    const strokeW = Math.max(2.0, Math.min(5.2, 4.6 - velocity * 1.4));

    ctx.strokeStyle = inkColor;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = strokeW;

    if (pts.length >= 3) {
      const p0 = pts[pts.length - 3];
      const p1 = pts[pts.length - 2];
      const p2 = pts[pts.length - 1];
      const mid1 = { x: (p0.x + p1.x) / 2, y: (p0.y + p1.y) / 2 };
      const mid2 = { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 };
      ctx.beginPath();
      ctx.moveTo(mid1.x, mid1.y);
      ctx.quadraticCurveTo(p1.x, p1.y, mid2.x, mid2.y);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(prev.x, prev.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
    }
  };

  const handleDrawUp = () => {
    isDrawingRef.current = false;
    pointsRef.current = [];
  };

  // Render typed signature preview canvas
  useEffect(() => {
    if (tab !== 'type') return;
    const canvas = typeCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const text = typedText.trim();
    if (!text) return;

    const selectedFont = SIGNATURE_FONTS.find((f) => f.id === fontId) ?? SIGNATURE_FONTS[0];
    ctx.font = selectedFont.css;
    ctx.fillStyle = inkColor;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    if (fontId === 'stamp') {
      // Crisp bordered rectangular stamp appearance
      const metrics = ctx.measureText(text.toUpperCase());
      const bw = Math.min(canvas.width - 40, metrics.width + 44);
      const bh = 88;
      const bx = (canvas.width - bw) / 2;
      const by = (canvas.height - bh) / 2;
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = 4;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.lineWidth = 1.5;
      ctx.strokeRect(bx + 5, by + 5, bw - 10, bh - 10);
      ctx.fillText(text.toUpperCase(), canvas.width / 2, canvas.height / 2 + 2, bw - 24);
    } else {
      ctx.fillText(text, canvas.width / 2, canvas.height / 2, canvas.width - 48);
    }
  }, [tab, typedText, fontId, inkColor]);

  // Process uploaded signature photo -> real automatic white-paper alpha removal
  useEffect(() => {
    if (tab !== 'upload' || !uploadedFile) return;
    let cancelled = false;

    (async () => {
      const bmp = await createImageBitmap(uploadedFile);
      try {
        if (cancelled) return;
        const canvas = uploadCanvasRef.current;
        if (!canvas) return;

        const maxW = 680;
        const maxH = 260;
        const scale = Math.min(maxW / bmp.width, maxH / bmp.height, 1);
        const drawW = Math.max(1, Math.round(bmp.width * scale));
        const drawH = Math.max(1, Math.round(bmp.height * scale));
        canvas.width = drawW;
        canvas.height = drawH;

        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        ctx.clearRect(0, 0, drawW, drawH);
        ctx.drawImage(bmp, 0, 0, drawW, drawH);

        // Alpha-matting white paper removal: transparent for bright neutral paper, crisp opaque for dark/colored ink
        const imgData = ctx.getImageData(0, 0, drawW, drawH);
        const d = imgData.data;
        const softBand = 28;
        for (let i = 0; i < d.length; i += 4) {
          const r = d[i];
          const g = d[i + 1];
          const b = d[i + 2];
          const luma = 0.299 * r + 0.587 * g + 0.114 * b;
          const chroma = Math.max(r, g, b) - Math.min(r, g, b);
          // Colored red/blue stamps & ink survive even at higher luminance!
          const effectiveLuma = luma - chroma * 0.75;

          if (effectiveLuma >= bgThreshold) {
            d[i + 3] = 0;
          } else if (effectiveLuma >= bgThreshold - softBand) {
            const t = (bgThreshold - effectiveLuma) / softBand;
            d[i + 3] = Math.round(Math.max(0, Math.min(255, t * 255)));
          } else {
            d[i + 3] = 255;
          }
        }
        ctx.putImageData(imgData, 0, 0);
      } finally {
        bmp.close();
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [tab, uploadedFile, bgThreshold]);

  const handleCommit = async () => {
    const activeCanvas =
      tab === 'draw'
        ? drawCanvasRef.current
        : tab === 'type'
          ? typeCanvasRef.current
          : uploadCanvasRef.current;

    if (!activeCanvas) return;
    setSaving(true);
    try {
      const exported = await exportTightPngBlob(activeCanvas);
      if (!exported) return;

      const defaultName =
        tab === 'type'
          ? typedText.trim() || 'Chữ ký mới'
          : kind === 'stamp'
            ? 'Con dấu mới'
            : 'Chữ ký tay';

      await onSave({
        id: createId('sig'),
        name: name.trim() || defaultName,
        kind,
        blob: exported.blob,
        width: exported.width,
        height: exported.height,
        createdAt: Date.now(),
      });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const canSave =
    (tab === 'draw' && hasDrawing) ||
    (tab === 'type' && typedText.trim().length > 0) ||
    (tab === 'upload' && uploadedFile !== null);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/60 backdrop-blur-sm p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-2xl border border-zinc-200 bg-white shadow-2xl overflow-hidden dark:border-zinc-800 dark:bg-zinc-950"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3.5 dark:border-zinc-800">
          <div>
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              Tạo Chữ ký / Con dấu trong suốt (PNG)
            </h3>
            <p className="text-[11px] text-zinc-500 dark:text-zinc-400">
              Lưu cục bộ dạng Blob trong IndexedDB để tái sử dụng trên mọi tài liệu
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Tabs */}
        <div className="flex items-center gap-1 border-b border-zinc-200 bg-zinc-50 px-5 py-2 dark:border-zinc-800 dark:bg-zinc-900/60">
          {[
            { id: 'draw' as const, label: 'Vẽ mượt (Bezier)', icon: PenTool },
            { id: 'type' as const, label: 'Gõ tên / Con dấu', icon: Type },
            { id: 'upload' as const, label: 'Ảnh giấy trắng → PNG', icon: ImagePlus },
          ].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-600 hover:bg-zinc-200/70 dark:text-zinc-400 dark:hover:bg-zinc-800'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="p-5 space-y-4">
          {/* Name & Kind + Ink Color */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] font-medium text-zinc-600 dark:text-zinc-400 mb-1">
                Tên gợi nhớ
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder={kind === 'stamp' ? 'VD: Con dấu công ty' : 'VD: Chữ ký chính'}
                className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100"
              />
            </div>

            <div className="flex items-end justify-between gap-2">
              <div className="flex items-center gap-1 rounded-xl border border-zinc-200 bg-zinc-50 p-0.5 dark:border-zinc-800 dark:bg-zinc-900">
                <button
                  type="button"
                  onClick={() => setKind('signature')}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                    kind === 'signature'
                      ? 'bg-white text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-white'
                      : 'text-zinc-500'
                  }`}
                >
                  <PenTool className="h-3 w-3" />
                  Chữ ký
                </button>
                <button
                  type="button"
                  onClick={() => setKind('stamp')}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                    kind === 'stamp'
                      ? 'bg-white text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-white'
                      : 'text-zinc-500'
                  }`}
                >
                  <Stamp className="h-3 w-3" />
                  Con dấu
                </button>
              </div>

              {tab !== 'upload' && (
                <div className="flex items-center gap-1.5">
                  {INK_COLORS.map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setInkColor(c.value)}
                      style={{ backgroundColor: c.value }}
                      className={`h-6 w-6 rounded-full border-2 transition ${
                        inkColor === c.value
                          ? 'border-indigo-600 scale-110 ring-2 ring-indigo-600/30'
                          : 'border-white dark:border-zinc-800'
                      }`}
                      title={c.label}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Tab 1: Smooth Bezier Drawing Pad */}
          {tab === 'draw' && (
            <div className="space-y-2">
              <div className="relative overflow-hidden rounded-xl border border-zinc-200 bg-white dark:border-zinc-700">
                <canvas
                  ref={drawCanvasRef}
                  width={680}
                  height={240}
                  onPointerDown={handleDrawDown}
                  onPointerMove={handleDrawMove}
                  onPointerUp={handleDrawUp}
                  onPointerCancel={handleDrawUp}
                  className="block h-52 w-full touch-none select-none cursor-crosshair"
                />
                {!hasDrawing && (
                  <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-zinc-400">
                    Ký tên trực tiếp bằng chuột hoặc ngón tay tại đây
                  </div>
                )}
              </div>
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={clearDrawCanvas}
                  className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-800"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  Xóa nét vẽ
                </button>
              </div>
            </div>
          )}

          {/* Tab 2: Typed Signature */}
          {tab === 'type' && (
            <div className="space-y-3">
              <input
                type="text"
                value={typedText}
                onChange={(e) => setTypedText(e.target.value)}
                placeholder="Nhập họ tên hoặc nội dung con dấu..."
                className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2 text-sm text-zinc-900 focus:border-indigo-600 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100"
              />
              <div className="flex flex-wrap gap-1.5">
                {SIGNATURE_FONTS.map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => {
                      setFontId(f.id);
                      if (f.id === 'stamp') {
                        setKind('stamp');
                        setInkColor('#dc2626');
                      }
                    }}
                    className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                      fontId === f.id
                        ? 'border-indigo-600 bg-indigo-600/10 text-indigo-700 dark:text-indigo-300'
                        : 'border-zinc-200 text-zinc-600 hover:bg-zinc-50 dark:border-zinc-800 dark:text-zinc-400'
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
              <div className="overflow-hidden rounded-xl border border-zinc-200 bg-white dark:border-zinc-700">
                <canvas ref={typeCanvasRef} width={680} height={180} className="block h-40 w-full" />
              </div>
            </div>
          )}

          {/* Tab 3: Upload Photo on White Paper -> Auto Transparent PNG */}
          {tab === 'upload' && (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => uploadInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2 text-xs font-medium text-zinc-800 hover:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200"
                >
                  <ImagePlus className="h-4 w-4 text-indigo-600" />
                  {uploadedFile ? 'Đổi ảnh chữ ký / con dấu' : 'Chọn ảnh chụp trên giấy trắng'}
                </button>
                {uploadedFile && (
                  <div className="flex items-center gap-2 text-xs text-zinc-500 tabular-nums">
                    <span>Ngưỡng tách nền:</span>
                    <input
                      type="range"
                      min={130}
                      max={245}
                      value={bgThreshold}
                      onChange={(e) => setBgThreshold(Number(e.target.value))}
                      className="w-28 accent-indigo-600"
                    />
                    <span className="w-8 font-mono">{bgThreshold}</span>
                  </div>
                )}
              </div>

              <div
                className="flex min-h-[160px] items-center justify-center overflow-hidden rounded-xl border border-dashed border-zinc-300 dark:border-zinc-700 p-3"
                style={{
                  backgroundImage:
                    'linear-gradient(45deg, rgba(161,161,170,0.16) 25%, transparent 25%), linear-gradient(-45deg, rgba(161,161,170,0.16) 25%, transparent 25%), linear-gradient(45deg, transparent 75%, rgba(161,161,170,0.16) 75%), linear-gradient(-45deg, transparent 75%, rgba(161,161,170,0.16) 75%)',
                  backgroundSize: '16px 16px',
                  backgroundPosition: '0 0, 0 8px, 8px -8px, -8px 0px',
                }}
              >
                {uploadedFile ? (
                  <canvas ref={uploadCanvasRef} className="max-h-44 max-w-full object-contain" />
                ) : (
                  <span className="text-xs text-zinc-500">
                    Nền giấy trắng sẽ tự động được tách thành trong suốt (PNG)
                  </span>
                )}
              </div>

              <input
                ref={uploadInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  if (f) setUploadedFile(f);
                  e.target.value = '';
                }}
              />
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 border-t border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl px-4 py-2 text-xs font-medium text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-800"
          >
            Hủy
          </button>
          <button
            type="button"
            disabled={!canSave || saving}
            onClick={() => void handleCommit()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-40 transition"
          >
            <Check className="h-4 w-4" />
            {saving ? 'Đang lưu...' : 'Lưu vào kho chữ ký'}
          </button>
        </div>
      </div>
    </div>
  );
};

