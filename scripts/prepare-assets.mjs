import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const rootDir = process.cwd();
const publicDir = path.join(rootDir, 'public');

function ensureDir(dirPath) {
  fs.mkdirSync(dirPath, { recursive: true });
}

function copyFile(src, dest) {
  ensureDir(path.dirname(dest));
  fs.copyFileSync(src, dest);
  const sizeKb = (fs.statSync(dest).size / 1024).toFixed(1);
  console.log(`  copied ${path.relative(rootDir, dest)} (${sizeKb} KB)`);
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

/**
 * Generates a crisp PNG scanner app icon (rounded indigo tile + white document + cyan scan laser line)
 * using zero external dependencies.
 */
function generateScannerIconPng(size) {
  const raw = Buffer.alloc(size * (1 + size * 4));
  const cx = size / 2;
  const cy = size / 2;
  const radius = size * 0.22;

  function insideRoundedRect(x, y, rx, ry, rw, rh, r) {
    const dx = Math.max(rx + r - x, 0, x - (rx + rw - r));
    const dy = Math.max(ry + r - y, 0, y - (ry + rh - r));
    return dx * dx + dy * dy <= r * r;
  }

  for (let y = 0; y < size; y++) {
    const rowStart = y * (1 + size * 4);
    raw[rowStart] = 0; // filter type 0
    for (let x = 0; x < size; x++) {
      const idx = rowStart + 1 + x * 4;
      const inBg = insideRoundedRect(x, y, size * 0.04, size * 0.04, size * 0.92, size * 0.92, radius);
      if (!inBg) {
        raw[idx] = 0;
        raw[idx + 1] = 0;
        raw[idx + 2] = 0;
        raw[idx + 3] = 0;
        continue;
      }

      // Indigo gradient background
      const t = (x + y) / (2 * size);
      let r = Math.round(30 + t * 49);
      let g = Math.round(27 + t * 43);
      let b = Math.round(75 + t * 154);
      let a = 255;

      // Document page card
      const docLeft = size * 0.25;
      const docTop = size * 0.17;
      const docW = size * 0.5;
      const docH = size * 0.66;
      const inDoc = insideRoundedRect(x, y, docLeft, docTop, docW, docH, size * 0.045);

      if (inDoc) {
        r = 248;
        g = 250;
        b = 252;

        // Text lines on document
        const lineLeft = size * 0.33;
        const lineRight = size * 0.67;
        const shortRight = size * 0.56;
        const lineH = size * 0.035;
        const isLine =
          (y >= size * 0.28 && y <= size * 0.28 + lineH && x >= lineLeft && x <= lineRight) ||
          (y >= size * 0.37 && y <= size * 0.37 + lineH && x >= lineLeft && x <= lineRight) ||
          (y >= size * 0.46 && y <= size * 0.46 + lineH && x >= lineLeft && x <= shortRight) ||
          (y >= size * 0.63 && y <= size * 0.63 + lineH && x >= lineLeft && x <= lineRight) ||
          (y >= size * 0.72 && y <= size * 0.72 + lineH && x >= lineLeft && x <= shortRight);

        if (isLine) {
          r = 148;
          g = 163;
          b = 184;
        }
      }

      // Corner bracket reticle
      const bracketPad = size * 0.16;
      const bracketLen = size * 0.13;
      const stroke = Math.max(2, size * 0.032);
      const inLeft = x >= bracketPad && x <= bracketPad + stroke;
      const inRight = x >= size - bracketPad - stroke && x <= size - bracketPad;
      const inTop = y >= bracketPad && y <= bracketPad + stroke;
      const inBottom = y >= size - bracketPad - stroke && y <= size - bracketPad;
      const nearTop = y >= bracketPad && y <= bracketPad + bracketLen;
      const nearBottom = y >= size - bracketPad - bracketLen && y <= size - bracketPad;
      const nearLeft = x >= bracketPad && x <= bracketPad + bracketLen;
      const nearRight = x >= size - bracketPad - bracketLen && x <= size - bracketPad;

      if (
        ((inLeft || inRight) && (nearTop || nearBottom)) ||
        ((inTop || inBottom) && (nearLeft || nearRight))
      ) {
        r = 56;
        g = 189;
        b = 248;
      }

      // Glowing cyan scan beam across middle
      const beamDist = Math.abs(y - cy * 1.08);
      if (x >= size * 0.16 && x <= size * 0.84 && beamDist <= size * 0.045) {
        const glow = Math.max(0, 1 - beamDist / (size * 0.045));
        const mix = glow * glow;
        r = Math.round(r * (1 - mix) + 34 * mix);
        g = Math.round(g * (1 - mix) + 211 * mix);
        b = Math.round(b * (1 - mix) + 238 * mix);
      }

      raw[idx] = r;
      raw[idx + 1] = g;
      raw[idx + 2] = b;
      raw[idx + 3] = a;
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const compressed = zlib.deflateSync(raw, { level: 9 });
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function main() {
  console.log('[prepare-assets] Copying local WASM & Worker assets into public/wasm...');

  // 1. OpenCV.js WASM bundle
  copyFile(
    path.join(rootDir, 'node_modules/@techstark/opencv-js/dist/opencv.js'),
    path.join(publicDir, 'wasm/opencv.js')
  );

  // 2. ONNX Runtime Web WASM SIMD Threaded artifacts
  const ortDist = path.join(rootDir, 'node_modules/onnxruntime-web/dist');
  for (const file of [
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
  ]) {
    copyFile(path.join(ortDist, file), path.join(publicDir, 'wasm/ort', file));
  }

  // 3. Tesseract.js worker & LSTM core WASM-JS bundles (worker.min.js loads *.wasm.js directly)
  const tessDestDir = path.join(publicDir, 'wasm/tesseract');
  if (fs.existsSync(tessDestDir)) {
    fs.rmSync(tessDestDir, { recursive: true, force: true });
  }
  copyFile(
    path.join(rootDir, 'node_modules/tesseract.js/dist/worker.min.js'),
    path.join(tessDestDir, 'worker.min.js')
  );
  const tessCoreDir = path.join(rootDir, 'node_modules/tesseract.js-core');
  for (const file of [
    'tesseract-core-simd-lstm.wasm.js',
    'tesseract-core-lstm.wasm.js',
  ]) {
    const src = path.join(tessCoreDir, file);
    if (fs.existsSync(src)) {
      copyFile(src, path.join(tessDestDir, file));
    }
  }

  // 4. pdfjs-dist worker
  copyFile(
    path.join(rootDir, 'node_modules/pdfjs-dist/build/pdf.worker.min.mjs'),
    path.join(publicDir, 'wasm/pdf.worker.min.mjs')
  );

  // 5. Generate PWA Icons & Favicon
  ensureDir(path.join(publicDir, 'icons'));
  fs.writeFileSync(path.join(publicDir, 'icons/icon-192.png'), generateScannerIconPng(192));
  fs.writeFileSync(path.join(publicDir, 'icons/icon-512.png'), generateScannerIconPng(512));
  console.log('  generated public/icons/icon-192.png & public/icons/icon-512.png');

  const faviconSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#312e81"/>
      <stop offset="100%" stop-color="#4f46e5"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="url(#bg)"/>
  <rect x="17" y="11" width="30" height="42" rx="3.5" fill="#f8fafc"/>
  <rect x="22" y="18" width="20" height="2.6" rx="1.3" fill="#94a3b8"/>
  <rect x="22" y="24" width="20" height="2.6" rx="1.3" fill="#94a3b8"/>
  <rect x="22" y="30" width="14" height="2.6" rx="1.3" fill="#94a3b8"/>
  <rect x="22" y="40" width="20" height="2.6" rx="1.3" fill="#94a3b8"/>
  <path d="M11 20V13a2 2 0 0 1 2-2h7M44 11h7a2 2 0 0 1 2 2v7M53 44v7a2 2 0 0 1-2 2h-7M20 53h-7a2 2 0 0 1-2-2v-7" fill="none" stroke="#38bdf8" stroke-width="3" stroke-linecap="round"/>
  <rect x="10" y="34" width="44" height="3" rx="1.5" fill="#22d3ee"/>
</svg>
`;
  fs.writeFileSync(path.join(publicDir, 'favicon.svg'), faviconSvg, 'utf8');
  console.log('  generated public/favicon.svg');

  // 6. Report presence of offline models/fonts/tessdata
  const requiredExternal = [
    'public/fonts/Roboto-Regular.ttf',
    'public/models/docaligner-lcnet100.onnx',
    'public/tessdata/eng.traineddata.gz',
    'public/tessdata/vie.traineddata.gz',
  ];
  console.log('[prepare-assets] Checking offline fonts, ONNX model & tessdata:');
  for (const rel of requiredExternal) {
    const full = path.join(rootDir, rel);
    if (fs.existsSync(full)) {
      const sizeKb = (fs.statSync(full).size / 1024).toFixed(1);
      console.log(`  OK  ${rel} (${sizeKb} KB)`);
    } else {
      console.log(`  MISSING  ${rel} (run: node scripts/download-offline-models.mjs)`);
    }
  }
}

main();
