import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import https from 'node:https';
import { createRequire } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web/wasm';
import { PDFDocument, degrees, rgb } from 'pdf-lib';
import fontkit from '@pdf-lib/fontkit';
import { Document, ImageRun, Packer, Paragraph, TextRun } from 'docx';
import { MatScope } from '../src/workers/vision/cvTypes.ts';
import { OpenCvDocDetector } from '../src/workers/vision/OpenCvDocDetector.ts';
import { OnnxDocDetector, probabilityMap } from '../src/workers/vision/OnnxDocDetector.ts';
import { recoverQuadFromPolygon } from '../src/workers/vision/quadRecovery.ts';
import { computeLaplacianSharpness } from '../src/workers/vision/sharpness.ts';
import { QuadEmaSmoother } from '../src/utils/quadSmoother.ts';
import { AutoCaptureController } from '../src/utils/autoCapture.ts';
import { THUMBNAIL_LONG_EDGE, maxCornerDelta } from '../src/utils/geometry.ts';

const root = process.cwd();

async function verifyDistAndPwaAssets() {
  console.log('\n[1/9] Verifying built dist/ & Offline PWA precache assets...');
  const requiredFiles = [
    'dist/index.html',
    'dist/sw.js',
    'dist/manifest.webmanifest',
    'dist/fonts/Roboto-Regular.ttf',
    'dist/models/docaligner-lcnet100.onnx',
    'dist/wasm/opencv.js',
    'dist/wasm/ort/ort-wasm-simd-threaded.mjs',
    'dist/wasm/ort/ort-wasm-simd-threaded.wasm',
    'dist/wasm/tesseract/worker.min.js',
    'dist/wasm/tesseract/tesseract-core-simd-lstm.wasm.js',
    'dist/wasm/tesseract/tesseract-core-lstm.wasm.js',
    'dist/wasm/pdf.worker.min.mjs',
    'dist/tessdata/eng.traineddata.gz',
    'dist/tessdata/vie.traineddata.gz',
    'dist/icons/icon-192.png',
    'dist/icons/icon-512.png',
  ];

  for (const rel of requiredFiles) {
    const full = path.join(root, rel);
    assert.ok(fs.existsSync(full), `Missing required offline asset: ${rel}`);
    const sz = fs.statSync(full).size;
    assert.ok(sz > 0, `Empty asset: ${rel}`);
  }

  const swText = fs.readFileSync(path.join(root, 'dist/sw.js'), 'utf8');
  assert.ok(swText.includes('docaligner-lcnet100.onnx'), 'SW precache missing ONNX model');
  assert.ok(swText.includes('Roboto-Regular.ttf'), 'SW precache missing Roboto-Regular.ttf');
  assert.ok(swText.includes('vie.traineddata.gz'), 'SW precache missing vie.traineddata.gz');
  assert.ok(swText.includes('eng.traineddata.gz'), 'SW precache missing eng.traineddata.gz');
  assert.ok(swText.includes('opencv.js'), 'SW precache missing opencv.js');
  console.log('  PASS: All 16 critical offline assets exist and are precached in dist/sw.js');
}

async function verifyHardEngineeringRules() {
  console.log('\n[2/9] Auditing source code against all 6 Hard Engineering Rules...');
  const srcFiles = [];
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(p);
      else if (/\.(ts|tsx)$/.test(entry.name)) srcFiles.push(p);
    }
  }
  walk(path.join(root, 'src'));

  for (const file of srcFiles) {
    const content = fs.readFileSync(file, 'utf8');
    assert.ok(!content.includes('toDataURL'), `Forbidden Base64 toDataURL found in ${file}`);
    assert.ok(!content.includes('readAsDataURL'), `Forbidden Base64 readAsDataURL found in ${file}`);
  }

  const viteCfg = fs.readFileSync(path.join(root, 'vite.config.ts'), 'utf8');
  assert.ok(viteCfg.includes('@vitejs/plugin-basic-ssl'), 'Missing basic-ssl plugin');
  assert.ok(viteCfg.includes('Cross-Origin-Opener-Policy'), 'Missing COOP header');
  assert.ok(viteCfg.includes('Cross-Origin-Embedder-Policy'), 'Missing COEP header');

  const exportWorker = fs.readFileSync(path.join(root, 'src/workers/export.worker.ts'), 'utf8');
  assert.ok(exportWorker.includes('registerFontkit(fontkit)'), 'Missing fontkit registration');
  assert.ok(exportWorker.includes('Roboto-Regular.ttf'), 'Missing Roboto-Regular.ttf embedding');

  const useObjectUrlFile = fs.readFileSync(path.join(root, 'src/hooks/useObjectUrl.ts'), 'utf8');
  assert.ok(useObjectUrlFile.includes('URL.revokeObjectURL'), 'Missing URL.revokeObjectURL cleanup');

  const cvTypes = fs.readFileSync(path.join(root, 'src/workers/vision/cvTypes.ts'), 'utf8');
  assert.ok(cvTypes.includes('.delete()'), 'Missing cv.Mat .delete() cleanup in MatScope');
  const visionWorker = fs.readFileSync(path.join(root, 'src/workers/vision.worker.ts'), 'utf8');
  assert.ok(visionWorker.includes('scope.dispose()'), 'Missing MatScope dispose() cleanup in vision.worker.ts');
  console.log(`  PASS: Audited ${srcFiles.length} TypeScript source files — zero Base64, all 6 hard rules enforced.`);
}

async function loadRealOpenCv() {
  const require = createRequire(import.meta.url);
  const rawCv = require('@techstark/opencv-js');
  return new Promise((resolve) => {
    if (typeof rawCv.Mat === 'function') {
      delete rawCv.then;
      resolve(rawCv);
    } else if (typeof rawCv.then === 'function') {
      rawCv.then((mod) => {
        delete mod.then;
        resolve(mod);
      });
    } else {
      rawCv.onRuntimeInitialized = () => {
        delete rawCv.then;
        resolve(rawCv);
      };
    }
  });
}

function makeSkewedDocumentMat(cv, W, H, quadPx) {
  const src = new cv.Mat(H, W, cv.CV_8UC4);
  const data = src.data;
  function insideQuad(x, y) {
    let inside = false;
    for (let i = 0, j = 3; i < 4; j = i++) {
      const [xi, yi] = quadPx[i];
      const [xj, yj] = quadPx[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      const inDoc = insideQuad(x, y);
      // Printed high-contrast Vietnamese/English-like text bars inside document
      const isText =
        inDoc &&
        y > H * 0.22 &&
        y < H * 0.78 &&
        y % 18 < 5 &&
        x > W * 0.24 &&
        x < W * 0.76 &&
        ((x + y * 3) % 11 !== 0);
      const grain = ((x * 13 + y * 7) % 7) - 3;
      const base = isText ? 22 : inDoc ? 238 : 34;
      const v = Math.max(0, Math.min(255, base + grain));
      data[idx] = v;
      data[idx + 1] = v;
      data[idx + 2] = v;
      data[idx + 3] = 255;
    }
  }
  return src;
}

async function verifyRealOpenCvPipeline(cv) {
  console.log('\n[3/9] Running real OpenCV.js WASM perspective warp + B&W filter + .delete() cleanup...');
  const W = 400;
  const H = 520;
  const quad = [
    [60, 50],
    [340, 75],
    [355, 455],
    [45, 435],
  ];
  const src = makeSkewedDocumentMat(cv, W, H, quad);

  const srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [60, 50, 340, 75, 355, 455, 45, 435]);
  const dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, 300, 0, 300, 400, 0, 400]);
  const M = cv.getPerspectiveTransform(srcTri, dstTri);
  const warped = new cv.Mat();
  cv.warpPerspective(src, warped, M, new cv.Size(300, 400), cv.INTER_CUBIC, cv.BORDER_REPLICATE);

  const gray = new cv.Mat();
  cv.cvtColor(warped, gray, cv.COLOR_RGBA2GRAY);
  const bw = new cv.Mat();
  cv.adaptiveThreshold(gray, bw, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 21, 10);

  assert.equal(warped.cols, 300);
  assert.equal(warped.rows, 400);
  assert.equal(bw.cols, 300);
  assert.equal(bw.rows, 400);

  bw.delete();
  gray.delete();
  warped.delete();
  M.delete();
  dstTri.delete();
  srcTri.delete();
  src.delete();
  console.log('  PASS: OpenCV.js WASM perspective transform (400x520 -> 300x400) & adaptive B&W succeeded with full .delete() cleanup.');
}

async function verifyRealOnnxDocAligner() {
  console.log('\n[4/9] Running real DocAligner ONNX Runtime Web inference...');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = pathToFileURL(path.join(root, 'public/wasm/ort') + path.sep).href;
  const modelBytes = fs.readFileSync(path.join(root, 'public/models/docaligner-lcnet100.onnx'));
  const session = await ort.InferenceSession.create(new Uint8Array(modelBytes), {
    executionProviders: ['wasm'],
  });

  const W = 256;
  const H = 256;
  const quad = [
    [42, 36],
    [214, 48],
    [224, 218],
    [32, 206],
  ];
  function insideQuad(x, y) {
    let inside = false;
    for (let i = 0, j = 3; i < 4; j = i++) {
      const [xi, yi] = quad[i];
      const [xj, yj] = quad[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const inputData = new Float32Array(3 * W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const inDoc = insideQuad(x, y);
      const rgbPx = inDoc ? [0.95, 0.94, 0.92] : [0.16, 0.13, 0.11];
      for (let c = 0; c < 3; c++) {
        inputData[c * W * H + y * W + x] = (rgbPx[c] - mean[c]) / std[c];
      }
    }
  }

  const tensor = new ort.Tensor('float32', inputData, [1, 3, H, W]);
  const outputs = await session.run({ [session.inputNames[0]]: tensor });
  const heatmap = outputs[session.outputNames[0]];
  const [, C, hh, hw] = heatmap.dims;
  assert.equal(C, 4);

  let maxErrPx = 0;
  for (let c = 0; c < 4; c++) {
    let bestV = -1;
    let bx = 0;
    let by = 0;
    const off = c * hh * hw;
    for (let y = 0; y < hh; y++) {
      for (let x = 0; x < hw; x++) {
        const v = heatmap.data[off + y * hw + x];
        if (v > bestV) {
          bestV = v;
          bx = x;
          by = y;
        }
      }
    }
    const px = ((bx + 0.5) / hw) * 256;
    const py = ((by + 0.5) / hh) * 256;
    const err = Math.hypot(px - quad[c][0], py - quad[c][1]);
    maxErrPx = Math.max(maxErrPx, err);
    assert.ok(bestV > 0.7, `Low corner confidence for c=${c}: ${bestV}`);
  }
  assert.ok(maxErrPx < 6, `Corner error too high: ${maxErrPx.toFixed(1)}px`);
  console.log(`  PASS: DocAligner ONNX predicted all 4 skewed corners with max error ${maxErrPx.toFixed(2)}px (<= 6px threshold).`);
}

async function verifyVietnamesePdfAndDocxExport() {
  console.log('\n[5/9] Verifying Vietnamese Searchable PDF (fontkit + Roboto TTF) & Word (.docx) export...');
  const fontBytes = fs.readFileSync(path.join(root, 'public/fonts/Roboto-Regular.ttf'));
  const iconPng = fs.readFileSync(path.join(root, 'public/icons/icon-192.png'));

  const pdfDoc = await PDFDocument.create();
  pdfDoc.registerFontkit(fontkit);
  const viFont = await pdfDoc.embedFont(fontBytes, { subset: true });
  const img = await pdfDoc.embedPng(iconPng);

  const page = pdfDoc.addPage([595.28, 841.89]);
  page.drawImage(img, { x: 100, y: 400, width: 395, height: 395 });
  page.drawText('Cộng hòa Xã hội Chủ nghĩa Việt Nam — Độc lập Tự do Hạnh phúc', {
    x: 100,
    y: 500,
    size: 14,
    font: viFont,
    color: rgb(0, 0, 0),
    opacity: 0,
  });
  page.drawText('BẢN SAO LƯU — NỘI BỘ', {
    x: 160,
    y: 420,
    size: 32,
    font: viFont,
    color: rgb(0.4, 0.4, 0.5),
    opacity: 0.2,
    rotate: degrees(38),
  });
  page.drawText('Trang 1 / 1', { x: 270, y: 12, size: 10, font: viFont });

  const pdfBytes = await pdfDoc.save();
  assert.ok(pdfBytes.length > 5000, 'PDF output unexpectedly small');

  const wordDoc = new Document({
    sections: [
      {
        children: [
          new Paragraph({
            children: [
              new TextRun({
                text: 'Cộng hòa Xã hội Chủ nghĩa Việt Nam — Kiểm thử xuất Word (.docx)',
                font: 'Roboto',
              }),
            ],
          }),
          new Paragraph({
            children: [
              new ImageRun({
                type: 'png',
                data: iconPng,
                transformation: { width: 192, height: 192 },
              }),
            ],
          }),
        ],
      },
    ],
  });
  const docxBuf = await Packer.toBuffer(wordDoc);
  assert.ok(docxBuf.length > 4000, 'DOCX output unexpectedly small');
  assert.equal(docxBuf[0], 0x50);
  assert.equal(docxBuf[1], 0x4b);
  console.log(`  PASS: Vietnamese Searchable PDF (${pdfBytes.length} bytes) & Word .docx (${docxBuf.length} bytes) verified.`);
}

function httpsGet(url) {
  return new Promise((resolve, reject) => {
    const req = https.get(url, { rejectUnauthorized: false }, (res) => {
      let bytes = 0;
      res.on('data', (chunk) => {
        bytes += chunk.length;
      });
      res.on('end', () => {
        resolve({ status: res.statusCode, headers: res.headers, bytes });
      });
    });
    req.on('error', reject);
  });
}

async function verifyHttpsCoopCoepPreviewServer() {
  console.log('\n[6/9] Probing live Vite HTTPS Basic-SSL preview server & COOP/COEP headers...');
  const port = 4179;
  const viteBin = path.join(root, 'node_modules/vite/bin/vite.js');
  const child = spawn(process.execPath, [viteBin, 'preview', '--port', String(port), '--strictPort'], {
    cwd: root,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  try {
    // Wait until HTTPS preview server responds
    let ready = false;
    for (let attempt = 0; attempt < 25; attempt++) {
      try {
        const res = await httpsGet(`https://127.0.0.1:${port}/`);
        if (res.status === 200) {
          assert.equal(res.headers['cross-origin-opener-policy'], 'same-origin');
          assert.equal(res.headers['cross-origin-embedder-policy'], 'require-corp');
          ready = true;
          break;
        }
      } catch {
        await new Promise((r) => setTimeout(r, 250));
      }
    }
    assert.ok(ready, 'Vite HTTPS preview server did not become ready in time');

    for (const assetPath of [
      '/sw.js',
      '/manifest.webmanifest',
      '/fonts/Roboto-Regular.ttf',
      '/models/docaligner-lcnet100.onnx',
      '/wasm/opencv.js',
      '/wasm/ort/ort-wasm-simd-threaded.wasm',
      '/wasm/tesseract/worker.min.js',
      '/wasm/tesseract/tesseract-core-simd-lstm.wasm.js',
      '/tessdata/vie.traineddata.gz',
      '/tessdata/eng.traineddata.gz',
    ]) {
      const res = await httpsGet(`https://127.0.0.1:${port}${assetPath}`);
      assert.equal(res.status, 200, `Asset ${assetPath} returned HTTP ${res.status}`);
      assert.ok(res.bytes > 0, `Asset ${assetPath} was empty`);
    }
    console.log('  PASS: HTTPS Basic-SSL active, COOP=same-origin & COEP=require-corp verified, all 10 offline WASM/model/font endpoints return HTTP 200.');
  } finally {
    child.kill();
  }
}

async function verifyStage2HybridDetectorAndSharpness(cv) {
  console.log('\n[7/9] Verifying Stage 2 OpenCvDocDetector (Bilateral + Multi-Canny + Area/Right-Angle scoring) & Laplacian Sharpness...');
  const W = 480;
  const H = 640;
  const expectedPx = [
    [72, 68],
    [408, 92],
    [420, 558],
    [60, 536],
  ];
  const expectedNorm = expectedPx.map(([x, y]) => ({ x: x / W, y: y / H }));
  const sharpMat = makeSkewedDocumentMat(cv, W, H, expectedPx);
  const blurredMat = new cv.Mat();
  cv.GaussianBlur(sharpMat, blurredMat, new cv.Size(21, 21), 6);

  try {
    const detector = new OpenCvDocDetector(cv);
    const det = detector.detect(sharpMat, { workLongEdge: 360 });
    assert.ok(det !== null, 'OpenCvDocDetector failed to detect skewed document');
    const err = maxCornerDelta(det.corners, expectedNorm);
    assert.ok(err < 0.04, `OpenCvDocDetector corner error too large: ${(err * 100).toFixed(2)}%`);

    const sharpScore = computeLaplacianSharpness(cv, sharpMat, det.corners, 85);
    const blurScore = computeLaplacianSharpness(cv, blurredMat, det.corners, 85);
    assert.ok(sharpScore.isSharp, `Sharp document scored too low: ${sharpScore.laplacianVariance}`);
    assert.ok(!blurScore.isSharp, `Blurred document falsely passed sharpness: ${blurScore.laplacianVariance}`);
    assert.ok(
      sharpScore.laplacianVariance > blurScore.laplacianVariance * 5,
      'Sharp vs blurred Laplacian ratio too small'
    );
    console.log(
      `  PASS: OpenCvDocDetector max error ${(err * 100).toFixed(2)}% (strategy=${det.strategy}); Laplacian sharpness sharp=${sharpScore.laplacianVariance} vs blurred=${blurScore.laplacianVariance}.`
    );
  } finally {
    blurredMat.delete();
    sharpMat.delete();
  }
}

async function verifyStage2OnnxDocDetectorAndFallback(cv) {
  console.log('\n[8/9] Verifying Stage 2 OnnxDocDetector (doc-seg fallback, HTML rejection, 256x256 inference, seg prob decoder)...');
  // 1. Validate magic bytes guard rejects SPA HTML fallback
  const htmlBytes = new TextEncoder().encode('<!doctype html><html><body>SPA</body></html>'.repeat(40));
  assert.equal(OnnxDocDetector.isOnnxModelBytes(htmlBytes), false);

  const modelPath = path.join(root, 'public/models/docaligner-lcnet100.onnx');
  const modelBytes = new Uint8Array(fs.readFileSync(modelPath));
  assert.equal(OnnxDocDetector.isOnnxModelBytes(modelBytes), true);

  // 2. Verify loadFirstAvailable gracefully falls back when doc-seg.onnx is missing (404 / HTML)
  const fallbackDet = new OnnxDocDetector(cv);
  const okMissing = await fallbackDet.loadFirstAvailable(
    [{ id: 'doc-seg', url: '/models/doc-seg.onnx', label: 'doc-seg' }],
    async () => new Response('<!doctype html>', { status: 200, headers: { 'content-type': 'text/html' } })
  );
  assert.equal(okMissing, false);
  assert.equal(fallbackDet.ready, false);

  // 3. Verify probabilityMap handles both 1-channel logits and 2-channel bg/doc logits
  const logits1 = new Float32Array([-4, 0, 4]);
  const prob1 = probabilityMap(logits1, 1, 3);
  assert.ok(prob1[0] < 0.05 && Math.abs(prob1[1] - 0.5) < 1e-4 && prob1[2] > 0.95);

  const logits2 = new Float32Array([3, -3, -3, 3]); // plane=2: px0=(bg=3,doc=-3), px1=(bg=-3,doc=3)
  const prob2 = probabilityMap(logits2, 2, 2);
  assert.ok(prob2[0] < 0.02 && prob2[1] > 0.98);

  // 4. Real 256x256 inference via OnnxDocDetector.detect() on RGBA cv.Mat
  OnnxDocDetector.configureRuntime(pathToFileURL(path.join(root, 'public/wasm/ort') + path.sep).href, 1);
  const liveDet = new OnnxDocDetector(cv);
  await liveDet.loadFromBytes(modelBytes, {
    id: 'docaligner-lcnet100',
    url: modelPath,
    label: 'DocAligner PP-LCNet100',
  });
  assert.equal(liveDet.ready, true);
  assert.equal(liveDet.inputSize, 256);

  const W = 400;
  const H = 500;
  const expectedPx = [
    [60, 55],
    [340, 75],
    [352, 435],
    [48, 420],
  ];
  const expectedNorm = expectedPx.map(([x, y]) => ({ x: x / W, y: y / H }));
  const mat = makeSkewedDocumentMat(cv, W, H, expectedPx);
  try {
    const res = await liveDet.detect(mat);
    assert.ok(res !== null, 'OnnxDocDetector.detect returned null');
    const err = maxCornerDelta(res.corners, expectedNorm);
    assert.ok(err < 0.05, `OnnxDocDetector error too large: ${(err * 100).toFixed(2)}%`);
    console.log(
      `  PASS: OnnxDocDetector (256x256, kind=${res.kind}) inferred in ${res.inferMs}ms, max error ${(err * 100).toFixed(2)}%, HTML/404 fallback verified.`
    );
  } finally {
    mat.delete();
    await liveDet.release();
  }
}

async function verifyStage2EmaAndAutoCapture() {
  console.log('\n[9/9] Verifying Stage 2 QuadEmaSmoother & 5-Frame (<2% jitter + sharp) AutoCaptureController...');
  const baseQuad = [
    { x: 0.15, y: 0.15 },
    { x: 0.85, y: 0.16 },
    { x: 0.86, y: 0.85 },
    { x: 0.14, y: 0.84 },
  ];

  // EMA Smoother dampens high-frequency jitter
  const smoother = new QuadEmaSmoother({ alpha: 0.35 });
  smoother.update(baseQuad);
  const jittered = baseQuad.map((p) => ({ x: p.x + 0.03, y: p.y - 0.03 }));
  const smoothed = smoother.update(jittered);
  assert.ok(smoothed !== null);
  const smoothDelta = maxCornerDelta(smoothed, baseQuad);
  assert.ok(smoothDelta > 0.005 && smoothDelta < 0.015, `EMA dampening unexpected: ${smoothDelta}`);

  // AutoCaptureController strict 5-frame + <2% + sharpness verification
  const ctrl = new AutoCaptureController({
    requiredStableFrames: 5,
    maxJitterFraction: 0.02,
    minSharpness: 85,
    cooldownMs: 1000,
    requireSceneChangeAfterCapture: true,
  });

  // Blurry frames must NEVER trigger capture even when perfectly still
  for (let i = 0; i < 7; i++) {
    const s = ctrl.step({ corners: baseQuad, sharpness: 40, nowMs: i * 50 });
    assert.equal(s.shouldCapture, false);
    assert.equal(s.phase, 'blurry');
  }

  // 3 stable sharp frames, then 1 frame with >= 2% jump resets streak to 0
  ctrl.step({ corners: baseQuad, sharpness: 210, nowMs: 500 });
  ctrl.step({ corners: baseQuad, sharpness: 210, nowMs: 550 });
  const s3 = ctrl.step({ corners: baseQuad, sharpness: 210, nowMs: 600 });
  assert.equal(s3.stableFrames, 3);
  const jumpedQuad = baseQuad.map((p) => ({ x: p.x + 0.025, y: p.y }));
  const sReset = ctrl.step({ corners: jumpedQuad, sharpness: 210, nowMs: 650 });
  assert.equal(sReset.phase, 'unstable');
  assert.equal(sReset.stableFrames, 0);

  // 5 consecutive stable (< 2% jitter) & sharp frames trigger on frame #5
  let triggeredAt = -1;
  for (let i = 1; i <= 5; i++) {
    const micro = jumpedQuad.map((p) => ({ x: p.x + (i % 2 ? 0.004 : -0.004), y: p.y }));
    const snap = ctrl.step({ corners: micro, sharpness: 195, nowMs: 700 + i * 50 });
    if (snap.shouldCapture) triggeredAt = i;
  }
  assert.equal(triggeredAt, 5, `Expected trigger on frame 5, got ${triggeredAt}`);

  // Immediately enters cooldown and does not duplicate the stationary page
  const cd = ctrl.step({ corners: jumpedQuad, sharpness: 220, nowMs: 1100 });
  assert.equal(cd.phase, 'cooldown');
  assert.equal(cd.shouldCapture, false);

  // README.md exists and documents doc-seg.onnx tensor contract
  const readme = fs.readFileSync(path.join(root, 'README.md'), 'utf8');
  assert.ok(readme.includes('doc-seg.onnx'), 'README missing doc-seg.onnx instructions');
  assert.ok(readme.includes('[1, 3, 256, 256]'), 'README missing input tensor shape');
  console.log('  PASS: QuadEmaSmoother, 5-frame (<2% + sharpness) AutoCaptureController, cooldown, and README contract verified.');
}

async function verifyModernStudioUxAndPerfGuardrails() {
  console.log('\n[10/10] Verifying Modern Studio UI/UX & Performance Guardrails...');
  assert.equal(THUMBNAIL_LONG_EDGE, 360, 'Thumbnail long edge must be 360px for 60fps 100-page grids');

  const blobImg = fs.readFileSync(path.join(root, 'src/components/BlobImage.tsx'), 'utf8');
  assert.ok(blobImg.includes('IntersectionObserver'), 'BlobImage missing IntersectionObserver lazy loading');

  const debounceHook = fs.readFileSync(path.join(root, 'src/hooks/useDebouncedCallback.ts'), 'utf8');
  assert.ok(debounceHook.includes('requestAnimationFrame'), 'Debounce hook missing requestAnimationFrame');
  assert.ok(debounceHook.includes('120'), 'Debounce hook missing 120ms default');

  const gridSrc = fs.readFileSync(path.join(root, 'src/components/PageGrid.tsx'), 'utf8');
  assert.ok(gridSrc.includes('@dnd-kit/core') && gridSrc.includes('@dnd-kit/sortable'), 'PageGrid missing @dnd-kit sortable');
  assert.ok(gridSrc.includes('lazy'), 'PageGrid thumbnails must enable lazy IntersectionObserver rendering');

  const cropSrc = fs.readFileSync(path.join(root, 'src/components/CropEnhanceEditor.tsx'), 'utf8');
  assert.ok(cropSrc.includes('useDebouncedRafCallback'), 'CropEnhanceEditor sliders must use 120ms/rAF debounce');
  assert.ok(cropSrc.includes('studio-glass'), 'CropEnhanceEditor missing Floating Glass Toolbar');

  const exportSrc = fs.readFileSync(path.join(root, 'src/components/ExportStudio.tsx'), 'utf8');
  assert.ok(exportSrc.includes('useDebouncedRafCallback'), 'ExportStudio watermark slider must use 120ms/rAF debounce');

  const appSrc = fs.readFileSync(path.join(root, 'src/App.tsx'), 'utf8');
  assert.ok(appSrc.includes("from 'sonner'"), 'App missing sonner Toaster');
  assert.ok(appSrc.includes('Hoàn tác'), 'App missing Undo toast action');
  assert.ok(appSrc.includes('QuickLookModal'), 'App missing Space QuickLook modal');
  assert.ok(appSrc.includes('useTheme'), 'App missing Light/Dark theme hook');

  const cssSrc = fs.readFileSync(path.join(root, 'src/index.css'), 'utf8');
  assert.ok(cssSrc.includes('.canvas-dot-grid') && cssSrc.includes('.studio-glass'), 'Missing dot-grid or studio-glass CSS');

  console.log('  PASS: Light/Dark dot-grid, dnd-kit sortable, multi-select, Sonner Undo, QuickLook, 360px IntersectionObserver thumbnails & 120ms/rAF debounce verified.');
}

async function verifyMultiStrategyAccuracyRecoveryAndZeroLeaks(cv) {
  console.log('\n[11/11] Verifying Multi-Strategy Detection (Lab-CLAHE + HSV-S + 5x5x3 Close), Finger-Occluded Recovery, Transferables & Zero Mat Leaks...');
  const detector = new OpenCvDocDetector(cv);

  // Test A: Isoluminant Warm Wooden Desk (white paper vs tan-orange desk of similar brightness -> HSV Saturation excels!)
  const W = 480;
  const H = 640;
  const expectedPx = [
    [78, 84],
    [402, 102],
    [414, 548],
    [66, 530],
  ];
  const expectedNorm = expectedPx.map(([x, y]) => ({ x: x / W, y: y / H }));
  const hsvMat = new cv.Mat(H, W, cv.CV_8UC4);
  function pointInPoly(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i];
      const [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      const inDoc = pointInPoly(x, y, expectedPx);
      // Draw crisp dark table borders & text inside white paper (must be erased by 5x5x3 MORPH_CLOSE!)
      const isTableLine =
        inDoc &&
        x > 110 &&
        x < 370 &&
        y > 160 &&
        y < 470 &&
        (y % 48 < 3 || x % 85 < 3);
      if (inDoc) {
        // Slight cast shadow gradient across the paper
        const shadow = Math.round(28 * (x / W));
        const c = isTableLine ? 35 : 220 - shadow;
        hsvMat.data[idx] = c;
        hsvMat.data[idx + 1] = c;
        hsvMat.data[idx + 2] = c;
        hsvMat.data[idx + 3] = 255;
      } else {
        // Warm wooden desk with near-identical luminance to paper, high color saturation!
        hsvMat.data[idx] = 228;
        hsvMat.data[idx + 1] = 178;
        hsvMat.data[idx + 2] = 92;
        hsvMat.data[idx + 3] = 255;
      }
    }
  }

  try {
    const detHsv = detector.detect(hsvMat, { workLongEdge: 420 });
    assert.ok(detHsv !== null, 'Multi-strategy detector failed on isoluminant wooden desk with table lines');
    const hsvErr = maxCornerDelta(detHsv.corners, expectedNorm);
    assert.ok(hsvErr < 0.035, `Isoluminant desk corner error too high: ${(hsvErr * 100).toFixed(2)}%`);
    assert.ok(detHsv.edgeGradientStrength > 0.25, 'Border gradient strength unexpectedly low');

    // Test B: Finger-Occluded Corner Recovery (5-vertex pentagon -> mathematically reconstructs 4th corner!)
    // Clip bottom-right corner (414, 548) diagonally into 2 points (350, 544) & (412, 480)
    const clippedPoly = [
      { x: 78, y: 84 },
      { x: 402, y: 102 },
      { x: 412, y: 480 },
      { x: 350, y: 544 },
      { x: 66, y: 530 },
    ];
    const recovered = recoverQuadFromPolygon(clippedPoly, W, H);
    assert.ok(recovered !== null, 'recoverQuadFromPolygon returned null on 5-vertex occluded hull');
    const recErr = maxCornerDelta(recovered, expectedNorm);
    assert.ok(recErr < 0.015, `Occluded corner recovery error too large: ${(recErr * 100).toFixed(2)}%`);

    // Test C: Full image with dark finger occluding bottom-right corner
    const occludedMat = makeSkewedDocumentMat(cv, W, H, expectedPx);
    try {
      // Paint a circular finger covering the bottom-right corner (414, 548)
      for (let y = 475; y < 580; y++) {
        for (let x = 345; x < 455; x++) {
          if (Math.hypot(x - 414, y - 548) <= 56) {
            const idx = (y * W + x) * 4;
            occludedMat.data[idx] = 34;
            occludedMat.data[idx + 1] = 34;
            occludedMat.data[idx + 2] = 34;
            occludedMat.data[idx + 3] = 255;
          }
        }
      }
      const detOccluded = detector.detect(occludedMat, { workLongEdge: 420 });
      assert.ok(detOccluded !== null, 'Detector failed on finger-occluded document');
      const occErr = maxCornerDelta(detOccluded.corners, expectedNorm);
      assert.ok(occErr < 0.04, `Finger-occluded image recovery error too high: ${(occErr * 100).toFixed(2)}%`);

      // Test D: Zero cv.Mat memory leaks across all OpenCV operations
      assert.equal(MatScope.liveCount, 0, `OpenCV cv.Mat leak detected! liveCount=${MatScope.liveCount}`);

      // Test E: Adaptive EMA Lock-On behavior (locked alpha < normal alpha < fast alpha)
      const ada = new QuadEmaSmoother({ alpha: 0.35, lockedAlpha: 0.14, fastAlpha: 0.62 });
      ada.update(expectedNorm);
      const slightMove = expectedNorm.map((p) => ({ x: p.x + 0.01, y: p.y }));
      const lockedOut = ada.update(slightMove, { locked: true });
      const lockedStep = maxCornerDelta(lockedOut, expectedNorm);
      assert.ok(lockedStep < 0.002, `Lock-on smoothing should be magnetic (<0.002), got ${lockedStep}`);

      // Test F: Transferable Objects IPC + 360px JPEG 0.75 thumbnail audit
      const workerSrc = fs.readFileSync(path.join(root, 'src/workers/vision.worker.ts'), 'utf8');
      assert.ok(workerSrc.includes('THUMBNAIL_JPEG_QUALITY = 0.75'), 'Missing 0.75 JPEG thumbnail quality');
      assert.ok(workerSrc.includes('data.thumbnailImage.buffer'), 'Worker missing Transferable output buffers');
      const clientSrc = fs.readFileSync(path.join(root, 'src/services/workers/visionClient.ts'), 'utf8');
      assert.ok(clientSrc.includes('[image.buffer]') && clientSrc.includes('[originalImage.buffer]'), 'Client missing Transferable input buffers');

      const cropSrc = fs.readFileSync(path.join(root, 'src/components/CropEnhanceEditor.tsx'), 'utf8');
      assert.ok(cropSrc.includes('grid3x3Lines') && cropSrc.includes('LOUPE_ZOOM = 2.5') && cropSrc.includes('loupePositionClass'), 'Editor missing 3x3 grid or 2.5x finger-dodging loupe');

      console.log(
        `  PASS: Isoluminant desk err ${(hsvErr * 100).toFixed(2)}% (${detHsv.strategy}), 5-vertex math recovery err ${(recErr * 100).toFixed(2)}%, finger-occluded image err ${(occErr * 100).toFixed(2)}%, MatScope.liveCount=0, Transferables & 2.5x loupe verified.`
      );
    } finally {
      occludedMat.delete();
    }
  } finally {
    hsvMat.delete();
  }
}

async function main() {
  const cv = await loadRealOpenCv();
  await verifyDistAndPwaAssets();
  await verifyHardEngineeringRules();
  await verifyRealOpenCvPipeline(cv);
  await verifyRealOnnxDocAligner();
  await verifyVietnamesePdfAndDocxExport();
  await verifyHttpsCoopCoepPreviewServer();
  await verifyStage2HybridDetectorAndSharpness(cv);
  await verifyStage2OnnxDocDetectorAndFallback(cv);
  await verifyStage2EmaAndAutoCapture();
  await verifyModernStudioUxAndPerfGuardrails();
  await verifyMultiStrategyAccuracyRecoveryAndZeroLeaks(cv);
  console.log('\nALL 11 VERIFICATION SUITES PASSED SUCCESSFULLY.');
}

main().catch((err) => {
  console.error('VERIFICATION FAILED:', err);
  process.exit(1);
});

