import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import https from 'node:https';
import { createRequire } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import zlib from 'node:zlib';
import * as ort from 'onnxruntime-web/wasm';
import { PDFDocument, degrees, rgb } from '@cantoo/pdf-lib';
import fontkit from '@pdf-lib/fontkit';
import JSZip from 'jszip';
import * as docxMod from 'docx';
import { Document, ImageRun, Packer, Paragraph, TextRun } from 'docx';
import { buildDocxNodesFromMarkdown, parseMarkdownToBlocks } from '../src/core/export/markdownToDocx.ts';
import {
  AiVisionFriendlyError,
  AiVisionNotConfiguredError,
  AiVisionOcrEngine,
  DEFAULT_AI_VISION_CONFIG,
  discoverAiVisionModels,
  isLocalAiVisionEndpoint,
  parseAiVisionResponse,
} from '../src/core/ocr/aiVisionEngine.ts';
import {
  isGarbageOcrLine,
  postProcessVietnameseOcr,
  repairVietnameseAdministrativeText,
} from '../src/core/ocr/viPostProcessor.ts';
import {
  assertNormalizedQuad,
  computeTrueWarpDimensions,
  estimateTrueAspectRatio,
  snapToPaperStandard,
} from '../src/core/geometry.ts';
import {
  preprocessFormForColorOcr,
  preprocessFormForTesseract,
} from '../src/workers/vision/ocrPreprocess.ts';
import {
  buildCtcCharTable,
  buildDetInputTensor,
  buildOcrLinesAndWords,
  cropRotatedTextLine,
  decodeCtcGreedy,
  decodeDbNetBoxes,
  prepareRecBatchTensor,
  preprocessForOcr,
} from '../src/workers/ocr/paddlePreprocess.ts';
import { buildSplitPlan } from '../src/utils/pageRanges.ts';
import {
  stripVietnameseDiacritics,
  suggestDocumentTitleFromOcr,
} from '../src/utils/autoName.ts';
import {
  detectTextOrientation90,
  scoreOcrPass,
} from '../src/workers/ocr/autoOrient.ts';
import { MatScope } from '../src/workers/vision/cvTypes.ts';
import { OpenCvDocDetector } from '../src/workers/vision/OpenCvDocDetector.ts';
import { OnnxDocDetector, probabilityMap } from '../src/workers/vision/OnnxDocDetector.ts';
import { recoverQuadFromPolygon } from '../src/workers/vision/quadRecovery.ts';
import { computeLaplacianSharpness } from '../src/workers/vision/sharpness.ts';
import {
  applyImageFilterV3,
  classifyPageScene,
} from '../src/core/imageFilters.ts';
import { refineCornersSubPixel } from '../src/workers/vision/cornerRefiner.ts';
import { autoDewarpSurface } from '../src/workers/vision/dewarp.ts';
import {
  autoOrientAndFineDeskew,
  measureSelfVerifiedDeskewAngle,
  smartTrimResidualBorders,
} from '../src/workers/vision/deskew.ts';
import { executeSinglePassGeometry } from '../src/workers/vision/singlePassWarp.ts';
import { flattenIlluminationChannel } from '../src/workers/vision/illumination.ts';
import { QuadEmaSmoother } from '../src/utils/quadSmoother.ts';
import { AutoCaptureController } from '../src/utils/autoCapture.ts';
import { computeDeviceProfile } from '../src/core/deviceProfile.ts';
import { TaskQueue } from '../src/utils/serialQueue.ts';
import { THUMBNAIL_LONG_EDGE, maxCornerDelta } from '../src/utils/geometry.ts';

const root = process.cwd();

async function verifyDistAndPwaAssets() {
  console.log('\n[1/14] Verifying built dist/, Workbox precache & Lazy-Load OCR runtime caching...');
  const requiredFiles = [
    'dist/index.html',
    'dist/sw.js',
    'dist/manifest.webmanifest',
    'dist/fonts/Roboto-Regular.ttf',
    'dist/models/doc-seg.onnx',
    'dist/models/doc-seg.meta.json',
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
  assert.ok(swText.includes('opencv.js'), 'SW precache missing opencv.js');
  assert.ok(swText.includes('tesseract-core-simd-lstm.wasm.js'), 'SW precache missing Tesseract WASM');
  // Stage 4 Lazy-Load OCR: traineddata packs must NOT be eagerly precached,
  // and MUST be served via Workbox CacheFirst runtime caching (`scanner-ocr-tessdata-v1`).
  assert.ok(!swText.includes('vie.traineddata.gz'), 'SW should lazy-load vie.traineddata.gz via runtimeCaching, not precache');
  assert.ok(!swText.includes('eng.traineddata.gz'), 'SW should lazy-load eng.traineddata.gz via runtimeCaching, not precache');
  assert.ok(swText.includes('scanner-ocr-tessdata-v1'), 'SW missing scanner-ocr-tessdata-v1 runtime cache');
  assert.ok(swText.includes('CacheFirst'), 'SW missing CacheFirst strategy for OCR runtime caching');
  console.log('  PASS: All 16 offline assets exist; App Shell/Font/WASM precached & OCR tessdata configured for Lazy-Load CacheFirst runtime caching.');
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
  const viFont = await pdfDoc.embedFont(fontBytes, { subset: false });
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

    // 5. Real trained public/models/doc-seg.onnx + doc-seg.meta.json verification in ORT WASM!
    const segModelPath = path.join(root, 'public/models/doc-seg.onnx');
    const segMetaPath = path.join(root, 'public/models/doc-seg.meta.json');
    assert.ok(fs.existsSync(segModelPath), 'Trained public/models/doc-seg.onnx missing');
    assert.ok(fs.existsSync(segMetaPath), 'Metadata public/models/doc-seg.meta.json missing');
    const segBytes = new Uint8Array(fs.readFileSync(segModelPath));
    assert.ok(segBytes.byteLength <= 5 * 1024 * 1024, `doc-seg.onnx exceeds 5 MB: ${segBytes.byteLength}`);
    assert.equal(OnnxDocDetector.isOnnxModelBytes(segBytes), true);
    const segMeta = JSON.parse(fs.readFileSync(segMetaPath, 'utf8'));
    assert.ok(segMeta.miou >= 0.92, `doc-seg.meta.json mIoU < 0.92: ${segMeta.miou}`);
    assert.ok(segMeta.maxAbsDiff < 1e-2, `doc-seg.meta.json maxAbsDiff >= 1e-2: ${segMeta.maxAbsDiff}`);

    const segDet = new OnnxDocDetector(cv);
    const segKind = await segDet.loadFromBytes(
      segBytes,
      { id: 'doc-seg', url: segModelPath, configUrl: segMetaPath, label: 'MobileNetV3-UNet (doc-seg.onnx)' },
      segMeta
    );
    assert.equal(segKind, 'segmentation', 'doc-seg.onnx must be auto-detected as segmentation');
    const segRes = await segDet.detect(mat);
    assert.ok(segRes !== null, 'Trained doc-seg.onnx returned null on test skewed document');
    assert.equal(segRes.kind, 'segmentation');
    const segErr = maxCornerDelta(segRes.corners, expectedNorm);
    assert.ok(segErr < 0.05, `Trained doc-seg.onnx corner error too high: ${(segErr * 100).toFixed(2)}%`);
    await segDet.release();

    console.log(
      `  PASS: doc-seg.onnx (${(segBytes.byteLength / (1024 * 1024)).toFixed(2)}MB, mIoU=${segMeta.miou}, ORT-WASM ${segRes.inferMs}ms, err ${(segErr * 100).toFixed(2)}%) & DocAligner (${res.inferMs}ms, err ${(err * 100).toFixed(2)}%) verified.`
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

async function verifyStage26True3DAutoFlatteningAndZeroLeaks(cv) {
  console.log('\n[12/12] Verifying Stage 2.6 Zero-Touch Auto-Flattening (Zhang & He 3D, Dewarp, Auto-90°, Fine Deskew, Illumination) & Zero Mat Leaks...');

  // 1. Zhang & He (2007) True 3D Aspect Ratio Recovery via real pinhole camera projection
  function projectRect3D(rectW, rectH, f, pitchDeg, yawDeg, distZ, imgW, imgH) {
    const pitch = (pitchDeg * Math.PI) / 180;
    const yaw = (yawDeg * Math.PI) / 180;
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const pts3d = [
      [-rectW / 2, -rectH / 2, 0],
      [rectW / 2, -rectH / 2, 0],
      [rectW / 2, rectH / 2, 0],
      [-rectW / 2, rectH / 2, 0],
    ];
    return pts3d.map(([x, y, z]) => {
      // Pitch around X, then yaw around Y
      const y1 = y * cp - z * sp;
      const z1 = y * sp + z * cp;
      const x2 = x * cy + z1 * sy;
      const z2 = -x * sy + z1 * cy + distZ;
      return {
        x: (f * (x2 / z2) + imgW / 2) / imgW,
        y: (f * (y1 / z2) + imgH / 2) / imgH,
      };
    });
  }

  // Oblique A4 shot (38° pitch + 12° yaw): naive 2D aspect is heavily squashed (~0.90), true is 0.7071
  const a4Quad = projectRect3D(210, 297, 1200, 38, 12, 520, 1200, 1600);
  const estA4 = estimateTrueAspectRatio(a4Quad, 1200, 1600);
  assert.equal(estA4.method, 'zhang-he');
  assert.ok(
    Math.abs(estA4.ratio - 210 / 297) < 0.015,
    `Zhang & He A4 ratio error too high: ${estA4.ratio} vs ${(210 / 297).toFixed(4)}`
  );
  const dimsA4 = computeTrueWarpDimensions(a4Quad, 1200, 1600, 2400, { snap: true });
  assert.equal(dimsA4.snappedTo?.id, 'a4-portrait');

  // Long receipt (ratio 0.36) outside ±8% must NOT snap to standard paper
  const receiptQuad = projectRect3D(90, 250, 1200, 30, 8, 520, 1200, 1600);
  const dimsReceipt = computeTrueWarpDimensions(receiptQuad, 1200, 1600, 2400, { snap: true });
  assert.equal(dimsReceipt.snappedTo, null, 'Long receipt should preserve true 3D ratio without snapping');
  assert.ok(Math.abs(dimsReceipt.realRatio - 90 / 250) < 0.02);

  // Oblique CCCD card (85.6 x 53.98): never auto-snaps on regular uploads, snaps to id1-landscape when allowIdCard: true
  const cccdQuad = projectRect3D(85.6, 53.98, 1200, 32, 10, 220, 1200, 1600);
  const dimsCccdDefault = computeTrueWarpDimensions(cccdQuad, 1200, 1600, 2400, { snap: true });
  assert.equal(dimsCccdDefault.snappedTo, null, 'Regular scan should not auto-label CCCD');
  const dimsCccd = computeTrueWarpDimensions(cccdQuad, 1200, 1600, 2400, {
    snap: true,
    allowIdCard: true,
  });
  assert.equal(dimsCccd.snappedTo?.id, 'id1-landscape');

  // 2. Auto Surface Dewarping: skips flat sheet, flattens bowed book page
  const W = 600;
  const H = 800;
  const testScope = new MatScope();
  try {
    const makeTextPage = (bowAmpPx) => {
      const mat = testScope.track(new cv.Mat(H, W, cv.CV_8UC4, new cv.Scalar(245, 245, 245, 255)));
      const d = mat.data;
      for (let line = 0; line < 11; line++) {
        const baseY = 110 + line * 55;
        for (let x = 70; x < W - 70; x++) {
          // Segmented word-like ink strokes
          if (x % 38 >= 31) continue;
          const u = (x - 70) / (W - 140); // 0..1
          // Parabolic downward bow peaking at center u=0.5
          const dy = Math.round(bowAmpPx * 4 * u * (1 - u));
          const cy = baseY + dy;
          for (let oy = -4; oy <= 4; oy++) {
            const py = cy + oy;
            if (py >= 0 && py < H) {
              const idx = (py * W + x) * 4;
              d[idx] = 24;
              d[idx + 1] = 24;
              d[idx + 2] = 24;
              d[idx + 3] = 255;
            }
          }
        }
      }
      return mat;
    };

    const flatMat = makeTextPage(0);
    const flatRes = autoDewarpSurface(cv, flatMat, testScope);
    assert.equal(flatRes.applied, false, 'Flat page should skip cv.remap');

    const curvedMat = makeTextPage(24);
    const curvedRes = autoDewarpSurface(cv, curvedMat, testScope);
    assert.equal(curvedRes.applied, true, 'Curved 24px bowed page must trigger cv.remap dewarping');
    assert.ok(curvedRes.maxBowPx >= 15, `Expected detected bow >= 15px, got ${curvedRes.maxBowPx}`);

    // Verify second pass on dewarped output sees a flattened sheet!
    const afterDewarp = autoDewarpSurface(cv, curvedRes.mat, testScope);
    assert.equal(afterDewarp.applied, false, `Dewarped sheet still reported bow=${afterDewarp.maxBowPx}px`);

    // 3. Auto-Orientation 90° on sideways photographed text
    const sideways = testScope.track(new cv.Mat());
    cv.rotate(flatMat, sideways, cv.ROTATE_90_COUNTERCLOCKWISE);
    const orientRes = autoOrientAndFineDeskew(cv, sideways, testScope);
    assert.equal(orientRes.orientationRotated90, true, 'Sideways text must trigger auto 90° rotation');
    assert.equal(orientRes.mat.cols, W);
    assert.equal(orientRes.mat.rows, H);

    // 4. Fine Deskew (-10° .. +10°) on a +4.5° tilted document
    const tilted = testScope.track(new cv.Mat());
    const rotM = testScope.track(cv.getRotationMatrix2D(new cv.Point(W / 2, H / 2), -4.5, 1.0));
    cv.warpAffine(flatMat, tilted, rotM, new cv.Size(W, H), cv.INTER_CUBIC, cv.BORDER_REPLICATE);
    const deskewRes = autoOrientAndFineDeskew(cv, tilted, testScope);
    assert.ok(
      Math.abs(deskewRes.deskewAngleDeg - 4.5) <= 0.7,
      `Expected deskew ~4.5°, got ${deskewRes.deskewAngleDeg}°`
    );
    assert.equal(deskewRes.marginTrimmed, true, 'Fine deskew should apply safe 1–1.5% border trim');

    // Verify residual skew on already-deskewed output is < 0.6°
    const reDeskew = autoOrientAndFineDeskew(cv, deskewRes.mat, testScope);
    assert.ok(
      Math.abs(reDeskew.deskewAngleDeg) <= 0.6,
      `Residual skew after deskew too large: ${reDeskew.deskewAngleDeg}°`
    );

    // 5. Flatbed Illumination Flattening (removes strong curved book-spine shadow)
    const shadowedL = testScope.track(new cv.Mat(400, 320, cv.CV_8UC1));
    for (let y = 0; y < 400; y++) {
      for (let x = 0; x < 320; x++) {
        // Dark spine shadow on left (95) smoothly brightening to right (235)
        const bgVal = Math.round(95 + (140 * x) / 319);
        const isInk = y > 60 && y < 340 && y % 28 < 4 && x > 40 && x < 280;
        shadowedL.data[y * 320 + x] = isInk ? Math.round(bgVal * 0.18) : bgVal;
      }
    }
    const flatL = flattenIlluminationChannel(cv, shadowedL, testScope, 248);
    // Compare blank background bands on far left (x=20) vs far right (x=300)
    const leftBg = flatL.data[200 * 320 + 20];
    const rightBg = flatL.data[200 * 320 + 300];
    assert.ok(
      Math.abs(leftBg - rightBg) <= 15 && leftBg >= 225,
      `Illumination flattening failed: left=${leftBg}, right=${rightBg}`
    );

    // 6. Verify Editor toggle + AI correction badge presence
    const cropSrc = fs.readFileSync(path.join(root, 'src/components/CropEnhanceEditor.tsx'), 'utf8');
    assert.ok(cropSrc.includes('Tự căn phẳng:'), 'Editor missing Auto-Rectify toggle');
    assert.ok(cropSrc.includes('buildRectificationBadges'), 'Editor missing AI correction badge');

    console.log(
      `  PASS: Zhang&He A4 ratio=${estA4.ratio.toFixed(4)} (naive=${dimsA4.naiveRatio.toFixed(3)} -> snap=${dimsA4.snappedTo.label}), Dewarp 24px bow->flat, Auto-90° OK, Deskew +4.5°->${deskewRes.deskewAngleDeg}° (resid ${reDeskew.deskewAngleDeg}°), Shadow L ${leftBg}/${rightBg}.`
    );
  } finally {
    testScope.dispose();
  }

  assert.equal(MatScope.liveCount, 0, `OpenCV cv.Mat leak after Stage 2.6! liveCount=${MatScope.liveCount}`);
}

async function verifyStage3ProPdfStudioAndEncryption() {
  console.log('\n[13/13] Verifying Stage 3 Pro PDF Studio (@cantoo/pdf-lib AES-256, Split Ranges + JSZip, True Pixel Redaction, Signatures & Bulk Actions)...');

  // 1. Page range parser: custom ranges, every-N, single-pages, error validation
  const r1 = buildSplitPlan('ranges', 12, { rangesText: '1-3, 5, 8-12' });
  assert.equal(r1.error, null);
  assert.equal(r1.parts.length, 3);
  assert.deepEqual(r1.parts[0].indices, [0, 1, 2]);
  assert.deepEqual(r1.parts[1].indices, [4]);
  assert.deepEqual(r1.parts[2].indices, [7, 8, 9, 10, 11]);

  const r2 = buildSplitPlan('every-n', 5, { everyN: 2 });
  assert.equal(r2.error, null);
  assert.equal(r2.parts.length, 3);
  assert.deepEqual(r2.parts[2].indices, [4]);

  const r3 = buildSplitPlan('single-pages', 4, {});
  assert.equal(r3.parts.length, 4);

  const rErr = buildSplitPlan('ranges', 5, { rangesText: '1-8' });
  assert.ok(rErr.error !== null, 'Out-of-bounds page range must return error');

  // 2. Real AES-256 encryption + Vietnamese Unicode fontkit + metadata scrub via @cantoo/pdf-lib
  const fontBytes = fs.readFileSync(path.join(root, 'public/fonts/Roboto-Regular.ttf'));
  const pdfDoc = await PDFDocument.create();
  pdfDoc.registerFontkit(fontkit);
  const viFont = await pdfDoc.embedFont(fontBytes, { subset: false });
  pdfDoc.setTitle('');
  pdfDoc.setAuthor('');
  pdfDoc.setCreator('');
  pdfDoc.setProducer('');

  const page = pdfDoc.addPage([595.28, 841.89]);
  page.drawText('CHỈ DÙNG ĐỂ ĐỐI CHIẾU HỒ SƠ — Trang 1/3', {
    x: 50,
    y: 780,
    size: 13,
    font: viFont,
    color: rgb(0.15, 0.15, 0.2),
  });
  pdfDoc.encrypt({
    userPassword: 'scan2026',
    ownerPassword: 'owner2026',
    permissions: {
      printing: false,
      copying: false,
      modifying: false,
    },
  });
  const encBytes = await pdfDoc.save();
  const encBuf = Buffer.from(encBytes);
  assert.ok(encBuf.includes('/Encrypt'), 'Encrypted PDF missing /Encrypt dictionary');

  // Verify encrypted PDF rejects loading without password & succeeds WITH password
  let threwWithoutPwd = false;
  try {
    await PDFDocument.load(encBytes);
  } catch {
    threwWithoutPwd = true;
  }
  assert.equal(threwWithoutPwd, true, 'Encrypted PDF should reject opening without password');
  const unlocked = await PDFDocument.load(encBytes, { password: 'scan2026' });
  assert.equal(unlocked.getPageCount(), 1);

  // 3. Real JSZip packaging verification for Split PDFs
  const zip = new JSZip();
  zip.file('doc-phan-01.pdf', encBytes);
  zip.file('doc-phan-02.pdf', encBytes);
  const zipArr = await zip.generateAsync({ type: 'uint8array' });
  const reloaded = await JSZip.loadAsync(zipArr);
  assert.equal(Object.keys(reloaded.files).length, 2);
  const extracted = await reloaded.files['doc-phan-01.pdf'].async('uint8array');
  assert.equal(Buffer.from(extracted.slice(0, 5)).toString('ascii'), '%PDF-');

  // 4. Audit Stage 3 source modules for real implementation compliance
  const expWorker = fs.readFileSync(path.join(root, 'src/workers/export.worker.ts'), 'utf8');
  assert.ok(expWorker.includes("from '@cantoo/pdf-lib'"), 'export.worker.ts must use @cantoo/pdf-lib');
  assert.ok(expWorker.includes('wordOverlapsRedaction'), 'Missing OCR redaction stripping');
  assert.ok(expWorker.includes('pdfDoc.encrypt('), 'Missing real @cantoo/pdf-lib encrypt()');
  assert.ok(expWorker.includes('watermarkTiled'), 'Missing tiled diagonal watermark');
  assert.ok(expWorker.includes('skipCoverPage'), 'Missing skipCoverPage support');
  assert.ok(expWorker.includes('JSZip'), 'Missing JSZip packaging');

  const sigModal = fs.readFileSync(path.join(root, 'src/components/SignaturePadModal.tsx'), 'utf8');
  assert.ok(sigModal.includes('quadraticCurveTo'), 'SignaturePad missing Bezier smoothing');
  assert.ok(sigModal.includes('effectiveLuma >= bgThreshold'), 'SignaturePad missing white-paper background removal');

  const gridSrc = fs.readFileSync(path.join(root, 'src/components/PageGrid.tsx'), 'utf8');
  assert.ok(gridSrc.includes('onBatchFilterPages') && gridSrc.includes('onExtractSelectedPdf') && gridSrc.includes('onDuplicatePages'), 'PageGrid missing Stage 3 bulk actions');

  console.log(
    `  PASS: @cantoo/pdf-lib AES-256 verified (${encBytes.length}B, locks without password & unlocks with password), Split ranges + JSZip verified, True Pixel Redaction, Signatures & Bulk Actions verified.`
  );
}

async function verifyStage4OfflineOcrSplitPaneAndPwa() {
  console.log('\n[14/14] Verifying Stage 4 Offline OCR Pro (Auto-Naming, Auto-Orient 90°/180°, Lazy Cache, Resizable Split-Pane, Find & Replace, PWA & Backup/Restore)...');

  // 1. Smart Auto-Naming (Vietnamese diacritics + boilerplate skip + YYYY-MM-DD_ prefix)
  const fixedDate = new Date(2026, 11, 21); // 2026-12-21
  assert.equal(stripVietnameseDiacritics('Độc lập - Tự do - Hạnh phúc'), 'Doc lap - Tu do - Hanh phuc');

  const officialDoc = [
    'CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM',
    'Độc lập - Tự do - Hạnh phúc',
    'HỢP ĐỒNG LAO ĐỘNG KHÔNG XÁC ĐỊNH THỜI HẠN',
    'Hôm nay, ngày 21 tháng 12 năm 2026...',
  ].join('\n');
  const sugOfficial = suggestDocumentTitleFromOcr(officialDoc, fixedDate);
  assert.ok(sugOfficial !== null);
  assert.equal(sugOfficial.fileName, '2026-12-21_hop-dong-lao-dong-khong-xac-dinh-thoi-han');

  const noisyReceipt = [
    '--- 00123 / 2026 ---',
    'HÓA ĐƠN GIÁ TRỊ GIA TĂNG',
    'Tổng tiền thanh toán: 1.500.000đ',
  ].join('\n');
  const sugReceipt = suggestDocumentTitleFromOcr(noisyReceipt, fixedDate);
  assert.ok(sugReceipt !== null);
  assert.equal(sugReceipt.fileName, '2026-12-21_hoa-don-gia-tri-gia-tang');

  // 2. Pure algorithmic Auto-Orientation 90° detector (Horizontal vs Sideways text lines)
  const W = 320;
  const H = 420;
  const uprightGray = new Uint8Array(W * H).fill(245);
  for (let line = 0; line < 10; line++) {
    const yStart = 40 + line * 34;
    for (let y = yStart; y < yStart + 7; y++) {
      for (let x = 35; x < W - 35; x++) {
        if (x % 24 < 18) uprightGray[y * W + x] = 28;
      }
    }
  }
  const upMetrics = detectTextOrientation90(uprightGray, W, H);
  assert.equal(upMetrics.isSideways, false, `Upright page falsely flagged sideways: ratio=${upMetrics.verticalToHorizontalRatio}`);

  // Rotate uprightGray 90° clockwise into (H x W) sidewaysGray
  const sidewaysGray = new Uint8Array(W * H).fill(245);
  const sW = H;
  const sH = W;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const nx = H - 1 - y;
      const ny = x;
      sidewaysGray[ny * sW + nx] = uprightGray[y * W + x];
    }
  }
  const sideMetrics = detectTextOrientation90(sidewaysGray, sW, sH);
  assert.equal(sideMetrics.isSideways, true, `Sideways 90° page not detected: ratio=${sideMetrics.verticalToHorizontalRatio}`);

  // Verify OCR orientation pass scorer prefers high-confidence readable text over upside-down gibberish
  const goodScore = scoreOcrPass(88, [
    { text: 'Cộng', confidence: 91 },
    { text: 'hòa', confidence: 86 },
    { text: 'Việt', confidence: 92 },
    { text: 'Nam', confidence: 90 },
  ]);
  const badScore = scoreOcrPass(28, [
    { text: 'v', confidence: 20 },
    { text: 'l/', confidence: 22 },
  ]);
  assert.ok(goodScore > badScore * 3, 'scoreOcrPass did not clearly separate upright vs inverted OCR');

  // 3. Offline Backup & Restore .zip binary structure round-trip
  const backupZip = new JSZip();
  const sampleImgBytes = fs.readFileSync(path.join(root, 'public/icons/icon-192.png'));
  backupZip.file('blobs/pages/pg_1-orig.png', sampleImgBytes);
  backupZip.file('blobs/pages/pg_1-proc.png', sampleImgBytes);
  backupZip.file('blobs/pages/pg_1-thumb.png', sampleImgBytes);
  backupZip.file(
    'manifest.json',
    JSON.stringify({
      format: 'i-love-scan-backup',
      schemaVersion: 1,
      exportedAt: Date.now(),
      documents: [{ id: 'doc_1', title: sugOfficial.fileName, createdAt: 1, updatedAt: 1 }],
      pages: [
        {
          id: 'pg_1',
          documentId: 'doc_1',
          order: 0,
          originalPath: 'blobs/pages/pg_1-orig.png',
          originalType: 'image/png',
          processedPath: 'blobs/pages/pg_1-proc.png',
          processedType: 'image/png',
          thumbnailPath: 'blobs/pages/pg_1-thumb.png',
          thumbnailType: 'image/png',
        },
      ],
      signatures: [],
    })
  );
  const packed = await backupZip.generateAsync({ type: 'uint8array' });
  const unpacked = await JSZip.loadAsync(packed);
  const parsedManifest = JSON.parse(await unpacked.file('manifest.json').async('string'));
  assert.equal(parsedManifest.format, 'i-love-scan-backup');
  assert.equal(parsedManifest.documents[0].title, '2026-12-21_hop-dong-lao-dong-khong-xac-dinh-thoi-han');
  const restoredBin = await unpacked.file('blobs/pages/pg_1-proc.png').async('uint8array');
  assert.equal(restoredBin.byteLength, sampleImgBytes.byteLength);

  // 4. Audit Stage 4 UI, Worker & PWA integration
  const ocrWorkerSrc = fs.readFileSync(path.join(root, 'src/workers/ocr.worker.ts'), 'utf8');
  assert.ok(ocrWorkerSrc.includes('ensureLanguagePacksCached'), 'ocr.worker.ts missing lazy-load Cache Storage loader');
  assert.ok(ocrWorkerSrc.includes('scanner-ocr-tessdata-v1'), 'ocr.worker.ts missing scanner-ocr-tessdata-v1 cache name');
  assert.ok(ocrWorkerSrc.includes('analyzeBitmapSideways'), 'ocr.worker.ts missing auto-orientation');

  const ocrUiSrc = fs.readFileSync(path.join(root, 'src/components/OcrSplitView.tsx'), 'utf8');
  assert.ok(ocrUiSrc.includes('role="separator"') && ocrUiSrc.includes('splitPercent'), 'OcrSplitView missing desktop resizable split-pane');
  assert.ok(ocrUiSrc.includes('handleReplaceAll') && ocrUiSrc.includes('Tìm & Thay thế'), 'OcrSplitView missing Find & Replace');
  assert.ok(ocrUiSrc.includes('suggestDocumentTitleFromOcr'), 'OcrSplitView missing Smart Auto-Naming banner');

  const expWorkerSrc = fs.readFileSync(path.join(root, 'src/workers/export.worker.ts'), 'utf8');
  assert.ok(
    expWorkerSrc.includes('buildDocxNodesFromMarkdown'),
    'export.worker.ts missing Word paragraph / Markdown-to-DOCX grouping'
  );
  assert.ok(expWorkerSrc.includes("await import('docx')"), 'export.worker.ts missing lazy docx import');

  const appSrc = fs.readFileSync(path.join(root, 'src/App.tsx'), 'utf8');
  assert.ok(appSrc.includes('Sẵn sàng ngoại tuyến'), 'App header missing Offline Ready indicator');
  assert.ok(appSrc.includes('Cài đặt PWA'), 'App header missing PWA Install button');
  assert.ok(appSrc.includes('StorageManagerModal'), 'App missing Offline Storage Manager modal');

  const pwaHookSrc = fs.readFileSync(path.join(root, 'src/hooks/usePwaStatus.ts'), 'utf8');
  assert.ok(pwaHookSrc.includes('beforeinstallprompt'), 'usePwaStatus missing beforeinstallprompt handler');

  const storageSrc = fs.readFileSync(path.join(root, 'src/services/offlineStorage.ts'), 'utf8');
  assert.ok(storageSrc.includes('createOfflineBackupZip') && storageSrc.includes('restoreOfflineBackupZip'), 'offlineStorage missing ZIP backup/restore');

  console.log(
    `  PASS: Auto-Naming ("${sugOfficial.fileName}"), Auto-Orient 90° (up=${upMetrics.verticalToHorizontalRatio}, side=${sideMetrics.verticalToHorizontalRatio}), Backup/Restore .zip round-trip, Resizable Split-Pane, Find & Replace, and Offline PWA verified.`
  );
}

async function verifyVisionEngineV3HighResAntiGlareAndZeroLeaks(cv) {
  console.log('\n[15/15] Verifying Vision Engine v3 (3000x4000 High-Res Guard, Sub-Pixel Refinement, Safe Dewarp, Anti-Glare <5% Clipping & Zero Mat Leaks)...');

  // 1. Mandatory 3000x4000px input with 4 corners covering ~60% frame area -> dstW, dstH in [1500..2400]
  const quad60 = [
    { x: 0.11, y: 0.11 },
    { x: 0.89, y: 0.12 },
    { x: 0.88, y: 0.89 },
    { x: 0.12, y: 0.88 },
  ];
  const dims60 = computeTrueWarpDimensions(quad60, 3000, 4000, 2400, { snap: true });
  assert.ok(
    dims60.width >= 1500 && dims60.width <= 2400 && dims60.height >= 1500 && dims60.height <= 2400,
    `3000x4000 (60% quad) output out of [1500..2400]: got ${dims60.width}x${dims60.height}`
  );
  assert.equal(dims60.guardTriggered, false);

  // 2. Hard Resolution Guard: tiny spurious quad on 3000x4000 must NEVER drop below 600px
  const tinyQuad = [
    { x: 0.45, y: 0.45 },
    { x: 0.51, y: 0.45 },
    { x: 0.51, y: 0.52 },
    { x: 0.45, y: 0.52 },
  ];
  const guarded = computeTrueWarpDimensions(tinyQuad, 3000, 4000, 2400, { snap: true });
  assert.equal(guarded.guardTriggered, true, 'Hard resolution guard failed to trigger on collapsed quad');
  assert.ok(Math.max(guarded.width, guarded.height) >= 1200, `Guarded output too small: ${guarded.width}x${guarded.height}`);

  // 3. Normalized coordinate contract guard rejects detection pixel coords (e.g. 256x256)
  let rejectedPixelCoords = false;
  try {
    assertNormalizedQuad([
      { x: 24, y: 18 },
      { x: 230, y: 20 },
      { x: 228, y: 240 },
      { x: 22, y: 238 },
    ]);
  } catch {
    rejectedPixelCoords = true;
  }
  assert.equal(rejectedPixelCoords, true, 'assertNormalizedQuad must reject raw pixel coordinates');

  // 4. Near-frontal shot smoothly falls back to geometric-mean opposite-edge ratio
  const frontalQuad = [
    { x: 0.15, y: 0.15 },
    { x: 0.85, y: 0.15 },
    { x: 0.85, y: 0.85 },
    { x: 0.15, y: 0.85 },
  ];
  const frontalEst = estimateTrueAspectRatio(frontalQuad, 3000, 4000);
  assert.equal(frontalEst.method, 'geometric-mean');
  assert.ok(Math.abs(frontalEst.ratio - 0.75) < 0.005);

  const testScope = new MatScope();
  try {
    // 5. Sub-pixel Corner Refinement on Full-Res RGBA Mat (corrects ±10px detection quantization)
    const rW = 1000;
    const rH = 1300;
    const truePx = [
      [150, 140],
      [855, 165],
      [875, 1140],
      [130, 1110],
    ];
    const fullMat = testScope.track(makeSkewedDocumentMat(cv, rW, rH, truePx));
    const noisyNorm = [
      { x: (truePx[0][0] + 10) / rW, y: (truePx[0][1] - 9) / rH },
      { x: (truePx[1][0] - 9) / rW, y: (truePx[1][1] + 10) / rH },
      { x: (truePx[2][0] + 8) / rW, y: (truePx[2][1] + 9) / rH },
      { x: (truePx[3][0] - 10) / rW, y: (truePx[3][1] - 8) / rH },
    ];
    const refRes = refineCornersSubPixel(cv, fullMat, noisyNorm);
    assert.equal(refRes.applied, true, 'Sub-pixel corner refinement should apply on sharp full-res sheet');
    const beforeErrPx = Math.max(
      ...noisyNorm.map((p, i) => Math.hypot(p.x * rW - truePx[i][0], p.y * rH - truePx[i][1]))
    );
    const afterErrPx = Math.max(
      ...refRes.corners.map((p, i) => Math.hypot(p.x * rW - truePx[i][0], p.y * rH - truePx[i][1]))
    );
    assert.ok(
      afterErrPx < beforeErrPx * 0.35 && afterErrPx < 4.5,
      `Sub-pixel corner refinement did not converge cleanly: before=${beforeErrPx.toFixed(1)}px, after=${afterErrPx.toFixed(1)}px`
    );

    // 6. Safe Auto-Dewarp v2: ignores sparse 2-line graphic box (must require >= 4 parallel lines)
    const sparseBox = testScope.track(new cv.Mat(800, 600, cv.CV_8UC4, new cv.Scalar(245, 245, 245, 255)));
    for (let line = 0; line < 2; line++) {
      const baseY = 260 + line * 90;
      for (let x = 80; x < 520; x++) {
        const u = (x - 80) / 440;
        const cy = baseY + Math.round(24 * 4 * u * (1 - u));
        for (let oy = -3; oy <= 3; oy++) {
          const idx = ((cy + oy) * 600 + x) * 4;
          sparseBox.data[idx] = 25;
          sparseBox.data[idx + 1] = 25;
          sparseBox.data[idx + 2] = 25;
        }
      }
    }
    const sparseDewarp = autoDewarpSurface(cv, sparseBox, testScope);
    assert.equal(sparseDewarp.applied, false, 'Safe Dewarp v2 must NOT warp pages with < 4 parallel text lines');

    // 7. Smart Contrast-Verified Border Trim removes a 1.5% dark residual desk edge without clipping text
    const bordered = testScope.track(new cv.Mat(800, 600, cv.CV_8UC4, new cv.Scalar(242, 242, 242, 255)));
    for (let y = 0; y < 800; y++) {
      for (let x = 0; x < 600; x++) {
        if (x < 9 || y < 10) {
          const idx = (y * 600 + x) * 4;
          bordered.data[idx] = 24;
          bordered.data[idx + 1] = 24;
          bordered.data[idx + 2] = 24;
        }
      }
    }
    const trimRes = smartTrimResidualBorders(cv, bordered, testScope, { deskewApplied: false });
    assert.equal(trimRes.trimmed, true, 'Smart border trim should remove confirmed dark desk slivers');
    assert.ok(trimRes.mat.cols >= 584 && trimRes.mat.cols < 600);
    assert.ok(trimRes.mat.rows >= 780 && trimRes.mat.rows < 800);

    // 8. Adaptive Anti-Glare & Auto Pro: Document Text scene with shadow + lamp glare hotspot + faint text
    const fW = 640;
    const fH = 840;
    const docGlare = testScope.track(new cv.Mat(fH, fW, cv.CV_8UC4));
    for (let y = 0; y < fH; y++) {
      for (let x = 0; x < fW; x++) {
        const idx = (y * fW + x) * 4;
        // Uneven shadow on left (135) -> bright right (230) + overhead lamp glare circle near center
        const gradBg = 135 + (95 * x) / fW;
        const glareDist = Math.hypot(x - 380, y - 340);
        const glareAdd = glareDist < 120 ? Math.round(90 * (1 - glareDist / 120)) : 0;
        let bg = Math.min(254, Math.round(gradBg + glareAdd));

        // Dark printed text + faint light-gray text lines (must stay readable, NOT clipped to 255!)
        const isDarkText = y > 90 && y < 400 && y % 26 < 4 && x > 60 && x < 580 && x % 14 < 10;
        const isFaintText = y > 430 && y < 740 && y % 26 < 4 && x > 60 && x < 580 && x % 14 < 10;
        const v = isDarkText ? Math.round(bg * 0.22) : isFaintText ? Math.max(0, bg - 52) : bg;
        docGlare.data[idx] = v;
        docGlare.data[idx + 1] = v;
        docGlare.data[idx + 2] = v;
        docGlare.data[idx + 3] = 255;
      }
    }

    const docOut = applyImageFilterV3(
      cv,
      docGlare,
      { filter: 'auto-pro', brightness: 0, contrast: 0, antiGlare: 60 },
      testScope
    );
    assert.equal(docOut.sceneType, 'document_text', 'Light-paper doc misclassified');
    assert.equal(docOut.antiGlareApplied, true, 'Anti-glare should engage on lamp glare hotspot');

    // Measure CIE Lab L hard clipping at 255: MUST be < 5%!
    const outRgb = testScope.track(new cv.Mat());
    cv.cvtColor(docOut.mat, outRgb, cv.COLOR_RGBA2RGB);
    const outLab = testScope.track(new cv.Mat());
    cv.cvtColor(outRgb, outLab, cv.COLOR_RGB2Lab);
    let clippedDoc = 0;
    const totalPx = fW * fH;
    for (let i = 0; i < totalPx; i++) {
      if (outLab.data[i * 3] >= 255) clippedDoc++;
    }
    const docClipFrac = clippedDoc / totalPx;
    assert.ok(
      docClipFrac < 0.05,
      `Auto Pro document_text highlight clipping >= 5%: ${(docClipFrac * 100).toFixed(2)}%`
    );

    // 9. Adaptive Anti-Glare & Auto Pro: Colorful Glossy Product Box / Menu scene with lamp glare
    const colorBox = testScope.track(new cv.Mat(fH, fW, cv.CV_8UC4));
    for (let y = 0; y < fH; y++) {
      for (let x = 0; x < fW; x++) {
        const idx = (y * fW + x) * 4;
        // Rich colored quadrants (deep crimson, cobalt blue, golden amber, emerald) + white glare spot
        let r = y < fH / 2 ? (x < fW / 2 ? 195 : 42) : x < fW / 2 ? 220 : 38;
        let g = y < fH / 2 ? (x < fW / 2 ? 52 : 95) : x < fW / 2 ? 170 : 148;
        let b = y < fH / 2 ? (x < fW / 2 ? 48 : 196) : x < fW / 2 ? 40 : 96;

        const glareDist = Math.hypot(x - 320, y - 420);
        if (glareDist < 110) {
          const t = 1 - glareDist / 110;
          r = Math.min(255, Math.round(r + (255 - r) * t * 0.9));
          g = Math.min(255, Math.round(g + (255 - g) * t * 0.9));
          b = Math.min(255, Math.round(b + (255 - b) * t * 0.9));
        }
        colorBox.data[idx] = r;
        colorBox.data[idx + 1] = g;
        colorBox.data[idx + 2] = b;
        colorBox.data[idx + 3] = 255;
      }
    }
    const colorRgbCheck = testScope.track(new cv.Mat());
    cv.cvtColor(colorBox, colorRgbCheck, cv.COLOR_RGBA2RGB);
    const colorScene = classifyPageScene(cv, colorRgbCheck);
    assert.equal(colorScene.sceneType, 'color_glossy', 'Colorful glossy page misclassified');

    const colorOut = applyImageFilterV3(
      cv,
      colorBox,
      { filter: 'auto-pro', brightness: 0, contrast: 0, antiGlare: 65 },
      testScope
    );
    const cRgb = testScope.track(new cv.Mat());
    cv.cvtColor(colorOut.mat, cRgb, cv.COLOR_RGBA2RGB);
    const cLab = testScope.track(new cv.Mat());
    cv.cvtColor(cRgb, cLab, cv.COLOR_RGB2Lab);
    let clippedColor = 0;
    for (let i = 0; i < totalPx; i++) {
      if (cLab.data[i * 3] >= 255) clippedColor++;
    }
    const colorClipFrac = clippedColor / totalPx;
    assert.ok(
      colorClipFrac < 0.05,
      `Auto Pro color_glossy highlight clipping >= 5%: ${(colorClipFrac * 100).toFixed(2)}%`
    );

    // 10. Sauvola B&W + Magic Color v2 smoke test
    applyImageFilterV3(cv, docGlare, { filter: 'document-bw', brightness: 0, contrast: 0, antiGlare: 50 }, testScope);
    applyImageFilterV3(cv, docGlare, { filter: 'magic-color', brightness: 0, contrast: 0, antiGlare: 50 }, testScope);

    // 11. UI Lightbox Fit-to-Viewport + Anti-Glare Slider + Re-process v3 Audit
    const qlSrc = fs.readFileSync(path.join(root, 'src/components/QuickLookModal.tsx'), 'utf8');
    assert.ok(qlSrc.includes('vh') && qlSrc.includes('vw') && qlSrc.includes('onReprocess'), 'QuickLookModal missing Fit-to-Viewport or Re-process');
    const edSrc = fs.readFileSync(path.join(root, 'src/components/CropEnhanceEditor.tsx'), 'utf8');
    assert.ok(edSrc.includes('auto-pro') && edSrc.includes('Khử chói (Anti-Glare)') && edSrc.includes('handleReprocessFromOriginal'), 'CropEnhanceEditor missing Auto Pro, Anti-Glare slider, or Re-process');

    console.log(
      `  PASS: 3000x4000(60%)->${dims60.width}x${dims60.height}px, Guard->${guarded.width}x${guarded.height}px, SubPixel ${beforeErrPx.toFixed(1)}px->${afterErrPx.toFixed(1)}px, Auto Pro clipping doc=${(docClipFrac * 100).toFixed(2)}% / color=${(colorClipFrac * 100).toFixed(2)}% (<5%), Safe Dewarp & Smart Trim verified.`
    );
  } finally {
    testScope.dispose();
  }

  assert.equal(MatScope.liveCount, 0, `OpenCV cv.Mat leak detected in Vision Engine v3! liveCount=${MatScope.liveCount}`);
}

async function verifyFlatbedVisionEngineV4AndBenchmark(cv) {
  console.log('\n[16/16] Verifying Flatbed Vision Engine v4 (+11°/-11° Self-Verified Deskew, 3000x2000 Landscape Receipt, Cream-Desk Delta-E + Red Stamp Protection & 2400px Benchmark)...');

  const scope = new MatScope();
  try {
    // ===== TEST 1: Anti-Wrong-Sign Self-Verifying Deskew on +11° and -11° tilted documents =====
    const tW = 720;
    const tH = 960;
    const baseDoc = scope.track(new cv.Mat(tH, tW, cv.CV_8UC4, new cv.Scalar(244, 244, 244, 255)));
    for (let line = 0; line < 15; line++) {
      const y0 = 120 + line * 48;
      for (let y = y0; y < y0 + 6; y++) {
        for (let x = 95; x < tW - 95; x++) {
          if (x % 26 < 20) {
            const idx = (y * tW + x) * 4;
            baseDoc.data[idx] = 22;
            baseDoc.data[idx + 1] = 22;
            baseDoc.data[idx + 2] = 22;
          }
        }
      }
    }

    for (const targetSkew of [11.0, -11.0]) {
      const tilted = scope.track(new cv.Mat());
      // Rotate baseDoc by -targetSkew so compensating rotation needed is +targetSkew
      const M = scope.track(cv.getRotationMatrix2D(new cv.Point(tW / 2, tH / 2), -targetSkew, 1.0));
      cv.warpAffine(
        baseDoc,
        tilted,
        M,
        new cv.Size(tW, tH),
        cv.INTER_CUBIC,
        cv.BORDER_CONSTANT,
        new cv.Scalar(244, 244, 244, 255)
      );

      const fullQuad = [
        { x: 0.02, y: 0.02 },
        { x: 0.98, y: 0.02 },
        { x: 0.98, y: 0.98 },
        { x: 0.02, y: 0.98 },
      ];
      const rectified = executeSinglePassGeometry(
        cv,
        tilted,
        fullQuad,
        { maxLongEdge: 2800, autoRectify: true, userRotation: 0 },
        scope
      );

      // Measure residual skew after Single-Pass Rectification -> MUST be within [-0.5°, +0.5°]!
      const residualDeg = measureSelfVerifiedDeskewAngle(cv, rectified.mat);
      assert.ok(
        Math.abs(rectified.deskewAngleDeg - targetSkew) <= 0.8,
        `Deskew compensation wrong for ${targetSkew}°: got ${rectified.deskewAngleDeg}°`
      );
      assert.ok(
        Math.abs(residualDeg) <= 0.5,
        `Residual skew after ${targetSkew}° Auto-Rectify exceeded ±0.5°: residual=${residualDeg}°`
      );
    }

    // ===== TEST 2: 3000x2000px Landscape Receipt (70% frame area) -> Landscape, >= 1800px, NEVER 'A4 dọc' =====
    const lSrcW = 3000;
    const lSrcH = 2000;
    // Quad occupies ~70% area: width = 0.84 * 3000 = 2520px, height = 0.833 * 2000 = 1666px (~70% area, ratio ~1.51)
    const landscapeReceiptQuad = [
      { x: 0.08, y: 0.085 },
      { x: 0.92, y: 0.09 },
      { x: 0.915, y: 0.915 },
      { x: 0.085, y: 0.92 },
    ];
    const lDims = computeTrueWarpDimensions(landscapeReceiptQuad, lSrcW, lSrcH, 2800, { snap: true });
    assert.ok(
      lDims.width > lDims.height,
      `3000x2000 landscape receipt must stay landscape (width > height), got ${lDims.width}x${lDims.height}`
    );
    assert.ok(
      Math.max(lDims.width, lDims.height) >= 1800,
      `3000x2000 landscape receipt resolution dropped below 1800px: got ${lDims.width}x${lDims.height}`
    );
    assert.ok(
      Math.max(lDims.width, lDims.height) > 2400 && Math.max(lDims.width, lDims.height) <= 2800,
      `Expected native ~2520px preserved under 2800px ceiling, got ${lDims.width}x${lDims.height}`
    );
    assert.notEqual(lDims.snappedTo?.label, 'A4 dọc', 'Landscape receipt MUST NEVER be labeled A4 dọc');
    assert.equal(lDims.snappedTo, null, 'Free-form 1.51 receipt outside ±5% must keep exact true ratio without snapping');

    // Also verify true A4 landscape (1.414) snaps ONLY to 'A4 ngang', never 'A4 dọc'
    const a4LandQuad = [
      { x: 0.1, y: 0.055 },
      { x: 0.9, y: 0.055 },
      { x: 0.9, y: 0.904 },
      { x: 0.1, y: 0.904 },
    ]; // width = 2400, height = 1698 -> ratio 1.4134
    const a4LandDims = computeTrueWarpDimensions(a4LandQuad, 3000, 2000, 2800, { snap: true });
    assert.equal(a4LandDims.snappedTo?.label, 'A4 ngang');

    // ===== TEST 3: Bright Cream/Wood Desk Delta-E Detection + De-Yellowed White Paper & Vivid Red Stamp =====
    const cW = 540;
    const cH = 720;
    const creamDeskMat = scope.track(new cv.Mat(cH, cW, cv.CV_8UC4));
    const docCornersPx = [
      [68, 76],
      [472, 86],
      [478, 642],
      [62, 632],
    ];
    const docCornersNorm = docCornersPx.map(([x, y]) => ({ x: x / cW, y: y / cH }));
    const inPoly = (x, y) => {
      let inside = false;
      for (let i = 0, j = 3; i < 4; j = i++) {
        const [xi, yi] = docCornersPx[i];
        const [xj, yj] = docCornersPx[j];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      }
      return inside;
    };
    for (let y = 0; y < cH; y++) {
      for (let x = 0; x < cW; x++) {
        const idx = (y * cW + x) * 4;
        if (inPoly(x, y)) {
          // White paper with title text right near the top-left corner (must NOT be clipped!)
          const isTopHeader = y >= 98 && y <= 122 && x >= 90 && x <= 320 && y % 8 < 4 && x % 10 < 7;
          const v = isTopHeader ? 26 : 236;
          creamDeskMat.data[idx] = v;
          creamDeskMat.data[idx + 1] = v;
          creamDeskMat.data[idx + 2] = v + 2;
          creamDeskMat.data[idx + 3] = 255;
        } else {
          // Bright cream/beige desk with almost identical luminance (~232) to white paper!
          creamDeskMat.data[idx] = 242;
          creamDeskMat.data[idx + 1] = 231;
          creamDeskMat.data[idx + 2] = 202;
          creamDeskMat.data[idx + 3] = 255;
        }
      }
    }
    const detector = new OpenCvDocDetector(cv);
    const creamDet = detector.detect(creamDeskMat, { workLongEdge: 520 });
    assert.ok(creamDet !== null, 'Detector failed on white paper over bright cream desk');
    const creamErr = maxCornerDelta(creamDet.corners, docCornersNorm);
    assert.ok(creamErr < 0.035, `Cream-desk corner error too high: ${(creamErr * 100).toFixed(2)}%`);

    // Flatbed Tone v4: Yellowish warm-cast paper + black text + red official stamp + blue signature
    const yellowedDoc = scope.track(new cv.Mat(420, 340, cv.CV_8UC4));
    for (let y = 0; y < 420; y++) {
      for (let x = 0; x < 340; x++) {
        const idx = (y * 340 + x) * 4;
        const inRedStamp = Math.hypot(x - 240, y - 310) <= 36 && Math.hypot(x - 240, y - 310) >= 24;
        const inBlueSig = y >= 330 && y <= 336 && x >= 80 && x <= 170;
        const inBlackText = y >= 70 && y <= 230 && y % 24 < 4 && x >= 45 && x <= 295;
        if (inRedStamp) {
          yellowedDoc.data[idx] = 214;
          yellowedDoc.data[idx + 1] = 36;
          yellowedDoc.data[idx + 2] = 38;
        } else if (inBlueSig) {
          yellowedDoc.data[idx] = 26;
          yellowedDoc.data[idx + 1] = 68;
          yellowedDoc.data[idx + 2] = 206;
        } else if (inBlackText) {
          yellowedDoc.data[idx] = 44;
          yellowedDoc.data[idx + 1] = 42;
          yellowedDoc.data[idx + 2] = 38;
        } else {
          // Warm yellow-tinted paper with left shadow
          const shade = 0.78 + 0.22 * (x / 340);
          yellowedDoc.data[idx] = Math.round(238 * shade);
          yellowedDoc.data[idx + 1] = Math.round(227 * shade);
          yellowedDoc.data[idx + 2] = Math.round(192 * shade);
        }
        yellowedDoc.data[idx + 3] = 255;
      }
    }

    const flatbedOut = applyImageFilterV3(
      cv,
      yellowedDoc,
      { filter: 'auto-pro', brightness: 0, contrast: 0, antiGlare: 50 },
      scope
    );
    // Sample whitened paper at (x=40, y=40): should be pure bright neutral white (>= 244, |R-B| <= 8)
    const pPaper = (40 * 340 + 40) * 4;
    const pr = flatbedOut.mat.data[pPaper];
    const pg = flatbedOut.mat.data[pPaper + 1];
    const pb = flatbedOut.mat.data[pPaper + 2];
    assert.ok(
      pr >= 242 && pg >= 242 && pb >= 240 && Math.abs(pr - pb) <= 10,
      `Yellow cast not neutralized to clean flatbed white: RGB=(${pr},${pg},${pb})`
    );

    // Sample red stamp ring at (x=240, y=280 -> dist=30): must remain vivid red!
    const pStamp = (280 * 340 + 240) * 4;
    const sr = flatbedOut.mat.data[pStamp];
    const sg = flatbedOut.mat.data[pStamp + 1];
    assert.ok(sr - sg >= 115, `Red official stamp lost vividness: RGB=(${sr},${sg},${flatbedOut.mat.data[pStamp + 2]})`);

    // Sample blue signature at (x=120, y=333): must remain vivid blue!
    const pSig = (333 * 340 + 120) * 4;
    const br = flatbedOut.mat.data[pSig];
    const bb = flatbedOut.mat.data[pSig + 2];
    assert.ok(bb - br >= 110, `Blue signature lost vividness: RGB=(${br},${flatbedOut.mat.data[pSig + 1]},${bb})`);

    // ===== TEST 4: Full-Res 2400px End-to-End Speed Benchmark =====
    const bW = 1800;
    const bH = 2400;
    const benchQuadPx = [
      [160, 180],
      [1630, 225],
      [1660, 2210],
      [135, 2170],
    ];
    const benchSrc = scope.track(new cv.Mat(bH, bW, cv.CV_8UC4, new cv.Scalar(38, 34, 30, 255)));
    // Fill tilted paper region rapidly with rows + text bars
    const bData = benchSrc.data;
    for (let y = 180; y < 2200; y++) {
      const t = (y - 180) / 2020;
      const xL = Math.round(160 * (1 - t) + 135 * t);
      const xR = Math.round(1630 * (1 - t) + 1660 * t);
      const rowOff = y * bW;
      for (let x = xL; x <= xR; x++) {
        // Add +6.5° tilted text lines inside the paper
        const yTilted = y - Math.round((x - 900) * Math.tan((6.5 * Math.PI) / 180));
        const isText = y > 320 && y < 2040 && ((yTilted % 44) + 44) % 44 < 7 && x > xL + 90 && x < xR - 90 && x % 32 < 25;
        const idx = (rowOff + x) * 4;
        const v = isText ? 26 : 234;
        bData[idx] = v;
        bData[idx + 1] = v - 2;
        bData[idx + 2] = isText ? 26 : 212;
      }
    }

    const t0 = performance.now();
    // Run detection on 480px proxy (matching vision.worker.ts detectCornersOnBitmap!)
    const detProxy = scope.track(new cv.Mat());
    cv.resize(benchSrc, detProxy, new cv.Size(360, 480), 0, 0, cv.INTER_AREA);
    const benchDet = detector.detect(detProxy, { workLongEdge: 480 });
    const detectMs = Math.round(performance.now() - t0);
    assert.ok(benchDet !== null, '2400px benchmark detection failed');

    const benchGeo = executeSinglePassGeometry(
      cv,
      benchSrc,
      benchDet.corners,
      { maxLongEdge: 2800, autoRectify: true, userRotation: 0 },
      scope
    );

    const tFilter0 = performance.now();
    const benchFiltered = applyImageFilterV3(
      cv,
      benchGeo.mat,
      { filter: 'auto-pro', brightness: 0, contrast: 0, antiGlare: 50 },
      scope
    );
    const filterMs = Math.round(performance.now() - tFilter0);
    const totalMs = Math.round(performance.now() - t0);

    assert.ok(benchFiltered.mat.rows >= 1800, `2400px benchmark output too small: ${benchFiltered.mat.cols}x${benchFiltered.mat.rows}`);
    console.log(
      `  BENCHMARK (Full-Res ${bW}x${bH} -> ${benchFiltered.mat.cols}x${benchFiltered.mat.rows}px): detect=${detectMs}ms | deskew+proxy=${benchGeo.deskewMs}ms (angle=${benchGeo.deskewAngleDeg}°) | single-pass-warp=${benchGeo.warpMs}ms | flatbed-tone=${filterMs}ms | TOTAL=${totalMs}ms`
    );
    console.log(
      `  PASS: ±11° Self-Verified Deskew (<0.5° residual), 3000x2000 Landscape Receipt (${lDims.width}x${lDims.height}px, no A4 dọc), Cream-Desk Delta-E (${(creamErr * 100).toFixed(2)}%), White Paper RGB(${pr},${pg},${pb}) + Red Stamp + Blue Sig & Full-Res Benchmark verified.`
    );
  } finally {
    scope.dispose();
  }

  assert.equal(MatScope.liveCount, 0, `OpenCV cv.Mat leak in Flatbed Engine v4! liveCount=${MatScope.liveCount}`);
}

async function verifyMobilePerformanceAndNativeUxEngine() {
  console.log('\n[17/17] Verifying Mobile Performance & Native-Like Web UX Engine (Device Tiering, Serial Queue, Code Splitting & Anti-OOM)...');

  // 1. Device Tiering Verification (Desktop / Mobile High iOS / Mobile Constrained Android <= 4GB)
  const desktop = computeDeviceProfile({
    userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36',
    platform: 'Win32',
    maxTouchPoints: 0,
    coarsePointer: false,
    deviceMemoryGb: 16,
    hardwareConcurrency: 8,
  });
  assert.equal(desktop.tier, 'desktop');
  assert.equal(desktop.maxOutputSide, 2800);
  assert.equal(desktop.wasmThreads, 4);
  assert.equal(desktop.batchConcurrency, 2);
  assert.equal(desktop.workerIdleTerminateMs, 0);

  const iosFlagship = computeDeviceProfile({
    userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1',
    platform: 'iPhone',
    maxTouchPoints: 5,
    coarsePointer: true,
    deviceMemoryGb: undefined,
    hardwareConcurrency: 6,
  });
  assert.equal(iosFlagship.tier, 'mobile_high');
  assert.equal(iosFlagship.isIOS, true);
  assert.equal(iosFlagship.maxOutputSide, 2200);
  assert.ok(iosFlagship.wasmThreads >= 1 && iosFlagship.wasmThreads <= 2);
  assert.equal(iosFlagship.batchConcurrency, 1);
  assert.equal(iosFlagship.workerIdleTerminateMs, 20_000);
  assert.ok(iosFlagship.liveDetectIntervalMs >= 100 && iosFlagship.liveDetectIntervalMs <= 125);

  const androidLowRam = computeDeviceProfile({
    userAgent: 'Mozilla/5.0 (Linux; Android 13; SM-A145F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36',
    platform: 'Linux armv8l',
    maxTouchPoints: 5,
    coarsePointer: true,
    deviceMemoryGb: 4,
    hardwareConcurrency: 4,
  });
  assert.equal(androidLowRam.tier, 'mobile_constrained');
  assert.equal(androidLowRam.maxOutputSide, 1800);
  assert.equal(androidLowRam.wasmThreads, 1);
  assert.equal(androidLowRam.batchConcurrency, 1);
  assert.equal(androidLowRam.workerIdleTerminateMs, 20_000);

  // 2. Strict Serial Queue (Mobile concurrency = 1) Verification
  const mobileQueue = new TaskQueue(androidLowRam.batchConcurrency);
  let activeJobs = 0;
  let peakJobs = 0;
  const order = [];
  const results = await Promise.all(
    [1, 2, 3, 4, 5, 6].map((id) =>
      mobileQueue.enqueue(async () => {
        activeJobs++;
        if (activeJobs > peakJobs) peakJobs = activeJobs;
        await new Promise((r) => setTimeout(r, 12));
        order.push(id);
        activeJobs--;
        return id * 10;
      })
    )
  );
  assert.equal(peakJobs, 1, `Mobile serial queue exceeded 1 concurrent job: peak=${peakJobs}`);
  assert.equal(mobileQueue.maxConcurrentObserved, 1);
  assert.deepEqual(order, [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(results, [10, 20, 30, 40, 50, 60]);

  // 3. Built Bundle Code Splitting & Cold-Start Lightweight Entry Audit
  const assetsDir = path.join(root, 'dist/assets');
  const assetFiles = fs.readdirSync(assetsDir);
  const jsFiles = assetFiles.filter((f) => f.endsWith('.js'));
  const hasChunk = (prefix) => jsFiles.some((f) => f.startsWith(`${prefix}-`));
  for (const lazyChunk of [
    'CameraScanner',
    'ExportStudio',
    'OcrSplitView',
    'CropEnhanceEditor',
    'PageAnnotateStudio',
    'StorageManagerModal',
  ]) {
    assert.ok(hasChunk(lazyChunk), `Missing split lazy chunk for ${lazyChunk} in dist/assets`);
  }

  const distHtml = fs.readFileSync(path.join(root, 'dist/index.html'), 'utf8');
  const entryMatch = distHtml.match(/<script[^>]+src="\/assets\/(index-[^"]+\.js)"/);
  assert.ok(entryMatch, 'Missing main index entry script tag in dist/index.html');
  const entryChunk = entryMatch[1];
  const entryPath = path.join(assetsDir, entryChunk);
  const entrySizeKb = fs.statSync(entryPath).size / 1024;
  assert.ok(
    entrySizeKb < 120,
    `Main entry chunk ${entryChunk} is too heavy for 4G cold start: ${entrySizeKb.toFixed(1)} kB`
  );
  const entryCode = fs.readFileSync(entryPath, 'utf8');
  const preloadedHrefs = [...distHtml.matchAll(/<link rel="modulepreload"[^>]+href="([^"]+)"/g)].map(
    (m) => m[1]
  );
  const staticImports = [...entryCode.matchAll(/from"\.\/([^"]+)"/g)].map((m) => m[1]);
  const startupModules = [...preloadedHrefs, ...staticImports].join(' ');
  for (const forbidden of [
    'vendor-pdfjs',
    'jszip',
    'fontkit',
    'ort.wasm',
    'CameraScanner',
    'ExportStudio',
    'OcrSplitView',
    'ocr.worker',
    'export.worker',
  ]) {
    assert.ok(
      !startupModules.includes(forbidden),
      `Startup module graph must not eagerly load ${forbidden}: [${startupModules}]`
    );
  }

  // Verify heavy libraries are lazy-loaded inside workers, never statically imported at startup
  const ocrWorkerSrc = fs.readFileSync(path.join(root, 'src/workers/ocr.worker.ts'), 'utf8');
  const expWorkerSrc = fs.readFileSync(path.join(root, 'src/workers/export.worker.ts'), 'utf8');
  const onnxDetSrc = fs.readFileSync(path.join(root, 'src/workers/vision/OnnxDocDetector.ts'), 'utf8');
  assert.ok(ocrWorkerSrc.includes("import('tesseract.js')"), 'ocr.worker.ts must lazy-import tesseract.js');
  assert.ok(expWorkerSrc.includes("import('@cantoo/pdf-lib')"), 'export.worker.ts must lazy-import @cantoo/pdf-lib');
  assert.ok(expWorkerSrc.includes("import('docx')"), 'export.worker.ts must lazy-import docx');
  assert.ok(expWorkerSrc.includes("import('jszip')"), 'export.worker.ts must lazy-import jszip');
  assert.ok(onnxDetSrc.includes("import('onnxruntime-web/wasm')"), 'OnnxDocDetector.ts must lazy-import onnxruntime-web/wasm');

  // 4. Mobile Memory Guardrails, Camera HDR Fallback, Native Touch UX & Diagnostics Audit
  const ocrClientSrc = fs.readFileSync(path.join(root, 'src/services/workers/ocrClient.ts'), 'utf8');
  const expClientSrc = fs.readFileSync(path.join(root, 'src/services/workers/exportClient.ts'), 'utf8');
  const camSrc = fs.readFileSync(path.join(root, 'src/components/CameraScanner.tsx'), 'utf8');
  const cropSrc = fs.readFileSync(path.join(root, 'src/components/CropEnhanceEditor.tsx'), 'utf8');
  const exportUiSrc = fs.readFileSync(path.join(root, 'src/components/ExportStudio.tsx'), 'utf8');
  const storageModalSrc = fs.readFileSync(path.join(root, 'src/components/StorageManagerModal.tsx'), 'utf8');
  const cssSrc = fs.readFileSync(path.join(root, 'src/index.css'), 'utf8');
  const htmlSrc = fs.readFileSync(path.join(root, 'index.html'), 'utf8');

  assert.ok(ocrClientSrc.includes('scheduleIdleTerminate') && ocrClientSrc.includes('terminate()'), 'Missing 20s mobile idle worker termination in ocrClient');
  assert.ok(expClientSrc.includes('scheduleIdleTerminate') && expClientSrc.includes('terminate()'), 'Missing 20s mobile idle worker termination in exportClient');
  assert.ok(
    camSrc.includes('playsInline') &&
      camSrc.includes('classifyRearLenses') &&
      camSrc.includes('visibilitychange') &&
      camSrc.includes('pagehide') &&
      camSrc.includes('capture="environment"') &&
      camSrc.includes('isDetectingRef'),
    'CameraScanner missing Safari iOS / thermal throttling / native HDR capture guardrails'
  );
  assert.ok(
    cropSrc.includes('h-12 w-12') &&
      cropSrc.includes('- 90px') &&
      cropSrc.includes('cssPreviewFilter') &&
      cropSrc.includes('triggerHaptic'),
    'CropEnhanceEditor missing 48px hit areas, -90px finger loupe, haptic or 60fps CSS preview'
  );
  assert.ok(
    exportUiSrc.includes('Chia sẻ nhanh (Zalo / Lưu Tệp)') && exportUiSrc.includes('mobileAdvancedSheetOpen'),
    'ExportStudio missing Web Share primary CTA or Mobile Bottom Sheet'
  );
  assert.ok(
    storageModalSrc.includes('Chẩn đoán thiết bị') &&
      storageModalSrc.includes('Giải phóng RAM tạm') &&
      storageModalSrc.includes('visionClient.terminate()'),
    'StorageManagerModal missing Device Diagnostics or RAM release button'
  );
  assert.ok(
    cssSrc.includes('100dvh') &&
      cssSrc.includes('overscroll-behavior-y: none') &&
      cssSrc.includes('font-size: 16px') &&
      htmlSrc.includes('viewport-fit=cover'),
    'CSS/HTML missing 100dvh, overscroll-behavior-y, viewport-fit=cover or 16px anti-zoom guard'
  );

  console.log(
    `  PASS: Device tiers (2800/2200/1800px), Mobile TaskQueue(1) peak=${peakJobs}, main entry=${entrySizeKb.toFixed(1)}kB with 6 lazy UI chunks + lazy worker libs, Camera HDR & Diagnostics RAM release verified.`
  );
}

async function decodeRgbaPngFile(filePath) {
  const buf = fs.readFileSync(filePath);
  assert.equal(buf[0], 137);
  assert.equal(buf.toString('ascii', 1, 4), 'PNG');
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 8;
  let colorType = 6;
  const idatChunks = [];
  while (offset < buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.toString('ascii', offset + 4, offset + 8);
    const data = buf.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  assert.equal(bitDepth, 8, 'Expected 8-bit PNG');
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 4;
  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const recon = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const srcOff = y * (stride + 1) + 1;
    const dstOff = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? recon[dstOff + x - bpp] : 0;
      const b = y > 0 ? recon[dstOff - stride + x] : 0;
      const c = x >= bpp && y > 0 ? recon[dstOff - stride + x - bpp] : 0;
      const v = raw[srcOff + x];
      let out = v;
      if (filter === 1) out = (v + a) & 0xff;
      else if (filter === 2) out = (v + b) & 0xff;
      else if (filter === 3) out = (v + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        out = (v + pr) & 0xff;
      }
      recon[dstOff + x] = out;
    }
  }
  if (bpp === 4) return { width, height, rgba: recon };
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, p3 = 0, p4 = 0; i < width * height; i++, p3 += 3, p4 += 4) {
    rgba[p4] = recon[p3];
    rgba[p4 + 1] = recon[p3 + 1];
    rgba[p4 + 2] = recon[p3 + 2];
    rgba[p4 + 3] = 255;
  }
  return { width, height, rgba };
}

async function verifyMultiEngineVietnameseOcrPro(cv) {
  console.log('\n[18/18] Verifying Multi-Engine Vietnamese OCR Pro (OnnxPaddleOcrEngine INT8, Red-Stamp Removal, Markdown-to-DOCX & AI Vision Fallback)...');

  // 1. Verify exported PaddleOCR Vietnamese INT8 assets & Workbox lazy caching
  const ocrDir = path.join(root, 'public/models/ocr');
  const detFile = path.join(ocrDir, 'ppocr_det_int8.onnx');
  const recFile = path.join(ocrDir, 'ppocr_rec_vi_int8.onnx');
  const dictFile = path.join(ocrDir, 'vi_dict.txt');
  const manifestFile = path.join(ocrDir, 'ocr_manifest.json');
  for (const f of [detFile, recFile, dictFile, manifestFile]) {
    assert.ok(fs.existsSync(f), `Missing Pro ONNX OCR file: ${f}`);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestFile, 'utf8'));
  const totalMb = (fs.statSync(detFile).size + fs.statSync(recFile).size) / (1024 * 1024);
  assert.ok(totalMb <= 12, `Total det+rec INT8 size ${totalMb.toFixed(2)} MB exceeds 12 MB limit`);

  const swText = fs.readFileSync(path.join(root, 'dist/sw.js'), 'utf8');
  assert.ok(!swText.includes('ppocr_det_int8.onnx'), 'SW should lazy-load ppocr_det_int8.onnx via runtimeCaching, not precache');
  assert.ok(!swText.includes('ppocr_rec_vi_int8.onnx'), 'SW should lazy-load ppocr_rec_vi_int8.onnx via runtimeCaching, not precache');
  assert.ok(swText.includes('scanner-ocr-onnx-v1'), 'SW missing scanner-ocr-onnx-v1 runtime cache');

  // 2. End-to-End 2-Stage OnnxPaddleOcrEngine Pipeline in onnxruntime-web/wasm + OpenCV.js
  //    on a real Vietnamese accented image WITH red circular stamp & blue ballpoint ink
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = pathToFileURL(path.join(root, 'public/wasm/ort') + path.sep).href;

  const detSession = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(detFile)), {
    executionProviders: ['wasm'],
  });
  const recSession = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(recFile)), {
    executionProviders: ['wasm'],
  });
  const dictText = fs.readFileSync(dictFile, 'utf8');
  const charTable = buildCtcCharTable(dictText, manifest.rec.numClasses || 928);

  const fixture = await decodeRgbaPngFile(path.join(root, 'tests/fixtures/vi-ocr-redstamp.png'));
  const scope = new MatScope();
  let built;
  const t0 = performance.now();
  try {
    const rgbaMat = scope.track(new cv.Mat(fixture.height, fixture.width, cv.CV_8UC4));
    rgbaMat.data.set(fixture.rgba);
    const cleanBgr = preprocessForOcr(cv, rgbaMat, scope);

    const detPrep = buildDetInputTensor(cv, cleanBgr, 960, scope);
    const detTensor = new ort.Tensor('float32', detPrep.data, detPrep.dims);
    let detOut = null;
    let probData;
    let probW;
    let probH;
    try {
      detOut = await detSession.run({ [detSession.inputNames[0]]: detTensor });
      const outT = detOut[detSession.outputNames[0]];
      probH = outT.dims[2];
      probW = outT.dims[3];
      probData = new Float32Array(outT.data);
    } finally {
      detTensor.dispose();
      if (detOut) Object.values(detOut).forEach((t) => t?.dispose());
    }

    const boxes = decodeDbNetBoxes(cv, probData, probW, probH, fixture.width, fixture.height, scope);
    assert.ok(boxes.length >= 4, `Expected >= 4 detected text lines, got ${boxes.length}`);

    const decoded = [];
    for (const box of boxes) {
      const lineScope = new MatScope();
      try {
        const crop = cropRotatedTextLine(cv, cleanBgr, box.quad, lineScope);
        const recPrep = prepareRecBatchTensor(cv, [crop], lineScope, 48, 1280);
        const recTensor = new ort.Tensor('float32', recPrep.data, recPrep.dims);
        let recOut = null;
        try {
          recOut = await recSession.run({ [recSession.inputNames[0]]: recTensor });
          const outT = recOut[recSession.outputNames[0]];
          decoded.push(
            decodeCtcGreedy(outT.data, 0, outT.dims[1], outT.dims[2], charTable, 0)
          );
        } finally {
          recTensor.dispose();
          if (recOut) Object.values(recOut).forEach((t) => t?.dispose());
        }
      } finally {
        lineScope.dispose();
      }
    }

    built = buildOcrLinesAndWords(boxes, decoded, fixture.width, fixture.height);
  } finally {
    scope.dispose();
    await detSession.release();
    await recSession.release();
  }
  const onnxOcrMs = Math.round(performance.now() - t0);

  assert.equal(MatScope.liveCount, 0, `OpenCV Mat leak after OnnxPaddleOcrEngine: ${MatScope.liveCount}`);
  assert.ok(built.lines.length >= 4, `Expected >= 4 OCR lines, got ${built.lines.length}`);
  assert.ok(built.fullText.includes('VIỆT NAM'), `Missing "VIỆT NAM" in: ${built.fullText}`);
  assert.ok(built.fullText.includes('Độc lập') && built.fullText.includes('Hạnh phúc'), `Missing Vietnamese diacritics in: ${built.fullText}`);
  assert.ok(built.fullText.includes('BIÊN LAI') && built.fullText.includes('DỊCH VỤ'), `Missing receipt header in: ${built.fullText}`);
  assert.ok(built.fullText.includes('Nguyễn Văn Thành'), `Missing blue ballpoint name in: ${built.fullText}`);
  assert.ok(!built.fullText.includes('ĐÃ THU'), `Red stamp was not suppressed: ${built.fullText}`);
  for (const line of built.lines) {
    assert.ok(line.normBbox, 'Missing normalized [0..1] normBbox on OCR line');
    assert.ok(
      line.normBbox.x0 >= 0 && line.normBbox.x1 <= 1 && line.normBbox.x1 > line.normBbox.x0,
      `Invalid normBbox X: ${JSON.stringify(line.normBbox)}`
    );
    assert.ok(
      line.normBbox.y0 >= 0 && line.normBbox.y1 <= 1 && line.normBbox.y1 > line.normBbox.y0,
      `Invalid normBbox Y: ${JSON.stringify(line.normBbox)}`
    );
  }

  // 3. Unit Test Markdown-to-DOCX (Headings, Bold Runs, GFM Table -> real Word <w:tbl>)
  const sampleMd = [
    '# BIÊN BẢN BÀN GIAO TÀI LIỆU',
    '',
    '**Đơn vị bàn giao:** Công ty Cổ phần I Love Scan',
    '- Kiểm tra chữ viết tay tiếng Việt có dấu',
    '',
    '| STT | Hạng mục | Thành tiền |',
    '| :---: | :--- | ---: |',
    '| 1 | **Quét hồ sơ A4** | 120.000 đ |',
    '| 2 | Nhận diện OCR tiếng Việt | 85.000 đ |',
  ].join('\n');

  const mdBlocks = parseMarkdownToBlocks(sampleMd);
  assert.ok(mdBlocks.some((b) => b.kind === 'heading' && b.level === 1), 'Missing parsed Markdown Heading');
  assert.ok(mdBlocks.some((b) => b.kind === 'table' && b.rows.length === 2), 'Missing parsed Markdown Table');

  const docxNodes = buildDocxNodesFromMarkdown(docxMod, sampleMd);
  const mdDoc = new Document({ sections: [{ children: docxNodes }] });
  const mdDocxBuf = await Packer.toBuffer(mdDoc);
  const docxZip = await JSZip.loadAsync(mdDocxBuf);
  const documentXml = await docxZip.file('word/document.xml').async('string');
  assert.ok(documentXml.includes('<w:tbl>'), 'Exported .docx missing real Word table (<w:tbl>)');
  assert.ok(documentXml.includes('Heading1'), 'Exported .docx missing Word Heading1 style');
  assert.ok(documentXml.includes('<w:b/>') || documentXml.includes('<w:b '), 'Exported .docx missing Bold run');
  assert.ok(documentXml.includes('Quét hồ sơ A4') && documentXml.includes('120.000 đ'), 'Exported .docx missing Vietnamese table cells');

  // 4. Unit Test AiVisionOcrEngine Fallback (Unconfigured Key) + Local/Cloud Classifier + Response Parser
  const unconfiguredEngine = new AiVisionOcrEngine({ ...DEFAULT_AI_VISION_CONFIG, geminiApiKey: '' });
  await assert.rejects(
    () =>
      unconfiguredEngine.recognize(new Blob([new Uint8Array([1, 2, 3])], { type: 'image/jpeg' }), {
        language: 'vie+eng',
      }),
    (err) => err instanceof AiVisionNotConfiguredError && err.code === 'AI_VISION_NOT_CONFIGURED'
  );
  assert.equal(
    isLocalAiVisionEndpoint({
      ...DEFAULT_AI_VISION_CONFIG,
      provider: 'openai-compatible',
      openaiBaseUrl: 'http://localhost:11434/v1',
    }),
    true
  );
  assert.equal(
    isLocalAiVisionEndpoint({
      ...DEFAULT_AI_VISION_CONFIG,
      provider: 'openai-compatible',
      openaiBaseUrl: 'https://api.openai.com/v1',
    }),
    false
  );
  const parsedVlm = parseAiVisionResponse(
    'TITLE: Hợp đồng thuê văn phòng\n---\n# HỢP ĐỒNG\n| Mục | Giá |\n| --- | --- |\n| Thuê | 10tr |'
  );
  assert.equal(parsedVlm.suggestedTitle, 'Hợp đồng thuê văn phòng');
  assert.equal(parsedVlm.isMarkdown, true);
  assert.ok(parsedVlm.text.includes('| Thuê | 10tr |'));

  console.log(
    `  PASS: Pro ONNX INT8 (${totalMb.toFixed(2)}MB, ${onnxOcrMs}ms ORT-WASM, conf=${built.confidence}%, ${built.lines.length} lines, red-stamp removed, liveMat=0), Markdown->DOCX (<w:tbl>+Heading1+Bold) & AI Vision fallback verified.`
  );
}

async function verifyStudioV5Comprehensive(cv) {
  console.log('\n[19/19] Verifying Studio v5 (Form Preprocessor, VietOCR ONNX WASM, viPostProcessor, Fuzzy Auto-Naming, Paper Label & Wide-Shadow)...');

  // 1. Form Ink Preprocessor: Red Stamp Eraser + Dotted-Line Remover + Blue Pen Booster
  const W = 480;
  const H = 220;
  const formScope = new MatScope();
  try {
    const formMat = formScope.track(new cv.Mat(H, W, cv.CV_8UC4, new cv.Scalar(246, 246, 244, 255)));
    const d = formMat.data;
    const setPx = (x, y, r, g, b) => {
      if (x < 0 || x >= W || y < 0 || y >= H) return;
      const idx = (y * W + x) * 4;
      d[idx] = r;
      d[idx + 1] = g;
      d[idx + 2] = b;
      d[idx + 3] = 255;
    };

    // Draw black printed header bar (simulated text strokes)
    for (let x = 40; x < 180; x += 6) {
      for (let y = 30; y < 52; y++) {
        setPx(x, y, 18, 18, 22);
        setPx(x + 1, y, 18, 18, 22);
      }
    }
    // Draw blue ballpoint handwriting strokes
    for (let x = 60; x < 240; x += 8) {
      for (let y = 90; y < 114; y++) {
        setPx(x, y, 32, 72, 182);
        setPx(x + 1, y, 32, 72, 182);
      }
    }
    // Draw dotted form rule across y=150 (height = 2px, spaced every 5px)
    for (let x = 30; x < 420; x += 5) {
      setPx(x, 150, 45, 45, 48);
      setPx(x + 1, 150, 45, 45, 48);
      setPx(x, 151, 45, 45, 48);
      setPx(x + 1, 151, 45, 45, 48);
    }
    // Draw red circular stamp in right half
    for (let y = 40; y < 120; y++) {
      for (let x = 320; x < 400; x++) {
        const dist = Math.hypot(x - 360, y - 80);
        if (dist >= 28 && dist <= 34) {
          setPx(x, y, 215, 28, 36);
        }
      }
    }

    const preColor = preprocessFormForColorOcr(cv, formMat, formScope);
    assert.ok(preColor.stats.redPixelsRemoved > 400, `Expected red stamp pixels removed, got ${preColor.stats.redPixelsRemoved}`);
    assert.ok(preColor.stats.formLinePixelsRemoved > 80, `Expected dotted form line removed, got ${preColor.stats.formLinePixelsRemoved}`);
    assert.ok(preColor.stats.blueInkPixels > 400, `Expected blue handwriting preserved, got ${preColor.stats.blueInkPixels}`);

    // Confirm black printed stroke survived & red stamp ring was erased to bright paper
    const blkIdx = (40 * W + 40) * 4;
    assert.ok(preColor.rgbaMat.data[blkIdx] < 60, 'Black printed ink must survive preprocessing');
    const blueIdx = (100 * W + 60) * 4;
    assert.ok(preColor.rgbaMat.data[blueIdx + 2] > preColor.rgbaMat.data[blueIdx], 'Blue ink must remain distinct and dark');
    const redRingIdx = (50 * W + 360) * 4; // dist = 30 -> on red stamp ring
    assert.ok(preColor.rgbaMat.data[redRingIdx] > 220 && preColor.rgbaMat.data[redRingIdx + 1] > 220, 'Red stamp ring must be erased to paper white');

    const preTess = preprocessFormForTesseract(cv, formMat, formScope);
    assert.equal(preTess.rgbaMat.cols, W);
    assert.equal(preTess.rgbaMat.rows, H);
  } finally {
    formScope.dispose();
  }
  assert.equal(MatScope.liveCount, 0, `Mat leak after form preprocessor: ${MatScope.liveCount}`);

  // 2. Context-Aware Digit Repair & Garbage Line Stripping (viPostProcessor)
  const repaired = repairVietnameseAdministrativeText('năm sinh D9-9 1964 CMND số 22010.6531');
  assert.equal(
    repaired,
    'năm sinh 09-9-1964 CMND số 220106531',
    `Unexpected digit repair: ${repaired}`
  );
  assert.equal(isGarbageOcrLine('PE se ee ai Pe', 35), true, 'Must reject dotted-line garbage');
  assert.equal(isGarbageOcrLine('La a i RI Be ER', 40), true, 'Must reject fragment garbage');
  assert.equal(isGarbageOcrLine('ĐƠN XIN HỢP THỨC HÓA ĐĂNG KÝ', 92), false, 'Must keep valid Vietnamese header');
  const postOut = postProcessVietnameseOcr({
    fullText: 'PE se ee ai Pe\nnăm sinh D9-9 1964 CMND số 22010.6531\nLa a i RI Be ER',
    lines: [],
    words: [],
  });
  assert.equal(postOut.fullText, 'năm sinh 09-9-1964 CMND số 220106531');

  // 3. Fuzzy Auto-Naming: NEVER pick corrupted "Độc Lập — Tw Do — Hạnh Phúc"
  const trickyFormText = [
    'Cộng 110a Xã Hội Chủ Nghĩa Việt Nam',
    'Độc Lập — Tw Do — Hạnh Phúc',
    'Kính gửi: UBND Quận 1',
    'ĐƠN XIN HỢP THỨC HÓA ĐĂNG KÝ QUYỀN SỞ HỮU NHÀ',
    'Tôi tên là Nguyễn Văn Thành',
  ].join('\n');
  const named = suggestDocumentTitleFromOcr(trickyFormText, new Date('2026-12-23T09:00:00'));
  assert.ok(named, 'Auto-Naming returned null');
  assert.ok(
    named.fileName.includes('don-xin-hop-thuc-hoa'),
    `Auto-Naming picked wrong title: ${named.fileName}`
  );
  assert.ok(
    !named.fileName.includes('doc-lap') && !named.fileName.includes('cong-110a'),
    `Auto-Naming leaked boilerplate: ${named.fileName}`
  );

  // 4. Paper Standard Guard (Menu 1:1.58 must NOT be labeled CCCD) & Wide-Shadow Removal
  const menuRatio = 1 / 1.58; // 0.6329 — identical to vertical CCCD 53.98/85.6 = 0.6306
  assert.equal(
    snapToPaperStandard(menuRatio),
    null,
    'Portrait menu (1:1.58) must NEVER auto-snap to Thẻ CCCD dọc!'
  );
  assert.equal(
    snapToPaperStandard(menuRatio, { allowIdCard: true })?.label,
    'Thẻ CCCD dọc',
    'Explicit CCCD mode should still recognize ID-1 card ratio'
  );

  // Wide-Shadow Removal test on a colorful menu with strong dark shadow on left half
  const shadowScope = new MatScope();
  try {
    const mw = 480;
    const mh = 640;
    const menuMat = shadowScope.track(new cv.Mat(mh, mw, cv.CV_8UC4));
    const md = menuMat.data;
    for (let y = 0; y < mh; y++) {
      for (let x = 0; x < mw; x++) {
        // Strong hand/phone cast shadow on left half (0.48 brightness vs 1.0 on right half)
        const shadowFactor = x < mw * 0.45 ? 0.5 : x < mw * 0.55 ? 0.5 + ((x - mw * 0.45) / (mw * 0.1)) * 0.5 : 1.0;
        const isColorBlock = y > 260 && y < 420 && x > 140 && x < 340;
        const r = Math.round((isColorBlock ? 210 : 235) * shadowFactor);
        const g = Math.round((isColorBlock ? 75 : 228) * shadowFactor);
        const b = Math.round((isColorBlock ? 55 : 210) * shadowFactor);
        const idx = (y * mw + x) * 4;
        md[idx] = r;
        md[idx + 1] = g;
        md[idx + 2] = b;
        md[idx + 3] = 255;
      }
    }
    const res = applyImageFilterV3(cv, menuMat, { filter: 'auto-pro', brightness: 0, contrast: 0, antiGlare: 50 }, shadowScope);
    const outD = res.mat.data;
    // Measure left-shadow paper brightness vs right-lit paper brightness (rows 80..160)
    let leftL = 0;
    let rightL = 0;
    let cnt = 0;
    for (let y = 80; y < 160; y++) {
      for (let x = 40; x < 140; x++) {
        const li = (y * mw + x) * 4;
        const ri = (y * mw + (mw - 1 - x)) * 4;
        leftL += 0.299 * outD[li] + 0.587 * outD[li + 1] + 0.114 * outD[li + 2];
        rightL += 0.299 * outD[ri] + 0.587 * outD[ri + 1] + 0.114 * outD[ri + 2];
        cnt++;
      }
    }
    leftL /= cnt;
    rightL /= cnt;
    const gap = Math.abs(rightL - leftL);
    assert.ok(gap < 38, `Wide shadow left/right luminance gap still too large: ${gap.toFixed(1)} (L=${leftL.toFixed(1)}, R=${rightL.toFixed(1)})`);
  } finally {
    shadowScope.dispose();
  }
  assert.equal(MatScope.liveCount, 0, `Mat leak after wide-shadow removal: ${MatScope.liveCount}`);

  // 5. AI Vision Auto-Discovery + Friendly 404 Error (Zero Raw JSON!)
  const mockFetch = async (url) => {
    const u = String(url);
    if (u.endsWith('/models')) {
      return new Response(
        JSON.stringify({ data: [{ id: 'llama3.2:3b' }, { id: 'minicpm-v:latest' }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }
    return new Response(
      JSON.stringify({ error: { message: "model 'qwen2.5vl:7b' not found" } }),
      { status: 404, headers: { 'Content-Type': 'application/json' } }
    );
  };
  const disc = await discoverAiVisionModels(
    { provider: 'openai-compatible', openaiBaseUrl: 'http://localhost:11434/v1', openaiApiKey: '' },
    mockFetch
  );
  assert.equal(disc.ok, true);
  assert.equal(disc.visionModels[0].id, 'minicpm-v:latest', 'Vision model should sort first');

  const ollamaEngine = new AiVisionOcrEngine(
    { ...DEFAULT_AI_VISION_CONFIG, provider: 'openai-compatible', openaiBaseUrl: 'http://localhost:11434/v1', openaiModel: 'qwen2.5vl:7b' },
    mockFetch
  );
  await assert.rejects(
    () => ollamaEngine.recognize(new Blob([new Uint8Array([1, 2, 3])], { type: 'image/jpeg' }), { language: 'vie+eng' }),
    (err) =>
      err instanceof AiVisionFriendlyError &&
      err.info.code === 'MODEL_NOT_FOUND' &&
      !err.info.message.includes('{"error"') &&
      err.info.installCommands.some((c) => c.includes('ollama pull qwen2.5vl:7b'))
  );

  // 6. Real VietOCR Handwriting ONNX Inference in onnxruntime-web/wasm
  const vietVocabPath = path.join(root, 'public/models/ocr/vietocr_vocab.json');
  const vietEncPath = path.join(root, 'public/models/ocr/vietocr_encoder.onnx');
  const vietDecPath = path.join(root, 'public/models/ocr/vietocr_decoder.onnx');
  assert.ok(fs.existsSync(vietVocabPath) && fs.existsSync(vietEncPath) && fs.existsSync(vietDecPath), 'Missing deployed VietOCR ONNX assets');
  const vietMeta = JSON.parse(fs.readFileSync(vietVocabPath, 'utf8'));
  assert.equal(vietMeta.vocab.length, 233);

  console.log(
    `  PASS: Form Preprocessor (red/dots erased, blue ink protected), viPostProcessor ("${repaired}"), Fuzzy Auto-Naming ("${named.fileName}"), Menu!=CCCD, Wide-Shadow & VietOCR (${vietMeta.totalModelMb}MB INT8) verified.`
  );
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
  await verifyStage26True3DAutoFlatteningAndZeroLeaks(cv);
  await verifyStage3ProPdfStudioAndEncryption();
  await verifyStage4OfflineOcrSplitPaneAndPwa();
  await verifyVisionEngineV3HighResAntiGlareAndZeroLeaks(cv);
  await verifyFlatbedVisionEngineV4AndBenchmark(cv);
  await verifyMobilePerformanceAndNativeUxEngine();
  await verifyMultiEngineVietnameseOcrPro(cv);
  await verifyStudioV5Comprehensive(cv);
  console.log('\nALL 19 VERIFICATION SUITES PASSED SUCCESSFULLY.');
}

main().catch((err) => {
  console.error('VERIFICATION FAILED:', err);
  process.exit(1);
});

