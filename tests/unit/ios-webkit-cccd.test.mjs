import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { BlobManager } from '../../src/services/blobManager.ts';
import {
  formatVietnameseError,
  isBlobNotFoundError,
  isMemoryError,
  isQuotaExceededError,
} from '../../src/utils/errorMessages.ts';
import { cloneToDetachedBlob, readBlobBytes } from '../../src/utils/imageDecode.ts';
import { applyImageFilterV3 } from '../../src/core/imageFilters.ts';
import { MatScope } from '../../src/workers/vision/cvTypes.ts';
import { executeSinglePassGeometry } from '../../src/workers/vision/singlePassWarp.ts';
import {
  CCCD_A4_HEIGHT,
  CCCD_A4_WIDTH,
  CCCD_CARD_HEIGHT,
  CCCD_CARD_WIDTH,
  ISO_ID1_ASPECT_RATIO,
  composeCccdA4FromMats,
} from '../../src/workers/vision/cccdComposer.ts';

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

function makeSyntheticCardMat(cv, width, height, variant) {
  const mat = new cv.Mat(height, width, cv.CV_8UC4);
  const d = mat.data;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const nx = x / width;
      const ny = y / height;
      const insideCard = nx >= 0.1 && nx <= 0.9 && ny >= 0.14 && ny <= 0.86;
      let r = 38;
      let g = 32;
      let b = 28;
      if (insideCard) {
        if (variant === 'front') {
          // Light cyan-cream CCCD front with red emblem on top-left and blue photo box on left
          r = 228;
          g = 240;
          b = 246;
          if (nx >= 0.14 && nx <= 0.34 && ny >= 0.35 && ny <= 0.78) {
            r = 45;
            g = 95;
            b = 185;
          } else if (nx >= 0.16 && nx <= 0.28 && ny >= 0.19 && ny <= 0.31) {
            r = 210;
            g = 38;
            b = 42;
          } else if (nx >= 0.4 && nx <= 0.85 && ny >= 0.25 && ny <= 0.75 && y % 16 < 4) {
            r = 24;
            g = 34;
            b = 58;
          }
        } else {
          // Warm ivory CCCD back with dark MRZ stripes at bottom and green chip/QR block top-right
          r = 244;
          g = 242;
          b = 228;
          if (nx >= 0.65 && nx <= 0.86 && ny >= 0.2 && ny <= 0.48) {
            r = 32;
            g = 128;
            b = 72;
          } else if (nx >= 0.15 && nx <= 0.85 && ny >= 0.62 && ny <= 0.8 && y % 12 < 5) {
            r = 20;
            g = 20;
            b = 24;
          }
        }
      }
      d[idx] = r;
      d[idx + 1] = g;
      d[idx + 2] = b;
      d[idx + 3] = 255;
    }
  }
  return mat;
}

function meanAbsDiffRgba(matA, matB) {
  assert.equal(matA.cols, matB.cols);
  assert.equal(matA.rows, matB.rows);
  const a = matA.data;
  const b = matB.data;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < a.length; i += 4) {
    sum += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
    count += 3;
  }
  return sum / Math.max(1, count);
}

let cachedCv = null;
async function getCv() {
  if (!cachedCv) cachedCv = await loadRealOpenCv();
  return cachedCv;
}

test('1. BlobManager caches ObjectURLs by blobId with zero premature revocation across tab switches & zero leaks on delete/unload', async () => {
  const createdUrls = new Set();
  const revokedUrls = new Set();
  let seq = 0;
  const origCreate = URL.createObjectURL;
  const origRevoke = URL.revokeObjectURL;

  URL.createObjectURL = () => {
    const u = `blob:https://ilovescan.test/${++seq}`;
    createdUrls.add(u);
    return u;
  };
  URL.revokeObjectURL = (u) => {
    revokedUrls.add(u);
  };

  try {
    const manager = new BlobManager();
    const idbBacking = new Map();

    const makeBytes = (fill) => new Uint8Array(64).fill(fill);
    const bOrig = new Blob([makeBytes(11)], { type: 'image/jpeg' });
    const bProc = new Blob([makeBytes(22)], { type: 'image/jpeg' });
    const bFront = new Blob([makeBytes(33)], { type: 'image/jpeg' });
    const bBack = new Blob([makeBytes(44)], { type: 'image/jpeg' });

    idbBacking.set('blob_orig_1', new Uint8Array(await bOrig.arrayBuffer()));
    idbBacking.set('blob_proc_1', new Uint8Array(await bProc.arrayBuffer()));
    idbBacking.set('blob_cccd_front', new Uint8Array(await bFront.arrayBuffer()));
    idbBacking.set('blob_cccd_back', new Uint8Array(await bBack.arrayBuffer()));

    manager.setPersistentLoader(async (blobId) => {
      const bytes = idbBacking.get(blobId);
      return bytes ? new Blob([bytes.slice()], { type: 'image/jpeg' }) : null;
    });

    manager.registerBlob('blob_orig_1', bOrig);
    manager.registerBlob('blob_proc_1', bProc);
    manager.registerBlob('blob_cccd_front', bFront);
    manager.registerBlob('blob_cccd_back', bBack);

    const firstOrig = manager.acquireUrl(bOrig);
    const firstFront = manager.acquireUrl(bFront, 'blob_cccd_front');
    const firstBack = manager.acquireUrl(bBack, 'blob_cccd_back');
    const firstProc = manager.acquireUrl(bProc);

    assert.equal(firstOrig.persistent, true);
    assert.equal(firstFront.persistent, true);
    assert.equal(firstBack.persistent, true);
    assert.equal(firstProc.persistent, true);

    // Simulate 100 rapid tab switches (4 Góc <-> Bộ lọc <-> Tinh chỉnh <-> Xoay, Mặt trước <-> Mặt sau <-> A4)
    for (let i = 0; i < 100; i++) {
      assert.equal(manager.acquireUrl(bOrig).url, firstOrig.url);
      assert.equal(manager.acquireUrl(bFront, 'blob_cccd_front').url, firstFront.url);
      assert.equal(manager.acquireUrl(bBack, 'blob_cccd_back').url, firstBack.url);
      assert.equal(manager.acquireUrl(bProc).url, firstProc.url);
    }

    assert.equal(revokedUrls.size, 0, 'Tab switches must NEVER revoke cached blobId ObjectURLs');
    assert.equal(manager.getStats().activeUrls, 4);
    assert.equal(manager.getStats().totalCreated, 4);
    assert.equal(manager.getStats().totalRevoked, 0);

    // Simulate iOS Safari background purge -> self-healing recoverObjectUrl from IndexedDB bytes
    const recoveredFrontUrl = await manager.recoverObjectUrl('blob_cccd_front');
    assert.ok(recoveredFrontUrl && recoveredFrontUrl !== firstFront.url);
    assert.equal(revokedUrls.has(firstFront.url), true);
    assert.equal(manager.getStats().activeUrls, 4);

    // Simulate genuine deletion of page 1 (revoke only page 1's blobs, keep CCCD blobs intact)
    manager.revokeBlobIds(['blob_orig_1', 'blob_proc_1']);
    assert.equal(revokedUrls.has(firstOrig.url), true);
    assert.equal(revokedUrls.has(firstProc.url), true);
    assert.equal(revokedUrls.has(recoveredFrontUrl), false);
    assert.equal(revokedUrls.has(firstBack.url), false);
    assert.equal(manager.getStats().activeUrls, 2);

    // Ephemeral untracked blob release works cleanly
    const ephemeralBlob = new Blob([makeBytes(99)], { type: 'image/png' });
    const eph = manager.acquireUrl(ephemeralBlob);
    assert.equal(eph.persistent, false);
    manager.releaseEphemeralUrl(eph.url);
    assert.equal(revokedUrls.has(eph.url), true);

    // Full session unload revokes everything with zero leaks
    manager.revokeAll();
    const finalStats = manager.getStats();
    assert.equal(finalStats.activeUrls, 0);
    assert.equal(finalStats.cachedBlobs, 0);
    assert.equal(finalStats.totalCreated, finalStats.totalRevoked);
    assert.equal(createdUrls.size, revokedUrls.size);
  } finally {
    URL.createObjectURL = origCreate;
    URL.revokeObjectURL = origRevoke;
  }
});

test('2. Detached Blob copying & Vietnamese WebKit error translation never leak raw English NotFoundError', async () => {
  const srcBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4, 5, 6]);
  const srcBlob = new Blob([srcBytes], { type: 'image/jpeg' });
  const { blob: detached, bytes } = await cloneToDetachedBlob(srcBlob, 'image/jpeg');
  assert.notEqual(detached, srcBlob);
  assert.equal(detached.size, srcBytes.length);

  // Mutate original typed array -> detached blob must remain immutable
  srcBytes.fill(0);
  const reread = await readBlobBytes(detached);
  assert.deepEqual(Array.from(reread), [0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4, 5, 6]);
  assert.deepEqual(Array.from(bytes), [0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4, 5, 6]);

  // Verify raw WebKit NotFoundError classification & localization
  const webkitNotFound = new DOMException('The object can not be found here.', 'NotFoundError');
  assert.equal(isBlobNotFoundError(webkitNotFound), true);
  const viMsg = formatVietnameseError(webkitNotFound, 'Áp bộ lọc thất bại');
  assert.ok(viMsg.includes('Áp bộ lọc thất bại'));
  assert.ok(viMsg.includes('Thử lại'));
  assert.ok(!/The object can not be found here/i.test(viMsg));
  assert.ok(!/NotFoundError/i.test(viMsg));

  const quotaErr = new DOMException('Quota exceeded', 'QuotaExceededError');
  assert.equal(isQuotaExceededError(quotaErr), true);
  assert.ok(formatVietnameseError(quotaErr).includes('Bộ nhớ cục bộ'));

  const oomErr = new Error('RuntimeError: memory access out of bounds');
  assert.equal(isMemoryError(oomErr), true);
  assert.ok(formatVietnameseError(oomErr).includes('RAM'));
});

test('3. Dual-Side CCCD: independent Front 4-corner edit leaves Back corners & pixels untouched, exact ISO ID-1 ratio & A4 1556x2200', async () => {
  const cv = await getCv();
  const scope = new MatScope();
  try {
    const frontSrc = scope.track(makeSyntheticCardMat(cv, 640, 440, 'front'));
    const backSrc = scope.track(makeSyntheticCardMat(cv, 640, 440, 'back'));

    const frontCornersA = [
      { x: 0.1, y: 0.14 },
      { x: 0.9, y: 0.14 },
      { x: 0.9, y: 0.86 },
      { x: 0.1, y: 0.86 },
    ];
    const backCornersA = [
      { x: 0.1, y: 0.14 },
      { x: 0.9, y: 0.14 },
      { x: 0.9, y: 0.86 },
      { x: 0.1, y: 0.86 },
    ];
    const backCornersSnapshot = JSON.stringify(backCornersA);

    const baseSideOpts = {
      rotation: 0,
      filter: 'auto-pro',
      brightness: 0,
      contrast: 0,
      antiGlare: 0,
      autoRectify: true,
    };

    const resA = composeCccdA4FromMats(
      cv,
      frontSrc,
      { ...baseSideOpts, corners: frontCornersA },
      backSrc,
      { ...baseSideOpts, corners: backCornersA },
      { pageWidth: CCCD_A4_WIDTH, pageHeight: CCCD_A4_HEIGHT, pageRotation: 0 },
      scope
    );

    // Exact A4 portrait & ISO ID-1 card slot dimensions
    assert.equal(resA.width, 1556);
    assert.equal(resA.height, 2200);
    assert.equal(resA.cardWidth, CCCD_CARD_WIDTH);
    assert.equal(resA.cardHeight, CCCD_CARD_HEIGHT);
    const actualCardRatio = resA.frontCardMat.cols / resA.frontCardMat.rows;
    assert.ok(
      Math.abs(actualCardRatio - ISO_ID1_ASPECT_RATIO) < 0.003,
      `ISO ID-1 ratio mismatch: got ${actualCardRatio.toFixed(4)}, expected ${ISO_ID1_ASPECT_RATIO.toFixed(4)}`
    );

    // Modify ONLY Front 4 corners (tight skewed crop inside front card)
    const frontCornersB = [
      { x: 0.22, y: 0.22 },
      { x: 0.86, y: 0.18 },
      { x: 0.84, y: 0.82 },
      { x: 0.16, y: 0.80 },
    ];

    const resB = composeCccdA4FromMats(
      cv,
      frontSrc,
      { ...baseSideOpts, corners: frontCornersB },
      backSrc,
      { ...baseSideOpts, corners: backCornersA },
      { pageWidth: CCCD_A4_WIDTH, pageHeight: CCCD_A4_HEIGHT, pageRotation: 0 },
      scope
    );

    assert.equal(JSON.stringify(backCornersA), backCornersSnapshot, 'Back corners must stay unchanged');
    const frontDiff = meanAbsDiffRgba(resA.frontCardMat, resB.frontCardMat);
    const backDiff = meanAbsDiffRgba(resA.backCardMat, resB.backCardMat);
    assert.ok(frontDiff > 5, `Editing front corners should visibly change front warp (diff=${frontDiff.toFixed(2)})`);
    assert.equal(backDiff, 0, `Editing front corners must NOT affect back warp (diff=${backDiff})`);

    // Now rotate ONLY Back 180° & crop Back independently -> Front stays bit-for-bit identical
    const backCornersB = [
      { x: 0.15, y: 0.18 },
      { x: 0.85, y: 0.20 },
      { x: 0.88, y: 0.82 },
      { x: 0.14, y: 0.84 },
    ];
    const resC = composeCccdA4FromMats(
      cv,
      frontSrc,
      { ...baseSideOpts, corners: frontCornersB },
      backSrc,
      { ...baseSideOpts, corners: backCornersB, rotation: 180 },
      { pageWidth: CCCD_A4_WIDTH, pageHeight: CCCD_A4_HEIGHT, pageRotation: 0 },
      scope
    );

    assert.equal(meanAbsDiffRgba(resB.frontCardMat, resC.frontCardMat), 0, 'Editing back side must NOT change front side');
    assert.ok(meanAbsDiffRgba(resB.backCardMat, resC.backCardMat) > 5, 'Editing back side must update back warp');
    assert.equal(resC.width, 1556);
    assert.equal(resC.height, 2200);
  } finally {
    scope.dispose();
  }
  assert.equal(MatScope.liveCount, 0, `OpenCV cv.Mat leak detected: liveCount=${MatScope.liveCount}`);
});

test('4. All 5 filters, batch apply-to-all, 90° rotation & auto-flatten work cleanly on both Standard and 2-Side CCCD pages with zero cv.Mat leaks', async () => {
  const cv = await getCv();
  const filters = ['auto-pro', 'magic-color', 'document-bw', 'grayscale', 'original'];
  const fullQuad = [
    { x: 0.1, y: 0.14 },
    { x: 0.9, y: 0.14 },
    { x: 0.9, y: 0.86 },
    { x: 0.1, y: 0.86 },
  ];

  const scope = new MatScope();
  try {
    const stdSrc = scope.track(makeSyntheticCardMat(cv, 600, 820, 'front'));
    const frontSrc = scope.track(makeSyntheticCardMat(cv, 640, 440, 'front'));
    const backSrc = scope.track(makeSyntheticCardMat(cv, 640, 440, 'back'));

    // 4A. Standard page: every filter + 90° rotation + autoRectify true/false
    let stdPortraitDims = null;
    for (const filter of filters) {
      const geo = executeSinglePassGeometry(
        cv,
        stdSrc,
        fullQuad,
        { maxLongEdge: 1200, autoRectify: filter !== 'original', userRotation: 0 },
        scope
      );
      const out = applyImageFilterV3(
        cv,
        geo.mat,
        { filter, brightness: 4, contrast: 6, antiGlare: 10 },
        scope
      ).mat;
      assert.ok(out.cols >= 200 && out.rows >= 200);
      if (filter === 'grayscale' || filter === 'document-bw') {
        // Check grayscale/B&W neutrality (Lab->RGB with antiGlare=10 allows <=2 LSB rounding)
        const d = out.data;
        let maxChroma = 0;
        for (let i = 0; i < d.length; i += 64) {
          maxChroma = Math.max(maxChroma, Math.max(d[i], d[i + 1], d[i + 2]) - Math.min(d[i], d[i + 1], d[i + 2]));
        }
        assert.ok(maxChroma <= 2, `${filter} output must remain monochrome (maxChroma=${maxChroma})`);
      }
      if (!stdPortraitDims) stdPortraitDims = { w: out.cols, h: out.rows };
    }

    // Standard page 90° rotation swaps aspect ratio cleanly
    const geoRot90 = executeSinglePassGeometry(
      cv,
      stdSrc,
      fullQuad,
      { maxLongEdge: 1200, autoRectify: false, userRotation: 90 },
      scope
    );
    const geoRot0 = executeSinglePassGeometry(
      cv,
      stdSrc,
      fullQuad,
      { maxLongEdge: 1200, autoRectify: false, userRotation: 0 },
      scope
    );
    assert.equal(geoRot90.mat.cols, geoRot0.mat.rows);
    assert.equal(geoRot90.mat.rows, geoRot0.mat.cols);

    // 4B. Dual-side CCCD page: apply every filter across both sides ("Áp dụng cho tất cả") + sheet 90° rotation + autoRectify toggle
    for (const filter of filters) {
      const sideOpts = {
        corners: fullQuad,
        rotation: 0,
        filter,
        brightness: 0,
        contrast: 0,
        antiGlare: 0,
        autoRectify: filter !== 'original',
      };
      const composed = composeCccdA4FromMats(
        cv,
        frontSrc,
        sideOpts,
        backSrc,
        sideOpts,
        { pageWidth: CCCD_A4_WIDTH, pageHeight: CCCD_A4_HEIGHT, pageRotation: 0 },
        scope
      );
      assert.equal(composed.width, 1556);
      assert.equal(composed.height, 2200);
      if (filter === 'grayscale' || filter === 'document-bw') {
        const d = composed.frontCardMat.data;
        let maxChroma = 0;
        for (let i = 0; i < d.length; i += 64) {
          maxChroma = Math.max(maxChroma, Math.max(d[i], d[i + 1], d[i + 2]) - Math.min(d[i], d[i + 1], d[i + 2]));
        }
        assert.ok(maxChroma <= 2, `CCCD ${filter} card must be monochrome (maxChroma=${maxChroma})`);
      }
    }

    // Sheet-level 90° rotation on CCCD swaps 1556x2200 -> 2200x1556
    const rotSheet = composeCccdA4FromMats(
      cv,
      frontSrc,
      { corners: fullQuad, rotation: 0, filter: 'magic-color', brightness: 0, contrast: 0, antiGlare: 0, autoRectify: true },
      backSrc,
      { corners: fullQuad, rotation: 90, filter: 'auto-pro', brightness: 0, contrast: 0, antiGlare: 0, autoRectify: false },
      { pageWidth: CCCD_A4_WIDTH, pageHeight: CCCD_A4_HEIGHT, pageRotation: 90 },
      scope
    );
    assert.equal(rotSheet.width, 2200);
    assert.equal(rotSheet.height, 1556);
  } finally {
    scope.dispose();
  }
  assert.equal(MatScope.liveCount, 0, `OpenCV cv.Mat leak after filter/rotate matrix: liveCount=${MatScope.liveCount}`);
});

test('5. WebKit/iOS Safari detector routes away from flaky Worker OffscreenCanvas while preserving Chrome fast path', async () => {
  const { isWebKitBrowser, supportsReliableWorkerOffscreenCanvas } = await import(
    '../../src/utils/imageDecode.ts'
  );
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  try {
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        userAgent:
          'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1',
        maxTouchPoints: 5,
      },
    });
    assert.equal(isWebKitBrowser(), true);
    assert.equal(supportsReliableWorkerOffscreenCanvas(), false);

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        userAgent:
          'Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36',
        maxTouchPoints: 5,
      },
    });
    assert.equal(isWebKitBrowser(), false);
  } finally {
    if (origNavDesc) {
      Object.defineProperty(globalThis, 'navigator', origNavDesc);
    }
  }
});
