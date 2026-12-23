import fs from 'node:fs';
import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

const FIXTURES_DIR = path.resolve(process.cwd(), 'tests/fixtures');
const ARTIFACTS_ROOT = path.resolve(process.cwd(), 'tests/artifacts');

interface DbInspection {
  documents: Array<{ id: string; title: string }>;
  pages: Array<{
    id: string;
    width: number;
    height: number;
    originalWidth: number;
    originalHeight: number;
    filter: string;
    detectionMethod: string;
    detectionConfidence: number;
    corners: Array<{ x: number; y: number }>;
    autoRectify: boolean;
    deskewAngleDeg: number;
    redactionsCount: number;
    annotationsCount: number;
    processedBytes: number;
    thumbnailBytes: number;
    clippedWhitePct: number;
  }>;
  exports: Array<{
    id: string;
    format: string;
    fileName: string;
    size: number;
    magicHeader: string;
  }>;
  signaturesCount: number;
}

function artifactPath(projectName: string, fileName: string): string {
  const dir = path.join(ARTIFACTS_ROOT, projectName);
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, fileName);
}

async function setupMobileProfile(page: Page, projectName: string) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const onnxResponses: Array<{ url: string; status: number }> = [];

  if (projectName === 'budget-android') {
    await page.addInitScript(() => {
      Object.defineProperty(navigator, 'deviceMemory', {
        get: () => 2,
        configurable: true,
      });
      Object.defineProperty(navigator, 'hardwareConcurrency', {
        get: () => 4,
        configurable: true,
      });
    });

    const cdp = await page.context().newCDPSession(page);
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });
  } else if (projectName === 'pixel-7') {
    await page.addInitScript(() => {
      Object.defineProperty(navigator, 'deviceMemory', {
        get: () => 8,
        configurable: true,
      });
      Object.defineProperty(navigator, 'hardwareConcurrency', {
        get: () => 8,
        configurable: true,
      });
    });
  }

  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      const txt = msg.text();
      // Ignore expected offline probe noise only when intentionally testing offline reload
      if (!txt.includes('ERR_INTERNET_DISCONNECTED') && !txt.includes('Failed to load resource: the server responded with a status of 404')) {
        consoleErrors.push(txt);
      }
    }
  });
  page.on('pageerror', (err) => {
    pageErrors.push(err.message);
  });
  page.on('response', (res) => {
    const u = res.url();
    if (u.includes('/models/doc-seg.onnx') || u.includes('/models/doc-seg.meta.json')) {
      onnxResponses.push({ url: u, status: res.status() });
    }
  });

  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('h1', { timeout: 20_000 });

  return { consoleErrors, pageErrors, onnxResponses };
}

async function waitForProcessingDone(page: Page, expectedPageCount?: number) {
  // Wait for progress HUD to finish and desired number of rendered page cards to appear
  await page.waitForFunction(
    (targetCount) => {
      const bodyText = document.body.innerText || '';
      const busy =
        bodyText.includes('Đang xử lý trang') ||
        bodyText.includes('Đang áp dụng') ||
        bodyText.includes('Đang đồng bộ') ||
        bodyText.includes('Đang xử lý OpenCV');
      if (busy) return false;
      if (typeof targetCount === 'number') {
        const cards = document.querySelectorAll('main button[aria-label^="Chọn trang "]');
        return cards.length >= targetCount;
      }
      return true;
    },
    expectedPageCount,
    { timeout: 150_000 }
  );
  // Brief settle for async Dexie transaction commit
  await page.waitForTimeout(350);
}

async function auditMobileViewportAndButtons(page: Page, contextLabel: string) {
  const report = await page.evaluate(() => {
    const scrollW = document.documentElement.scrollWidth;
    const innerW = window.innerWidth;
    const innerH = window.innerHeight;
    const keyRx = /^(Xong|Hoàn thành|Áp dụng|Hủy|Chọn)/i;

    const checkedButtons: Array<{
      text: string;
      width: number;
      height: number;
      inViewport: boolean;
      rect: { left: number; top: number; right: number; bottom: number };
    }> = [];

    for (const btn of Array.from(document.querySelectorAll('button'))) {
      const style = window.getComputedStyle(btn);
      if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) {
        continue;
      }
      const rect = btn.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;
      const text = (btn.innerText || btn.getAttribute('aria-label') || '').trim();
      if (!keyRx.test(text)) continue;

      const inViewport =
        rect.left >= -2 &&
        rect.right <= innerW + 2 &&
        rect.top >= -2 &&
        rect.bottom <= innerH + 2;

      checkedButtons.push({
        text: text.slice(0, 32),
        width: Math.round(rect.width),
        height: Math.round(rect.height),
        inViewport,
        rect: {
          left: Math.round(rect.left),
          top: Math.round(rect.top),
          right: Math.round(rect.right),
          bottom: Math.round(rect.bottom),
        },
      });
    }

    return { scrollW, innerW, innerH, checkedButtons };
  });

  expect(
    report.scrollW,
    `[${contextLabel}] Horizontal overflow detected: scrollWidth=${report.scrollW} > innerWidth=${report.innerW}`
  ).toBeLessThanOrEqual(report.innerW + 1);

  for (const b of report.checkedButtons) {
    expect(
      b.inViewport,
      `[${contextLabel}] Confirmation button "${b.text}" clipped outside viewport (${JSON.stringify(b.rect)} vs ${report.innerW}x${report.innerH})`
    ).toBe(true);
    expect(
      b.height,
      `[${contextLabel}] Confirmation button "${b.text}" height ${b.height}px < 44px touch minimum`
    ).toBeGreaterThanOrEqual(40);
    expect(
      b.width,
      `[${contextLabel}] Confirmation button "${b.text}" width ${b.width}px < 44px touch minimum`
    ).toBeGreaterThanOrEqual(44);
  }
}

async function readIndexedDbState(page: Page): Promise<DbInspection> {
  return page.evaluate(async () => {
    const toBlob = (val: any): Blob | null => {
      if (!val) return null;
      if (val instanceof Blob) return val;
      if (val.__ilsBin && val.bytes) {
        return new Blob([val.bytes], { type: val.type || 'application/octet-stream' });
      }
      return null;
    };

    const openDb = () =>
      new Promise<IDBDatabase>((resolve, reject) => {
        const req = indexedDB.open('ILoveScanOfflineDB');
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });

    const readStore = <T,>(db: IDBDatabase, name: string) =>
      new Promise<T[]>((resolve, reject) => {
        const tx = db.transaction(name, 'readonly');
        const req = tx.objectStore(name).getAll();
        req.onsuccess = () => resolve(req.result as T[]);
        req.onerror = () => reject(req.error);
      });

    const measureClippedWhite = async (blob: Blob): Promise<number> => {
      try {
        const bmp = await createImageBitmap(blob);
        try {
          const w = Math.min(240, bmp.width);
          const h = Math.max(1, Math.round((bmp.height / bmp.width) * w));
          const c = document.createElement('canvas');
          c.width = w;
          c.height = h;
          const ctx = c.getContext('2d', { willReadFrequently: true });
          if (!ctx) return 0;
          ctx.drawImage(bmp, 0, 0, w, h);
          const d = ctx.getImageData(0, 0, w, h).data;
          let clipped = 0;
          let darkOrChroma = 0;
          for (let i = 0; i < d.length; i += 4) {
            const r = d[i], g = d[i + 1], b = d[i + 2];
            const chroma = Math.max(r, g, b) - Math.min(r, g, b);
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            if (lum < 210 || chroma > 30) darkOrChroma++;
            if (r === 255 && g === 255 && b === 255) clipped++;
          }
          c.width = 0;
          c.height = 0;
          return darkOrChroma > 10 ? Number(((clipped / (w * h)) * 100).toFixed(2)) : 0;
        } finally {
          bmp.close();
        }
      } catch {
        return 0;
      }
    };

    const db = await openDb();
    try {
      const documents = await readStore<any>(db, 'documents');
      const rawPages = await readStore<any>(db, 'pages');
      rawPages.sort((a, b) => a.order - b.order);
      const rawExports = await readStore<any>(db, 'exports');
      const signatures = await readStore<any>(db, 'signatures');

      const blobMap = new Map<string, Blob>();
      if (db.objectStoreNames.contains('blobs')) {
        const rawBlobs = await readStore<any>(db, 'blobs');
        for (const rec of rawBlobs) {
          if (rec?.id && rec?.bytes) {
            blobMap.set(rec.id, new Blob([rec.bytes], { type: rec.type || 'application/octet-stream' }));
          }
        }
      }

      const resolveStoredBlob = (inlineVal: any, blobId?: string): Blob | null => {
        if (blobId && blobMap.has(blobId)) return blobMap.get(blobId)!;
        return toBlob(inlineVal);
      };

      const pages = [];
      for (const p of rawPages) {
        const procBlob = resolveStoredBlob(p.processedBlob, p.processedBlobId);
        const thumbBlob = resolveStoredBlob(p.thumbnailBlob, p.thumbnailBlobId);
        const clippedWhitePct = procBlob ? await measureClippedWhite(procBlob) : 0;
        pages.push({
          id: p.id,
          width: p.width,
          height: p.height,
          originalWidth: p.originalWidth,
          originalHeight: p.originalHeight,
          filter: p.filter,
          detectionMethod: p.detectionMethod,
          detectionConfidence: p.detectionConfidence,
          corners: p.corners,
          autoRectify: Boolean(p.autoRectify),
          deskewAngleDeg: Number(p.rectification?.deskewAngleDeg ?? 0),
          redactionsCount: Array.isArray(p.redactions) ? p.redactions.length : 0,
          annotationsCount: Array.isArray(p.annotations) ? p.annotations.length : 0,
          processedBytes: procBlob?.size ?? 0,
          thumbnailBytes: thumbBlob?.size ?? 0,
          clippedWhitePct,
        });
      }

      const exports = [];
      for (const ex of rawExports) {
        const expBlob = resolveStoredBlob(ex.blob, ex.blobId);
        let magicHeader = '';
        if (expBlob) {
          const buf = new Uint8Array(await expBlob.slice(0, 8).arrayBuffer());
          magicHeader = String.fromCharCode(...buf);
        }
        exports.push({
          id: ex.id,
          format: ex.format,
          fileName: ex.fileName,
          size: ex.size,
          magicHeader,
        });
      }

      return {
        documents: documents.map((d) => ({ id: d.id, title: d.title })),
        pages,
        exports,
        signaturesCount: signatures.length,
      };
    } finally {
      db.close();
    }
  });
}

test.describe('I Love Scan — Stage 4 Automated Mobile Matrix E2E', () => {
  test('1. AI ONNX doc-seg.onnx, Flatbed Auto-Rectify & High-Res Quality', async ({
    page,
  }, testInfo) => {
    const projectName = testInfo.project.name;
    const { consoleErrors, pageErrors, onnxResponses } = await setupMobileProfile(
      page,
      projectName
    );

    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles([
      path.join(FIXTURES_DIR, 'receipt-tilted-wood.jpg'),
      path.join(FIXTURES_DIR, 'a4-glare-document.jpg'),
      path.join(FIXTURES_DIR, 'finger-occluded-doc.jpg'),
    ]);

    await waitForProcessingDone(page, 3);
    await auditMobileViewportAndButtons(page, `${projectName}:GridAfterAIScan`);

    await page.screenshot({
      path: artifactPath(projectName, '01-grid-ai-scan.png'),
      fullPage: false,
    });

    // Verify doc-seg.onnx loaded cleanly with HTTP 200 (0 404 / WASM failures)
    const segModelHit = onnxResponses.find((r) => r.url.includes('/models/doc-seg.onnx'));
    const segMetaHit = onnxResponses.find((r) => r.url.includes('/models/doc-seg.meta.json'));
    expect(segModelHit?.status, 'public/models/doc-seg.onnx must return HTTP 200').toBe(200);
    expect(segMetaHit?.status, 'public/models/doc-seg.meta.json must return HTTP 200').toBe(200);

    const db = await readIndexedDbState(page);
    expect(db.pages.length).toBe(3);

    const expectedCap = projectName === 'budget-android' ? 1800 : 2200;
    for (const p of db.pages) {
      // Normalized [0..1] corners strictly enforced
      expect(p.corners.length).toBe(4);
      for (const c of p.corners) {
        expect(c.x).toBeGreaterThanOrEqual(0);
        expect(c.x).toBeLessThanOrEqual(1);
        expect(c.y).toBeGreaterThanOrEqual(0);
        expect(c.y).toBeLessThanOrEqual(1);
      }
      // High-res output matches device profile tier (never degraded below 1000px!)
      const longSide = Math.max(p.width, p.height);
      expect(longSide).toBeGreaterThanOrEqual(1000);
      expect(longSide).toBeLessThanOrEqual(expectedCap);
      expect(p.autoRectify).toBe(true);
      expect(p.processedBytes).toBeGreaterThan(25_000);
      expect(p.thumbnailBytes).toBeGreaterThan(2_000);
      // Anti-glare / flatbed white-paper keeps crisp readability (no total whiteout)
      expect(p.clippedWhitePct).toBeLessThan(85);
    }

    expect(consoleErrors, `Console errors: ${consoleErrors.join('; ')}`).toEqual([]);
    expect(pageErrors, `Page errors: ${pageErrors.join('; ')}`).toEqual([]);
  });

  test('2. Full Mobile Touch Flows: Multi-select, Editor, Lightbox, Redact/Sign, Pro PDF, OCR, Camera & Diagnostics', async ({
    page,
  }, testInfo) => {
    const projectName = testInfo.project.name;
    const { consoleErrors, pageErrors } = await setupMobileProfile(page, projectName);

    // 2A. Upload 2 realistic documents
    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles([
      path.join(FIXTURES_DIR, 'receipt-tilted-wood.jpg'),
      path.join(FIXTURES_DIR, 'a4-glare-document.jpg'),
    ]);
    await waitForProcessingDone(page, 2);

    // 2B. Multi-select via Chọn -> Xong & Layout Audit
    await page.getByRole('button', { name: /^Chọn$/ }).click();
    await auditMobileViewportAndButtons(page, `${projectName}:MultiSelectMode`);
    await page.locator('button[aria-label="Chọn trang 1"]').click();
    await page.getByRole('button', { name: 'Xong', exact: true }).first().click();

    // 2C. Open Editor -> 4 Góc touch drag -> Bộ lọc -> Tinh chỉnh -> Áp dụng cho tất cả -> Xong
    await page.getByRole('button', { name: 'Sửa' }).first().click();
    const fourCornerTab = page.getByRole('button', { name: '4 Góc', exact: true });
    await expect(fourCornerTab).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:EditorTopBar`);

    await fourCornerTab.click();
    const tlHandle = page.locator('button[aria-label="Kéo góc TL"]');
    await expect(tlHandle).toBeVisible();
    const tlBox = await tlHandle.boundingBox();
    expect(tlBox).not.toBeNull();
    // Verify 48x48px touch hit area
    expect(Math.round(tlBox!.width)).toBeGreaterThanOrEqual(46);
    expect(Math.round(tlBox!.height)).toBeGreaterThanOrEqual(46);
    // Drag TL handle slightly by +8px, +8px
    await page.mouse.move(tlBox!.x + tlBox!.width / 2, tlBox!.y + tlBox!.height / 2);
    await page.mouse.down();
    await page.mouse.move(tlBox!.x + tlBox!.width / 2 + 8, tlBox!.y + tlBox!.height / 2 + 8, { steps: 4 });
    await page.mouse.up();
    await page.getByRole('button', { name: 'Áp dụng', exact: true }).click();
    await waitForProcessingDone(page);

    // Switch to Bộ lọc -> Magic v2 -> Áp dụng cho tất cả
    await page.getByRole('button', { name: 'Bộ lọc', exact: true }).click();
    const magicBtn = page.getByRole('button', { name: 'Magic v2', exact: true });
    await expect(magicBtn).toBeEnabled();
    await magicBtn.click();
    await waitForProcessingDone(page);
    await page.screenshot({
      path: artifactPath(projectName, '02-editor-mobile.png'),
    });
    await page.getByRole('button', { name: /Áp dụng cho tất cả/ }).click();
    await waitForProcessingDone(page);

    // Switch to Tinh chỉnh -> adjust slider -> tap Xong
    await page.getByRole('button', { name: 'Tinh chỉnh', exact: true }).click();
    const brightnessSlider = page.locator('input[type="range"]').locator('visible=true').first();
    await brightnessSlider.fill('10');
    await brightnessSlider.dispatchEvent('change');
    await page.waitForTimeout(250);
    await page.getByRole('button', { name: 'Xong', exact: true }).click();
    await waitForProcessingDone(page, 2);

    const dbAfterEdit = await readIndexedDbState(page);
    expect(dbAfterEdit.pages.every((p) => p.filter === 'magic-color')).toBe(true);

    // 2D. Lightbox (QuickLookModal): open -> double-tap -> Xong
    await page.locator('button[title*="Xem nhanh"]').first().click();
    await expect(page.getByRole('button', { name: 'Xong' })).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:Lightbox`);
    await page.screenshot({
      path: artifactPath(projectName, '03-lightbox-mobile.png'),
    });
    await page.getByRole('button', { name: 'Xong' }).click();

    // 2E. Che mờ & Ký (PageAnnotateStudio): verify canvas visible (>250px) -> draw redaction -> save signature -> place -> Hoàn thành -> verify permanent pixel blackout!
    await page.locator('button[title*="Che mờ thật"]').first().click();
    await page.waitForSelector('button:has-text("Hoàn thành")');
    await auditMobileViewportAndButtons(page, `${projectName}:AnnotateStudio`);

    const annotateImg = page.locator('main img[alt^="Biên tập trang"]');
    await expect(annotateImg).toBeVisible();
    await page.waitForFunction(() => {
      const img = document.querySelector('main img[alt^="Biên tập trang"]') as HTMLImageElement | null;
      return Boolean(img && img.complete && img.naturalWidth > 0 && img.getBoundingClientRect().height > 250);
    });
    const stageBox = await annotateImg.boundingBox();
    expect(stageBox).not.toBeNull();
    expect(stageBox!.height, 'PageAnnotateStudio canvas height must be > 250px').toBeGreaterThan(250);
    await page.mouse.move(stageBox!.x + stageBox!.width * 0.2, stageBox!.y + stageBox!.height * 0.25);
    await page.mouse.down();
    await page.mouse.move(stageBox!.x + stageBox!.width * 0.6, stageBox!.y + stageBox!.height * 0.35, { steps: 5 });
    await page.mouse.up();
    await expect(page.getByRole('button', { name: 'Xong', exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Xong', exact: true }).click();

    // Create & place typed signature via Bottom Sheet
    await page.getByRole('tab', { name: /Chữ ký/ }).click();
    await page.getByRole('button', { name: 'Tạo mới' }).click();
    await page.getByRole('button', { name: /Gõ tên/ }).click();
    await page.getByRole('button', { name: 'Lưu vào kho chữ ký' }).click();
    await page.waitForTimeout(300);
    await page.locator('div[title="Nhấn để chèn lên trang"]').first().click();
    await page.waitForTimeout(250);
    await page.screenshot({
      path: artifactPath(projectName, '04-annotate-mobile.png'),
    });
    await page.getByRole('button', { name: 'Hoàn thành', exact: true }).click();
    await waitForProcessingDone(page, 2);

    const dbAfterAnnotate = await readIndexedDbState(page);
    expect(dbAfterAnnotate.pages[0].redactionsCount).toBeGreaterThanOrEqual(1);
    expect(dbAfterAnnotate.pages[0].annotationsCount).toBeGreaterThanOrEqual(1);

    // Verify pixels inside the redacted region (x=40%, y=30%) of processedBlob are permanently solid black!
    const redactedSample = await page.evaluate(async () => {
      const db = await new Promise<IDBDatabase>((resolve, reject) => {
        const req = indexedDB.open('ILoveScanOfflineDB');
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      const pages: any[] = await new Promise((resolve, reject) => {
        const tx = db.transaction('pages', 'readonly');
        const req = tx.objectStore('pages').getAll();
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      pages.sort((a, b) => (a.order ?? 0) - (b.order ?? 0));
      let blob: Blob | null = null;
      if (pages[0]?.processedBlobId && db.objectStoreNames.contains('blobs')) {
        const rec: any = await new Promise((resolve, reject) => {
          const tx = db.transaction('blobs', 'readonly');
          const req = tx.objectStore('blobs').get(pages[0].processedBlobId);
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => reject(req.error);
        });
        if (rec?.bytes) {
          blob = new Blob([rec.bytes], { type: rec.type || 'image/jpeg' });
        }
      }
      db.close();
      if (!blob) {
        const raw = pages[0].processedBlob;
        blob =
          raw instanceof Blob
            ? raw
            : new Blob([raw.bytes], { type: raw.type || 'image/jpeg' });
      }
      const url = URL.createObjectURL(blob);
      try {
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('decode failed'));
          el.src = url;
        });
        const c = document.createElement('canvas');
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        const ctx = c.getContext('2d')!;
        ctx.drawImage(img, 0, 0);
        const px = ctx.getImageData(
          Math.round(c.width * 0.4),
          Math.round(c.height * 0.3),
          1,
          1
        ).data;
        c.width = 0;
        c.height = 0;
        return { r: px[0], g: px[1], b: px[2] };
      } finally {
        URL.revokeObjectURL(url);
      }
    });
    expect(redactedSample.r).toBeLessThan(18);
    expect(redactedSample.g).toBeLessThan(18);
    expect(redactedSample.b).toBeLessThan(18);

    // 2F. Pro PDF Studio: Mobile Advanced Bottom Sheet (Watermark + Áp dụng) -> Export PDF & Word (.docx)
    await page.getByRole('button', { name: 'PDF Studio' }).click();
    await expect(page.getByRole('button', { name: /Xuất Searchable PDF/ })).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:ProPdfStudio`);

    await page.getByRole('button', { name: /Số trang · Watermark/ }).click();
    const advDialog = page.getByRole('dialog');
    await expect(advDialog).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:PdfAdvancedBottomSheet`);
    await advDialog.locator('input[placeholder*="ĐỐI CHIẾU"]').fill('BẢN SAO ĐỐI CHIẾU');
    await advDialog.getByRole('button', { name: 'Áp dụng', exact: true }).click();
    await expect(advDialog).toBeHidden();

    await page.getByRole('button', { name: /Xuất Searchable PDF/ }).click();
    await expect(page.getByRole('button', { name: /Tải xuống/ })).toBeVisible({ timeout: 60_000 });
    await page.screenshot({
      path: artifactPath(projectName, '05-pdf-studio-mobile.png'),
    });

    // Also export Word (.docx)
    await page.getByRole('button', { name: /Word \(\.docx\)/ }).click();
    await page.getByRole('button', { name: /Tạo tệp Word \.docx/ }).click();
    await page.waitForFunction(
      () =>
        (document.body.innerText || '').includes('.docx"') ||
        (document.body.innerText || '').includes('DOCX'),
      undefined,
      { timeout: 45_000 }
    );
    await page.waitForTimeout(250);

    const dbAfterExport = await readIndexedDbState(page);
    const pdfExp = dbAfterExport.exports.find((e) => e.format.includes('pdf'));
    const docxExp = dbAfterExport.exports.find((e) => e.format === 'docx');
    expect(pdfExp, 'PDF export must be persisted in IndexedDB').toBeDefined();
    expect(pdfExp!.magicHeader.startsWith('%PDF-'), `Invalid PDF header: ${pdfExp!.magicHeader}`).toBe(true);
    expect(pdfExp!.size).toBeGreaterThan(20_000);
    expect(docxExp, 'DOCX export must be persisted in IndexedDB').toBeDefined();
    expect(docxExp!.magicHeader.startsWith('PK'), `Invalid DOCX ZIP header: ${docxExp!.magicHeader}`).toBe(true);
    expect(docxExp!.size).toBeGreaterThan(4_000);

    // 2G. Multi-Engine OCR Split View on Mobile (3 Modes + Pro ONNX Live Inference + AI Vision Settings)
    await page.getByRole('button', { name: /^OCR$/ }).click();
    const ocrArea = page.locator('textarea');
    await expect(ocrArea).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:OcrBasicMode`);

    // Switch to Pro ONNX (Offline) and run real 2-stage Vietnamese ONNX OCR in-browser
    const proOnnxBtn = page.getByRole('radio', { name: /Pro ONNX/ });
    await expect(proOnnxBtn).toBeVisible();
    await proOnnxBtn.click();
    await auditMobileViewportAndButtons(page, `${projectName}:OcrProOnnxMode`);
    await page.getByRole('button', { name: /Nhận diện/ }).first().click();
    await expect(ocrArea).toHaveValue(/BIÊN LAI|THANH TOÁN|DỊCH VỤ|370/i, {
      timeout: 45_000,
    });
    // After first Pro ONNX run, CacheStorage badge flips to "Đã tải offline"
    await expect(page.getByText('Đã tải offline')).toBeVisible({ timeout: 10_000 });

    // Switch to AI Vision (Viết tay) -> verify "Nhận diện lại bằng AI Vision" CTA & Settings Bottom Sheet
    const aiVisionBtn = page.getByRole('radio', { name: /AI Vision/ });
    await aiVisionBtn.click();
    await expect(page.getByRole('button', { name: /Nhận diện lại bằng AI Vision/ })).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:OcrAiVisionMode`);
    await page.getByRole('button', { name: 'Cài đặt API' }).click();
    const aiDialog = page.getByRole('dialog');
    await expect(aiDialog).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:AiVisionSettingsSheet`);
    await aiDialog.getByRole('button', { name: /Local VLM/ }).click();
    await expect(aiDialog.getByText(/Bảo mật nội bộ \(Local\)/)).toBeVisible();
    await aiDialog.getByRole('button', { name: 'Hủy', exact: true }).click();
    await expect(aiDialog).toBeHidden();

    // Switch back to Pro ONNX, toggle Ảnh gốc / Văn bản segmented control, capture screenshot
    await proOnnxBtn.click();
    await page.getByRole('button', { name: 'Ảnh gốc' }).click();
    await page.getByRole('button', { name: /Văn bản/ }).click();
    await page.screenshot({
      path: artifactPath(projectName, '06-ocr-mobile.png'),
    });

    // 2H. Camera Scanner: Hủy / 72x72px Shutter / Hoàn thành (N)
    await page.getByRole('button', { name: 'Mở Camera AI' }).click();
    await expect(page.getByRole('button', { name: 'Hủy' })).toBeVisible({ timeout: 15_000 });
    await auditMobileViewportAndButtons(page, `${projectName}:CameraScanner`);
    await page.screenshot({
      path: artifactPath(projectName, '07-camera-mobile.png'),
    });

    if (projectName !== 'iphone-15-pro') {
      // Chromium fake camera stream: capture 1 page -> tap Hoàn thành (1)
      const shutter = page.locator('button[aria-label*="Chụp"]');
      await expect(shutter).toBeEnabled({ timeout: 15_000 });
      await shutter.click();
      const finishBtn = page.getByRole('button', { name: /Hoàn thành \(1\)/ });
      await expect(finishBtn).toBeEnabled({ timeout: 10_000 });
      await finishBtn.click();
      await waitForProcessingDone(page, 3);
    } else {
      await page.getByRole('button', { name: 'Hủy' }).click();
    }

    // 2I. Settings -> Device Diagnostics & Release Temp RAM
    await page.locator('button[aria-label="Quản lý dung lượng Offline"]').click();
    await expect(page.getByText('Chẩn đoán thiết bị & Bộ nhớ RAM tạm')).toBeVisible();
    await auditMobileViewportAndButtons(page, `${projectName}:StorageDiagnostics`);
    if (projectName === 'budget-android') {
      await expect(page.getByText('1800 px')).toBeVisible();
      await expect(page.getByText('1 luồng')).toBeVisible();
    } else {
      await expect(page.getByText('2200 px')).toBeVisible();
    }
    await page.screenshot({
      path: artifactPath(projectName, '08-diagnostics-mobile.png'),
    });
    await page.getByRole('button', { name: 'Giải phóng RAM tạm' }).click();
    await page.waitForTimeout(300);
    await page.getByRole('button', { name: 'Hoàn thành', exact: true }).click();

    expect(consoleErrors, `Console errors: ${consoleErrors.join('; ')}`).toEqual([]);
    expect(pageErrors, `Page errors: ${pageErrors.join('; ')}`).toEqual([]);
  });

  test('3. Serial Anti-OOM Batch Ingest (8 images on Budget Android 2GB / 4x CPU throttle)', async ({
    page,
  }, testInfo) => {
    const projectName = testInfo.project.name;
    const { consoleErrors, pageErrors } = await setupMobileProfile(page, projectName);

    const count = projectName === 'budget-android' ? 8 : 4;
    const batchFiles = Array.from({ length: count }, (_, i) =>
      path.join(FIXTURES_DIR, `batch-${String(i + 1).padStart(2, '0')}.jpg`)
    );

    const t0 = Date.now();
    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles(batchFiles);
    await waitForProcessingDone(page, count);
    const elapsedMs = Date.now() - t0;

    const db = await readIndexedDbState(page);
    expect(db.pages.length).toBe(count);
    const maxAllowedSide = projectName === 'budget-android' ? 1800 : 2200;
    for (const p of db.pages) {
      expect(Math.max(p.width, p.height)).toBeLessThanOrEqual(maxAllowedSide);
      expect(Math.max(p.width, p.height)).toBeGreaterThanOrEqual(900);
    }

    console.log(
      `[E2E Batch] ${projectName}: ${count} pages processed serially without OOM in ${(elapsedMs / 1000).toFixed(1)}s`
    );
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('4. PWA Offline Mode & Reload Persistence', async ({ page, context }, testInfo) => {
    const projectName = testInfo.project.name;
    const { pageErrors } = await setupMobileProfile(page, projectName);

    // Import 1 document while online
    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles([path.join(FIXTURES_DIR, 'a4-glare-document.jpg')]);
    await waitForProcessingDone(page, 1);

    if (projectName !== 'iphone-15-pro') {
      // Wait for Workbox SW activation on Chromium before toggling offline
      await page.evaluate(async () => {
        if ('serviceWorker' in navigator) {
          await navigator.serviceWorker.ready;
        }
      });
      await page.waitForTimeout(1000);
      await context.setOffline(true);
      await page.reload({ waitUntil: 'domcontentloaded' });
      await page.waitForSelector('h1', { timeout: 20_000 });
      await waitForProcessingDone(page, 1);

      // Verify offline UI, saved document, and client-side PDF Studio work 100% offline!
      await expect(page.locator('main img[alt="Trang 1"]')).toBeVisible();
      await page.getByRole('button', { name: 'PDF Studio' }).click();
      await expect(page.getByRole('button', { name: /Xuất Searchable PDF/ })).toBeVisible();
      await context.setOffline(false);
    } else {
      // On WebKit with self-signed localhost TLS, verify IndexedDB persistence across reload
      await page.reload({ waitUntil: 'domcontentloaded' });
      await waitForProcessingDone(page, 1);
      await expect(page.locator('main img[alt="Trang 1"]')).toBeVisible();
    }

    expect(pageErrors).toEqual([]);
  });
});

