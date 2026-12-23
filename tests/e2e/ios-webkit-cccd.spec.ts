import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

const FIXTURES_DIR = path.resolve(process.cwd(), 'tests/fixtures');

interface BrokenImgInfo {
  alt: string;
  src: string;
  complete: boolean;
  naturalWidth: number;
  naturalHeight: number;
}

async function waitForBusyDone(page: Page, expectedPageCards?: number) {
  await page.waitForFunction(
    (targetCards) => {
      const txt = document.body.innerText || '';
      const busy =
        txt.includes('Đang xử lý trang') ||
        txt.includes('Đang xử lý OpenCV') ||
        txt.includes('Đang áp dụng') ||
        txt.includes('Đang đồng bộ') ||
        txt.includes('Đang ghép 2 mặt CCCD') ||
        txt.includes('Đang xoay') ||
        txt.includes('Đang dò 4 góc');
      if (busy) return false;
      if (typeof targetCards === 'number') {
        const cards = document.querySelectorAll('main button[aria-label^="Chọn trang "]');
        return cards.length >= targetCards;
      }
      return true;
    },
    expectedPageCards,
    { timeout: 120_000 }
  );
  await page.waitForTimeout(300);
}

/**
 * Verifies every visible <img> on screen finished decoding with naturalWidth > 0
 * (zero broken `?` images, zero alt-text fallback placeholders) and no raw WebKit
 * `The object can not be found here` / `NotFoundError` leaked into the UI.
 */
async function assertNoBrokenImagesOrNotFoundText(page: Page, label: string) {
  await page
    .waitForFunction(
      () => {
        const imgs = Array.from(document.querySelectorAll('img')).filter((img) => {
          const style = window.getComputedStyle(img);
          const rect = img.getBoundingClientRect();
          return (
            style.display !== 'none' &&
            style.visibility !== 'hidden' &&
            rect.width > 0 &&
            rect.height > 0
          );
        });
        return imgs.every((img) => img.complete && img.naturalWidth > 0);
      },
      undefined,
      { timeout: 15_000 }
    )
    .catch(() => {
      // Let detailed assertion below report exact broken <img> metadata
    });

  const audit = await page.evaluate(() => {
    const broken: BrokenImgInfo[] = [];
    let visibleCount = 0;
    for (const img of Array.from(document.querySelectorAll('img'))) {
      const style = window.getComputedStyle(img);
      const rect = img.getBoundingClientRect();
      if (
        style.display === 'none' ||
        style.visibility === 'hidden' ||
        rect.width === 0 ||
        rect.height === 0
      ) {
        continue;
      }
      visibleCount += 1;
      if (!img.complete || img.naturalWidth === 0) {
        broken.push({
          alt: img.alt,
          src: img.src.slice(0, 80),
          complete: img.complete,
          naturalWidth: img.naturalWidth,
          naturalHeight: img.naturalHeight,
        });
      }
    }
    const bodyText = document.body.innerText || '';
    const hasRawNotFound =
      /the object can not be found here/i.test(bodyText) || /\bNotFoundError\b/.test(bodyText);
    return { visibleCount, broken, hasRawNotFound };
  });

  expect(
    audit.hasRawNotFound,
    `[${label}] Raw WebKit NotFoundError surfaced in UI text!`
  ).toBe(false);
  expect(
    audit.broken,
    `[${label}] Broken <img> detected (naturalWidth === 0): ${JSON.stringify(audit.broken)}`
  ).toEqual([]);
  expect(audit.visibleCount, `[${label}] Expected at least 1 visible decoded <img>`).toBeGreaterThan(
    0
  );
}

async function readDbPagesAndBlobs(page: Page) {
  return page.evaluate(async () => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open('ILoveScanOfflineDB');
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    try {
      const readAll = <T,>(store: string) =>
        new Promise<T[]>((resolve, reject) => {
          const tx = db.transaction(store, 'readonly');
          const req = tx.objectStore(store).getAll();
          req.onsuccess = () => resolve(req.result as T[]);
          req.onerror = () => reject(req.error);
        });
      const pages = (await readAll<any>('pages')).sort((a, b) => a.order - b.order);
      const blobs = db.objectStoreNames.contains('blobs') ? await readAll<any>('blobs') : [];
      const blobIds = new Set(blobs.map((b) => b.id));
      const exportsList = await readAll<any>('exports');
      const exportHeaders: Array<{ format: string; size: number; header: string }> = [];
      for (const ex of exportsList) {
        let bytes: Uint8Array | null = null;
        if (ex.blobId) {
          const rec = blobs.find((b) => b.id === ex.blobId);
          if (rec?.bytes) bytes = new Uint8Array(rec.bytes);
        } else if (ex.blob instanceof Blob) {
          bytes = new Uint8Array(await ex.blob.slice(0, 8).arrayBuffer());
        } else if (ex.blob?.bytes) {
          bytes = new Uint8Array(ex.blob.bytes);
        }
        exportHeaders.push({
          format: ex.format,
          size: ex.size,
          header: bytes ? String.fromCharCode(...bytes.slice(0, 5)) : '',
        });
      }
      return {
        blobCount: blobs.length,
        pages: pages.map((p) => ({
          id: p.id,
          pageKind: p.pageKind ?? 'standard',
          width: p.width,
          height: p.height,
          filter: p.filter,
          rotation: p.rotation,
          autoRectify: Boolean(p.autoRectify),
          hasOriginalBlob: Boolean(p.originalBlobId && blobIds.has(p.originalBlobId)),
          hasProcessedBlob: Boolean(p.processedBlobId && blobIds.has(p.processedBlobId)),
          cccd: p.cccd
            ? {
                frontCorners: p.cccd.front.corners,
                backCorners: p.cccd.back.corners,
                frontFilter: p.cccd.front.filter,
                backFilter: p.cccd.back.filter,
                hasFrontOrig: Boolean(
                  p.cccd.front.originalBlobId && blobIds.has(p.cccd.front.originalBlobId)
                ),
                hasBackOrig: Boolean(
                  p.cccd.back.originalBlobId && blobIds.has(p.cccd.back.originalBlobId)
                ),
              }
            : null,
        })),
        exports: exportHeaders,
      };
    } finally {
      db.close();
    }
  });
}

test.describe('iOS Safari / WebKit — Storage Resilience, Dual-Side CCCD 4-Corner & Mobile UX', () => {
  test('1. Full iPhone WebKit workflow: normal page + 2-side CCCD independent 4-corners, all filters, apply-to-all, rotate 90°, flatten, PDF, OCR & reload (0 errors, 0 broken imgs)', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        if (!txt.includes('Failed to load resource: the server responded with a status of 404')) {
          consoleErrors.push(txt);
        }
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    await page.goto('/', { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('h1', { timeout: 20_000 });

    // A. Ingest 3 pages (1 normal document + 2 photos to compose into a 2-side CCCD A4 page)
    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles([
      path.join(FIXTURES_DIR, 'a4-glare-document.jpg'),
      path.join(FIXTURES_DIR, 'receipt-tilted-wood.jpg'),
      path.join(FIXTURES_DIR, 'finger-occluded-doc.jpg'),
    ]);
    await waitForBusyDone(page, 3);
    await assertNoBrokenImagesOrNotFoundText(page, 'GalleryAfterIngest');

    // B. Enter selection mode -> assert NO duplicate "Xong" button!
    await page.getByRole('button', { name: /^Chọn$/ }).click();
    const xongCount = await page.getByRole('button', { name: 'Xong', exact: true }).count();
    expect(xongCount, 'Gallery selection mode must have ONLY ONE "Xong" button').toBe(1);

    // Select page 2 & page 3 -> tap "Ghép CCCD A4"
    await page.locator('button[aria-label="Chọn trang 2"]').click();
    await page.locator('button[aria-label="Chọn trang 3"]').click();
    const composeBtn = page.getByRole('button', { name: /Ghép CCCD A4/ });
    await expect(composeBtn).toBeVisible();
    await composeBtn.click();

    // Composing CCCD automatically opens the Editor with Mặt trước | Mặt sau | Trang ghép A4 switcher
    const switcher = page.getByRole('tablist', { name: 'Chế độ chỉnh sửa CCCD 2 mặt' });
    await expect(switcher).toBeVisible({ timeout: 60_000 });
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdEditorOpened');

    // Verify all 3 CCCD tabs exist
    const frontTab = switcher.getByRole('tab', { name: 'Mặt trước' });
    const backTab = switcher.getByRole('tab', { name: 'Mặt sau' });
    const sheetTab = switcher.getByRole('tab', { name: 'Trang ghép A4' });
    await expect(frontTab).toBeVisible();
    await expect(backTab).toBeVisible();
    await expect(sheetTab).toBeVisible();

    // C. Verify dedicated metadata strip does NOT overlap preview image, and opening Bộ lọc drawer does NOT clip image top
    await page.getByRole('button', { name: 'Bộ lọc', exact: true }).click();
    await page.waitForTimeout(250);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdFilterDrawerOpen');

    const layoutCheck = await page.evaluate(() => {
      const img = document.querySelector('main img') as HTMLImageElement | null;
      const metaSpan = Array.from(document.querySelectorAll('span')).find((s) =>
        (s.textContent || '').includes('1556×2200')
      );
      if (!img) return { ok: false, reason: 'no preview img' };
      const imgRect = img.getBoundingClientRect();
      const stage = img.closest('.canvas-dot-grid') as HTMLElement | null;
      const stageRect = stage ? stage.getBoundingClientRect() : null;
      const metaRect = metaSpan?.closest('div.shrink-0')?.getBoundingClientRect() ?? null;
      return {
        ok: true,
        imgTop: Math.round(imgRect.top),
        imgBottom: Math.round(imgRect.bottom),
        stageTop: stageRect ? Math.round(stageRect.top) : 0,
        stageBottom: stageRect ? Math.round(stageRect.bottom) : 0,
        metaBottom: metaRect ? Math.round(metaRect.bottom) : 0,
      };
    });
    expect(layoutCheck.ok).toBe(true);
    if (layoutCheck.metaBottom > 0) {
      expect(
        layoutCheck.metaBottom,
        `Metadata bar (bottom=${layoutCheck.metaBottom}) must NOT overlap preview image (top=${layoutCheck.imgTop})`
      ).toBeLessThanOrEqual(layoutCheck.imgTop + 2);
    }
    expect(
      layoutCheck.imgTop,
      `Preview image top (${layoutCheck.imgTop}) clipped above stage top (${layoutCheck.stageTop}) when mobile drawer open`
    ).toBeGreaterThanOrEqual(layoutCheck.stageTop - 2);
    expect(
      layoutCheck.imgBottom,
      `Preview image bottom (${layoutCheck.imgBottom}) clipped below stage bottom (${layoutCheck.stageBottom})`
    ).toBeLessThanOrEqual(layoutCheck.stageBottom + 2);

    // D. Switch to "4 Góc" -> verify original Front & Back images render validly (complete && naturalWidth > 0)
    await page.getByRole('button', { name: '4 Góc', exact: true }).click();
    await page.waitForTimeout(300);
    await assertNoBrokenImagesOrNotFoundText(page, 'Cccd4CornersFront');

    // Confirm Front original image is loaded and NOT broken
    const cropImg = page.locator('img[alt*="hiệu chỉnh 4 góc"]');
    await expect(cropImg).toBeVisible();
    const frontDims = await cropImg.evaluate((el: HTMLImageElement) => ({
      complete: el.complete,
      naturalWidth: el.naturalWidth,
      naturalHeight: el.naturalHeight,
    }));
    expect(frontDims.complete).toBe(true);
    expect(frontDims.naturalWidth).toBeGreaterThan(0);

    // Confirm corner handle touch target >= 44x44px and touch-action: none
    const tlHandle = page.locator('button[aria-label="Kéo góc TL"]');
    await expect(tlHandle).toBeVisible();
    const handleAudit = await tlHandle.evaluate((el) => {
      const r = el.getBoundingClientRect();
      const s = window.getComputedStyle(el);
      return { w: r.width, h: r.height, touchAction: s.touchAction };
    });
    expect(handleAudit.w).toBeGreaterThanOrEqual(44);
    expect(handleAudit.h).toBeGreaterThanOrEqual(44);
    expect(handleAudit.touchAction).toBe('none');

    // Drag Front TL corner inward & verify 2.5x magnifier loupe appears during drag!
    const tlBox = (await tlHandle.boundingBox())!;
    await page.mouse.move(tlBox.x + tlBox.width / 2, tlBox.y + tlBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(tlBox.x + tlBox.width / 2 + 24, tlBox.y + tlBox.height / 2 + 22, {
      steps: 5,
    });
    await expect(page.locator('[data-testid="corner-loupe"]')).toBeVisible();
    await page.mouse.up();

    // Switch to Mặt sau inside 4 Góc -> verify Back original image loads cleanly (naturalWidth > 0)
    await backTab.click();
    await page.waitForTimeout(300);
    await assertNoBrokenImagesOrNotFoundText(page, 'Cccd4CornersBack');
    const backDims = await cropImg.evaluate((el: HTMLImageElement) => ({
      complete: el.complete,
      naturalWidth: el.naturalWidth,
      naturalHeight: el.naturalHeight,
    }));
    expect(backDims.complete).toBe(true);
    expect(backDims.naturalWidth).toBeGreaterThan(0);

    // Drag Back BR corner inward independently & verify loupe appears
    const brHandle = page.locator('button[aria-label="Kéo góc BR"]');
    const brBox = (await brHandle.boundingBox())!;
    await page.mouse.move(brBox.x + brBox.width / 2, brBox.y + brBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(brBox.x + brBox.width / 2 - 22, brBox.y + brBox.height / 2 - 20, {
      steps: 5,
    });
    await expect(page.locator('[data-testid="corner-loupe"]')).toBeVisible();
    await page.mouse.up();

    // Tap "Áp dụng" -> warp Front & Back independently to ISO ID-1 & recompose A4 1556x2200
    await page.getByRole('button', { name: 'Áp dụng', exact: true }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdAfterApply4Corners');

    // Inspect IndexedDB: verify CCCD page is 1556x2200, keeps BOTH front & back originalBlobId,
    // and Front/Back corners were saved independently!
    const dbAfterCccdWarp = await readDbPagesAndBlobs(page);
    const cccdPage = dbAfterCccdWarp.pages.find((p) => p.pageKind === 'cccd');
    expect(cccdPage, 'CCCD page must exist in IndexedDB').toBeDefined();
    expect(cccdPage!.width).toBe(1556);
    expect(cccdPage!.height).toBe(2200);
    expect(cccdPage!.cccd?.hasFrontOrig).toBe(true);
    expect(cccdPage!.cccd?.hasBackOrig).toBe(true);
    expect(cccdPage!.cccd!.frontCorners[0].x).toBeGreaterThan(0.05);
    expect(cccdPage!.cccd!.backCorners[2].x).toBeLessThan(0.95);
    expect(JSON.stringify(cccdPage!.cccd!.frontCorners)).not.toBe(
      JSON.stringify(cccdPage!.cccd!.backCorners)
    );

    // E. Switch to "Bộ lọc" -> test EVERY filter on CCCD + "Áp dụng cho tất cả"
    await page.getByRole('button', { name: 'Bộ lọc', exact: true }).click();
    for (const filterLabel of ['Auto Pro', 'Magic v2', 'B&W', 'Thang xám', 'Gốc', 'Auto Pro']) {
      await page.getByRole('button', { name: filterLabel, exact: true }).click();
      await waitForBusyDone(page);
      await assertNoBrokenImagesOrNotFoundText(page, `CccdFilter:${filterLabel}`);
    }

    await page.getByRole('button', { name: /Áp dụng cho tất cả/ }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdApplyFilterToAll');

    // F. Switch to "Xoay" -> rotate +90° + toggle Phẳng off/on + rapid tab switching
    await sheetTab.click();
    await page.getByRole('button', { name: 'Xoay', exact: true }).click();
    await page.getByRole('button', { name: 'Phải 90°' }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdRotate90');

    const dbAfterRot = await readDbPagesAndBlobs(page);
    const rotCccd = dbAfterRot.pages.find((p) => p.pageKind === 'cccd')!;
    expect(rotCccd.width).toBe(2200);
    expect(rotCccd.height).toBe(1556);

    // Toggle Phẳng off and back on
    await page.getByRole('button', { name: /Phẳng:/ }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdFlattenToggle1');
    await page.getByRole('button', { name: /Phẳng:/ }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'CccdFlattenToggle2');

    // Rapidly switch across all 4 tabs (4 Góc -> Bộ lọc -> Tinh chỉnh -> Xoay) 3 cycles (WebKit URL stability test!)
    for (let cycle = 0; cycle < 3; cycle++) {
      await page.getByRole('button', { name: '4 Góc', exact: true }).click();
      await page.waitForTimeout(120);
      await page.getByRole('button', { name: 'Bộ lọc', exact: true }).click();
      await page.waitForTimeout(120);
      await page.getByRole('button', { name: 'Tinh chỉnh', exact: true }).click();
      await page.waitForTimeout(120);
      await page.getByRole('button', { name: 'Xoay', exact: true }).click();
      await page.waitForTimeout(120);
    }
    await assertNoBrokenImagesOrNotFoundText(page, 'AfterRapidTabSwitch');

    // Exit editor back to Gallery
    await page.getByRole('button', { name: 'Xong', exact: true }).click();
    await waitForBusyDone(page, 4);
    await assertNoBrokenImagesOrNotFoundText(page, 'GalleryAfterEditor');

    // G. Apply filter from Gallery bulk toolbar onto BOTH standard page (Trang 1) & CCCD page (Trang 4)
    await page.getByRole('button', { name: /^Chọn$/ }).click();
    await page.locator('button[aria-label="Chọn trang 1"]').click();
    await page.locator('button[aria-label="Chọn trang 4"]').click();
    await page.locator('button[title="Áp bộ lọc hàng loạt"]').click();
    await page.getByRole('button', { name: 'Magic Color v2', exact: true }).click();
    await waitForBusyDone(page, 4);
    await page.getByRole('button', { name: 'Xong', exact: true }).click();
    await assertNoBrokenImagesOrNotFoundText(page, 'GalleryAfterBulkFilter');

    // H. Reload WebKit page -> verify full IndexedDB persistence & 4 Góc original images survive reload!
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('h1', { timeout: 20_000 });
    await waitForBusyDone(page, 4);
    await assertNoBrokenImagesOrNotFoundText(page, 'GalleryAfterReload');

    // Re-open CCCD page (Trang 4) -> enter 4 Góc -> confirm BOTH Front & Back original images load cleanly!
    const editButtons = page.getByRole('button', { name: 'Sửa' });
    await editButtons.nth(3).click();
    await expect(
      page.getByRole('tablist', { name: 'Chế độ chỉnh sửa CCCD 2 mặt' })
    ).toBeVisible({ timeout: 20_000 });
    await page.getByRole('button', { name: '4 Góc', exact: true }).click();
    await page.waitForTimeout(250);
    await assertNoBrokenImagesOrNotFoundText(page, 'Cccd4CornersFrontAfterReload');
    await page.getByRole('tab', { name: 'Mặt sau' }).click();
    await page.waitForTimeout(250);
    await assertNoBrokenImagesOrNotFoundText(page, 'Cccd4CornersBackAfterReload');
    await page.getByRole('button', { name: 'Xong', exact: true }).click();
    await waitForBusyDone(page, 4);

    // I. PDF Export check (must include both normal pages & CCCD A4 page with valid %PDF- header)
    await page.getByRole('button', { name: 'PDF Studio' }).click();
    await expect(page.getByRole('button', { name: /Xuất Searchable PDF/ })).toBeVisible();
    await page.getByRole('button', { name: /Xuất Searchable PDF/ }).click();
    await expect(page.getByRole('button', { name: /Tải xuống/ })).toBeVisible({ timeout: 90_000 });

    const dbAfterPdf = await readDbPagesAndBlobs(page);
    const pdfRec = dbAfterPdf.exports.find((e) => e.format.includes('pdf'));
    expect(pdfRec, 'PDF export must be stored in IndexedDB').toBeDefined();
    expect(pdfRec!.header).toBe('%PDF-');
    expect(pdfRec!.size).toBeGreaterThan(25_000);

    // J. OCR verification (Pro ONNX offline on WebKit)
    await page.getByRole('button', { name: /^OCR$/ }).click();
    const proOnnxRadio = page.getByRole('radio', { name: /Pro ONNX/ });
    await expect(proOnnxRadio).toBeVisible();
    await proOnnxRadio.click();
    await page.getByRole('button', { name: /Nhận diện/ }).first().click();
    const ocrTextarea = page.locator('textarea');
    await expect(ocrTextarea).not.toHaveValue('', { timeout: 60_000 });
    await page.getByRole('button', { name: 'Ảnh gốc' }).click();
    await page.waitForTimeout(200);
    await assertNoBrokenImagesOrNotFoundText(page, 'OcrAfterRun');

    // K. Strict zero-error final assertions
    const notFoundErrors = consoleErrors.filter((e) =>
      /NotFoundError|The object can not be found here/i.test(e)
    );
    expect(notFoundErrors, `WebKit NotFoundError console errors: ${notFoundErrors.join('; ')}`).toEqual([]);
    expect(consoleErrors, `Unexpected console errors: ${consoleErrors.join('; ')}`).toEqual([]);
    expect(pageErrors, `Uncaught pageerrors: ${pageErrors.join('; ')}`).toEqual([]);
  });

  test('2. Legacy page missing originalBlobId auto-falls back to processedBlobId cleanly on WebKit (0 NotFoundError, 0 broken imgs)', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.goto('/', { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('h1', { timeout: 20_000 });

    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles([path.join(FIXTURES_DIR, 'receipt-tilted-wood.jpg')]);
    await waitForBusyDone(page, 1);

    // Deliberately strip originalBlobId & originalBlob from the stored page record to simulate legacy corruption
    await page.evaluate(async () => {
      const db = await new Promise<IDBDatabase>((resolve, reject) => {
        const req = indexedDB.open('ILoveScanOfflineDB');
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction('pages', 'readwrite');
        const store = tx.objectStore('pages');
        const getReq = store.getAll();
        getReq.onsuccess = () => {
          const pages = getReq.result as any[];
          for (const p of pages) {
            delete p.originalBlobId;
            delete p.originalBlob;
            store.put(p);
          }
        };
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      db.close();
    });

    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('h1', { timeout: 20_000 });
    await waitForBusyDone(page, 1);

    // Open editor -> 4 Góc -> Bộ lọc (B&W) -> Xoay (+90°): must fall back to processedBlobId cleanly!
    await page.getByRole('button', { name: 'Sửa' }).first().click();
    await page.getByRole('button', { name: '4 Góc', exact: true }).click();
    await page.waitForTimeout(250);
    await assertNoBrokenImagesOrNotFoundText(page, 'LegacyFallback4Corners');

    await page.getByRole('button', { name: 'Bộ lọc', exact: true }).click();
    await page.getByRole('button', { name: 'B&W', exact: true }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'LegacyFallbackFilter');

    await page.getByRole('button', { name: 'Xoay', exact: true }).click();
    await page.getByRole('button', { name: 'Phải 90°' }).click();
    await waitForBusyDone(page);
    await assertNoBrokenImagesOrNotFoundText(page, 'LegacyFallbackRotate');

    expect(consoleErrors, `Console errors: ${consoleErrors.join('; ')}`).toEqual([]);
    expect(pageErrors, `Page errors: ${pageErrors.join('; ')}`).toEqual([]);
  });
});
