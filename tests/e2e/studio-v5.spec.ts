import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const FIXTURES_DIR = path.resolve(process.cwd(), 'tests/fixtures');
const DESKTOP_ARTIFACTS_DIR = path.resolve(process.cwd(), 'tests/artifacts/desktop-chrome');

test.describe('Studio v5 — Desktop Redact/Sign Flatten & AI Vision Ollama Auto-Discovery E2E', () => {
  test('Desktop Redact/Sign renders visible canvas (>250px), flattens solid black redaction, and AI Vision handles Ollama 404 with model dropdown & clean Vietnamese guidance', async ({
    page,
  }) => {
    fs.mkdirSync(DESKTOP_ARTIFACTS_DIR, { recursive: true });
    const pageErrors: string[] = [];
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.setViewportSize({ width: 1280, height: 820 });

    const corsHeaders = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': '*',
    };

    // Mock local Ollama server: /v1/models returns 2 installed models (including 1 Vision model),
    // while /v1/chat/completions returns HTTP 404 for missing qwen2.5vl:7b!
    await page.route('http://localhost:11434/v1/models', async (route) => {
      if (route.request().method() === 'OPTIONS') {
        await route.fulfill({ status: 204, headers: corsHeaders });
        return;
      }
      await route.fulfill({
        status: 200,
        headers: corsHeaders,
        contentType: 'application/json',
        body: JSON.stringify({
          object: 'list',
          data: [
            { id: 'llama3.2:3b', object: 'model' },
            { id: 'minicpm-v:latest', object: 'model' },
          ],
        }),
      });
    });

    await page.route('http://localhost:11434/v1/chat/completions', async (route) => {
      if (route.request().method() === 'OPTIONS') {
        await route.fulfill({ status: 204, headers: corsHeaders });
        return;
      }
      await route.fulfill({
        status: 404,
        headers: corsHeaders,
        contentType: 'application/json',
        body: JSON.stringify({
          error: { message: "model 'qwen2.5vl:7b' not found", type: 'api_error' },
        }),
      });
    });

    await page.goto('/', { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('main');

    // 1. Upload realistic receipt image
    const fileInput = page.locator('input[type="file"][accept*="pdf"]');
    await fileInput.setInputFiles([path.join(FIXTURES_DIR, 'receipt-tilted-wood.jpg')]);
    await expect(page.locator('main button[aria-label^="Chọn trang "]').first()).toBeVisible({
      timeout: 30_000,
    });

    // 2. Open "Che mờ & Ký" on Desktop -> verify canvas image boundingBox().height > 250
    await page.locator('button[title*="Che mờ thật"]').first().click();
    const img = page.locator('main img[alt^="Biên tập trang"]');
    await expect(img).toBeVisible();
    await page.waitForFunction(() => {
      const el = document.querySelector('main img[alt^="Biên tập trang"]') as HTMLImageElement | null;
      return Boolean(el && el.complete && el.naturalWidth > 0 && el.getBoundingClientRect().height > 250);
    });
    const box = await img.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.height).toBeGreaterThan(250);

    // Draw blackout redaction box over [20%..60%, 25%..38%]
    await page.mouse.move(box!.x + box!.width * 0.2, box!.y + box!.height * 0.25);
    await page.mouse.down();
    await page.mouse.move(box!.x + box!.width * 0.6, box!.y + box!.height * 0.38, { steps: 6 });
    await page.mouse.up();
    await expect(page.getByRole('button', { name: 'Xong', exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Xong', exact: true }).click();

    // Switch to Signature tab -> create & place typed signature -> Hoàn thành
    await page.getByRole('tab', { name: /Chữ ký/ }).click();
    await page.getByRole('button', { name: 'Tạo mới' }).click();
    await page.getByRole('button', { name: /Gõ tên/ }).click();
    await page.getByRole('button', { name: 'Lưu vào kho chữ ký' }).click();
    await page.locator('div[title="Nhấn để chèn lên trang"]').first().click();
    await page.screenshot({
      path: path.join(DESKTOP_ARTIFACTS_DIR, '01-annotate-desktop.png'),
    });
    await page.getByRole('button', { name: 'Hoàn thành', exact: true }).click();

    // Verify returned to Grid & processedBlob pixel inside redaction is permanently black
    await expect(page.locator('main button[aria-label^="Chọn trang "]').first()).toBeVisible({
      timeout: 15_000,
    });
    const samplePx = await page.evaluate(async () => {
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
        blob = raw instanceof Blob ? raw : new Blob([raw.bytes], { type: raw.type || 'image/jpeg' });
      }
      const url = URL.createObjectURL(blob);
      try {
        const image = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('decode error'));
          el.src = url;
        });
        const c = document.createElement('canvas');
        c.width = image.naturalWidth;
        c.height = image.naturalHeight;
        const ctx = c.getContext('2d')!;
        ctx.drawImage(image, 0, 0);
        const px = ctx.getImageData(
          Math.round(c.width * 0.4),
          Math.round(c.height * 0.31),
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
    expect(samplePx.r).toBeLessThan(18);
    expect(samplePx.g).toBeLessThan(18);
    expect(samplePx.b).toBeLessThan(18);

    // 3. Open OCR -> switch to AI Vision -> configure Local Ollama -> test auto-discovery & 404 recovery
    await page.getByRole('button', { name: 'OCR' }).first().click();
    await page.getByRole('radio', { name: /AI Vision/ }).click();
    await page.getByRole('button', { name: 'Cài đặt API' }).click();

    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    await dialog.getByRole('button', { name: /Local VLM/ }).click();

    // Auto-discovery dropdown must populate with discovered Vision model "minicpm-v:latest"
    const modelSelect = dialog.locator('select[aria-label="Chọn model đang cài đặt"]');
    await expect(modelSelect).toBeVisible({ timeout: 10_000 });
    const optionTexts = await modelSelect.locator('option').allTextContents();
    expect(optionTexts.some((t) => t.includes('minicpm-v:latest'))).toBe(true);

    // Deliberately enter missing model "qwen2.5vl:7b" & save -> trigger OCR -> assert clean Vietnamese guidance (ZERO raw JSON!)
    await dialog.locator('input[placeholder="qwen2.5vl:7b"]').fill('qwen2.5vl:7b');
    await dialog.getByRole('button', { name: 'Áp dụng', exact: true }).click();
    await expect(dialog).toBeHidden();

    await page.getByRole('button', { name: /Nhận diện/ }).first().click();

    const alertBox = page.locator('[role="alert"]');
    await expect(alertBox).toBeVisible({ timeout: 10_000 });
    const alertText = await alertBox.innerText();
    expect(alertText).toContain('qwen2.5vl:7b');
    expect(alertText).toContain('ollama pull qwen2.5vl:7b');
    expect(alertText).toContain('Chuyển sang Gemini Vision API (BYOK)');
    expect(alertText).not.toContain('{"error"');

    await page.screenshot({
      path: path.join(DESKTOP_ARTIFACTS_DIR, '02-ai-vision-404-desktop.png'),
    });
    expect(pageErrors, `Page errors: ${pageErrors.join('; ')}`).toEqual([]);
  });
});

