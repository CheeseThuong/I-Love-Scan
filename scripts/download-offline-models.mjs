import fs from 'node:fs';
import path from 'node:path';

const rootDir = process.cwd();

const ASSETS = [
  {
    dest: 'public/fonts/Roboto-Regular.ttf',
    minBytes: 100_000,
    urls: [
      'https://raw.githubusercontent.com/googlefonts/roboto-2/main/src/hinted/Roboto-Regular.ttf',
      'https://cdn.jsdelivr.net/gh/googlefonts/roboto-2@main/src/hinted/Roboto-Regular.ttf',
      'https://raw.githubusercontent.com/openmaptiles/fonts/master/roboto/Roboto-Regular.ttf',
    ],
  },
  {
    dest: 'public/models/docaligner-lcnet100.onnx',
    minBytes: 500_000,
    urls: [
      'https://huggingface.co/kittypdf/DocAligner-ONNX/resolve/main/docaligner-lcnet100.onnx',
      'https://huggingface.co/7rplus/pagescan-weights/resolve/main/docaligner-lcnet100.onnx',
    ],
  },
  {
    dest: 'public/tessdata/eng.traineddata.gz',
    minBytes: 500_000,
    urls: [
      'https://cdn.jsdelivr.net/npm/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz',
      'https://raw.githubusercontent.com/naptha/tessdata/gh-pages/4.0.0_fast/eng.traineddata.gz',
    ],
  },
  {
    dest: 'public/tessdata/vie.traineddata.gz',
    minBytes: 200_000,
    urls: [
      'https://cdn.jsdelivr.net/npm/@tesseract.js-data/vie/4.0.0_best_int/vie.traineddata.gz',
      'https://raw.githubusercontent.com/naptha/tessdata/gh-pages/4.0.0_fast/vie.traineddata.gz',
    ],
  },
];

async function downloadWithFallback(asset) {
  const targetPath = path.join(rootDir, asset.dest);
  fs.mkdirSync(path.dirname(targetPath), { recursive: true });

  if (fs.existsSync(targetPath) && fs.statSync(targetPath).size >= asset.minBytes) {
    const sizeKb = (fs.statSync(targetPath).size / 1024).toFixed(1);
    console.log(`[skip] ${asset.dest} already exists (${sizeKb} KB)`);
    return;
  }

  let lastErr = null;
  for (const url of asset.urls) {
    try {
      console.log(`[download] ${asset.dest} <- ${url}`);
      const res = await fetch(url, {
        redirect: 'follow',
        headers: { 'User-Agent': 'ILoveScan-AssetFetcher/1.0' },
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} ${res.statusText}`);
      }
      const arrBuf = await res.arrayBuffer();
      if (arrBuf.byteLength < asset.minBytes) {
        throw new Error(
          `Downloaded file too small (${arrBuf.byteLength} bytes < ${asset.minBytes})`
        );
      }
      fs.writeFileSync(targetPath, Buffer.from(arrBuf));
      console.log(
        `[ok] ${asset.dest} saved (${(arrBuf.byteLength / 1024).toFixed(1)} KB)`
      );
      return;
    } catch (err) {
      lastErr = err;
      console.warn(`  failed from ${url}: ${err.message}`);
    }
  }
  throw new Error(`Failed to download ${asset.dest}: ${lastErr?.message}`);
}

async function main() {
  for (const asset of ASSETS) {
    await downloadWithFallback(asset);
  }
  console.log('[done] All offline fonts, ONNX model, and tessdata downloaded.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

