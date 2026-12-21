"""Helper script to prepare external real document datasets for `ml/dataset_builder.py`.

Supports downloading lightweight open document validation samples from HuggingFace/GitHub
(when `--fetch-open-samples` is passed) and documents exact directory layouts for:
  - SmartDoc 2015
  - MIDV-500 / MIDV-2020
  - WarpDoc / Doc3D
  - SROIE 2019
  - Custom real phone photos (`ml/data/real_samples/`)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = REPO_ROOT / "ml" / "data" / "external"
REAL_SAMPLES_DIR = REPO_ROOT / "ml" / "data" / "real_samples"

PUBLIC_DATASETS_GUIDE = """
====================================================================
I Love Scan — External Real Document Datasets Integration Guide
====================================================================

Place any of the following real datasets under `ml/data/external/` or
`ml/data/real_samples/` — `ml/dataset_builder.py` auto-discovers them:

1. MIDV-500 / MIDV-2020 (Identity cards in the wild):
   - URL: https://github.com/fcakyon/midv500  (or `pip install midv500`)
   - Layout: `ml/data/external/midv500/<clip>/images/*.tif|jpg` + `ground_truth/*.json`

2. SmartDoc 2015 (ICDAR Document Capture Challenge):
   - URL: https://sites.google.com/site/icdar15smartdoc/
   - Layout: `ml/data/external/smartdoc2015/images/*.jpg` + `ground_truth/*.json`

3. WarpDoc / Doc3D (Curved & folded book/document photos):
   - URL: https://github.com/cvlab-stonybrook/doc3D-renderer
   - Layout: `ml/data/external/warpdoc/images/*.jpg` + `masks/*.png`

4. SROIE (Scanned & photographed receipts):
   - URL: https://rrc.cvc.uab.es/?ch=13
   - Layout: `ml/data/external/sroie/images/*.jpg` + `masks/*.png` (or sidecar `.json` quad)

5. Your own real phone photos (`ml/data/real_samples/`):
   - Put `photo_01.jpg` alongside `photo_01.json`:
     `{"corners": [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]}`
     (pixel coords or normalized [0..1] coords both accepted)
   - OR `photo_01_mask.png` (binary 0/255 mask).
"""


def setup_directories() -> None:
    for sub in ("smartdoc2015", "midv500", "warpdoc", "sroie"):
        (EXTERNAL_DIR / sub).mkdir(parents=True, exist_ok=True)
    REAL_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    readme = REAL_SAMPLES_DIR / "README.txt"
    if not readme.exists():
        readme.write_text(PUBLIC_DATASETS_GUIDE.strip() + "\n", encoding="utf-8")


def fetch_open_validation_samples(limit: int = 8) -> int:
    """Optionally fetches small open-licensed sample document images from HuggingFace datasets API."""
    out_dir = EXTERNAL_DIR / "hf_open_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Lightweight public dataset metadata query (FUNSD / receipts preview rows via datasets-server)
    api_url = f"https://datasets-server.huggingface.co/rows?dataset=nielsr/funsd&config=funsd&split=test&offset=0&length={limit}"
    saved = 0
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "I-Love-Scan-ML-Builder/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        for idx, row_wrap in enumerate(rows):
            img_info = row_wrap.get("row", {}).get("image")
            src_url = img_info.get("src") if isinstance(img_info, dict) else None
            if not src_url:
                continue
            dst_img = out_dir / f"funsd_doc_{idx:03d}.png"
            dst_json = out_dir / f"funsd_doc_{idx:03d}.json"
            urllib.request.urlretrieve(src_url, dst_img)
            # FUNSD scans fill full page — annotate exact full-page boundary quad
            dst_json.write_text(
                json.dumps({"corners": [[0.01, 0.01], [0.99, 0.01], [0.99, 0.99], [0.01, 0.99]]}),
                encoding="utf-8",
            )
            saved += 1
    except Exception as exc:
        print(f"[download_public_datasets] Could not fetch online HF preview samples ({exc}); continuing offline.")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare external datasets directory for I Love Scan ML pipeline.")
    parser.add_argument("--fetch-open-samples", action="store_true", help="Attempt downloading lightweight public samples")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    setup_directories()
    print(PUBLIC_DATASETS_GUIDE)
    if args.fetch_open_samples:
        n = fetch_open_validation_samples(limit=args.limit)
        print(f"[download_public_datasets] Downloaded {n} open sample documents into {EXTERNAL_DIR / 'hf_open_samples'}.")


if __name__ == "__main__":
    main()

