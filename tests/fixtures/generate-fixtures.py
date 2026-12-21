"""Generate realistic high-resolution test fixture images for Stage 4 Playwright Mobile E2E tests.

Creates:
  - receipt-tilted-wood.jpg  (1600x2100): Vietnamese receipt tilted +12 deg on bright light-wood desk
  - a4-glare-document.jpg    (1600x2100): Vietnamese A4 contract with lamp glare, shadow, red stamp, blue sig
  - finger-occluded-doc.jpg  (1600x2100): A4 sheet with skin-toned finger occluding bottom-right corner
  - batch-01.jpg .. batch-08.jpg (1200x1600): 8 varied pages for Budget Android Anti-OOM serial batch test
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FONT_PATH = REPO_ROOT / "public" / "fonts" / "Roboto-Regular.ttf"
OUT_DIR = Path(__file__).resolve().parent


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if FONT_PATH.exists():
        return ImageFont.truetype(str(FONT_PATH), size=size)
    return ImageFont.load_default()


def render_vietnamese_receipt(w: int = 860, h: int = 1280) -> np.ndarray:
    img = Image.new("RGB", (w, h), (244, 241, 232))
    d = ImageDraw.Draw(img)
    f_h = load_font(40)
    f_b = load_font(28)
    f_s = load_font(22)
    ink = (26, 28, 32)
    d.text((64, 52), "BIÊN LAI THANH TOÁN DỊCH VỤ", fill=ink, font=f_h)
    d.text((64, 112), "CÔNG TY CỔ PHẦN CÔNG NGHỆ I LOVE SCAN", fill=(70, 75, 85), font=f_s)
    d.line([(56, 158), (w - 56, 158)], fill=ink, width=4)

    rows = [
        ("1. Quét tài liệu chuẩn máy scan", "120.000 đ"),
        ("2. Nhận diện văn bản OCR Tiếng Việt", "85.000 đ"),
        ("3. Xuất Searchable PDF & Word", "95.000 đ"),
        ("4. Mã hóa bảo mật AES-256", "40.000 đ"),
        ("5. Ghép 2 mặt CCCD chuẩn A4", "30.000 đ"),
    ]
    y = 198
    for label, price in rows:
        d.text((64, y), label, fill=ink, font=f_b)
        d.text((w - 220, y), price, fill=ink, font=f_b)
        d.line([(64, y + 48), (w - 64, y + 48)], fill=(195, 198, 205), width=2)
        y += 88

    d.line([(56, y + 20), (w - 56, y + 20)], fill=ink, width=4)
    d.text((64, y + 46), "TỔNG CỘNG (ĐÃ GỒM VAT):", fill=ink, font=f_h)
    d.text((w - 250, y + 46), "370.000 đ", fill=(185, 28, 28), font=f_h)

    # Crisp QR block
    qx, qy, cell = 76, h - 290, 12
    for r in range(15):
        for c in range(15):
            if (r < 4 and c < 4) or (r < 4 and c > 10) or (r > 10 and c < 4) or ((r * 7 + c * 13) % 3 == 0):
                d.rectangle([qx + c * cell, qy + r * cell, qx + (c + 1) * cell - 2, qy + (r + 1) * cell - 2], fill=ink)

    # Red official stamp
    cx, cy, rad = w - 210, h - 200, 88
    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(210, 32, 36), width=7)
    d.ellipse([cx - rad + 16, cy - rad + 16, cx + rad - 16, cy + rad - 16], outline=(210, 32, 36), width=3)
    d.text((cx - 64, cy - 16), "ĐÃ THU TIỀN", fill=(210, 32, 36), font=f_s)

    # Blue pen signature
    pts = [(cx - 120 + i * 16, cy + 12 + int(math.sin(i * 1.1) * 26)) for i in range(16)]
    d.line(pts, fill=(24, 72, 205), width=6, joint="curve")
    return np.asarray(img, dtype=np.uint8)


def render_a4_contract(w: int = 1100, h: int = 1556, page_num: int = 1) -> np.ndarray:
    img = Image.new("RGB", (w, h), (247, 246, 241))
    d = ImageDraw.Draw(img)
    f_h = load_font(38)
    f_b = load_font(27)
    f_s = load_font(22)
    ink = (22, 24, 28)

    d.text((160, 72), "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", fill=ink, font=f_h)
    d.text((310, 128), "Độc lập - Tự do - Hạnh phúc", fill=ink, font=f_b)
    d.line([(290, 174), (w - 290, 174)], fill=ink, width=3)
    d.text((140, 224), f"HỢP ĐỒNG DỊCH VỤ SỐ HÓA HỒ SƠ (TRANG {page_num})", fill=(30, 58, 138), font=f_h)

    lines = [
        "Điều 1. Đối tượng và phạm vi công việc quét tài liệu ngoại tuyến:",
        "Hệ thống tự động căn phẳng phối cảnh 3D, khử nghiêng tự kiểm chứng",
        "và giữ nguyên màu con dấu đỏ cùng chữ ký mực xanh sắc nét.",
        "Điều 2. Bảo mật dữ liệu 100% cục bộ trên thiết bị người dùng:",
        "Toàn bộ tệp ảnh và PDF được lưu dạng Blob trong IndexedDB,",
        "tuyệt đối không gửi lên máy chủ trung gian và hỗ trợ mã hóa AES-256.",
        "Điều 3. Tiêu chuẩn đầu ra độ phân giải cao chuẩn máy scan để bàn.",
    ]
    y = 310
    for line in lines:
        d.text((92, y), line, fill=ink, font=f_b)
        y += 62

    # Crisp structured table
    tx0, ty0, tx1, ty1 = 92, y + 32, w - 92, y + 352
    d.rectangle([tx0, ty0, tx1, ty1], outline=ink, width=3)
    for r in range(1, 5):
        ry = ty0 + r * 64
        d.line([(tx0, ry), (tx1, ry)], fill=(120, 125, 135), width=2)
    d.line([(tx0 + 110, ty0), (tx0 + 110, ty1)], fill=(120, 125, 135), width=2)
    d.line([(tx1 - 240, ty0), (tx1 - 240, ty1)], fill=(120, 125, 135), width=2)
    for r in range(5):
        ry = ty0 + r * 64 + 16
        d.text((tx0 + 28, ry), f"0{r + 1}", fill=ink, font=f_s)
        d.text((tx0 + 136, ry), f"Hạng mục kiểm định chuẩn Flatbed v4 #{r + 1}", fill=ink, font=f_s)
        d.text((tx1 - 210, ry), "ĐẠT CHUẨN", fill=(21, 128, 61), font=f_s)

    # Red stamp + blue signature at bottom right
    cx, cy, rad = w - 250, h - 220, 96
    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(215, 28, 36), width=8)
    d.text((cx - 72, cy - 16), "XÁC NHẬN", fill=(215, 28, 36), font=f_b)
    pts = [(cx - 140 + i * 18, cy + 48 + int(math.sin(i * 0.9) * 28)) for i in range(16)]
    d.line(pts, fill=(29, 78, 216), width=6, joint="curve")
    return np.asarray(img, dtype=np.uint8)


def make_light_wood_desk(w: int, h: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.array([218, 192, 152], dtype=np.float32)
    grain = (np.sin(yy * 0.045 + np.sin(xx * 0.008) * 3.5) * 11.0 + np.sin(yy * 0.12) * 4.5)[..., None]
    noise = rng.normal(0, 3.0, (h, w, 3))
    return np.clip(base + grain + noise, 0, 255).astype(np.uint8)


def make_dark_desk(w: int, h: int, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([58, 52, 46], dtype=np.float32)
    noise = rng.normal(0, 5.0, (h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def composite_document(
    doc_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    tilt_deg: float = 0.0,
    perspective_skew: float = 0.03,
    add_glare: bool = False,
    add_finger: bool = False,
) -> np.ndarray:
    bh, bw = bg_rgb.shape[:2]
    dh, dw = doc_rgb.shape[:2]

    # Fit document cleanly around ~68% of canvas
    scale = min((bw * 0.72) / dw, (bh * 0.74) / dh)
    rw, rh = dw * scale, dh * scale
    cx, cy = bw * 0.5, bh * 0.5

    # Local corners with subtle perspective trapezium + exact rotation tilt_deg
    base_pts = np.array(
        [
            [-rw * (0.5 - perspective_skew), -rh * 0.5],
            [rw * (0.5 - perspective_skew), -rh * 0.5],
            [rw * 0.5, rh * 0.5],
            [-rw * 0.5, rh * 0.5],
        ],
        dtype=np.float32,
    )
    rad = math.radians(tilt_deg)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    dst_pts = (base_pts @ rot.T) + np.array([cx, cy], dtype=np.float32)
    src_pts = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(doc_rgb, H, (bw, bh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.full((dh, dw), 255, dtype=np.uint8), H, (bw, bh), flags=cv2.INTER_NEAREST)

    # Soft contact drop-shadow under paper sheet
    shadow = cv2.GaussianBlur(mask, (0, 0), sigmaX=14).astype(np.float32) / 255.0
    M_s = np.float32([[1, 0, 10], [0, 1, 14]])
    shadow = cv2.warpAffine(shadow, M_s, (bw, bh))
    bg_sh = np.clip(bg_rgb.astype(np.float32) * (1.0 - 0.28 * shadow[..., None]), 0, 255)

    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    out = np.clip(warped.astype(np.float32) * alpha + bg_sh * (1.0 - alpha), 0, 255).astype(np.float32)

    if add_glare:
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        # Diagonal shadow + bright overhead lamp glare spot
        shadow_grad = 0.72 + 0.28 * (1.0 / (1.0 + np.exp(-((xx - bw * 0.45) * 0.5 + (yy - bh * 0.5) * 0.5) / 140.0)))
        out *= shadow_grad[..., None]
        glare = np.exp(-(((xx - bw * 0.58) ** 2) / (2 * 180.0**2) + ((yy - bh * 0.36) ** 2) / (2 * 140.0**2)))
        out = out + glare[..., None] * 92.0

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if add_finger:
        br = dst_pts[2]
        origin = (int(bw + 40), int(br[1] + 90))
        target = (int(br[0] - 28), int(br[1] - 26))
        cv2.line(out_u8, origin, target, (206, 162, 134), 110, lineType=cv2.LINE_AA)
        cv2.circle(out_u8, target, 42, (224, 184, 158), -1, lineType=cv2.LINE_AA)

    return out_u8


def save_rgb(path: Path, rgb: np.ndarray, quality: int = 92) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Receipt tilted +12 deg on bright light-wood desk (1600x2100)
    receipt = render_vietnamese_receipt()
    wood = make_light_wood_desk(1600, 2100, seed=11)
    save_rgb(OUT_DIR / "receipt-tilted-wood.jpg", composite_document(receipt, wood, tilt_deg=12.0, perspective_skew=0.035))

    # 2. A4 contract with lamp glare + cast shadow (1600x2100)
    a4 = render_a4_contract(page_num=1)
    dark = make_dark_desk(1600, 2100, seed=22)
    save_rgb(OUT_DIR / "a4-glare-document.jpg", composite_document(a4, dark, tilt_deg=-4.5, perspective_skew=0.04, add_glare=True))

    # 3. A4 sheet with finger occluding bottom-right corner (1600x2100)
    a4_2 = render_a4_contract(page_num=2)
    wood2 = make_light_wood_desk(1600, 2100, seed=33)
    save_rgb(OUT_DIR / "finger-occluded-doc.jpg", composite_document(a4_2, wood2, tilt_deg=3.0, perspective_skew=0.03, add_finger=True))

    # 4. 8 batch documents for Budget Android Anti-OOM serial queue test (1200x1600)
    rng = random.Random(77)
    for i in range(1, 9):
        pg = render_a4_contract(w=900, h=1270, page_num=i)
        bg = make_light_wood_desk(1200, 1600, seed=100 + i) if i % 2 == 0 else make_dark_desk(1200, 1600, seed=100 + i)
        comp = composite_document(pg, bg, tilt_deg=rng.uniform(-7.0, 7.0), perspective_skew=0.025)
        save_rgb(OUT_DIR / f"batch-{i:02d}.jpg", comp, quality=88)

    print(f"[generate-fixtures] Created 11 realistic test fixtures in {OUT_DIR}")


if __name__ == "__main__":
    main()

