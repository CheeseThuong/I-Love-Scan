"""Hybrid Real + Synthetic Hard-Case Dataset Builder for I Love Scan (doc-seg.onnx).

Supports:
  1. External real datasets automatically scanned from `ml/data/external/`:
     - SmartDoc 2015 / MIDV-500 & MIDV-2020 (JSON quad annotations)
     - WarpDoc / Doc3D / SROIE / Generic `images/` + `masks/` pairs
     - Custom real phone photos in `ml/data/real_samples/` with sidecar `.json` quads or `_mask.png`
  2. High-realism Synthetic Hard-Case Generator (default 4,500 train + 500 val):
     - Diverse document types: Vietnamese A4 portrait/landscape (Roboto-Regular.ttf diacritics,
       tables, red official stamps, blue Bezier signatures), long thermal receipts with QR/barcodes,
       ID cards / CCCD / business cards, book pages, glossy color covers/menus.
     - 35%+ hard-negative low-contrast backgrounds (bright cream/white desks, light wood grain),
       plus dark wood, granite/marble, linen/fabric mats, cluttered desk distractors.
     - Realistic physical distortions: up to 40-deg 3D perspective homography, thin-plate/wave paper
       curvature, oblique phone/hand cast shadows, lamp specular glare, finger/thumb occluding an
       edge or corner, camera ISO noise & subtle motion blur.
     - Crisp 256x256 binary masks + normalized [TL, TR, BR, BL] ground-truth corners in manifest.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FONT_PATH = REPO_ROOT / "public" / "fonts" / "Roboto-Regular.ttf"
IMG_SIZE = 256

VN_HEADERS = [
    "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
    "Độc lập - Tự do - Hạnh phúc",
    "HỢP ĐỒNG LAO ĐỘNG KHÔNG XÁC ĐỊNH THỜI HẠN",
    "HÓA ĐƠN GIÁ TRỊ GIA TĂNG (BẢN THỂ HIỆN)",
    "BIÊN LAI THU TIỀN DỊCH VỤ CÔNG",
    "GIẤY ĐỀ NGHỊ THANH TOÁN CHI PHÍ",
    "PHIẾU GIAO HÀNG & XÁC NHẬN NGHIỆM THU",
    "THÔNG BÁO KẾT QUẢ GIẢI QUYẾT HỒ SƠ",
    "CĂN CƯỚC CÔNG DÂN / CITIZEN IDENTITY CARD",
    "BIÊN BẢN BÀN GIAO TÀI SẢN THIẾT BỊ",
]

VN_BODY_LINES = [
    "Căn cứ Bộ luật Lao động số 45/2019/QH14 của Quốc hội nước CHXHCN Việt Nam;",
    "Bên A: Công ty TNHH Công nghệ Phần mềm Minh Anh — MST: 0109283746",
    "Địa chỉ: Tầng 12, Tòa nhà Discovery, Cầu Giấy, Thành phố Hà Nội.",
    "Bên B: Ông/Bà Nguyễn Minh Tuấn — Số CCCD: 001096018472 cấp ngày 14/05/2023.",
    "Điều 1: Thời hạn và công việc hợp đồng được thực hiện theo quy định hiện hành.",
    "Tổng cộng tiền thanh toán (đã bao gồm thuế GTGT 8%): 14.850.000 VNĐ.",
    "Số tiền viết bằng chữ: Mười bốn triệu tám trăm năm mươi nghìn đồng chẵn.",
    "Ghi chú: Vui lòng kiểm tra kỹ thông tin mã tra cứu trước khi ký xác nhận.",
    "Ngày lập chứng từ: 21/12/2026 — Người lập biểu đã kiểm tra đối chiếu bản gốc.",
    "Mọi thắc mắc xin liên hệ tổng đài hỗ trợ khách hàng 1900 6868 (miễn cước).",
]

RECEIPT_ITEMS = [
    ("Cà phê sữa đá lớn", "45.000"),
    ("Bánh mì pate đặc biệt", "38.000"),
    ("Trà đào cam sả", "52.000"),
    ("Nước khoáng Lavie 500ml", "12.000"),
    ("Giấy in A4 Double A 80gsm", "92.000"),
    ("Bút bi Thiên Long TL-027", "25.000"),
    ("Túi hồ sơ nút bấm F4", "18.000"),
    ("Phí dịch vụ đóng gói", "15.000"),
]


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points strictly as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]
    return np.stack([tl, tr, br, bl], axis=0)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if DEFAULT_FONT_PATH.exists():
        try:
            return ImageFont.truetype(str(DEFAULT_FONT_PATH), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _draw_qr_block(draw: ImageDraw.ImageDraw, x0: int, y0: int, size: int, rng: random.Random) -> None:
    cells = 15
    cell = max(2, size // cells)
    draw.rectangle([x0, y0, x0 + cell * cells, y0 + cell * cells], fill=(252, 252, 252))
    for r in range(cells):
        for c in range(cells):
            in_finder = (r < 4 and c < 4) or (r < 4 and c >= cells - 4) or (r >= cells - 4 and c < 4)
            filled = in_finder or rng.random() < 0.48
            if in_finder:
                border = (
                    r in (0, 3) or c in (0, 3)
                    or (c >= cells - 4 and (r in (0, 3) or c in (cells - 4, cells - 1)))
                    or (r >= cells - 4 and (r in (cells - 4, cells - 1) or c in (0, 3)))
                )
                center = (
                    (1 <= r <= 2 and 1 <= c <= 2)
                    or (1 <= r <= 2 and cells - 3 <= c <= cells - 2)
                    or (cells - 3 <= r <= cells - 2 and 1 <= c <= 2)
                )
                filled = border or center
            if filled:
                draw.rectangle(
                    [x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell - 1, y0 + (r + 1) * cell - 1],
                    fill=(20, 20, 24),
                )


def _draw_red_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, radius: int, rng: random.Random) -> None:
    red = (rng.randint(185, 225), rng.randint(25, 55), rng.randint(25, 55))
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=red, width=3)
    inner = max(6, radius - 7)
    draw.ellipse([cx - inner, cy - inner, cx + inner, cy + inner], outline=red, width=2)
    font = _load_font(max(9, radius // 3))
    draw.text((cx - radius // 2, cy - radius // 5), "ĐÃ DUYỆT", fill=red, font=font)


def _draw_blue_signature(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, rng: random.Random) -> None:
    blue = (rng.randint(15, 45), rng.randint(55, 105), rng.randint(170, 225))
    pts = []
    steps = rng.randint(10, 18)
    for i in range(steps):
        px = x0 + int((i / max(1, steps - 1)) * w) + rng.randint(-6, 6)
        py = y0 + int(h * 0.5 + math.sin(i * 1.45 + rng.random()) * (h * 0.42))
        pts.append((px, py))
    draw.line(pts, fill=blue, width=rng.randint(2, 3), joint="curve")


def render_synthetic_document(rng: random.Random) -> tuple[np.ndarray, str]:
    """Render a realistic high-detail document canvas (RGB uint8) and return (img, doc_type)."""
    doc_type = rng.choices(
        ["a4_portrait", "a4_landscape", "receipt", "id_card", "book_page", "color_glossy"],
        weights=[0.30, 0.14, 0.20, 0.14, 0.10, 0.12],
        k=1,
    )[0]

    if doc_type == "a4_portrait":
        w, h = 360, 508
    elif doc_type == "a4_landscape":
        w, h = 508, 360
    elif doc_type == "receipt":
        w = rng.randint(210, 260)
        h = rng.randint(420, 560)
    elif doc_type == "id_card":
        if rng.random() < 0.85:
            w, h = 380, 240
        else:
            w, h = 240, 380
    elif doc_type == "book_page":
        w, h = 380, 510
    else:  # color_glossy
        w, h = (360, 480) if rng.random() < 0.7 else (480, 340)

    # Paper base tone: crisp white, warm ivory, slightly recycled cream, or colored card/glossy
    if doc_type == "id_card":
        base = (rng.randint(215, 242), rng.randint(228, 248), rng.randint(222, 246))
    elif doc_type == "color_glossy":
        palette = [
            (245, 240, 232),
            (230, 240, 250),
            (250, 236, 232),
            (38, 52, 78),
            (168, 42, 48),
            (34, 96, 78),
        ]
        base = rng.choice(palette)
    else:
        tone = rng.randint(232, 253)
        warm = rng.randint(0, 18)
        base = (min(255, tone + rng.randint(-3, 3)), min(255, tone - warm // 3), max(185, tone - warm))

    img = Image.new("RGB", (w, h), base)
    draw = ImageDraw.Draw(img)
    is_dark_bg = (base[0] * 0.299 + base[1] * 0.587 + base[2] * 0.114) < 120
    ink = (242, 244, 248) if is_dark_bg else (rng.randint(18, 52), rng.randint(18, 52), rng.randint(22, 58))
    muted = (195, 200, 210) if is_dark_bg else (rng.randint(90, 130), rng.randint(90, 130), rng.randint(95, 135))

    f_title = _load_font(16 if doc_type != "receipt" else 13)
    f_body = _load_font(11 if doc_type != "id_card" else 10)
    f_small = _load_font(9)

    if doc_type in ("a4_portrait", "a4_landscape", "book_page"):
        # Optional colored top banner or header rule
        if rng.random() < 0.35:
            accent = (rng.randint(25, 180), rng.randint(45, 140), rng.randint(90, 210))
            draw.rectangle([0, 0, w, rng.randint(26, 46)], fill=accent)
            draw.text((22, 10), rng.choice(VN_HEADERS), fill=(250, 250, 252), font=f_title)
            y = 58
        else:
            draw.text((24, 22), rng.choice(VN_HEADERS), fill=ink, font=f_title)
            draw.line([(24, 46), (w - 24, 46)], fill=muted, width=1)
            y = 58

        # Optional faint notebook / ruled lines
        if doc_type == "book_page" and rng.random() < 0.3:
            for ry in range(60, h - 24, 20):
                draw.line([(16, ry), (w - 16, ry)], fill=(205, 218, 232), width=1)

        # Text paragraphs
        for _ in range(rng.randint(5, 9)):
            if y > h - 130:
                break
            line = rng.choice(VN_BODY_LINES)
            draw.text((24, y), line[: max(24, (w - 48) // 6)], fill=ink, font=f_body)
            y += rng.randint(16, 22)

        # Crisp table (real hard-case: must NOT confuse detector into cropping table instead of paper!)
        if rng.random() < 0.65 and y < h - 120:
            tx0, tx1 = 24, w - 24
            rows = rng.randint(3, 5)
            row_h = 20
            ty0 = y + 6
            ty1 = min(h - 90, ty0 + rows * row_h)
            draw.rectangle([tx0, ty0, tx1, ty1], outline=ink, width=2)
            for r in range(1, rows):
                ry = ty0 + r * row_h
                if ry < ty1:
                    draw.line([(tx0, ry), (tx1, ry)], fill=muted, width=1)
            for c_frac in (0.14, 0.62, 0.80):
                cx = int(tx0 + (tx1 - tx0) * c_frac)
                draw.line([(cx, ty0), (cx, ty1)], fill=muted, width=1)
            for r in range(rows):
                ry = ty0 + r * row_h + 4
                if ry + 10 < ty1:
                    draw.text((tx0 + 6, ry), f"{r + 1}", fill=ink, font=f_small)
                    draw.text((int(tx0 + (tx1 - tx0) * 0.16), ry), "Hạng mục dịch vụ hồ sơ", fill=ink, font=f_small)
                    draw.text((int(tx0 + (tx1 - tx0) * 0.82), ry), "1.250k", fill=ink, font=f_small)
            y = ty1 + 14

        # Official red stamp + blue signature + optional QR near footer
        if rng.random() < 0.55:
            _draw_red_stamp(draw, w - 82, h - 68, rng.randint(24, 34), rng)
        if rng.random() < 0.65:
            _draw_blue_signature(draw, w - 125, h - 75, 86, 36, rng)
        if rng.random() < 0.45:
            _draw_qr_block(draw, 24, h - 82, 56, rng)

    elif doc_type == "receipt":
        draw.text((18, 16), "SIÊU THỊ MINI MART VN", fill=ink, font=f_title)
        draw.text((18, 36), "ĐC: 128 Nguyễn Trãi, Thanh Xuân", fill=muted, font=f_small)
        draw.line([(12, 52), (w - 12, 52)], fill=muted, width=1)
        y = 62
        for _ in range(rng.randint(6, 12)):
            if y > h - 120:
                break
            item, price = rng.choice(RECEIPT_ITEMS)
            draw.text((14, y), item[:22], fill=ink, font=f_body)
            draw.text((w - 58, y), price, fill=ink, font=f_body)
            y += rng.randint(18, 24)
        draw.line([(12, y + 4), (w - 12, y + 4)], fill=ink, width=2)
        draw.text((14, y + 12), "TỔNG CỘNG:", fill=ink, font=f_title)
        draw.text((w - 78, y + 12), "348.000đ", fill=ink, font=f_title)
        # Barcode + QR at bottom of receipt
        _draw_qr_block(draw, w // 2 - 30, min(h - 76, y + 42), 60, rng)

    elif doc_type == "id_card":
        # Emblem + header + portrait box + QR
        accent = (rng.randint(160, 210), rng.randint(35, 60), rng.randint(35, 60))
        draw.rectangle([10, 10, w - 10, h - 10], outline=(160, 175, 190), width=1)
        draw.ellipse([18, 18, 52, 52], fill=accent)
        draw.text((62, 18), "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VN", fill=ink, font=f_small)
        draw.text((62, 34), "CĂN CƯỚC CÔNG DÂN", fill=accent, font=f_title)
        # Portrait box
        draw.rectangle([20, 68, 96, min(h - 24, 172)], fill=(90, 130, 185), outline=(60, 80, 110), width=2)
        draw.ellipse([42, 82, 74, 114], fill=(225, 188, 158))
        draw.pieslice([28, 118, 88, 172], 180, 360, fill=(35, 50, 75))
        # Text fields
        tx = 110 if w > h else 20
        ty = 72 if w > h else 184
        for field in ["Số: 001096018472", "Họ tên: NGUYỄN VĂN AN", "Ngày sinh: 15/08/1996", "Quê quán: Hà Nội"]:
            if ty < h - 22:
                draw.text((tx, ty), field, fill=ink, font=f_body)
                ty += 22
        if w > h:
            _draw_qr_block(draw, w - 64, 16, 46, rng)

    else:  # color_glossy (menu / magazine / product box cover)
        accent1 = (rng.randint(25, 220), rng.randint(40, 200), rng.randint(40, 220))
        accent2 = (rng.randint(20, 200), rng.randint(30, 190), rng.randint(60, 230))
        draw.rectangle([0, 0, w, int(h * 0.34)], fill=accent1)
        draw.text((20, 24), rng.choice(VN_HEADERS)[:28], fill=(252, 252, 252), font=f_title)
        # Glossy photo/card blocks inside cover
        draw.rounded_rectangle([20, int(h * 0.40), w - 20, int(h * 0.72)], radius=12, fill=accent2)
        for ry in range(int(h * 0.76), h - 24, 20):
            draw.text((22, ry), rng.choice(VN_BODY_LINES)[:34], fill=ink, font=f_body)

    arr = np.asarray(img, dtype=np.uint8)
    # Add subtle realistic paper fiber texture
    fiber = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 2.2, arr.shape)
    arr = np.clip(arr.astype(np.float32) + fiber, 0, 255).astype(np.uint8)
    return arr, doc_type


def render_background(size: int, rng: random.Random) -> tuple[np.ndarray, str]:
    """Generate realistic desk/table backgrounds with >= 35% hard low-contrast bright desks."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    bg_type = rng.choices(
        ["bright_cream_desk", "light_wood", "white_desk", "dark_wood", "granite", "fabric_mat", "cluttered_desk"],
        weights=[0.22, 0.20, 0.14, 0.14, 0.10, 0.10, 0.10],
        k=1,
    )[0]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    if bg_type == "bright_cream_desk":
        # Low-contrast cream/beige laminate desk (luminance ~210-238, close to white paper!)
        base = np.array([rng.randint(215, 242), rng.randint(205, 234), rng.randint(182, 218)], dtype=np.float32)
        grad = ((xx / size - 0.5) * rng.uniform(-18, 18) + (yy / size - 0.5) * rng.uniform(-18, 18))[..., None]
        noise = np_rng.normal(0, rng.uniform(2.0, 5.5), (size, size, 3))
        bg = np.clip(base + grad + noise, 0, 255).astype(np.uint8)

    elif bg_type == "white_desk":
        # Very hard: white paper on matte white / light gray desk!
        lum = rng.randint(212, 244)
        base = np.array([lum + rng.randint(-6, 6), lum + rng.randint(-6, 6), lum + rng.randint(-6, 6)], dtype=np.float32)
        grad = ((xx / size - 0.5) * rng.uniform(-20, 20) + (yy / size - 0.5) * rng.uniform(-20, 20))[..., None]
        noise = np_rng.normal(0, 3.0, (size, size, 3))
        bg = np.clip(base + grad + noise, 0, 255).astype(np.uint8)

    elif bg_type in ("light_wood", "dark_wood"):
        if bg_type == "light_wood":
            base = np.array([rng.randint(195, 232), rng.randint(165, 208), rng.randint(122, 172)], dtype=np.float32)
        else:
            base = np.array([rng.randint(58, 118), rng.randint(40, 84), rng.randint(26, 62)], dtype=np.float32)
        horiz = rng.random() < 0.5
        coord = yy if horiz else xx
        ortho = xx if horiz else yy
        freq = rng.uniform(0.08, 0.25)
        grain = (
            np.sin(coord * freq + np.sin(ortho * 0.03) * 3.0) * rng.uniform(6, 15)
            + np.sin(coord * freq * 2.7) * rng.uniform(3, 8)
        )[..., None]
        noise = np_rng.normal(0, 4.0, (size, size, 3))
        bg = np.clip(base + grain + noise, 0, 255).astype(np.uint8)

    elif bg_type == "granite":
        base = np.array([rng.randint(85, 195)] * 3, dtype=np.float32) + np_rng.uniform(-12, 12, 3)
        coarse = cv2.resize(
            np_rng.normal(0, 22, (size // 4, size // 4, 3)).astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_CUBIC,
        )
        speck = np_rng.normal(0, 14, (size, size, 1))
        bg = np.clip(base + coarse + speck, 0, 255).astype(np.uint8)

    elif bg_type == "fabric_mat":
        base = np.array([rng.randint(60, 205), rng.randint(65, 205), rng.randint(70, 205)], dtype=np.float32)
        weave = (np.sin(xx * 0.85) * 7.0 + np.sin(yy * 0.85) * 7.0)[..., None]
        noise = np_rng.normal(0, 4.5, (size, size, 3))
        bg = np.clip(base + weave + noise, 0, 255).astype(np.uint8)

    else:  # cluttered_desk
        base = np.array([rng.randint(120, 225), rng.randint(110, 210), rng.randint(95, 195)], dtype=np.float32)
        bg = np.clip(base + np_rng.normal(0, 6.0, (size, size, 3)), 0, 255).astype(np.uint8)
        # Draw realistic desk distractors (pens, phone edge, coaster, notebook edge)
        for _ in range(rng.randint(2, 5)):
            kind = rng.choice(["rect", "circle", "pen"])
            col = tuple(int(c) for c in np_rng.integers(25, 235, size=3))
            if kind == "rect":
                x1, y1 = rng.randint(-20, size - 20), rng.randint(-20, size - 20)
                x2, y2 = x1 + rng.randint(30, 110), y1 + rng.randint(20, 90)
                cv2.rectangle(bg, (x1, y1), (x2, y2), col, -1)
            elif kind == "circle":
                cv2.circle(bg, (rng.randint(0, size), rng.randint(0, size)), rng.randint(14, 42), col, -1)
            else:
                p1 = (rng.randint(0, size), rng.randint(0, size))
                p2 = (p1[0] + rng.randint(-120, 120), p1[1] + rng.randint(-120, 120))
                cv2.line(bg, p1, p2, col, rng.randint(4, 10), lineType=cv2.LINE_AA)

    return bg, bg_type


def project_3d_quad(doc_w: int, doc_h: int, out_size: int, rng: random.Random) -> np.ndarray:
    """Project a 3D rectangle with realistic tilt/yaw/pitch up to 40 deg into image space."""
    aspect = doc_w / max(1.0, float(doc_h))
    # Normalize rectangle so longest side is 1.0 in 3D world
    if aspect >= 1.0:
        rw, rh = 1.0, 1.0 / aspect
    else:
        rw, rh = aspect, 1.0

    # Random 3D camera angles (up to ~38-40 deg tilt + arbitrary in-plane roll)
    pitch = math.radians(rng.uniform(-38, 38))
    yaw = math.radians(rng.uniform(-35, 35))
    roll = math.radians(rng.uniform(-22, 22) + rng.choice([0, 0, 0, 90, -90]))

    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)

    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    rot = rx @ ry @ rz

    corners_3d = np.array(
        [
            [-rw / 2, -rh / 2, 0.0],
            [rw / 2, -rh / 2, 0.0],
            [rw / 2, rh / 2, 0.0],
            [-rw / 2, rh / 2, 0.0],
        ],
        dtype=np.float32,
    )

    f = rng.uniform(1.6, 2.8)
    dist_z = rng.uniform(1.85, 2.95)
    pts = (corners_3d @ rot.T)
    pts[:, 2] += dist_z

    proj = np.stack([f * pts[:, 0] / pts[:, 2], f * pts[:, 1] / pts[:, 2]], axis=1)

    # Fit inside target frame with realistic margins (covering 22%..86% area)
    min_xy = proj.min(axis=0)
    max_xy = proj.max(axis=0)
    span = np.maximum(1e-4, max_xy - min_xy)
    target_fill = rng.uniform(0.56, 0.92)
    scale = (out_size * target_fill) / max(span[0], span[1])

    proj_px = (proj - (min_xy + max_xy) * 0.5) * scale
    half_w = (max_xy[0] - min_xy[0]) * 0.5 * scale
    half_h = (max_xy[1] - min_xy[1]) * 0.5 * scale

    margin_x = max(4.0, out_size * 0.5 - half_w - 4.0)
    margin_y = max(4.0, out_size * 0.5 - half_h - 4.0)
    cx = out_size * 0.5 + rng.uniform(-margin_x, margin_x) * 0.75
    cy = out_size * 0.5 + rng.uniform(-margin_y, margin_y) * 0.75

    proj_px[:, 0] += cx
    proj_px[:, 1] += cy
    proj_px = np.clip(proj_px, 2.0, out_size - 3.0)
    return order_quad_points(proj_px)


def apply_paper_curvature(
    img: np.ndarray,
    mask: np.ndarray,
    quad: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply smooth thin-plate/book-page wave warp to image, mask and corners together."""
    h, w = img.shape[:2]
    amp_x = rng.uniform(-5.5, 5.5)
    amp_y = rng.uniform(-7.0, 7.0)
    freq = rng.uniform(0.7, 1.4)
    phase = rng.uniform(0, math.pi * 2)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1, w - 1)
    ny = yy / max(1, h - 1)

    dx = amp_x * np.sin(ny * math.pi * freq + phase) * np.sin(nx * math.pi)
    dy = amp_y * np.sin(nx * math.pi * freq + phase) * np.sin(ny * math.pi)

    map_x = (xx - dx).astype(np.float32)
    map_y = (yy - dy).astype(np.float32)

    warped_img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped_mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Shift corner coordinates approximately by forward displacement
    new_quad = quad.copy()
    for i in range(4):
        qx, qy = new_quad[i]
        u = np.clip(qx / max(1, w - 1), 0.0, 1.0)
        v = np.clip(qy / max(1, h - 1), 0.0, 1.0)
        new_quad[i, 0] = np.clip(qx + amp_x * math.sin(v * math.pi * freq + phase) * math.sin(u * math.pi), 1.0, w - 2.0)
        new_quad[i, 1] = np.clip(qy + amp_y * math.sin(u * math.pi * freq + phase) * math.sin(v * math.pi), 1.0, h - 2.0)

    return warped_img, warped_mask, order_quad_points(new_quad)


def add_cast_shadow_and_glare(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic directional cast shadows (hand/phone) and specular lamp glare."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Directional oblique cast shadow (60% of samples)
    if rng.random() < 0.65:
        angle = rng.uniform(0, math.pi * 2)
        cx = rng.uniform(0.15, 0.85) * w
        cy = rng.uniform(0.15, 0.85) * h
        dist = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
        softness = rng.uniform(12.0, 42.0)
        shadow_mask = 1.0 / (1.0 + np.exp(-dist / softness))
        strength = rng.uniform(0.45, 0.82)
        factor = strength + (1.0 - strength) * shadow_mask
        out *= factor[..., None]

    # Specular lamp glare hotspot (35% of samples)
    if rng.random() < 0.35:
        gx = rng.uniform(0.15, 0.85) * w
        gy = rng.uniform(0.15, 0.85) * h
        sx = rng.uniform(16.0, 52.0)
        sy = rng.uniform(16.0, 52.0)
        glare = np.exp(-(((xx - gx) ** 2) / (2 * sx * sx) + ((yy - gy) ** 2) / (2 * sy * sy)))
        intensity = rng.uniform(45.0, 125.0)
        out = out + glare[..., None] * intensity

    return np.clip(out, 0, 255).astype(np.uint8)


def add_finger_occlusion(img: np.ndarray, quad: np.ndarray, rng: random.Random) -> np.ndarray:
    """Paint a realistic thumb/finger occluding one edge or corner of the document."""
    h, w = img.shape[:2]
    out = img.copy()

    # Pick either a corner or an edge midpoint to occlude
    if rng.random() < 0.55:
        target = quad[rng.randint(0, 3)]
    else:
        idx = rng.randint(0, 3)
        target = 0.5 * (quad[idx] + quad[(idx + 1) % 4])

    # Origin outside nearest image border pointing inward toward the paper edge/corner
    tx, ty = float(target[0]), float(target[1])
    dists = [tx, w - tx, ty, h - ty]
    side = int(np.argmin(dists))
    if side == 0:
        origin = (-18.0, ty + rng.uniform(-35, 35))
    elif side == 1:
        origin = (w + 18.0, ty + rng.uniform(-35, 35))
    elif side == 2:
        origin = (tx + rng.uniform(-35, 35), -18.0)
    else:
        origin = (tx + rng.uniform(-35, 35), h + 18.0)

    # Natural skin tone palette (diverse warm tones)
    skin_base = rng.choice([
        (214, 172, 146),
        (194, 146, 118),
        (162, 114, 88),
        (230, 192, 168),
    ])
    thickness = rng.randint(15, 28)

    # Subtle contact shadow under finger on paper
    shadow_layer = np.zeros((h, w), dtype=np.uint8)
    cv2.line(
        shadow_layer,
        (int(origin[0]), int(origin[1])),
        (int(tx + 3), int(ty + 4)),
        255,
        thickness + 8,
        lineType=cv2.LINE_AA,
    )
    shadow_blur = cv2.GaussianBlur(shadow_layer, (11, 11), 0).astype(np.float32) / 255.0
    out = np.clip(out.astype(np.float32) * (1.0 - 0.32 * shadow_blur[..., None]), 0, 255).astype(np.uint8)

    # Draw finger shaft + rounded tip + subtle fingernail highlight
    cv2.line(
        out,
        (int(origin[0]), int(origin[1])),
        (int(tx), int(ty)),
        skin_base,
        thickness,
        lineType=cv2.LINE_AA,
    )
    nail_col = tuple(min(255, c + 18) for c in skin_base)
    cv2.circle(out, (int(tx), int(ty)), max(4, thickness // 3), nail_col, -1, lineType=cv2.LINE_AA)
    return out


def generate_synthetic_sample(args: tuple[int, int, str, str]) -> dict[str, Any]:
    """Worker function generating one 256x256 synthetic hard-case sample."""
    idx, seed, img_dir_str, mask_dir_str = args
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Render at 384x384 then downscale to 256x256 for anti-aliased crisp edges
    work = 384
    doc_rgb, doc_type = render_synthetic_document(rng)
    bg_rgb, bg_type = render_background(work, rng)

    dh, dw = doc_rgb.shape[:2]
    src_quad = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
    dst_quad = project_3d_quad(dw, dh, work, rng)

    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped_doc = cv2.warpPerspective(doc_rgb, H, (work, work), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    doc_mask = cv2.warpPerspective(
        np.full((dh, dw), 255, dtype=np.uint8),
        H,
        (work, work),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Subtle physical drop-shadow right beneath the sheet edges (critical cue on white desks!)
    shadow_alpha = cv2.GaussianBlur(doc_mask, (0, 0), sigmaX=rng.uniform(2.0, 6.0)).astype(np.float32) / 255.0
    shift_x, shift_y = rng.randint(-4, 5), rng.randint(1, 6)
    M_shift = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shadow_shifted = cv2.warpAffine(shadow_alpha, M_shift, (work, work))
    shadow_darkness = rng.uniform(0.12, 0.36)
    bg_shadowed = np.clip(bg_rgb.astype(np.float32) * (1.0 - shadow_darkness * shadow_shifted[..., None]), 0, 255)

    # Anti-aliased paper edge composite
    alpha = cv2.GaussianBlur(doc_mask.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
    comp = np.clip(warped_doc.astype(np.float32) * alpha + bg_shadowed * (1.0 - alpha), 0, 255).astype(np.uint8)

    # Paper curvature / book-page wave warp (32% of samples)
    curved = False
    if rng.random() < 0.32:
        comp, doc_mask, dst_quad = apply_paper_curvature(comp, doc_mask, dst_quad, rng)
        curved = True

    # Cast shadows & specular glare
    comp = add_cast_shadow_and_glare(comp, rng)

    # Finger/thumb occlusion over edge or corner (20% of samples; GT mask preserves paper shape!)
    occluded = False
    if rng.random() < 0.20:
        comp = add_finger_occlusion(comp, dst_quad, rng)
        occluded = True

    # Camera color temperature / white balance shift, sensor noise & slight motion blur
    if rng.random() < 0.55:
        wb = np.array([rng.uniform(0.90, 1.12), rng.uniform(0.94, 1.06), rng.uniform(0.86, 1.12)], dtype=np.float32)
        comp = np.clip(comp.astype(np.float32) * wb, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        sigma = rng.uniform(2.0, 9.0)
        comp = np.clip(comp.astype(np.float32) + np_rng.normal(0, sigma, comp.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.22:
        k = rng.choice([3, 5])
        comp = cv2.GaussianBlur(comp, (k, k), rng.uniform(0.4, 1.2))

    # Resize to final 256x256 model resolution
    img_256 = cv2.resize(comp, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    mask_256 = cv2.resize(doc_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    mask_256 = np.where(mask_256 >= 128, 255, 0).astype(np.uint8)

    # Optional realistic JPEG compression artifact simulation
    jpeg_q = rng.randint(72, 95)
    stem = f"syn_{idx:05d}"
    img_path = Path(img_dir_str) / f"{stem}.jpg"
    mask_path = Path(mask_dir_str) / f"{stem}.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(img_256, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    cv2.imwrite(str(mask_path), mask_256)

    norm_corners = (dst_quad / float(work)).clip(0.0, 1.0).tolist()
    return {
        "id": stem,
        "image": f"images/{stem}.jpg",
        "mask": f"masks/{stem}.png",
        "corners": [[round(x, 5), round(y, 5)] for x, y in norm_corners],
        "source": "synthetic",
        "doc_type": doc_type,
        "bg_type": bg_type,
        "curved": curved,
        "occluded": occluded,
    }


def _extract_quad_from_json(json_path: Path, img_w: int, img_h: int) -> np.ndarray | None:
    """Parse SmartDoc / MIDV-500 / MIDV-2020 / custom sidecar JSON quad formats."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    raw = None
    if isinstance(data, dict):
        for key in ("quad", "corners", "points", "polygon"):
            if key in data and isinstance(data[key], list) and len(data[key]) == 4:
                raw = data[key]
                break
        # MIDV-2020 VIA / COCO-like nested structure
        if raw is None and "via_img_metadata" in data:
            for meta in data["via_img_metadata"].values():
                regions = meta.get("regions", [])
                if regions:
                    sa = regions[0].get("shape_attributes", {})
                    xs, ys = sa.get("all_points_x"), sa.get("all_points_y")
                    if xs and ys and len(xs) == 4 and len(ys) == 4:
                        raw = [[xs[i], ys[i]] for i in range(4)]
                        break
    elif isinstance(data, list) and len(data) == 4:
        raw = data

    if raw is None:
        return None

    pts = []
    for item in raw:
        if isinstance(item, dict) and "x" in item and "y" in item:
            pts.append([float(item["x"]), float(item["y"])])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            pts.append([float(item[0]), float(item[1])])
        else:
            return None

    arr = np.asarray(pts, dtype=np.float32)
    # If normalized [0..1], convert to pixels
    if arr.max() <= 1.05:
        arr[:, 0] *= img_w
        arr[:, 1] *= img_h
    return order_quad_points(arr)


def ingest_external_real_samples(
    external_roots: list[Path],
    out_img_dir: Path,
    out_mask_dir: Path,
) -> list[dict[str, Any]]:
    """Scan `ml/data/external/` & `ml/data/real_samples/` for real annotated document samples."""
    records: list[dict[str, Any]] = []
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    counter = 0

    for ext_root in external_roots:
        if not ext_root.exists():
            continue
        for img_path in sorted(ext_root.rglob("*")):
            if img_path.suffix.lower() not in img_exts:
                continue
            if img_path.stem.endswith("_mask") or "masks" in img_path.parts:
                continue

            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]

            # Look for matching mask file or quad JSON sidecar
            mask_candidates = [
                img_path.with_name(f"{img_path.stem}_mask.png"),
                img_path.parent.parent / "masks" / f"{img_path.stem}.png",
            ]
            json_candidates = [
                img_path.with_suffix(".json"),
                img_path.parent.parent / "ground_truth" / f"{img_path.stem}.json",
            ]

            mask_bin: np.ndarray | None = None
            quad_px: np.ndarray | None = None

            for mc in mask_candidates:
                if mc.exists():
                    m = cv2.imread(str(mc), cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        mask_bin = np.where(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) >= 128, 255, 0).astype(np.uint8)
                        break

            for jc in json_candidates:
                if jc.exists():
                    quad_px = _extract_quad_from_json(jc, w, h)
                    if quad_px is not None:
                        break

            if mask_bin is None and quad_px is not None:
                mask_bin = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(mask_bin, np.round(quad_px).astype(np.int32), 255)

            if mask_bin is None:
                continue

            if quad_px is None:
                cnts, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                largest = max(cnts, key=cv2.contourArea)
                hull = cv2.convexHull(largest)
                rect = cv2.minAreaRect(hull)
                quad_px = order_quad_points(cv2.boxPoints(rect))

            img_256 = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            mask_256 = cv2.resize(mask_bin, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            mask_256 = np.where(mask_256 >= 128, 255, 0).astype(np.uint8)

            stem = f"real_{counter:05d}"
            counter += 1
            cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), img_256, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            cv2.imwrite(str(out_mask_dir / f"{stem}.png"), mask_256)

            norm_corners = np.stack([quad_px[:, 0] / max(1, w), quad_px[:, 1] / max(1, h)], axis=1).clip(0.0, 1.0)
            records.append(
                {
                    "id": stem,
                    "image": f"images/{stem}.jpg",
                    "mask": f"masks/{stem}.png",
                    "corners": [[round(float(x), 5), round(float(y), 5)] for x, y in norm_corners],
                    "source": f"real:{ext_root.name}",
                    "doc_type": "real",
                    "bg_type": "real",
                    "curved": False,
                    "occluded": False,
                }
            )

    return records


def build_dataset(
    output_dir: Path,
    train_count: int = 4500,
    val_count: int = 500,
    seed: int = 42,
    workers: int | None = None,
) -> dict[str, Any]:
    """Build hybrid real + synthetic hard-case dataset on disk."""
    img_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingest any real annotated datasets present under ml/data/external & ml/data/real_samples
    external_roots = [
        REPO_ROOT / "ml" / "data" / "external",
        REPO_ROOT / "ml" / "data" / "real_samples",
    ]
    real_records = ingest_external_real_samples(external_roots, img_dir, mask_dir)

    # 2. Generate synthetic hard-case samples in parallel
    total_syn = train_count + val_count
    worker_count = workers or max(1, min(os.cpu_count() or 4, 8))
    tasks = [(i, seed + i * 7919, str(img_dir), str(mask_dir)) for i in range(total_syn)]

    print(
        f"[dataset_builder] Real samples found: {len(real_records)} | "
        f"Generating {total_syn} synthetic hard-case samples using {worker_count} workers..."
    )
    syn_records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as pool:
        for rec in tqdm(pool.map(generate_synthetic_sample, tasks, chunksize=32), total=total_syn, desc="Generating"):
            syn_records.append(rec)

    # Split real records 85/15 between train and val; split synthetic strictly train_count / val_count
    rng = random.Random(seed)
    rng.shuffle(real_records)
    real_val_n = max(1, int(len(real_records) * 0.15)) if len(real_records) >= 2 else 0
    val_records = real_records[:real_val_n] + syn_records[train_count:]
    train_records = real_records[real_val_n:] + syn_records[:train_count]

    low_contrast_bgs = {"bright_cream_desk", "light_wood", "white_desk"}
    low_contrast_ratio = sum(1 for r in syn_records if r["bg_type"] in low_contrast_bgs) / max(1, len(syn_records))

    manifest = {
        "image_size": IMG_SIZE,
        "seed": seed,
        "summary": {
            "total": len(train_records) + len(val_records),
            "train": len(train_records),
            "val": len(val_records),
            "real_samples": len(real_records),
            "synthetic_samples": len(syn_records),
            "low_contrast_desk_ratio": round(low_contrast_ratio, 4),
            "curved_ratio": round(sum(1 for r in syn_records if r["curved"]) / max(1, len(syn_records)), 4),
            "occluded_ratio": round(sum(1 for r in syn_records if r["occluded"]) / max(1, len(syn_records)), 4),
        },
        "train": train_records,
        "val": val_records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[dataset_builder] Saved manifest -> {manifest_path}")
    print(f"[dataset_builder] Summary: {json.dumps(manifest['summary'], ensure_ascii=False)}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hybrid real + synthetic hard-case dataset for doc-seg.onnx")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "ml" / "data" / "processed")
    parser.add_argument("--train-count", type=int, default=4500)
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    build_dataset(
        output_dir=args.out,
        train_count=args.train_count,
        val_count=args.val_count,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

