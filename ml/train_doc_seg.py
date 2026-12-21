"""Train MobileNetV3-Small UNet document segmentation model (`doc-seg.onnx`).

Features:
  - Auto CUDA GPU detection with FP16 AMP (`torch.amp`) + safe batch-size scaling for 6-8GB VRAM
  - CPU-safe fallback configuration if run without CUDA
  - Loss: 0.4 * BCEWithLogitsLoss + 0.4 * DiceLoss + 0.2 * BoundaryLoss
  - Live Albumentations train augmentations (flips, 90-deg rotations, lighting/noise/blur)
  - Full validation metrics: mIoU, Doc Foreground IoU, Dice, Boundary F1, Mean Corner Error (% side)
  - CosineAnnealingLR + Early Stopping + best checkpoint persistence (`ml/checkpoints/best.pt`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset_builder import IMG_SIZE, REPO_ROOT, order_quad_points
from model import DocSegCombinedLoss, MobileDocSegUNet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DocSegDataset(Dataset):
    def __init__(self, data_dir: Path, records: list[dict[str, Any]], augment: bool = False) -> None:
        self.data_dir = data_dir
        self.records = records
        self.augment = augment
        self.transform = (
            A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.35),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(brightness_limit=0.22, contrast_limit=0.22, p=0.6),
                    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=22, val_shift_limit=18, p=0.45),
                    A.OneOf(
                        [
                            A.GaussNoise(std_range=(0.01, 0.05), p=1.0),
                            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                            A.MotionBlur(blur_limit=(3, 5), p=1.0),
                        ],
                        p=0.35,
                    ),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        bgr = cv2.imread(str(self.data_dir / rec["image"]))
        mask = cv2.imread(str(self.data_dir / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            raise FileNotFoundError(f"Missing sample files for {rec['id']}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != IMG_SIZE or rgb.shape[1] != IMG_SIZE:
            rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.transform is not None:
            aug = self.transform(image=rgb, mask=mask)
            rgb = aug["image"]
            mask = aug["mask"]

        img_f = rgb.astype(np.float32) / 255.0
        img_f = (img_f - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1))

        mask_bin = (mask >= 128).astype(np.float32)[None, :, :]
        mask_t = torch.from_numpy(mask_bin)

        corners = np.asarray(rec["corners"], dtype=np.float32).reshape(4, 2)
        corners_t = torch.from_numpy(corners)
        return img_t, mask_t, corners_t


def extract_quad_from_mask(prob_mask: np.ndarray, threshold: float = 0.5) -> np.ndarray | None:
    """Extract normalized [TL, TR, BR, BL] 4-corner quad from 256x256 predicted mask."""
    h, w = prob_mask.shape
    binary = (prob_mask >= threshold).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k3)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k5)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < h * w * 0.03:
        return None

    hull = cv2.convexHull(largest)
    peri = cv2.arcLength(hull, True)

    quad = None
    for eps in (0.015, 0.025, 0.04, 0.06, 0.085):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break

    if quad is None:
        pts = hull.reshape(-1, 2).astype(np.float32)
        if len(pts) >= 4:
            s = pts[:, 0] + pts[:, 1]
            d = pts[:, 0] - pts[:, 1]
            quad = np.stack([pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]], axis=0)
        else:
            quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)

    quad = order_quad_points(quad)
    quad[:, 0] = np.clip((quad[:, 0] + 0.5) / w, 0.0, 1.0)
    quad[:, 1] = np.clip((quad[:, 1] + 0.5) / h, 0.0, 1.0)
    return quad


def compute_boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, tol_px: int = 2) -> float:
    """Compute Boundary F1 within +/- tol_px morphological dilation band."""
    k3 = np.ones((3, 3), dtype=np.uint8)
    pred_edge = cv2.morphologyEx(pred_bin, cv2.MORPH_GRADIENT, k3) > 0
    gt_edge = cv2.morphologyEx(gt_bin, cv2.MORPH_GRADIENT, k3) > 0

    if not pred_edge.any() and not gt_edge.any():
        return 1.0
    if not pred_edge.any() or not gt_edge.any():
        return 0.0

    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    gt_dil = cv2.dilate(gt_edge.astype(np.uint8), k_tol) > 0
    pred_dil = cv2.dilate(pred_edge.astype(np.uint8), k_tol) > 0

    precision = float((pred_edge & gt_dil).sum()) / max(1.0, float(pred_edge.sum()))
    recall = float((gt_edge & pred_dil).sum()) / max(1.0, float(gt_edge.sum()))
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    model.eval()
    doc_ious: list[float] = []
    bg_ious: list[float] = []
    dices: list[float] = []
    bf1s: list[float] = []
    corner_errs: list[float] = []
    corner_detected = 0
    total_samples = 0

    for imgs, masks, gt_corners in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
        gts = masks.numpy()[:, 0]
        gt_c_np = gt_corners.numpy()

        for i in range(probs.shape[0]):
            total_samples += 1
            pred_b = (probs[i] >= threshold).astype(np.uint8)
            gt_b = (gts[i] >= 0.5).astype(np.uint8)

            inter_fg = float((pred_b & gt_b).sum())
            union_fg = float((pred_b | gt_b).sum())
            doc_iou = (inter_fg + 1e-6) / (union_fg + 1e-6)

            pred_bg = 1 - pred_b
            gt_bg = 1 - gt_b
            inter_bg = float((pred_bg & gt_bg).sum())
            union_bg = float((pred_bg | gt_bg).sum())
            bg_iou = (inter_bg + 1e-6) / (union_bg + 1e-6)

            dice = (2.0 * inter_fg + 1e-6) / (float(pred_b.sum()) + float(gt_b.sum()) + 1e-6)
            doc_ious.append(doc_iou)
            bg_ious.append(bg_iou)
            dices.append(dice)
            bf1s.append(compute_boundary_f1(pred_b, gt_b, tol_px=2))

            pred_quad = extract_quad_from_mask(probs[i], threshold=threshold)
            if pred_quad is not None:
                corner_detected += 1
                dist = np.linalg.norm(pred_quad - gt_c_np[i], axis=1).mean()
                corner_errs.append(float(dist) * 100.0)
            else:
                corner_errs.append(25.0)

    doc_iou_mean = float(np.mean(doc_ious))
    bg_iou_mean = float(np.mean(bg_ious))
    miou_mean = 0.5 * (doc_iou_mean + bg_iou_mean)
    return {
        "miou": round(miou_mean, 5),
        "doc_iou": round(doc_iou_mean, 5),
        "bg_iou": round(bg_iou_mean, 5),
        "dice": round(float(np.mean(dices)), 5),
        "boundary_f1": round(float(np.mean(bf1s)), 5),
        "mean_corner_error_pct": round(float(np.mean(corner_errs)), 3),
        "corner_detect_rate": round(corner_detected / max(1, total_samples), 4),
    }


def train(
    data_dir: Path,
    checkpoint_dir: Path,
    report_path: Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float = 1.2e-3,
    patience: int = 7,
    min_miou: float = 0.92,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    if use_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        auto_bs = 32 if vram_gb >= 6.5 else 16
        auto_epochs = 22
        print(f"[train_doc_seg] GPU detected: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM) | FP16 AMP enabled")
    else:
        cpu_threads = os.cpu_count() or 4
        torch.set_num_threads(min(16, max(2, cpu_threads // 2)))
        auto_bs = 32 if cpu_threads >= 12 else 16
        auto_epochs = 14
        print(f"[train_doc_seg] CPU mode ({cpu_threads} logical threads, torch_threads={torch.get_num_threads()}) | optimized schedule.")

    # Use local workspace backbone cache when present so training works 100% offline
    local_hub_ckpt = checkpoint_dir / "hub" / "checkpoints" / "mobilenet_v3_small-047dcff4.pth"
    if local_hub_ckpt.exists():
        os.environ["TORCH_HOME"] = str(checkpoint_dir)

    eff_bs = batch_size or auto_bs
    eff_epochs = epochs or auto_epochs

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    train_records = manifest["train"]
    val_records = manifest["val"]
    if not use_cuda:
        cpu_cap = 2400 if (os.cpu_count() or 4) >= 16 else 1200
        if len(train_records) > cpu_cap:
            train_records = train_records[:cpu_cap]

    train_ds = DocSegDataset(data_dir, train_records, augment=True)
    val_ds = DocSegDataset(data_dir, val_records, augment=False)

    num_workers = 4 if use_cuda else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=eff_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eff_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )

    model = MobileDocSegUNet(pretrained=True).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[train_doc_seg] MobileDocSegUNet parameters: {param_count:,} | train={len(train_ds)} | val={len(val_ds)} | bs={eff_bs} | epochs={eff_epochs}")

    criterion = DocSegCombinedLoss(bce_weight=0.4, dice_weight=0.4, boundary_weight=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=eff_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    best_ckpt = checkpoint_dir / "best.pt"

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    stale_epochs = 0
    t_start = time.time()

    for epoch in range(1, eff_epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        t_ep = time.time()

        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(imgs)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        metrics = evaluate_model(model, val_loader, device)
        ep_sec = time.time() - t_ep

        # Selection score balances document foreground IoU + Boundary F1
        sel_score = 0.65 * metrics["doc_iou"] + 0.35 * metrics["boundary_f1"]
        improved = sel_score > best_score
        if improved:
            best_score = sel_score
            best_metrics = dict(metrics)
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                    "input_size": IMG_SIZE,
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                    "param_count": param_count,
                },
                best_ckpt,
            )
        else:
            stale_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "sec": round(ep_sec, 1),
            **metrics,
        }
        history.append(row)
        star = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{eff_epochs} ({ep_sec:4.1f}s) | loss={avg_loss:.4f} | "
            f"mIoU={metrics['miou']:.4f} | DocIoU={metrics['doc_iou']:.4f} | "
            f"Dice={metrics['dice']:.4f} | BoundF1={metrics['boundary_f1']:.4f} | "
            f"CornerErr={metrics['mean_corner_error_pct']:.2f}%{star}",
            flush=True,
        )

        # Early stop only after minimum convergence epochs
        if stale_epochs >= patience and epoch >= 10 and best_metrics.get("miou", 0.0) >= min_miou:
            print(f"[train_doc_seg] Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
            break

    total_sec = time.time() - t_start
    summary = {
        "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "param_count": param_count,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "total_train_sec": round(total_sec, 1),
        "best_metrics": best_metrics,
        "checkpoint": str(best_ckpt),
        "history": history,
    }
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_doc_seg] Done in {total_sec:.1f}s | Best checkpoint: {best_ckpt}")
    print(f"[train_doc_seg] Best Validation Metrics: {json.dumps(best_metrics)}")

    if best_metrics.get("miou", 0.0) < min_miou or best_metrics.get("doc_iou", 0.0) < min_miou:
        raise RuntimeError(
            f"Validation accuracy below required threshold {min_miou:.2f}: "
            f"mIoU={best_metrics.get('miou')}, doc_iou={best_metrics.get('doc_iou')}"
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small UNet for I Love Scan doc-seg.onnx")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "processed")
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "ml" / "checkpoints")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "ml" / "reports" / "train_metrics.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--min-miou", type=float, default=0.92)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        report_path=args.report,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_miou=args.min_miou,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

