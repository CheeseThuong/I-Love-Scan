"""Export trained MobileDocSegUNet checkpoint (`ml/checkpoints/best.pt`) to optimized ONNX.

Pipeline:
  1. Export to ONNX opset 17 (`[1, 3, 256, 256]` -> `[1, 1, 256, 256]` logits)
  2. Simplify graph via `onnxsim` (if installed) + ONNX checker validation
  3. Evaluate optional INT8 dynamic quantization (or FP16) vs FP32 on validation set:
     picks the most compact model <= 5 MB with mIoU drop <= 0.5% and PyTorch-vs-ORT
     `max_abs_diff < 1e-2`
  4. Verify strict numerical parity (`max_abs_diff < 1e-2`) against PyTorch on real val images
  5. Deploy to `public/models/doc-seg.onnx` + write `public/models/doc-seg.meta.json`
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from dataset_builder import IMG_SIZE, REPO_ROOT
from model import MobileDocSegUNet
from train_doc_seg import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_boundary_f1,
    extract_quad_from_mask,
)

MAX_MODEL_BYTES = 5 * 1024 * 1024  # 5.0 MB strict mobile budget


def preprocess_rgb(rgb: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)


def evaluate_onnx_on_val(
    onnx_path: Path,
    data_dir: Path,
    val_records: list[dict[str, Any]],
    threshold: float = 0.5,
) -> dict[str, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    doc_ious: list[float] = []
    bg_ious: list[float] = []
    dices: list[float] = []
    bf1s: list[float] = []
    corner_errs: list[float] = []
    latencies_ms: list[float] = []

    for rec in val_records:
        bgr = cv2.imread(str(data_dir / rec["image"]))
        mask = cv2.imread(str(data_dir / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = preprocess_rgb(rgb)

        t0 = time.perf_counter()
        logits = sess.run([out_name], {in_name: inp})[0][0, 0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        pred_b = (probs >= threshold).astype(np.uint8)
        gt_b = (cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) >= 128).astype(np.uint8)

        inter_fg = float((pred_b & gt_b).sum())
        union_fg = float((pred_b | gt_b).sum())
        doc_iou = (inter_fg + 1e-6) / (union_fg + 1e-6)

        inter_bg = float(((1 - pred_b) & (1 - gt_b)).sum())
        union_bg = float(((1 - pred_b) | (1 - gt_b)).sum())
        bg_iou = (inter_bg + 1e-6) / (union_bg + 1e-6)

        dice = (2.0 * inter_fg + 1e-6) / (float(pred_b.sum()) + float(gt_b.sum()) + 1e-6)
        doc_ious.append(doc_iou)
        bg_ious.append(bg_iou)
        dices.append(dice)
        bf1s.append(compute_boundary_f1(pred_b, gt_b, tol_px=2))

        gt_quad = np.asarray(rec["corners"], dtype=np.float32).reshape(4, 2)
        pred_quad = extract_quad_from_mask(probs, threshold=threshold)
        if pred_quad is not None:
            corner_errs.append(float(np.linalg.norm(pred_quad - gt_quad, axis=1).mean()) * 100.0)
        else:
            corner_errs.append(25.0)

    doc_iou_m = float(np.mean(doc_ious))
    bg_iou_m = float(np.mean(bg_ious))
    return {
        "miou": round(0.5 * (doc_iou_m + bg_iou_m), 5),
        "doc_iou": round(doc_iou_m, 5),
        "dice": round(float(np.mean(dices)), 5),
        "boundary_f1": round(float(np.mean(bf1s)), 5),
        "mean_corner_error_pct": round(float(np.mean(corner_errs)), 3),
        "ort_cpu_mean_ms": round(float(np.mean(latencies_ms)), 2),
    }


def measure_pytorch_vs_ort_diff(
    model: torch.nn.Module,
    onnx_path: Path,
    data_dir: Path,
    val_records: list[dict[str, Any]],
    sample_count: int = 16,
) -> tuple[float, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    model.eval()

    with torch.no_grad():
        for rec in val_records[:sample_count]:
            bgr = cv2.imread(str(data_dir / rec["image"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            inp = preprocess_rgb(rgb)

            pt_logits = model(torch.from_numpy(inp)).numpy()
            ort_logits = sess.run([out_name], {in_name: inp})[0]

            pt_prob = 1.0 / (1.0 + np.exp(-np.clip(pt_logits, -30.0, 30.0)))
            ort_prob = 1.0 / (1.0 + np.exp(-np.clip(ort_logits, -30.0, 30.0)))

            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(pt_logits - ort_logits))))
            max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_prob - ort_prob))))

    return max_logit_diff, max_prob_diff


def export_model(
    checkpoint_path: Path,
    data_dir: Path,
    output_onnx: Path,
    output_meta: Path,
    try_quantize: bool = True,
) -> dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run ml/train_doc_seg.py first.")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MobileDocSegUNet(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    work_dir = checkpoint_path.parent / "onnx_build"
    work_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = work_dir / "doc-seg-fp32.onnx"

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    print(f"[export_onnx] Exporting MobileDocSegUNet -> {fp32_path} (opset 17)...")
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["mask_logits"],
        dynamo=False,
    )

    # Simplify graph if onnxsim is installed
    simplified = False
    try:
        import onnxsim  # type: ignore

        loaded = onnx.load(str(fp32_path))
        simp_model, ok = onnxsim.simplify(loaded)
        if ok:
            onnx.save(simp_model, str(fp32_path))
            simplified = True
            print("[export_onnx] Graph simplified with onnxsim.")
    except Exception:
        pass

    onnx.checker.check_model(onnx.load(str(fp32_path)))

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    val_records = manifest["val"]

    fp32_size = fp32_path.stat().st_size
    fp32_logit_diff, fp32_prob_diff = measure_pytorch_vs_ort_diff(model, fp32_path, data_dir, val_records)
    fp32_metrics = evaluate_onnx_on_val(fp32_path, data_dir, val_records)
    print(
        f"[export_onnx] FP32: size={fp32_size / (1024 * 1024):.2f} MB | "
        f"max_logit_diff={fp32_logit_diff:.6f} | max_prob_diff={fp32_prob_diff:.6f} | "
        f"mIoU={fp32_metrics['miou']:.4f} | DocIoU={fp32_metrics['doc_iou']:.4f} | "
        f"CornerErr={fp32_metrics['mean_corner_error_pct']:.2f}% | ORT={fp32_metrics['ort_cpu_mean_ms']:.1f}ms"
    )

    chosen_path = fp32_path
    chosen_precision = "fp32"
    chosen_metrics = fp32_metrics
    chosen_logit_diff = fp32_logit_diff
    chosen_prob_diff = fp32_prob_diff

    # Optionally test INT8 dynamic quantization to shrink bundle size further while guaranteeing
    # <= 0.5% mIoU drop and max_abs_diff < 1e-2 (only select if strictly valid!)
    if try_quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q8_path = work_dir / "doc-seg-int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(q8_path),
                weight_type=QuantType.QUInt8,
            )
            q8_size = q8_path.stat().st_size
            q8_logit_diff, q8_prob_diff = measure_pytorch_vs_ort_diff(model, q8_path, data_dir, val_records)
            q8_metrics = evaluate_onnx_on_val(q8_path, data_dir, val_records)
            miou_drop = fp32_metrics["miou"] - q8_metrics["miou"]
            print(
                f"[export_onnx] INT8: size={q8_size / (1024 * 1024):.2f} MB | "
                f"max_logit_diff={q8_logit_diff:.5f} | max_prob_diff={q8_prob_diff:.5f} | "
                f"mIoU={q8_metrics['miou']:.4f} (drop={miou_drop * 100:.2f}%)"
            )
            if (
                q8_size < fp32_size
                and q8_size <= MAX_MODEL_BYTES
                and miou_drop <= 0.005
                and q8_logit_diff < 1e-2
                and q8_metrics["miou"] >= 0.92
            ):
                chosen_path = q8_path
                chosen_precision = "int8-dynamic"
                chosen_metrics = q8_metrics
                chosen_logit_diff = q8_logit_diff
                chosen_prob_diff = q8_prob_diff
        except Exception as exc:
            print(f"[export_onnx] INT8 dynamic quantization skipped ({exc}); using FP32.")

    # Hard quality & size gates
    final_size = chosen_path.stat().st_size
    if final_size > MAX_MODEL_BYTES:
        raise RuntimeError(f"Exported ONNX exceeds 5 MB limit: {final_size / (1024 * 1024):.2f} MB")
    if chosen_logit_diff >= 1e-2:
        raise RuntimeError(f"PyTorch vs ONNX Runtime parity failed: max_abs_diff={chosen_logit_diff:.6f} >= 1e-2")
    if chosen_metrics["miou"] < 0.92:
        raise RuntimeError(f"Exported ONNX mIoU {chosen_metrics['miou']:.4f} < 0.92")

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen_path, output_onnx)

    meta = {
        "version": "1.0.0",
        "architecture": "MobileNetV3-Small-UNet",
        "precision": chosen_precision,
        "opset": 17,
        "simplified": simplified,
        "inputName": "image",
        "outputName": "mask_logits",
        "inputShape": [1, 3, IMG_SIZE, IMG_SIZE],
        "outputShape": [1, 1, IMG_SIZE, IMG_SIZE],
        "inputSize": IMG_SIZE,
        "channelOrder": "rgb",
        "pixelScale": 255,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "threshold": 0.5,
        "sizeBytes": final_size,
        "sizeMb": round(final_size / (1024 * 1024), 3),
        "maxAbsDiff": round(chosen_logit_diff, 6),
        "maxProbDiff": round(chosen_prob_diff, 6),
        "miou": chosen_metrics["miou"],
        "docIou": chosen_metrics["doc_iou"],
        "dice": chosen_metrics["dice"],
        "boundaryF1": chosen_metrics["boundary_f1"],
        "meanCornerErrorPct": chosen_metrics["mean_corner_error_pct"],
        "ortCpuMeanMs": chosen_metrics["ort_cpu_mean_ms"],
        "exportedAt": datetime.now(timezone.utc).isoformat(),
    }
    output_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[export_onnx] Deployed -> {output_onnx} ({meta['sizeMb']} MB, {chosen_precision})")
    print(f"[export_onnx] Metadata -> {output_meta}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained doc-seg model to public/models/doc-seg.onnx")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "ml" / "checkpoints" / "best.pt")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "processed")
    parser.add_argument("--output-onnx", type=Path, default=REPO_ROOT / "public" / "models" / "doc-seg.onnx")
    parser.add_argument("--output-meta", type=Path, default=REPO_ROOT / "public" / "models" / "doc-seg.meta.json")
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    export_model(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_onnx=args.output_onnx,
        output_meta=args.output_meta,
        try_quantize=not args.no_quantize,
    )


if __name__ == "__main__":
    main()

