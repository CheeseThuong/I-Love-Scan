"""Lightweight MobileNetV3-Small UNet for real-time Web/Mobile Document Segmentation.

Input : [B, 3, 256, 256] RGB float32 normalized with ImageNet mean/std
Output: [B, 1, 256, 256] float32 logits (apply sigmoid >= threshold for binary mask)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class DSConvBlock(nn.Module):
    """Depthwise-separable Conv-BN-Hardswish block for compact, fast WASM inference."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.Hardswish(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            DSConvBlock(in_ch + skip_ch, out_ch),
            DSConvBlock(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class MobileDocSegUNet(nn.Module):
    """Compact MobileNetV3-Small UNet (~1.05M params, <= 4.3 MB FP32 ONNX)."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        feats = backbone.features

        # MobileNetV3-Small multi-scale encoder taps for 256x256 input:
        # s1 (stride  2): 16 ch, 128x128
        # s2 (stride  4): 16 ch,  64x64
        # s3 (stride  8): 24 ch,  32x32
        # s4 (stride 16): 48 ch,  16x16
        # s5 (stride 32): 576 ch,  8x8
        self.enc1 = feats[0:1]
        self.enc2 = feats[1:2]
        self.enc3 = feats[2:4]
        self.enc4 = feats[4:9]
        self.enc5 = feats[9:13]

        # Compact bottleneck projection (576 -> 128) keeps model size <= 4.3 MB FP32
        self.bottleneck = nn.Sequential(
            nn.Conv2d(576, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(inplace=True),
            DSConvBlock(128, 128),
        )

        self.dec4 = DecoderStage(128, 48, 80)
        self.dec3 = DecoderStage(80, 24, 56)
        self.dec2 = DecoderStage(56, 16, 40)
        self.dec1 = DecoderStage(40, 16, 28)

        # Full-resolution boundary refinement branch (256x256)
        self.stem_refiner = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
        )
        self.head = nn.Sequential(
            DSConvBlock(28 + 16, 24),
            nn.Conv2d(24, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stem = self.stem_refiner(x)
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        s5 = self.enc5(s4)

        b = self.bottleneck(s5)
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([up, stem], dim=1))


class DocSegCombinedLoss(nn.Module):
    """0.4 * BCEWithLogitsLoss + 0.4 * DiceLoss + 0.2 * BoundaryLoss.

    BoundaryLoss extracts a 5px-wide morphological gradient band around the GT document
    contour and penalizes both logit BCE and soft Dice inside that band so paper edges
    and corners stay razor-sharp without rounding.
    """

    def __init__(self, bce_weight: float = 0.4, dice_weight: float = 0.4, boundary_weight: float = 0.2) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight

    @staticmethod
    def _dice_loss(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()

    @staticmethod
    def _boundary_band(targets: torch.Tensor) -> torch.Tensor:
        # Morphological gradient: dilate(5x5) - erode(5x5) isolates the 4 document edges
        dilated = F.max_pool2d(targets, kernel_size=5, stride=1, padding=2)
        eroded = -F.max_pool2d(-targets, kernel_size=5, stride=1, padding=2)
        band = (dilated - eroded).clamp(0.0, 1.0)
        return band

    @staticmethod
    def _soft_edge_map(probs: torch.Tensor) -> torch.Tensor:
        dilated = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool2d(-probs, kernel_size=3, stride=1, padding=1)
        return (dilated - eroded).clamp(0.0, 1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)
        dice = self._dice_loss(probs, targets)

        # Boundary loss: weighted BCE focused on the 5px contour band + soft-edge Dice
        gt_band = self._boundary_band(targets)
        pixel_bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        band_bce = (pixel_bce * gt_band).sum(dim=(1, 2, 3)) / (gt_band.sum(dim=(1, 2, 3)) + 1.0)
        pred_edge = self._soft_edge_map(probs)
        gt_edge = self._soft_edge_map(targets)
        edge_dice = self._dice_loss(pred_edge, gt_edge)
        boundary_loss = 0.5 * band_bce.mean() + 0.5 * edge_dice

        return (
            self.bce_weight * bce
            + self.dice_weight * dice
            + self.boundary_weight * boundary_loss
        )

