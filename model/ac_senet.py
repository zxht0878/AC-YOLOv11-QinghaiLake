# -*- coding: utf-8 -*-
"""
AC-SENet backbone (Paper §§3.4.1–3.4.3)
- Squeeze: Dual-Modal Pooling (Soft Pooling + Global Max Pooling; Eqs. (1)–(3) concept)
- Excitation: Dual-Path Excitation Block (DPEB): channel re-calibration + spatial modulation
- Adjustment: multi-scale dynamic weighting + deformable feature calibration (placeholder)
- Built on ResNet-152; outputs C3, C4, C5 to the YOLO neck.
Note: This is a readable skeleton aligned with the paper; not intended as a runnable implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet152


# -------------------------
# 3.4.1 Squeeze: Dual-Modal Pooling
# -------------------------
class SoftPooling1x1(nn.Module):
    """
    Soft Pooling (Eqs. (1)–(2) concept):
    For U∈R^{B×C×H×W}, apply softmax over spatial positions to emphasize high responses,
    then compute a weighted mean -> 1×1×C descriptor.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)                 # [B, C, HW]
        w = torch.softmax(x_flat, dim=-1)         # soft weights across spatial positions
        y = (w * x_flat).sum(dim=-1, keepdim=True)  # [B, C, 1]
        return y.view(B, C, 1, 1)                 # [B, C, 1, 1]


class DualModalSqueeze(nn.Module):
    """
    Dual-modal squeeze: SoftPooling + Global Max Pooling fused by a learnable α (Eq. (3)):
    Z_fused = α*y_soft + (1-α)*z_max, α∈[0,1].
    """
    def __init__(self, channels: int, alpha_init: float = 0.5):
        super().__init__()
        self.softpool = SoftPooling1x1()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_soft = self.softpool(x)                     # [B, C, 1, 1]
        z_max = F.adaptive_max_pool2d(x, 1)          # [B, C, 1, 1]
        a = torch.clamp(self.alpha, 0.0, 1.0)        # constrain α∈[0,1]
        z_fused = a * y_soft + (1.0 - a) * z_max
        return z_fused


# -------------------------
# 3.4.2 Excitation: DPEB (channel + spatial)
# -------------------------
class HardSigmoid(nn.Module):
    def forward(self, x):
        # Approximate hard-sigmoid: ReLU6(x+3)/6
        return F.relu6(x + 3.0) / 6.0


class ChannelExcitation(nn.Module):
    """
    Channel excitation: FC reduce → LeakyReLU → FC expand → Hard-Sigmoid.
    Produces S∈[0,1] for per-channel re-calibration.
    """
    def __init__(self, channels: int, reduction: int = 16, negative_slope: float = 0.2):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.gate = HardSigmoid()

    def forward(self, z_fused: torch.Tensor) -> torch.Tensor:
        s = self.fc2(self.act(self.fc1(z_fused)))     # [B, C, 1, 1]
        return self.gate(s)


class SpatialModulation(nn.Module):
    """
    Spatial modulation: depthwise 3×3 + pointwise 1×1 to produce a spatial attention map,
    then element-wise modulate the re-calibrated features.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x_recal: torch.Tensor) -> torch.Tensor:
        m = self.pw(self.dw(x_recal))                 # [B, C, H, W]
        return x_recal * torch.sigmoid(m)


class DPEB(nn.Module):
    """
    Dual-Path Excitation Block (DPEB)
    - Dual-modal squeeze → channel excitation → spatial modulation.
    - Emphasizes city-wall edges, corners, and ditch shadows; suppresses background clutter.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = DualModalSqueeze(channels)
        self.channel_excitation = ChannelExcitation(channels, reduction=reduction)
        self.spatial = SpatialModulation(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_fused = self.squeeze(x)                     # [B, C, 1, 1]
        s = self.channel_excitation(z_fused)          # [B, C, 1, 1]
        x_recal = x * s                               # channel re-calibration
        out = self.spatial(x_recal)                   # spatial modulation
        return out


# -------------------------
# 3.4.3 Adjustment: multi-scale weighting + deformable calibration (placeholder)
# -------------------------
class DeformableFeatureCalibration(nn.Module):
    """
    Placeholder for deformable convolutional calibration:
    In practice, replace with mmcv.ops.DeformConv2d or torchvision.ops.deform_conv2d.
    Here we show a simple conv+BN+ReLU as a readable placeholder.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.refine = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.refine(x)))


class AdjustmentBlock(nn.Module):
    """
    Multi-scale dynamic weighting (Eq. (4) concept) + deformable calibration + residual (Eq. (5)):
    Input: three scale-specific features {X1', X2', X3'} aligned to the same channel count C.
    Output: X_final.
    """
    def __init__(self, channels: int, num_scales: int = 3):
        super().__init__()
        self.score_conv = nn.Conv1d(in_channels=num_scales, out_channels=num_scales, kernel_size=1, bias=True)
        self.deform = DeformableFeatureCalibration(channels)

    def forward(self, xs):
        # xs: List[Tensor], each [B, C, H, W]
        x_stack = torch.stack(xs, dim=1)              # [B, K, C, H, W], K=3
        B, K, C, H, W = x_stack.shape

        # channel-wise softmax weights per scale
        scores = x_stack.mean(dim=[-1, -2])           # [B, K, C] (spatial avg)
        logits = self.score_conv(scores)              # [B, K, C]
        weights = torch.softmax(logits, dim=1)        # [B, K, C]
        weights = weights.view(B, K, C, 1, 1)

        # fuse: sum_k w_{k,c} * X'_k
        x_fused = (x_stack * weights).sum(dim=1)      # [B, C, H, W]

        # deformable (placeholder) + residual
        x_cal = self.deform(x_fused)
        x_final = x_cal + x_fused
        return x_final


# -------------------------
# ResNet-152 backbone + attention/adjustment
# -------------------------
class AC_SENet(nn.Module):
    """
    ResNet-152 backbone with DPEB + Adjustment blocks.
    Returns C3 (1/8), C4 (1/16), C5 (1/32) feature maps for the YOLO neck.
    """
    def __init__(self, pretrained: bool = False, out_indices=(2, 3, 4)):
        super().__init__()
        base = resnet152(weights=None if not pretrained else None)  # placeholder: no weights loaded

        # ResNet stem
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        # ResNet stages
        self.layer1 = base.layer1  # 1/4
        self.layer2 = base.layer2  # 1/8  -> C3
        self.layer3 = base.layer3  # 1/16 -> C4
        self.layer4 = base.layer4  # 1/32 -> C5

        # Attention (DPEB) after each stage
        self.att2 = DPEB(channels=512)    # ResNet-152 layer2 output: 512
        self.att3 = DPEB(channels=1024)
        self.att4 = DPEB(channels=2048)

        # Adjustment blocks (multi-scale fusion + deformable placeholder)
        self.adj2 = AdjustmentBlock(channels=512)
        self.adj3 = AdjustmentBlock(channels=1024)
        self.adj4 = AdjustmentBlock(channels=2048)

        self.out_indices = out_indices

    def forward(self, x: torch.Tensor):
        # stem
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        # stages
        x1 = self.layer1(x)                    # 1/4
        x2 = self.layer2(x1)                   # 1/8
        x3 = self.layer3(x2)                   # 1/16
        x4 = self.layer4(x3)                   # 1/32

        # attention-enhanced features
        c3 = self.att2(x2)
        c4 = self.att3(x3)
        c5 = self.att4(x4)

        # “multi-scale” adjustment (demo: reuse same-scale features as three streams)
        c3 = self.adj2([c3, c3, c3])
        c4 = self.adj3([c4, c4, c4])
        c5 = self.adj4([c5, c5, c5])

        # outputs to the YOLO neck
        return (c3, c4, c5)
