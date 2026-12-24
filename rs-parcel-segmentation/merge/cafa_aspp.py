"""CAFA-ASPP for a controlled DeepLabV3+ ablation.

Reproduced from Figs. 4-5 and Eqs. (1)-(7) of:
"Feature-Aligned Cell Detection for Heterogeneous Microscopic Images With
Focal Attenuated Distance Transform", IEEE T-ASE, 2026.

The original paper does not publish implementation details for every channel
width. This implementation follows the diagrams and equations directly while
keeping the DeepLabV3+ ASPP input/output width and dropout unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Hardswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3.0, inplace=True) / 6.0


class CoordinateAttention(nn.Module):
    """Coordinate attention used to refine the concatenated CAFA features."""

    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            Hardswish(),
        )
        self.attn_h = nn.Conv2d(hidden, channels, kernel_size=1)
        self.attn_v = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):
        _, _, h, w = x.shape
        # Average over height and width respectively, preserving coordinates.
        context_h = x.mean(dim=2, keepdim=True)  # N,C,1,W
        context_v = x.mean(dim=3, keepdim=True).transpose(2, 3)  # N,C,1,H
        context = self.shared(torch.cat([context_h, context_v], dim=3))
        context_h, context_v = torch.split(context, [w, h], dim=3)
        context_v = context_v.transpose(2, 3)
        weight_h = torch.sigmoid(self.attn_h(context_h))
        weight_v = torch.sigmoid(self.attn_v(context_v))
        return x * weight_h * weight_v


class OffsetHead(nn.Module):
    """1x1 Conv-BN-LeakyReLU + 3x3 Conv offset head from Fig. 4."""

    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(hidden_channels, 2, kernel_size=3, padding=1),
        )
        # Identity alignment at initialization is more stable than random warps.
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self, x):
        return self.block(x)


def align_feature(feature, offset):
    """Differentiable bilinear alignment in Eq. (7); offsets are in pixels."""

    n, _, h, w = feature.shape
    dtype, device = feature.dtype, feature.device
    y = torch.linspace(-1.0, 1.0, h, dtype=dtype, device=device)
    x = torch.linspace(-1.0, 1.0, w, dtype=dtype, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(n, -1, -1, -1)

    # offset[:, 0] is vertical and offset[:, 1] is horizontal (paper notation).
    offset_y = offset[:, 0] * (2.0 / max(h - 1, 1))
    offset_x = offset[:, 1] * (2.0 / max(w - 1, 1))
    sampling_grid = base_grid + torch.stack([offset_x, offset_y], dim=-1)
    return F.grid_sample(
        feature,
        sampling_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


class CAFA(nn.Module):
    """Coordinate-Attention-based Feature Alignment from Fig. 4."""

    def __init__(self, low_channels, high_channels):
        super().__init__()
        self.low_projection = nn.Sequential(
            nn.Conv2d(low_channels, high_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(high_channels),
        )
        merged_channels = 2 * high_channels
        self.coordinate_attention = CoordinateAttention(merged_channels)
        self.low_offset = OffsetHead(merged_channels, high_channels)
        self.high_offset = OffsetHead(merged_channels, high_channels)

    def forward(self, low_feature, high_feature):
        low_feature = self.low_projection(low_feature)
        if low_feature.shape[-2:] != high_feature.shape[-2:]:
            low_feature = F.interpolate(
                low_feature,
                size=high_feature.shape[-2:],
                mode="bilinear",
                align_corners=True,
            )

        merged = torch.cat([low_feature, high_feature], dim=1)
        refined = self.coordinate_attention(merged)
        aligned_low = align_feature(low_feature, self.low_offset(refined))
        aligned_high = align_feature(high_feature, self.high_offset(refined))
        # Eq. (6): [A(Flr, tau_lr) + A(Fhr, tau_hr), Fhr].
        return torch.cat([aligned_low + aligned_high, high_feature], dim=1)


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        padding = dilation if kernel_size == 3 else 0
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )


class PoolingBranch(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.project = ConvBNAct(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.project(self.pool(x))


class CAFAASPP(nn.Module):
    """Feature Alignment-Enhanced ASPP from Fig. 5.

    Rates remain configurable. For the controlled remote-sensing experiment,
    use the baseline's (6, 12, 18) so CAFA is the only experimental variable.
    """

    def __init__(self, in_channels, out_channels=256, atrous_rates=(6, 12, 18), dropout=0.5):
        super().__init__()
        if len(atrous_rates) != 3:
            raise ValueError("CAFA-ASPP requires exactly three atrous rates")

        self.stem = ConvBNAct(in_channels, out_channels, kernel_size=3)
        self.direct_branch = ConvBNAct(out_channels, out_channels, kernel_size=1)
        self.atrous_branches = nn.ModuleList(
            ConvBNAct(out_channels, out_channels, kernel_size=3, dilation=rate)
            for rate in atrous_rates
        )
        self.pooling_branch = PoolingBranch(out_channels, out_channels)
        self.aligners = nn.ModuleList(
            [CAFA(out_channels, out_channels) for _ in range(4)]
        )

        # One direct C-channel branch plus four 2C-channel CAFA outputs.
        merged_channels = out_channels * 9
        self.project = nn.Sequential(
            nn.Conv2d(merged_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        reference = self.stem(x)
        outputs = [self.direct_branch(reference)]
        for branch, aligner in zip(self.atrous_branches, self.aligners[:3]):
            outputs.append(aligner(branch(reference), reference))
        pooled = self.pooling_branch(reference)
        outputs.append(self.aligners[3](pooled, reference))
        return self.project(torch.cat(outputs, dim=1))

