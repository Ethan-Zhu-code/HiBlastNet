# Copyright (c) OpenMMLab. All rights reserved.
"""C₂BPNet-Small with a randomly initialized MSCANgcaa encoder.

Architecture reference: https://github.com/JLab724/C2BPNet/tree/09bc61b
Only the Small variant is implemented. It uses split-axis attention with
soft structural contrast in all four stages and a deformable DSCS decoder.
"""

import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .c2bpnet_head import LightHamHead
from .segformer_utils import DropPath, init_conv_layer, init_layer_norm, init_linear_layer


class GeoPrior(nn.Module):
    """Combine distance, intensity decay and soft contrast along each axis."""

    def __init__(self, channels, heads):
        super().__init__()
        frequencies = 1.0 / (10000 ** torch.linspace(0, 1, channels // heads // 2))
        self.register_buffer("angle", frequencies.repeat_interleave(2))
        exponent = -2 - 4 * torch.arange(heads, dtype=torch.float) / heads
        self.register_buffer("decay", torch.log(1 - 2 ** exponent))
        self.weight = nn.Parameter(torch.ones(2, 1, 1, 1))
        self.sigma = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _difference(intensity):
        return intensity.unsqueeze(-1) - intensity.unsqueeze(-2)

    def _axis_decay(self, intensity):
        index = torch.arange(intensity.shape[-1], device=intensity.device, dtype=self.decay.dtype)
        distance = (index[:, None] - index[None, :]).abs()
        decay = self.decay[:, None, None, None]
        intensity_decay = self._difference(intensity).abs() * decay
        return self.weight[0] * (distance * decay) + self.weight[1] * intensity_decay

    def _soft_contrast(self, intensity):
        # Keep the two difference paths separate for the original AMP gradient order.
        return torch.exp(-self._difference(intensity).square() / (2 * self.sigma.square() + 1e-6))

    def forward(self, x):
        height, width = x.shape[-2:]
        intensity = x.max(dim=1, keepdim=True).values.sigmoid()
        index = torch.arange(height * width, device=x.device, dtype=self.angle.dtype)
        phase = (index[:, None] * self.angle).reshape(height, width, -1)
        vertical = intensity.transpose(-2, -1)
        decay_h = self._axis_decay(vertical)
        decay_w = self._axis_decay(intensity)
        mask_h = decay_h + self._soft_contrast(vertical)
        mask_w = decay_w + self._soft_contrast(intensity)
        return phase.sin(), phase.cos(), mask_h, mask_w


def _rotate(x, sin, cos):
    rotated = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    return x * cos + rotated * sin


class LocalPositionEncoding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)

    def forward(self, x):
        return self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class SplitAxisAttention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.lepe = LocalPositionEncoding(channels)
        self.out_proj = nn.Linear(channels, channels)

    @staticmethod
    def _attend(q, k, v, mask):
        # Finite Q and K can produce scores above 65504 before softmax.
        # Keep the dot product in FP32 even when the outer AMP context is FP16.
        with torch.autocast(device_type=q.device.type, enabled=False):
            if q.dtype in (torch.float16, torch.bfloat16):
                q, k = q.float(), k.float()
            scores = q @ k.transpose(-1, -2) + mask
        return scores.softmax(-1).to(v.dtype) @ v

    def forward(self, x, prior):
        batch, height, width, channels = x.shape
        sin, cos, mask_h, mask_w = prior

        def split_heads(t):
            return t.view(batch, height, width, self.heads, -1).permute(0, 3, 1, 2, 4)

        q = _rotate(split_heads(self.q_proj(x)), sin, cos)
        k = _rotate(split_heads(self.k_proj(x) * self.scale), sin, cos)
        value = self.v_proj(x)
        v = split_heads(value)
        vertical = self._attend(
            q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3), mask_h
        ).transpose(2, 3)
        horizontal = self._attend(q, k, v, mask_w)
        out = (vertical + horizontal) / 2
        out = out.permute(0, 2, 3, 1, 4).reshape(batch, height, width, channels)
        return self.out_proj(out + self.lepe(value))


class MultiScaleGate(nn.Module):
    """Apply parallel depthwise strip filters to the same 5x5 projection."""

    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        for i, side in enumerate((7, 11, 21)):
            self.add_module(f"conv{i}_1", nn.Conv2d(
                channels, channels, (1, side), padding=(0, side // 2), groups=channels
            ))
            self.add_module(f"conv{i}_2", nn.Conv2d(
                channels, channels, (side, 1), padding=(side // 2, 0), groups=channels
            ))
        self.conv3 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        base = self.conv0(x)
        short = self.conv0_2(self.conv0_1(base))
        medium = self.conv1_2(self.conv1_1(base))
        long = self.conv2_2(self.conv2_1(base))
        return self.conv3(base + short + medium + long) * x


class SpatialAttention(nn.Module):
    def __init__(self, channels, heads=8):
        super().__init__()
        self.proj_1 = nn.Conv2d(channels, channels, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = MultiScaleGate(channels)
        self.proj_2 = nn.Conv2d(channels, channels, 1)
        self.full_gsa = SplitAxisAttention(channels, heads)
        self.geo_prior = GeoPrior(channels, heads)
        self.downsample = nn.AvgPool2d(2, 2)

    def forward(self, x):
        gated = self.spatial_gating_unit(self.activation(self.proj_1(x)))
        x = self.proj_2(gated) + x
        down = self.downsample(x)
        attention = self.full_gsa(down.permute(0, 2, 3, 1), self.geo_prior(down))
        return x + F.interpolate(
            attention.permute(0, 3, 1, 2), size=x.shape[-2:], mode="bilinear", align_corners=False
        )


class ConvMLP(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        return self.fc2(self.act(self.dwconv(self.fc1(x))))


class MSCABlock(nn.Module):
    def __init__(self, channels, mlp_ratio, drop_path):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.attn = SpatialAttention(channels)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.BatchNorm2d(channels)
        self.mlp = ConvMLP(channels, channels * mlp_ratio)
        self.layer_scale_1 = nn.Parameter(torch.full((channels,), 1e-2))
        self.layer_scale_2 = nn.Parameter(torch.full((channels,), 1e-2))

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        return x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
        )

    def forward(self, x):
        return self.proj(x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.norm(self.proj(x))


class MSCANgcaa(nn.Module):
    def __init__(self, drop_path_rate=0.1):
        super().__init__()
        widths = (64, 128, 320, 512)
        depths = (2, 2, 4, 2)
        ratios = (8, 8, 4, 4)
        drop_rates = iter(torch.linspace(0, drop_path_rate, sum(depths)).tolist())
        for i, (width, depth, ratio) in enumerate(zip(widths, depths, ratios)):
            embed = Stem() if i == 0 else OverlapPatchEmbed(widths[i - 1], width)
            blocks = nn.Sequential(*(
                MSCABlock(width, ratio, next(drop_rates)) for _ in range(depth)
            ))
            self.add_module(f"patch_embed{i + 1}", embed)
            self.add_module(f"block{i + 1}", blocks)
            self.add_module(f"norm{i + 1}", nn.LayerNorm(width))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                init_linear_layer(module)
            elif isinstance(module, nn.LayerNorm):
                init_layer_norm(module)
            elif isinstance(module, nn.Conv2d):
                init_conv_layer(module)

    def forward(self, x):
        features = []
        for i in range(1, 5):
            x = getattr(self, f"patch_embed{i}")(x)
            x = getattr(self, f"block{i}")(x)
            x = getattr(self, f"norm{i}")(x.permute(0, 2, 3, 1))
            x = x.permute(0, 3, 1, 2).contiguous()
            features.append(x)
        return features


class C2BPNetSmall(nn.Module):
    def __init__(self, num_classes=4, drop_path_rate=0.1):
        super().__init__()
        self.backbone = MSCANgcaa(drop_path_rate)
        self.decode_head = LightHamHead(num_classes)

    def forward(self, x):
        output = self._segment(x)
        if torch.isfinite(output).all():
            return output
        if self.training or not torch.is_autocast_enabled():
            raise FloatingPointError("C2BPNet logits are non-finite")

        # Recompute the actual logits, never replace non-finite scores with a
        # constant or drop a tile. This path is shared by validation and test.
        warnings.warn("C2BPNet non-finite AMP logits; retrying this batch in FP32", RuntimeWarning)
        with torch.autocast(device_type=x.device.type, enabled=False):
            output = self._segment(x.float())
        if not torch.isfinite(output).all():
            raise FloatingPointError("C2BPNet logits are non-finite in both AMP and FP32")
        return output

    def _segment(self, x):
        height, width = x.shape[-2:]
        # Seven stride-8 cells are needed for the decoder's 7x7 neighborhood.
        if min(height, width) < 49:
            x = F.pad(x, (0, max(0, 49 - width), 0, max(0, 49 - height)))
        logits = self.decode_head(self.backbone(x))
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits[..., :height, :width]


def get_c2bpnet_small(num_classes=4, drop_path_rate=0.1):
    return C2BPNetSmall(num_classes=num_classes, drop_path_rate=drop_path_rate)
