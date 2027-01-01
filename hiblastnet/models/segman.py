"""SegMAN-S encoder and 144-channel decoder for single-GPU R5 training.

Architecture reference: yunxiangfu2001/SegMAN at 33c9c261a26d80853f4e50930877ca2863016ae4.
Optional CUDA operators are selected explicitly for an entire run. The pure
PyTorch implementation uses the same weights and needs no external packages.
"""

import os
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .c2bpnet_head import local_attention, natten_attention
from .segformer_utils import DropPath
from .segman_scan import SpatialScan


def _depthwise(channels):
    return nn.Conv2d(channels, channels, 3, padding=1, groups=channels)


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, channels):
        super().__init__(channels, eps=1e-6)

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class RoPE(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        frequency = 1.0 / (10000 ** torch.linspace(0, 1, channels // heads // 4))
        self.register_buffer("angle", frequency.repeat_interleave(2))

    def forward(self, height, width):
        rows = torch.arange(height, device=self.angle.device)[:, None] * self.angle
        cols = torch.arange(width, device=self.angle.device)[:, None] * self.angle
        angles = torch.cat((rows[:, None].expand(-1, width, -1),
                            cols[None].expand(height, -1, -1)), dim=-1)
        return angles.sin(), angles.cos()


def _rotate(x, sin, cos):
    rotated = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, channels, heads, side, global_mode, accelerated):
        super().__init__()
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.global_mode = global_mode
        self.accelerated = accelerated
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.lepe = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.rpb = nn.ParameterList([nn.Parameter(torch.zeros(heads, 2 * side - 1, 2 * side - 1))])
        if global_mode:
            # The 224-pixel base grid is 7x7 at stride 32.
            self.rpb.append(nn.Parameter(torch.zeros(heads, 49, 49)))
        else:
            self.dwconv = nn.Sequential(_depthwise(channels), nn.BatchNorm2d(channels))
            self.ssm = SpatialScan(channels, accelerated)
            self.norm = LayerNorm2d(channels)

    def forward(self, x, pos):
        batch, channels, height, width = x.shape
        parts = self.qkv(x)
        lepe = self.lepe(parts[:, -channels:])
        q, k, v = parts.reshape(batch, 3, self.heads, -1, height, width).permute(1, 0, 2, 4, 5, 3)
        q, k = _rotate(q, *pos) * self.scale, _rotate(k, *pos)
        q, k, v = (t.flatten(2, 3).contiguous() for t in (q, k, v))
        if self.accelerated:
            values = natten_attention(q, k, v, self.rpb[0], height, width)
        else:
            values = local_attention(q, k, v, self.rpb[0], height, width,
                                     chunk=1024 if channels <= 144 else 384)
        if self.global_mode:
            logits = torch.einsum("bnlc,bnmc->bnlm", q, k)
            bias = F.interpolate(self.rpb[1][None], size=logits.shape[-2:],
                                 mode="bicubic", align_corners=False)
            mixed = torch.einsum("bnlm,bnmc->bncl", (logits + bias).softmax(-1), values)
            mixed = mixed.reshape(batch, channels, height, width).contiguous()
        else:
            local = values.transpose(-2, -1).reshape(batch, channels, height, width).contiguous()
            mixed = self.norm(self.ssm(F.silu(self.dwconv(local)))) + local
        return self.proj(mixed + lepe)


class FFN(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = _depthwise(hidden)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        return self.fc2(x + self.dwconv(x))


class Block(nn.Module):
    def __init__(self, channels, mixer, hidden, drop=0.0):
        super().__init__()
        self.cpe1 = _depthwise(channels)
        self.norm1 = LayerNorm2d(channels)
        self.token_mixer = mixer
        self.cpe2 = _depthwise(channels)
        self.norm2 = LayerNorm2d(channels)
        self.mlp = FFN(channels, hidden)
        self.drop_path = DropPath(drop) if drop else nn.Identity()

    def forward(self, x, *pos):
        x = x + self.cpe1(x)
        x = x + self.drop_path(self.token_mixer(self.norm1(x), *pos))
        x = x + self.cpe2(x)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class Stage(nn.Module):
    def __init__(self, channels, heads, side, ratio, drops, global_mode, accelerated):
        super().__init__()
        self.rope = RoPE(channels, heads)
        self.blocks = nn.ModuleList(
            Block(channels, Attention(channels, heads, side, global_mode, accelerated),
                  int(ratio * channels), drop) for drop in drops
        )

    def forward(self, x):
        pos = self.rope(*x.shape[-2:])
        for block in self.blocks:
            x = block(x, pos)
        return x


class Encoder(nn.Module):
    def __init__(self, drop_path_rate, accelerated):
        super().__init__()
        stem = []
        for i, (cin, cout, stride) in enumerate(((3, 32, 2), (32, 32, 1), (32, 64, 2), (64, 64, 1))):
            stem.extend((nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)))
            if i < 3:
                stem.append(nn.GELU())
        self.patch_embed = nn.Sequential(*stem)
        widths, depths = (64, 144, 288, 512), (2, 2, 10, 4)
        heads, windows, ratios = (2, 4, 8, 16), (11, 9, 7, 7), (4, 4, 3.4, 3.4)
        drops = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.layers = nn.ModuleList()
        for i, width in enumerate(widths):
            rates = drops[sum(depths[:i]):sum(depths[:i + 1])]
            self.layers.append(Stage(width, heads[i], windows[i], ratios[i], rates, i == 3, accelerated))
            self.layers.append(nn.Sequential(
                nn.Conv2d(width, widths[i + 1], 3, 2, 1, bias=False),
                nn.BatchNorm2d(widths[i + 1]),
            ) if i < 3 else nn.Identity())
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.patch_embed(x)
        features = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i % 2 == 0:
                features.append(x)
        return features


def _conv(cin, cout, kernel=1, stride=1, padding=0):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, padding, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU())


def _resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class Projection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Linear(channels, 288)

    def forward(self, x):
        tokens = self.proj(x.flatten(2).transpose(1, 2))
        return tokens.transpose(1, 2).unflatten(-1, x.shape[-2:])


class Decoder(nn.Module):
    def __init__(self, num_classes, accelerated):
        super().__init__()
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(144, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, std=0.01)
        nn.init.zeros_(self.conv_seg.bias)
        self.conv_downsample_2 = _conv(144, 288, 3, 2, 1)
        self.conv_downsample_4 = _conv(144, 576, 5, 4, 1)
        self.linear_c4 = Projection(512)
        self.linear_c3 = Projection(288)
        self.linear_c2 = Projection(144)
        self.linear_fuse = _conv(864, 144)
        self.reduce_channels = nn.ModuleList(_conv(576 * 2 ** i, 144) for i in range(3))
        self.vssm = Block(432, SpatialScan(432, accelerated), 1728)
        self.short_path = _conv(144, 144)
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), _conv(144, 144))
        self.proj_out = _conv(432, 288)
        self.cat = _conv(1584, 144)

    def forward(self, features):
        _, f2, f3, f4 = features
        shape = f2.shape[-2:]
        c4 = _resize(self.linear_c4(f4), shape).contiguous()
        c3 = _resize(self.linear_c3(f3), shape).contiguous()
        c2 = self.linear_c2(f2)
        x = self.linear_fuse(torch.cat((c4, c3, c2), dim=1))
        short = self.short_path(x)
        pooled = _resize(self.image_pool(x), shape).contiguous()
        half, quarter = self.conv_downsample_2(x), self.conv_downsample_4(x)
        scales = (self.reduce_channels[2](F.pixel_unshuffle(x, 4)),
                  self.reduce_channels[1](F.pixel_unshuffle(half, 2)),
                  self.reduce_channels[0](quarter))
        mixed = _resize(self.vssm(torch.cat(scales, dim=1)), shape)
        residual = self.proj_out(mixed)
        fused = self.cat(torch.cat((short, pooled, mixed, c2 + residual, c3 + residual,
                                    c4 + residual), dim=1))
        return self.conv_seg(self.dropout(fused))


class SegMANS(nn.Module):
    def __init__(self, num_classes=4, drop_path_rate=0.0):
        super().__init__()
        backend = os.environ.get("BLASTSEG_SEGMAN_BACKEND", "torch")
        if backend not in ("torch", "cuda"):
            raise ValueError("BLASTSEG_SEGMAN_BACKEND must be torch or cuda")
        self.backbone = Encoder(drop_path_rate, backend == "cuda")
        self.decode_head = Decoder(num_classes, backend == "cuda")

    def forward(self, x):
        output = self._segment(x)
        if torch.isfinite(output).all():
            return output
        if self.training or not torch.is_autocast_enabled():
            raise FloatingPointError("SegMAN logits are non-finite")
        warnings.warn("SegMAN non-finite AMP logits, retrying this batch in FP32", RuntimeWarning)
        with torch.autocast(device_type=x.device.type, enabled=False):
            output = self._segment(x.float())
        if not torch.isfinite(output).all():
            raise FloatingPointError("SegMAN logits are non-finite in both AMP and FP32")
        return output

    def _segment(self, x):
        height, width = x.shape[-2:]
        # Pixel unshuffle needs stride-32 alignment and the final window is 7x7.
        pad_h, pad_w = (max(224, (size + 31) // 32 * 32) - size for size in (height, width))
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        logits = self.decode_head(self.backbone(x))
        return _resize(logits, x.shape[-2:])[..., :height, :width]


def get_segman_s(num_classes=4, drop_path_rate=0.0):
    return SegMANS(num_classes, drop_path_rate)
