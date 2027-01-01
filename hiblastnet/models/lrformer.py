"""LRFormer-S with the two-pass LRHead, implemented in PyTorch.

Architecture reference: yuhuan-wu/LRFormer at 59f276481f48acfd99168aa211fa20442d342cb8,
configs_local/lrformer/lrformer-s-160k_ade20k.py. Uses local BatchNorm and
initializes from scratch for single-device segmentation.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .segformer_utils import DropPath, init_layer_norm, init_linear_layer


_WIDTHS = (64, 128, 320, 512)
_DEPTHS = (3, 3, 12, 3)
_POOL_SIZES = (11, 8, 6, 4)


def _init_weights(module):
    if isinstance(module, nn.Linear):
        init_linear_layer(module)
    elif isinstance(module, nn.LayerNorm):
        init_layer_norm(module)


def _depthwise(channels):
    return nn.Conv2d(channels, channels, 3, padding=1, groups=channels)


def _tokens(x):
    return x.flatten(2).transpose(1, 2)


def _feature_map(x, size):
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *size)


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _pool(x, short_side):
    # Preserve the aspect ratio, rounding exact half pixels upwards.
    height, width = x.shape[-2:]
    if width >= height:
        size = (short_side, round(width * short_side / height + 0.001))
    else:
        size = (round(height * short_side / width + 0.001), short_side)
    return F.adaptive_avg_pool2d(x, size)


class _PoolingAttention(nn.Module):
    """Attention on pooled queries and a four-level key/value pyramid."""

    def __init__(self, dim, heads, *, decoder=False):
        super().__init__()
        self.num_heads = heads
        self.scale = (dim // heads) ** -0.5
        self.decoder = decoder
        if decoder:
            self.q_pooled_size = 32
            self.pooled_sizes = tuple(2 * size for size in _POOL_SIZES)
            self.q = nn.Conv2d(dim, dim, 1)
            self.kv = nn.Linear(dim, 2 * dim)
        else:
            self.q_pooled_size = 16
            self.pooled_sizes = _POOL_SIZES
            # Preserve the reference backbone's q.0 and kv.0 state dict keys.
            self.q = nn.Sequential(nn.Linear(dim, dim))
            self.kv = nn.Sequential(nn.Linear(dim, 2 * dim))
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, d_convs=None):
        batch, channels, height, width = x.shape
        head_dim = channels // self.num_heads
        pooled = _pool(x, self.q_pooled_size)
        if self.decoder:
            q = self.q(pooled).reshape(batch, self.num_heads, head_dim, -1)
            q = q.transpose(2, 3).contiguous()
        else:
            q = self.q(_tokens(pooled)).reshape(batch, -1, self.num_heads, head_dim)
            q = q.transpose(1, 2).contiguous()

        pyramid = []
        for i, size in enumerate(self.pooled_sizes):
            level = _pool(x, size)
            if d_convs is not None:
                level = level + d_convs[i](level)
            pyramid.append(level.flatten(2))
        tokens = self.norm(torch.cat(pyramid, dim=2).transpose(1, 2))
        kv = self.kv(tokens).reshape(batch, -1, 2, self.num_heads, head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(batch, -1, channels)
        return _resize(_feature_map(self.proj(out), pooled.shape[-2:]), (height, width))


class _IRB(nn.Module):
    def __init__(self, dim, ratio):
        super().__init__()
        hidden = dim * ratio
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.act = nn.GELU()
        self.conv = _depthwise(hidden)
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        x = self.act(self.fc1(x))
        return self.fc2(x + self.conv(x))


class _EncoderBlock(nn.Module):
    def __init__(self, dim, heads, ratio, drop_path, layer_scale):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _PoolingAttention(dim, heads)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _IRB(dim, ratio)
        self.cpe = _depthwise(dim)
        self.layer_scale_1 = nn.Parameter(torch.full((dim,), 1e-6)) if layer_scale else None
        self.layer_scale_2 = nn.Parameter(torch.full((dim,), 1e-6)) if layer_scale else None

    def forward(self, x, size, d_convs):
        spatial = _feature_map(x, size)
        x = _tokens(self.cpe(spatial) + spatial)
        attention = _tokens(self.attn(_feature_map(self.norm1(x), size), d_convs))
        if self.layer_scale_1 is not None:
            attention = self.layer_scale_1 * attention
        x = x + self.drop_path(attention)
        residual = _tokens(self.mlp(_feature_map(self.norm2(x), size)))
        if self.layer_scale_2 is not None:
            residual = self.layer_scale_2 * residual
        return x + self.drop_path(residual)


class _Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
        )
        self.norm = nn.LayerNorm(64, eps=1e-6)

    def forward(self, x):
        x = self.conv1(x)
        return self.norm(_tokens(x)), x.shape[-2:]


class _PatchEmbed(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
        self.norm = nn.LayerNorm(out_channels, eps=1e-6)

    def forward(self, x):
        x = self.proj(x)
        return self.norm(_tokens(x)), x.shape[-2:]


class LRFormerBackbone(nn.Module):
    def __init__(self, drop_path_rate=0.2):
        super().__init__()
        self.patch_embed1 = _Stem()
        for stage, (src, dst) in enumerate(zip(_WIDTHS, _WIDTHS[1:]), start=2):
            setattr(self, f"patch_embed{stage}", _PatchEmbed(src, dst))

        # Each stage shares its four depthwise convolutions across all its blocks.
        for stage, dim in enumerate(_WIDTHS, start=1):
            convs = nn.ModuleList(_depthwise(dim) for _ in _POOL_SIZES)
            setattr(self, f"d_convs{stage}", convs)

        rates = iter(torch.linspace(0, drop_path_rate, sum(_DEPTHS)).tolist())
        stages = zip(_WIDTHS, _DEPTHS, (2, 4, 10, 16), (8, 8, 4, 4))
        for stage, (dim, depth, heads, ratio) in enumerate(stages, start=1):
            blocks = nn.ModuleList(
                _EncoderBlock(dim, heads, ratio, next(rates), layer_scale=stage >= 3)
                for _ in range(depth)
            )
            setattr(self, f"block{stage}", blocks)
        self.apply(_init_weights)

    def forward(self, x):
        features = []
        for stage in range(1, 5):
            x, size = getattr(self, f"patch_embed{stage}")(x)
            d_convs = getattr(self, f"d_convs{stage}")
            for block in getattr(self, f"block{stage}"):
                x = block(x, size, d_convs)
            x = _feature_map(x, size)
            features.append(x)
        return features


class _FusionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = _PoolingAttention(dim, heads=8, decoder=True)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = _IRB(dim, ratio=4)
        self.cpe = _depthwise(dim)
        self.layer_scale_1 = nn.Parameter(torch.full((dim,), 1e-6))
        self.layer_scale_2 = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        x = self.cpe(x) + x
        x = x + self.layer_scale_1[None, :, None, None] * self.attn(self.norm1(x))
        return x + self.layer_scale_2[None, :, None, None] * self.mlp(self.norm2(x))


def _squeeze(in_channels, dim):
    return nn.Sequential(
        nn.Conv2d(in_channels, dim, 1, bias=False),
        nn.BatchNorm2d(dim),
        nn.ReLU(),
    )


class LRHead(nn.Module):
    """Fuse stages 2–4 at stride eight, then fuse stage 4 again."""

    def __init__(self, num_classes):
        super().__init__()
        dim = 384
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(dim, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, std=0.01)
        nn.init.zeros_(self.conv_seg.bias)
        self.squeeze1 = _squeeze(sum(_WIDTHS[1:]), dim)
        self.squeeze2 = _squeeze(dim + _WIDTHS[-1], dim)
        self.fuse_block1 = _FusionBlock(dim)
        self.fuse_block2 = _FusionBlock(dim)
        self.apply(_init_weights)

    def forward(self, features):
        size = features[1].shape[-2:]
        levels = [_resize(level, size) for level in features[1:]]
        x = self.fuse_block1(self.squeeze1(torch.cat(levels, dim=1)))
        x = self.fuse_block2(self.squeeze2(torch.cat((x, levels[-1]), dim=1)))
        return self.conv_seg(self.dropout(x))


class LRFormerS(nn.Module):
    def __init__(self, num_classes=4, drop_path_rate=0.2):
        super().__init__()
        self.backbone = LRFormerBackbone(drop_path_rate)
        self.decode_head = LRHead(num_classes)

    def forward(self, x):
        logits = self.decode_head(self.backbone(x))
        return _resize(logits, x.shape[-2:])


def get_lrformer_s(num_classes=4, drop_path_rate=0.2):
    return LRFormerS(num_classes=num_classes, drop_path_rate=drop_path_rate)
