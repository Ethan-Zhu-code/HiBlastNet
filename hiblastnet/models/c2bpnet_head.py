"""C₂BPNet-Small DSCS decoder with optional NATTEN (JLab724/C2BPNet, 09bc61b)."""

import os

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _attend(query, key, value, bias, indices, offsets):
    keys = key[:, :, indices, :]
    scores = (query.unsqueeze(-2) @ keys.transpose(-1, -2)).squeeze(-2)
    weights = (scores + bias.flatten(1)[:, offsets]).softmax(-1)
    return (weights.unsqueeze(-2) @ value[:, :, indices, :]).squeeze(-2)


def local_attention(q, k, v, bias, height, width, chunk=128):
    """Attend to fixed-size neighborhoods with edge windows shifted inward.

    Q is already scaled. Recompute each chunk in backward to avoid retaining
    the full expanded K and V neighborhoods of the stride-8 feature map.
    """
    side = (bias.shape[-1] + 1) // 2
    if min(height, width) < side:
        raise ValueError(f"Neighborhood attention requires at least {side}x{side} features")
    delta = torch.arange(side, device=q.device)
    dy, dx = delta.repeat_interleave(side), delta.repeat(side)
    out = []
    for start in range(0, height * width, chunk):
        idx = torch.arange(start, min(start + chunk, height * width), device=q.device)[:, None]
        row, col = idx // width, idx % width
        y = (row - side // 2).clamp(0, height - side) + dy
        x = (col - side // 2).clamp(0, width - side) + dx
        indices = y * width + x
        offsets = (y - row + side - 1) * (2 * side - 1) + (x - col + side - 1)
        args = (q[:, :, start:start + chunk], k, v, bias, indices, offsets)
        if torch.is_grad_enabled():
            out.append(checkpoint(_attend, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            out.append(_attend(*args))
    return torch.cat(out, dim=2)


def natten_attention(q, k, v, bias, height, width):
    """Use the original, unfused neighborhood operations with relative bias."""
    from natten.functional import na2d_av, na2d_qk

    side = (bias.shape[-1] + 1) // 2
    size = (side, side)
    q, k, v = (t.unflatten(2, (height, width)) for t in (q, k, v))
    scores = na2d_qk(q, k, kernel_size=size, dilation=(1, 1), rpb=bias)
    out = na2d_av(scores.softmax(-1), v, kernel_size=size, dilation=(1, 1))
    return out.flatten(2, 3)


class _ChannelNorm(torch.autograd.Function):
    """Channel-wise normalization with the DSCS reduction order under AMP."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        centered = x - x.mean(1, keepdim=True)
        var = centered.square().mean(1, keepdim=True)
        normalized = centered / (var + 1e-6).sqrt()
        ctx.save_for_backward(normalized, var, weight)
        return weight[:, None, None] * normalized + bias[:, None, None]

    @staticmethod
    def backward(ctx, grad):
        normalized, var, weight = ctx.saved_tensors
        g = grad * weight[:, None, None]
        dx = 1.0 / (var + 1e-6).sqrt() * (
            g - normalized * (g * normalized).mean(1, keepdim=True) - g.mean(1, keepdim=True)
        )
        return dx, (grad * normalized).sum((0, 2, 3)), grad.sum((0, 2, 3))


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return _ChannelNorm.apply(x, self.weight, self.bias)


class DeformableNeighborhoodAttention(nn.Module):
    """Sample each head with learned offsets before projecting keys and values."""

    def __init__(self, channels, heads=8, side=7):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        backend = os.environ.get("BLASTSEG_C2BPNET_ATTENTION", "torch")
        if backend not in ("torch", "natten"):
            raise ValueError(f"Unknown C2BPNet attention backend {backend!r}")
        self.attend = natten_attention if backend == "natten" else local_attention
        self.conv_offset = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, side, padding=side // 2, groups=self.head_dim),
            LayerNorm2d(self.head_dim),
            nn.GELU(),
            nn.Conv2d(self.head_dim, 2, 1, bias=False),
        )
        self.proj_q = nn.Conv2d(channels, channels, 1)
        self.proj_k = nn.Conv2d(channels, channels, 1)
        self.proj_v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.rpb = nn.Parameter(torch.empty(heads, side * 2 - 1, side * 2 - 1))
        nn.init.trunc_normal_(self.rpb, std=0.02)
        self.rpe_table = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)

    def _sample(self, x, q):
        batch, _, height, width = x.shape
        shape = (batch * self.heads, self.head_dim, height, width)
        offsets = self.conv_offset(q.reshape(shape)).tanh()
        # A normalized displacement of 2/(size-1) is one pixel for align_corners=True.
        rows = torch.arange(height, dtype=x.dtype, device=x.device) / (height - 1) * 2 - 1
        cols = torch.arange(width, dtype=x.dtype, device=x.device) / (width - 1) * 2 - 1
        # Round the scale to the offset dtype before multiplication, as in DSCS.
        step = offsets.new_tensor([2.0 / (height - 1), 2.0 / (width - 1)])
        dy, dx = (offsets * step[None, :, None, None]).unbind(1)
        y = rows[:, None] + dy
        x_pos = cols[None, :] + dx
        grid = torch.stack((x_pos, y), dim=-1)
        sampled = F.grid_sample(x.reshape(shape), grid, mode="bilinear", align_corners=True)
        return sampled.reshape_as(x)

    def forward(self, x):
        batch, channels, height, width = x.shape

        def split_heads(t):
            t = t.reshape(batch, self.heads, self.head_dim, height * width)
            return t.transpose(-2, -1).contiguous()

        q = self.proj_q(x)
        sampled = self._sample(x, q)
        positional = self.rpe_table(q)
        out = self.attend(
            split_heads(q) * self.scale,
            split_heads(self.proj_k(sampled)),
            split_heads(self.proj_v(sampled)),
            self.rpb, height, width,
        )
        out = out.transpose(-2, -1).reshape(batch, channels, height, width)
        return self.proj_out(out + positional)


class Hamburger(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ham_in = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True))
        self.ham = DeformableNeighborhoodAttention(channels)
        self.ham_out = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(32, channels),
        )

    def forward(self, x):
        return F.relu(x + self.ham_out(self.ham(self.ham_in(x))), inplace=True)


def _project(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.GroupNorm(32, out_channels),
        nn.ReLU(),
    )


class LightHamHead(nn.Module):
    """Fuse the last three encoder stages at stride eight."""

    def __init__(self, num_classes):
        super().__init__()
        channels = 1024
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, std=0.01)
        nn.init.zeros_(self.conv_seg.bias)
        self.squeeze = _project(128 + 320 + 512, channels)
        self.hamburger = Hamburger(channels)
        self.align = _project(channels, channels)

    def forward(self, features):
        size = features[1].shape[-2:]
        inputs = [
            F.interpolate(level, size=size, mode="bilinear", align_corners=False)
            for level in features[1:]
        ]
        x = self.squeeze(torch.cat(inputs, dim=1))
        x = self.align(self.hamburger(x))
        return self.conv_seg(self.dropout(x))
