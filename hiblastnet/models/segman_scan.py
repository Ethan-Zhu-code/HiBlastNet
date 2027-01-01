"""Four-direction scalar-state selective scan for SegMAN-S.

The optional oflex extension is loaded only inside a CUDA scan. The reference
path evaluates the same affine recurrence using PyTorch parallel prefix sums.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def cross_scan(x):
    orders = torch.stack((x.flatten(2), x.transpose(2, 3).flatten(2)), dim=1)
    return torch.cat((orders, orders.flip(-1)), dim=1)


def cross_merge(y, height, width):
    rows, cols = (y[:, :2] + y[:, 2:].flip(-1)).unbind(1)
    rows = rows.unflatten(-1, (height, width))
    cols = cols.unflatten(-1, (width, height)).transpose(-2, -1)
    return rows + cols


def _prefix(a, b):
    """Solve h[t] = a[t] * h[t-1] + b[t] starting at zero, with no divisions."""
    length = b.shape[-1]
    if length == 1:
        return b
    if length % 2:
        first = b[..., :1]
        rest = torch.cat((a[..., 1:2] * first + b[..., 1:2], b[..., 2:]), -1)
        return torch.cat((first, _prefix(a[..., 1:], rest)), -1)
    ae, ao = a[..., ::2], a[..., 1::2]
    be, bo = b[..., ::2], b[..., 1::2]
    odd = _prefix(ao * ae, ao * be + bo)
    even = torch.cat((be[..., :1], ae[..., 1:] * odd[..., :-1] + be[..., 1:]), -1)
    return torch.stack((even, odd), dim=-1).flatten(-2)


def reference_scan(u, delta, a, b, c, skip, bias):
    batch, groups, _, length = b.shape
    dt = F.softplus(delta + bias[None, :, None])
    transition = torch.exp(dt * a)
    drive = (dt * u).reshape(batch, groups, -1, length) * b
    state = _prefix(transition, drive.flatten(1, 2))
    return (state.reshape_as(drive) * c).flatten(1, 2) + skip[None, :, None] * u


class _OflexScan(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, u, dt, a, b, c, skip, bias):
        import selective_scan_cuda_oflex as oflex

        out, state, *_ = oflex.fwd(u, dt, a, b, c, skip, bias, True, 1, True)
        ctx.save_for_backward(u, dt, a, b, c, skip, bias, state)
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad):
        import selective_scan_cuda_oflex as oflex

        u, dt, a, b, c, skip, bias, state = ctx.saved_tensors
        grads = oflex.bwd(u, dt, a, b, c, skip, bias, grad.contiguous(), state, True, 1)
        return tuple(grads[:7])


def selective_scan(u, dt, a, b, c, skip, bias, accelerated):
    if accelerated:
        # Decoder layer norm and the grouped projections can have different AMP
        # dtypes. The fused kernel requires one input type and FP32 A, D, bias.
        dtype = torch.promote_types(u.dtype, dt.dtype)
        return _OflexScan.apply(u.to(dtype), dt.to(dtype), a, b.to(dtype), c.to(dtype), skip, bias)
    if torch.is_grad_enabled():
        return checkpoint(reference_scan, u, dt, a, b, c, skip, bias,
                          use_reentrant=False, preserve_rng_state=False)
    return reference_scan(u, dt, a, b, c, skip, bias)


def _time_projection(rank, channels):
    proj = nn.Linear(rank, channels)
    nn.init.uniform_(proj.weight, -rank ** -0.5, rank ** -0.5)
    # Log-uniform time steps and inverse softplus bias as in the S encoder.
    dt = torch.exp(torch.rand(channels) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    with torch.no_grad():
        proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
    return proj


class SpatialScan(nn.Module):
    """Four independent projections and recurrences, one state per channel."""

    def __init__(self, channels, accelerated):
        super().__init__()
        self.accelerated = accelerated
        self.rank = math.ceil(channels / 16)
        inputs = [nn.Linear(channels, self.rank + 2, bias=False) for _ in range(4)]
        self.x_proj_weight = nn.Parameter(torch.stack([p.weight for p in inputs]).view(-1, channels, 1))
        steps = [_time_projection(self.rank, channels) for _ in range(4)]
        self.dt_projs_weight = nn.Parameter(torch.stack([p.weight for p in steps]))
        self.dt_projs_bias = nn.Parameter(torch.stack([p.bias for p in steps]))
        self.A_logs = nn.Parameter(torch.zeros(4 * channels, 1))
        self.Ds = nn.Parameter(torch.ones(4 * channels))

    def forward(self, x):
        batch, channels, height, width = x.shape
        u = cross_scan(x).flatten(1, 2)
        projected = F.conv1d(u, self.x_proj_weight, groups=4)
        dt, b, c = projected.unflatten(1, (4, self.rank + 2)).split((self.rank, 1, 1), dim=2)
        weights = self.dt_projs_weight.reshape(4 * channels, self.rank, 1)
        dt = F.conv1d(dt.flatten(1, 2), weights, groups=4).contiguous()
        out = selective_scan(
            u, dt, -self.A_logs.float().exp(), b.contiguous(), c.contiguous(),
            self.Ds.float(), self.dt_projs_bias.flatten().float(), self.accelerated,
        )
        return cross_merge(out.reshape(batch, 4, channels, -1), height, width)
