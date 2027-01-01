"""Local refiner (L) and resistant-type localizer (RLoc)."""

import torch
from torch import nn
from torch.nn import functional as F


def _upsample(x, target):
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


def _conv_dtype(x):
    """Pack inputs at the convolution's CUDA autocast precision."""
    if not x.is_cuda or not torch.is_autocast_enabled():
        return x.dtype
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()


class LocalRHHead(nn.Module):
    """RH-3L. Its quarter-resolution input comes entirely from the current window."""

    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(32, 4, 1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(inplace=True),
        )
        self.local = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(8, 1, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def _inputs(self, image, base):
        n, _, h, w = image.shape
        p = base.float().softmax(1)
        lead = p[:, 3:4] - p[:, :3].amax(1, keepdim=True)
        avg = F.avg_pool2d(lead, 3, 1, 1, count_include_pad=True)
        del lead
        support = F.max_pool2d(avg, 5, 1, 2).relu_()
        gate = (4 * p[:, 1:2] * p[:, 3:4]) * support
        delta = p[:, 3:4] - p[:, 1:2]

        # Only the convolution consumes these slices. Pack them once at AMP
        # precision and release the FP32 fields before computing RGB detail.
        inputs = p.new_empty(n, h, w, 16, dtype=_conv_dtype(p)).permute(0, 3, 1, 2)
        inputs[:, 6:10].copy_(p)
        inputs[:, 10:11].copy_(avg)
        inputs[:, 11:12].copy_(support)
        del p, avg, support
        rgb = image.float()
        detail = rgb - F.avg_pool2d(rgb, 5, 1, 2, count_include_pad=False)
        inputs[:, :3].copy_(rgb)
        inputs[:, 3:6].copy_(detail)

        # The original concatenation made detail NCHW before the reduction.
        # Reducing a channels-last view directly changes FP32 rounding on CUDA.
        local = torch.cat((detail.contiguous().mean(1, keepdim=True), delta), 1)
        del detail, delta
        if h % 4 or w % 4:
            local = F.pad(local, (0, (-w) % 4, 0, (-h) % 4), mode="replicate")
        extra = self.reduce(F.pixel_unshuffle(local, 4))
        del local
        inputs[:, 12:].copy_(_upsample(extra, image))
        return inputs, gate

    def forward(self, image, base):
        x, gate = self._inputs(image, base)
        # Feed CUDA 3x3 convolutions directly in NHWC to avoid cuDNN's
        # hidden layout workspaces. BatchNorm and the final 1x1 must keep
        # the checkpoint's NCHW arithmetic. Release each input before packing
        # the output to avoid three native activations being live together.
        if x.is_cuda:
            for offset in (0, 3):
                x = x.contiguous(memory_format=torch.channels_last)
                x = self.local[offset](x)
                x = x.contiguous()
                x = self.local[offset + 2](self.local[offset + 1](x))
        else:
            x = self.local(x.contiguous())
        raw = self.out(x)
        correction = (gate * raw.float().tanh()).to(base.dtype)
        return torch.cat((base[:, :1], base[:, 1:2] - correction, base[:, 2:3], base[:, 3:4] + correction), 1)


def _conv(in_channels, out_channels, kernel=3, stride=1, dilation=1, last=False):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel, stride, (kernel // 2) * dilation, dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.Identity() if last else nn.SiLU(inplace=True),
    )


class _Block(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            _conv(channels, channels, dilation=dilation),
            _conv(channels, channels, last=True),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x), inplace=True)


class _Decoder(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.low = _conv(in_channels, channels, 1)
        self.mix = nn.Sequential(_conv(2 * channels, channels, 1), _Block(channels))

    def forward(self, x, skip):
        # AMP can promote interpolation to FP32. Cast its result at the
        # convolution boundary before concatenating the skip, then release it.
        up = _upsample(self.low(x), skip).to(skip.dtype)
        mixed = self.mix[0](torch.cat((up, skip), 1))
        return self.mix[1](mixed)


class RLoc(nn.Module):
    """RLoc deployment network. Keys match the original portable EMA state dict."""

    def __init__(self):
        super().__init__()
        self.halfres = nn.Sequential(_conv(40, 32), _Block(32))
        self.quarter = nn.Sequential(_conv(32, 48, 3, 2), _Block(48), _Block(48))
        self.eighth = nn.Sequential(_conv(48, 80, 3, 2), _Block(80), _Block(80))
        self.coarse = nn.Sequential(_conv(80, 112, 3, 2), _Block(112), _Block(112, 2), _Block(112))
        self.d8 = _Decoder(112, 80)
        self.d4 = _Decoder(80, 48)
        self.d2 = _Decoder(48, 32)
        self.place = nn.Sequential(_conv(48, 24), nn.Conv2d(24, 1, 1))
        self.appearance = nn.Conv2d(32, 4, 1)
        self.evidence = nn.Sequential(_conv(24, 16), _Block(16))
        self.combine = nn.Sequential(_conv(53, 32, 1), _Block(32), _Block(32), nn.Conv2d(32, 4, 1))

    @staticmethod
    def _appearance_input(x):
        # Only materialize FP32 where required. Pooling is local to a 256px
        # tile, including at replicated borders and at the outer halo.
        # Read the strided byte fields directly into contiguous FP32 planes
        # for pooling and pixel unshuffle, without staging all 11 channels.
        rgb = x[:, :3].to(torch.float32, memory_format=torch.contiguous_format)
        rgb.sub_(125.0).div_(52.0)
        n, _, h, w = rgb.shape
        features = rgb.new_empty(n, 40, h // 2, w // 2, dtype=_conv_dtype(rgb))
        features[:, :12].copy_(F.pixel_unshuffle(rgb, 2))
        avg = F.avg_pool2d(rgb, 5, 1, 2, count_include_pad=False)
        features[:, 12:24].copy_(F.pixel_unshuffle((rgb - avg).mul_(6).clamp_(-4, 4), 2))
        del avg
        broad = F.avg_pool2d(F.avg_pool2d(rgb, 4, 4), 7, 1, 3, count_include_pad=False)
        high = (rgb - _upsample(broad, rgb)).mul_(3).clamp_(-4, 4)
        features[:, 24:36].copy_(F.pixel_unshuffle(high, 2))
        del rgb, high, broad
        ctx = x[:, 7:11].to(torch.float32, memory_format=torch.contiguous_format)
        ctx.div_(72.0).sub_(0.6)
        features[:, 36:].copy_(F.avg_pool2d(ctx, 2, 2))
        return features

    def _decode(self, x):
        f2 = self.halfres(self._appearance_input(x))
        f4 = self.quarter(f2)
        f8 = self.eighth(f4)
        x8 = self.d8(self.coarse(f8), f8)
        x4 = self.d4(x8, f4)
        del f4, f8, x8
        return self.d2(x4, f2), self.place(x4)

    def forward(self, tiles):
        x = tiles.permute(0, 3, 1, 2)
        decoded, loc = self._decode(x)
        raw = self.appearance(decoded)
        n, _, h, w = decoded.shape
        dif = x[:, 4:7].to(torch.float32, memory_format=torch.contiguous_format)
        dif.sub_(128.0).div_(10.0)
        bias = dif[:, :1].clamp(-7.0, 7.0).mul_(0.28)
        # The two downstream convolution stacks use channels-last weights.
        prior = decoded.new_empty(n, h, w, 24).permute(0, 3, 1, 2)
        prior[:, :12].copy_(F.pixel_unshuffle(dif.clamp_(-8.0, 8.0).div_(4), 2))
        p = F.pixel_unshuffle(x[:, 3:4], 2)
        prior[:, 12:16].copy_(p == 3)
        prior[:, 16:20].copy_(p == 2)
        prior[:, 20:24].copy_(p == 1)
        del dif, p
        evidence = self.evidence(prior)
        del prior
        features = decoded.new_empty(n, h, w, 53).permute(0, 3, 1, 2)
        features[:, :32].copy_(decoded)
        features[:, 32:48].copy_(evidence)
        features[:, 48:49].copy_(_upsample(loc, decoded).clamp_(-9.0, 9.0) / 4)
        features[:, 49:].copy_(raw.clamp(-10.0, 10.0) / 4)
        del decoded, evidence
        adjustment = F.pixel_shuffle(self.combine(features), 2).float()
        raw = F.pixel_shuffle(raw, 2).float()
        z = adjustment + 0.4 * raw + bias
        return z, raw, loc.float()
