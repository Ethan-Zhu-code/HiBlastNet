"""Full differentiable forward passes used to fit L and RLoc."""

import torch
from torch import nn
from torch.nn import functional as F

from ...inference.rloc import CORE, HALO
from ...models.rloc import LocalRHHead, RLoc, _upsample


class LocalFit(LocalRHHead):
    """Inputs from the frozen main network are detached. L uses only local fields."""

    @staticmethod
    @torch.no_grad()
    def features(image, base):
        p = base.float().softmax(1)
        lead = p[:, 3:4] - p[:, :3].amax(1, keepdim=True)
        avg = F.avg_pool2d(lead, 3, 1, 1, count_include_pad=True)
        support = F.max_pool2d(avg, 5, 1, 2).relu()
        gate = (4 * p[:, 1:2] * p[:, 3:4]) * support
        rgb = image.float()
        detail = rgb - F.avg_pool2d(rgb, 5, 1, 2, count_include_pad=False)
        return torch.cat((rgb, detail, p, avg, support), dim=1), gate

    @staticmethod
    @torch.no_grad()
    def local_quarter(feats):
        # Native feature order is RGB, RGB high-pass, p(B,H,S,R), avg, support.
        detail = feats[:, 3:6].mean(1, keepdim=True)
        rh = feats[:, 9:10] - feats[:, 7:8]
        local = torch.cat((detail, rh), dim=1)
        h, w = local.shape[-2:]
        if h % 4 or w % 4:
            local = F.pad(local, (0, (-w) % 4, 0, (-h) % 4), mode="replicate")
        return F.pixel_unshuffle(local, 4)

    def forward(self, image, base):
        feats, gate = self.features(image, base)
        q = self.local_quarter(feats)
        extra = _upsample(self.reduce(q), feats)
        raw = self.out(self.local(torch.cat((feats, extra.to(feats.dtype)), dim=1)))
        correction = (gate * raw.float().tanh()).to(base.dtype)
        return torch.cat(
            (base[:, :1], base[:, 1:2] - correction, base[:, 2:3], base[:, 3:4] + correction), dim=1
        )


class RLocFit(RLoc):
    """The branch fit uses dense 256px views and training-only jitter."""

    def __init__(self):
        super().__init__()
        nn.init.constant_(self.appearance.bias, -2.0)
        nn.init.constant_(self.place[-1].bias, -2.0)
        nn.init.constant_(self.combine[-1].bias, -0.5)

    def forward(self, a):
        # Inputs are uint8 NHWC. Additional colour jitter never changes the labels.
        x = a.permute(0, 3, 1, 2).float()
        rgb = (x[:, :3] - 125.0) / 52.0
        ctx = x[:, 7:11] / 72.0 - 0.6
        dif = (x[:, 4:7] - 128.0) / 10.0
        p = x[:, 3:4]
        if self.training:
            n = len(a)
            scale = torch.rand(n, 1, 1, 1, device=x.device) * 0.20 + 0.90
            rgb = (
                rgb * scale
                + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.32
                + (torch.rand(n, 3, 1, 1, device=x.device) - 0.5) * 0.18
            )
            dif = dif * (torch.rand(n, 1, 1, 1, device=x.device) * 0.4 + 0.8)
            ctx = ctx * (1.0 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.26)
        avg = F.avg_pool2d(rgb, 5, stride=1, padding=2, count_include_pad=False)
        broad = F.avg_pool2d(F.avg_pool2d(rgb, 4, 4), 7, stride=1, padding=3, count_include_pad=False)
        detail = torch.cat(
            (rgb, ((rgb - avg) * 6.0).clamp(-4, 4), ((rgb - _upsample(broad, rgb)) * 3.0).clamp(-4, 4)), 1
        )
        features = torch.cat((F.pixel_unshuffle(detail, 2), F.avg_pool2d(ctx, 2, 2)), 1)
        f2 = self.halfres(features)
        f4 = self.quarter(f2)
        f8 = self.eighth(f4)
        x8 = self.d8(self.coarse(f8), f8)
        x4 = self.d4(x8, f4)
        loc = self.place(x4)
        x2 = self.d2(x4, f2)
        raw = self.appearance(x2)
        prior = torch.cat(
            (dif.clamp(-8.0, 8.0) / 4.0, (p == 3).float(), (p == 2).float(), (p == 1).float()), 1
        )
        e = self.evidence(F.pixel_unshuffle(prior, 2))
        feat = torch.cat((x2, e, _upsample(loc, x2).clamp(-9.0, 9.0) / 4, raw.clamp(-10.0, 10.0) / 4), dim=1)
        adjustment = F.pixel_shuffle(self.combine(feat), 2).float()
        raw = F.pixel_shuffle(raw, 2).float()
        z = adjustment + 0.4 * raw + 0.28 * dif[:, :1].clamp(-7.0, 7.0)
        return z, raw, loc.float()


def region_score(a):
    return a[..., HALO : HALO + CORE, HALO : HALO + CORE]


def pointloss(logit, y, weight):
    # Normalize per batch. The denominator for binary CE does not depend on the predictions.
    bce = (
        F.binary_cross_entropy_with_logits(logit, y, reduction="none") * weight
    ).sum() / weight.sum().clamp_min(1)
    prob = logit.sigmoid()
    dice = 1.0 - (2 * (prob * y * weight).sum() + 1) / (((prob + y) * weight).sum() + 1)
    return bce, dice


def objective(output, batch):
    z, raw, loc = output
    z = region_score(z)
    raw = region_score(raw)
    tissue = batch[:, HALO : HALO + CORE, HALO : HALO + CORE]
    gt = tissue[..., 11].unsqueeze(1)
    code = tissue[..., 12].unsqueeze(1)
    base = tissue[..., 3].unsqueeze(1)
    ok = (gt != 255).float()
    y = (gt == 3).float()
    eligible = (base == 1) | (base == 3)
    band = code & 7
    mid = (band == 2) | (band == 3)
    aux = (code & 16) > 0
    miss = ((code & 8) > 0) & mid
    weight = ok * (0.12 + 0.88 * eligible.float()) * (1.0 + 0.10 * mid + 0.13 * (band == 1) + 0.35 * miss)
    main_bce, main_dice = pointloss(z, y, weight)
    rgb_bce, rgb_dice = pointloss(
        raw, y, ok * (0.25 + 0.75 * (gt != 0).float()) * (1.0 + 0.25 * mid + 0.40 * miss)
    )
    # Explicit support target. Each true component has at least one core pixel.
    target = F.max_pool2d(aux.float() * ok, 4, 4)
    lweight = F.max_pool2d(ok, 4, 4) * (1.0 + 1.5 * F.max_pool2d(miss.float() * ok, 4, 4) + 0.25 * target)
    logits = loc[:, :, HALO // 4 : (HALO + CORE) // 4, HALO // 4 : (HALO + CORE) // 4]
    center_bce, center_dice = pointloss(logits, target, lweight)
    main = 12 * main_bce + main_dice
    app = 12 * rgb_bce + rgb_dice
    place = 6 * center_bce + center_dice
    loss = main + 0.38 * app + 0.28 * place
    with torch.no_grad():
        hit = ((z > 0) & miss & aux & (gt != 255)).sum().float()
        possible = (miss & aux & (gt != 255)).sum().float()
    return loss, torch.stack(
        [v.detach() for v in (loss, main, app, place, main_bce, main_dice, hit, possible)]
    )
