"""Fixed execution path for the five folded-window inference ablations."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F


def fold_batchnorm(net):
    graph = copy.deepcopy(net).eval().requires_grad_(False)
    for seq in graph.modules():
        if not isinstance(seq, nn.Sequential):
            continue
        for i in range(len(seq) - 1):
            conv, norm = seq[i], seq[i + 1]
            if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                seq[i] = torch.nn.utils.fuse_conv_bn_eval(conv, norm)
                seq[i + 1] = nn.Identity()
    return graph.to(memory_format=torch.channels_last)


class Omit(nn.Module):
    def forward(self, x):
        return None


class OutputOnly(nn.Module):
    def __init__(self, h0):
        super().__init__()
        assert not h0.training and h0.deploy
        self.h0 = h0
        ref = h0.multiscale_detail_refinement
        assert ref.boundary_feature is not None
        ref.boundary_head = Omit()
        self.skip = 0

    def forward(self, x):
        c4, c6, c2 = self.h0.forward_features(x)
        size = x.shape[-2:]
        skip = self.skip
        # Retain full-width semantic features through all global operations.
        # Clip only the local path. Detail/semantic features live on 8px grids.
        if skip:
            c4 = c4[:, :, :, skip // 8 : -skip // 8]
            c6 = c6[:, :, :, skip // 8 : -skip // 8]
            c2 = c2[:, :, :, skip // 4 : -skip // 4]
            size = (size[0], size[1] - 2 * skip)
        coarse = self.h0.head.main_head(c6)
        fine = self.h0.multiscale_detail_refinement(c2, c4, c6)[0]
        combined = F.interpolate(coarse, size=size, mode="bilinear", align_corners=False) + F.interpolate(
            fine, size=size, mode="bilinear", align_corners=False
        )
        if skip:
            combined = F.pad(combined, (skip, skip))
        return combined


class SparseLocal(nn.Module):
    """Target the L gate in each *unblended* 1024 x 640 window.

    The support is max5(avg3(pR - max(other))). A positive value requires an R
    winner within Chebyshev distance 3. Select all cores touching such a winner,
    including ties. The auxiliary pixel-unshuffle has a 4-pixel lattice, so patch
    offsets must be multiples of 4. Shift outer patches against the real window
    boundary to preserve its pool padding. All reads see the original base.
    """

    def __init__(self, model, local, core=64, halo=16, cap=128):
        super().__init__()
        assert core >= 16 and core % 4 == 0 and halo >= 16 and halo % 4 == 0 and cap > 0
        self.model = model
        self.local = local
        self.core = core
        self.halo = halo
        self.cap = cap

    def forward(self, image):
        return self.refine(image, self.model(image))

    def refine(self, image, logits):
        n, _, h, w = logits.shape
        c, d = self.core, self.halo
        side = c + 2 * d
        if h % c or w % c or min(h, w) < side:
            return self.local(image, logits)
        r = logits[:, 3] >= logits[:, :3].amax(1)
        # An unfolded view plus reduction avoids one very large pooling kernel
        # per output cell. Padding is false, including at the corners.
        regions = F.pad(r, (3, 3, 3, 3)).unfold(1, c + 6, c).unfold(2, c + 6, c)
        ids = regions.any((-2, -1)).nonzero()
        del r, regions
        if not len(ids):
            return logits
        a = image.permute(0, 2, 3, 1)
        b = logits.permute(0, 2, 3, 1)
        out = b.clone(memory_format=torch.contiguous_format)
        axis = torch.arange(side, device=image.device)[None, :]
        for idx in ids.split(self.cap):
            batch, iy, ix = idx.unbind(1)
            y, x = iy[:, None] * c, ix[:, None] * c
            sy = (y - d).clamp(0, h - side)
            sx = (x - d).clamp(0, w - side)
            gather = (batch[:, None, None], (sy + axis)[:, :, None], (sx + axis)[:, None, :])
            rgb = a[gather].permute(0, 3, 1, 2)
            base = b[gather].permute(0, 3, 1, 2)
            change = self.local(rgb, base).permute(0, 2, 3, 1)
            del rgb, base
            cy, cx = y + axis[:, :c], x + axis[:, :c]
            src = (
                torch.arange(len(idx), device=image.device)[:, None, None],
                (cy - sy)[:, :, None],
                (cx - sx)[:, None, :],
            )
            out[batch[:, None, None], cy[:, :, None], cx[:, None, :]] = change[src]
            del change
        return out.permute(0, 3, 1, 2)


class WindowLocal(SparseLocal):
    def forward(self, image):
        z = self.model(image)
        k = self.model.skip
        if not k:
            return self.refine(image, z)
        # Zero-filled unused logits are four-way ties. Do not send these areas
        # back through the L branch. Width is still a multiple of 64.
        valid = slice(k, -k)
        center = self.refine(image[:, :, :, valid], z[:, :, :, valid])
        z[:, :, :, valid].copy_(center)
        return z


class CoreDecoder(nn.Module):
    """Only z and loc inside the stitched core are requested by the predictor.

    D2 needs two neighbours, evidence three and combine four on the half grid.
    With one neighbour for bilinear interpolation, eight pixels of margin on that
    grid (16 full-resolution pixels) are sufficient. The encoder and D4 use the
    entire original tile. The auxiliary appearance tensor is not exported.
    """

    def __init__(self, head, halo):
        super().__init__()
        assert halo >= 16 and halo % 4 == 0
        self.net = head
        self.cut = halo - 16

    def forward(self, tiles):
        m = self.net
        k = self.cut
        if k == 0:
            return m(tiles)
        x = tiles.permute(0, 3, 1, 2)
        f2 = m.halfres(m._appearance_input(x))
        f4 = m.quarter(f2)
        f8 = m.eighth(f4)
        x8 = m.d8(m.coarse(f8), f8)
        x4 = m.d4(x8, f4)
        del f4, f8, x8
        q = k // 4
        half = k // 2
        loc = m.place(x4)
        dec = m.d2(
            x4[:, :, q:-q, q:-q].contiguous(memory_format=torch.channels_last),
            f2[:, :, half:-half, half:-half],
        )
        del f2, x4
        x = x[:, :, k:-k, k:-k]
        raw = m.appearance(dec)
        n, _, h, w = dec.shape
        dif = x[:, 4:7].to(torch.float32, memory_format=torch.contiguous_format)
        dif.sub_(128.0).div_(10.0)
        bias = dif[:, :1].clamp(-7.0, 7.0).mul_(0.28)
        prior = dec.new_empty(n, h, w, 24).permute(0, 3, 1, 2)
        prior[:, :12].copy_(F.pixel_unshuffle(dif.clamp_(-8.0, 8.0).div_(4), 2))
        p = F.pixel_unshuffle(x[:, 3:4], 2)
        prior[:, 12:16].copy_(p == 3)
        prior[:, 16:20].copy_(p == 2)
        prior[:, 20:24].copy_(p == 1)
        del dif, p
        evidence = m.evidence(prior)
        del prior
        # Only four neighbouring positions are still required by combine.
        # Preserve a halo of four here, keeping the 2x2 raw channel order.
        s = slice(4, -4)
        packed = dec.new_empty(n, h - 8, w - 8, 53).permute(0, 3, 1, 2)
        packed[:, :32].copy_(dec[:, :, s, s])
        packed[:, 32:48].copy_(evidence[:, :, s, s])
        up = F.interpolate(loc[:, :, q:-q, q:-q], size=(h, w), mode="bilinear", align_corners=False)
        packed[:, 48:49].copy_(up[:, :, s, s].clamp_(-9.0, 9.0) / 4)
        del dec, evidence, up
        raw = raw[:, :, s, s].contiguous(memory_format=torch.channels_last)
        packed[:, 49:].copy_(raw.clamp(-10.0, 10.0) / 4)
        delta = F.pixel_shuffle(m.combine(packed), 2).float()
        appearance = F.pixel_shuffle(raw, 2).float()
        z = delta + 0.4 * appearance + bias[:, :, 8:-8, 8:-8]
        return F.pad(z, (k + 8,) * 4), None, loc.float()
