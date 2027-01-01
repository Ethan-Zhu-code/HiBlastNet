"""Rebuild training inputs, RLoc targets, sampling sites and the fixed crop schedule."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy import ndimage as nd

from ...inference.rloc import HALO, SIDE

KINDS = {"r": 11, "miss": 3, "large": 2, "tiny": 1, "s": 2, "tissue": 8, "hard": 5}
BATCH = sum(KINDS.values())
STEPS = 320
EPOCHS = 24


def pack(p, z):
    assert p.shape == z.shape[1:] and z.shape[0] == 4 and np.isfinite(z).all()
    assert np.array_equal(p, z.argmax(0))
    pp = np.empty((*p.shape, 4), np.uint8)
    pp[:, :, 0] = p

    def q(x):
        return np.clip(np.rint(x * 10.0) + 128, 0, 255).astype(np.uint8)

    h = np.maximum(z[0], z[1])
    pp[:, :, 1] = q(z[3] - np.maximum(h, z[2]))
    pp[:, :, 2] = q(z[2] - np.maximum(h, z[3]))
    pp[:, :, 3] = q(z[1] - z[0])
    return pp


def context(p):
    # Density over short and long neighbourhoods. Normalize each by predicted leaf area.
    h, w = p.shape
    small = (max(w // 8, 1), max(h // 8, 1))
    a = np.stack(
        [cv2.resize((p == k).astype(np.float32), small, interpolation=cv2.INTER_AREA) for k in (1, 2, 3)],
        axis=2,
    )
    result = []
    for win in ((15, 31), (69, 151)):
        u = cv2.blur(a, win, borderType=cv2.BORDER_CONSTANT)
        q = u[:, :, [2, 1]] / np.maximum(u.sum(axis=2, keepdims=True), 0.08)
        score = np.clip(np.rint(np.sqrt(np.maximum(0, q)) * np.float32([800, 360])), 0, 255).astype(np.uint8)
        result.append(cv2.resize(score, (w, h), interpolation=cv2.INTER_LINEAR))
    return np.concatenate(result, axis=2)


def features(rgb, b):
    assert b.shape == (*rgb.shape[:2], 4) and rgb.dtype == b.dtype == np.uint8
    assert b[..., 0].max() <= 3
    return np.concatenate((rgb, b, context(b[:, :, 0])), axis=2)


def region(a, y, x, size=SIDE):
    # Halo padding by edge replication, same convention at evaluation.
    h, w = a.shape[:2]
    assert y < h and x < w and y + size > 0 and x + size > 0
    f = a[max(0, y) : y + size, max(0, x) : x + size]
    if f.shape[:2] != (size, size):
        f = cv2.copyMakeBorder(
            f, max(0, -y), max(0, y + size - h), max(0, -x), max(0, x + size - w), cv2.BORDER_REPLICATE
        )
    assert f.shape[:2] == (size, size)
    return f


def targets(g, b, seed):
    yy = np.zeros_like(g)
    # 1..4 is size, 8 for total miss, 16 for component interior.
    reg = g == 3
    cc, n = nd.label(reg, np.ones((3, 3)))
    areas = np.bincount(cc[reg], minlength=n + 1)
    hit = np.bincount(cc[b[..., 0] == 3], minlength=n + 1) > 0
    code = np.digitize(areas, [33, 129, 513]).astype(np.uint8) + 1
    code[~hit] += 8
    code[0] = 0
    yy[:] = code[cc]
    rng = np.random.default_rng(seed)
    picks = []
    if n:
        dt = cv2.distanceTransform(reg.astype(np.uint8), cv2.DIST_L2, 5)
        peak = np.zeros(n + 1, np.float32)
        np.maximum.at(peak, cc[reg], dt[reg])
        inner = reg & (dt >= 0.55 * peak[cc])
        yy[inner] += 16
        boxes = nd.find_objects(cc)
        for k, box in enumerate(boxes, 1):
            y, x = box
            score = (cc[box] == k) * dt[box]
            a, bx = np.unravel_index(score.argmax(), score.shape)
            j = int(areas[k])
            kind = "tiny" if j < 33 else "large" if j > 512 else "miss" if not hit[k] else "r"
            picks.append((kind, a + y.start, bx + x.start))
        assert (np.bincount(cc[inner], minlength=n + 1)[1:] >= 1).all()
    # Sample top uncertain healthy pixels, including false positives, away from R.
    safe = cv2.dilate(reg.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
    p = b[..., 0]
    rmargin = b[..., 1]
    pool = (
        (g == 1)
        & safe
        & ((p == 1) | (p == 3))
        & (rmargin >= cv2.dilate(rmargin, np.ones((13, 13), np.uint8)))
    )
    idx = np.flatnonzero(pool)
    if len(idx):
        score = rmargin.ravel()[idx] + rng.uniform(0, 1, len(idx))
        take = idx[score.argsort()[-80:]]
        picks.extend(("hard", int(v // g.shape[1]), int(v % g.shape[1])) for v in take)
    for kind, k, count in [("tissue", g > 0, 80), ("s", g == 2, 12)]:
        ids = np.flatnonzero(k[::4, ::4])
        if len(ids):
            y, x = np.divmod(rng.choice(ids, size=count), k[::4, ::4].shape[1])
            picks.extend((kind, int(i * 4), int(j * 4)) for i, j in zip(y, x))
    return yy, picks


def samples(pool, epoch, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    sites = np.concatenate(
        [pool[k][rng.integers(0, len(pool[k]), (STEPS, n))] for k, n in KINDS.items()], axis=1
    )
    # Small random displacement within the supervised center; overlapping views are not forced to be centered.
    sites[:, :, 1:] -= rng.integers(HALO + 4, SIDE - HALO - 4, (STEPS, BATCH, 2), dtype=np.int32)
    return np.concatenate((sites, rng.integers(0, 4, (STEPS, BATCH, 1), dtype=np.int32)), axis=2)


class Batches:
    def __init__(self, files, plans):
        self.files = files
        self.plans = plans
        self.arrays = {}

    def __len__(self):
        return len(self.plans)

    def __getitem__(self, idx):
        out = np.empty((BATCH, SIDE, SIDE, 13), np.uint8)
        for j, (k, y, x, aug) in enumerate(self.plans[idx]):
            if k not in self.arrays:
                self.arrays[k] = np.load(self.files[k], mmap_mode="r")
            data = self.arrays[k]
            patch = region(data, y, x)
            if y < 0 or x < 0 or y + SIDE > len(data) or x + SIDE > data.shape[1]:
                # The replicated exterior remains input context, never a target.
                if y < 0:
                    patch[:-y, :, 11] = 255
                if x < 0:
                    patch[:, :-x, 11] = 255
                if y + SIDE > len(data):
                    patch[len(data) - y :, :, 11] = 255
                if x + SIDE > data.shape[1]:
                    patch[:, data.shape[1] - x :, 11] = 255
            if aug & 1:
                patch = patch[::-1]
            if aug & 2:
                patch = patch[:, ::-1]
            out[j] = patch
        return torch.from_numpy(out)
