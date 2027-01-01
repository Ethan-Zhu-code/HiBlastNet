"""Native-resolution inference for the guarded RLoc branch after Hann fusion."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

CORE = 192
HALO = 32
SIDE = CORE + 2 * HALO
BATCH_SIZE = 32
WEIGHT = 0.65
CUT = -0.4
MIN_AREA = 8
MIN_CONFIDENCE = 1.0


def _density_scores(density):
    maps = []
    for window in ((15, 31), (69, 151)):
        blurred = cv2.blur(density, window, borderType=cv2.BORDER_CONSTANT)
        healthy, susceptible, resistant = cv2.split(blurred)
        area = np.maximum(healthy + susceptible + resistant, 0.08)
        for field, scale in ((resistant, 800), (susceptible, 360)):
            scaled = np.sqrt(np.maximum(0, field / area)) * np.float32(scale)
            maps.append(np.rint(scaled).clip(0, 255).astype(np.uint8))
    return cv2.merge(maps)


def _area_taps(length, device):
    """Get the actual OpenCV INTER_AREA weights for one axis in source order."""
    small = length // 8
    # For length >= 64, each cell spans at most 8 + 7/8 pixels and
    # intersects at most ten source pixels. A repeating identity matrix
    # therefore gives each tap its own channel without a dense resize matrix.
    taps = 10
    basis = np.eye(taps, dtype=np.float32)[np.arange(length) % taps]
    weights = cv2.resize(basis, (taps, small), interpolation=cv2.INTER_AREA)
    cells = np.arange(small)
    indices = cells * length // small + np.arange(taps)[:, None]
    weights = weights[cells, indices % taps]
    indices = indices.clip(max=length - 1).astype(np.int32)
    return (
        torch.from_numpy(indices).to(device, non_blocking=True),
        torch.from_numpy(weights).to(device, non_blocking=True),
    )


def _ordered_sum(terms):
    # The reduction order matters at the subsequent uint8 rounding boundary.
    total = terms[0]
    for term in terms[1:]:
        total.add_(term)
    return total


def _area_density(prediction):
    h, w = prediction.shape
    ix, wx = _area_taps(w, prediction.device)
    iy, wy = _area_taps(h, prediction.device)
    labels = torch.arange(1, 4, dtype=torch.uint8, device=prediction.device)
    masks = prediction[:, ix].transpose(0, 1).unsqueeze(-1) == labels
    horizontal = _ordered_sum(torch.where(masks, wx[:, None, :, None], 0.0))
    return _ordered_sum(horizontal[iy] * wy[:, :, None, None])


def _linear_taps(small, length, device):
    # OpenCV's uint8 INTER_LINEAR path uses half-pixel centers and 11-bit
    # coefficients. Keep both endpoint weights even where indices clamp.
    pos = torch.arange(length, device=device, dtype=torch.float64)
    pos = ((pos + 0.5) * (1.0 / (length / small)) - 0.5).float()
    lower = pos.floor().int()
    weight = ((pos - lower) * 2048).round().int()
    return lower.clamp(0, small - 1), (lower + 1).clamp(0, small - 1), weight


def _linear_context(low, h, w):
    left, right, wx = _linear_taps(low.shape[1], w, low.device)
    top, bottom, wy = _linear_taps(low.shape[0], h, low.device)
    wx = wx[None, :, None]
    # Match the two fixed-point rounding steps, including at the first and
    # last rows. Bound the temporary int32 storage for long, narrow leaves.
    horizontal = (low[:, left] * (2048 - wx) + low[:, right] * wx) >> 4
    result = low.new_empty(h, w, 4)
    step = max(1, 1_500_000 // w)
    for start in range(0, h, step):
        rows = slice(start, start + step)
        weight = wy[rows, None, None]
        value = horizontal[top[rows]].mul_(2048 - weight).bitwise_right_shift_(16)
        value.add_(horizontal[bottom[rows]].mul_(weight).bitwise_right_shift_(16))
        result[rows].copy_(value.add_(2).bitwise_right_shift_(2))
        del value
    return result


def context_maps(prediction: torch.Tensor) -> torch.Tensor:
    """Only the small density and score maps cross devices for the OpenCV blur."""
    h, w = prediction.shape
    if prediction.is_cuda and min(h, w) >= 64:
        density = _area_density(prediction).cpu().numpy()
        low = torch.from_numpy(_density_scores(density)).to(prediction.device)
        return _linear_context(low, h, w)
    classes = prediction.cpu().numpy()
    small = max(w // 8, 1), max(h // 8, 1)
    density = cv2.merge(
        [
            cv2.resize((classes == k).astype(np.float32), small, interpolation=cv2.INTER_AREA)
            for k in (1, 2, 3)
        ]
    )
    maps = cv2.resize(_density_scores(density), (w, h), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(maps).to(prediction.device)


def _quantize(x: torch.Tensor) -> torch.Tensor:
    # All callers pass fresh differences. Explicit rounding before the offset
    # preserves ties-to-even, including negative half-way values.
    return x.mul_(10).round_().add_(128).clamp_(0, 255).byte()


def pack_logits(prediction: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Pack class, R margin, S margin and healthy-background difference in NHWC order."""
    background, healthy, susceptible, resistant = logits.unbind()
    other = torch.maximum(background, healthy)
    return torch.stack(
        (
            prediction,
            _quantize(resistant - torch.maximum(other, susceptible)),
            _quantize(susceptible - torch.maximum(other, resistant)),
            _quantize(healthy - background),
        ),
        dim=-1,
    )


def prepare_inputs(rgb: torch.Tensor, logits: torch.Tensor, prediction: torch.Tensor):
    """Reuse the on-device RGB and classification. Keep a host copy for final R/H updates."""
    packed = pack_logits(prediction, logits)
    context = context_maps(prediction)
    classes = prediction.cpu().numpy()
    return torch.cat((rgb, packed, context), dim=-1), classes


def _stitch(blocks, rows, cols, h, w):
    side = blocks.shape[-1]
    grid = blocks.view(rows, cols, side, side).transpose(1, 2)
    return grid.reshape(rows * side, cols * side)[:h, :w]


def _compact_axis(coordinates, length):
    # Retain one gap between disconnected runs. For any two candidate
    # pixels, distances 0 and 1 stay unchanged and larger distances stay >1.
    occupied = np.zeros(length, dtype=bool)
    occupied[coordinates] = True
    keep = occupied.copy()
    keep[1:] |= occupied[:-1]
    mapping = np.cumsum(keep, dtype=np.int32)
    return mapping[coordinates] - 1, mapping[-1]


def _components(classes, indices, scores, locations):
    """Preserve anchored components and apply the original guarded admission rule."""
    old = classes == 3
    result = classes.copy()
    result[old] = 1
    if not indices.size:
        return result
    # Label only the candidate grid. Eight-connectivity and areas are
    # preserved. All tests against the original R mask use native positions.
    h, w = classes.shape
    rows, cols = np.divmod(indices, w)
    y, height = _compact_axis(rows, h)
    x, width = _compact_axis(cols, w)
    raw = np.zeros((height, width), dtype=np.uint8)
    raw[y, x] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        raw,
        8,
        cv2.CV_32S,
        cv2.CCL_SAUF,
    )
    ids = labels[y, x]
    anchor = np.zeros(n, bool)
    anchor[ids[old[rows, cols]]] = True
    far = stats[:, cv2.CC_STAT_AREA] >= MIN_AREA
    near = cv2.dilate(old.view(np.uint8), np.ones((3, 3), np.uint8))
    far[ids[near[rows, cols] != 0]] = False
    far[0] = False
    choose = far[ids]
    candidates = ids[choose]
    peak = np.full(n, -1e3, np.float32)
    locmax = peak.copy()
    np.maximum.at(peak, candidates, scores[choose])
    np.maximum.at(locmax, candidates, locations[choose])
    good = peak - CUT + 0.25 * np.clip(locmax, -4.0, 4.0) >= MIN_CONFIDENCE
    accept = anchor | (far & good)
    accept[0] = False
    result.ravel()[indices[accept[ids]]] = 3
    return result


def refine_mask(classes, features, margin, loc, *, guarded=True):
    """Return only candidate positions and their two scores to the CPU."""
    p = features[..., 3]
    # Use actual FP32 division, as in NumPy. CUDA division by a Python scalar
    # can multiply by a rounded reciprocal and move a score across the cutoff.
    divisor = margin.new_tensor(10.0, dtype=torch.float32)
    delta = (features[..., 4].float() - 128.0) / divisor
    scores = delta * (1.0 - WEIGHT) + WEIGHT * margin.float()
    valid = torch.isfinite(scores).all() & torch.isfinite(loc).all()
    raw = (scores >= CUT) & ((p == 1) | (p == 3))
    indices = raw.flatten().nonzero().flatten()
    y, x = indices // p.shape[1], indices % p.shape[1]
    values = torch.stack((scores[y, x], loc[y // 4, x // 4].float()))
    if not valid.item():
        raise FloatingPointError("Non-finite RLoc scores")
    if not guarded:
        # Stage D replaces the base R mask with all eligible pixels above threshold.
        result = classes.copy()
        result[result == 3] = 1
        result.ravel()[indices.cpu().numpy()] = 3
        return result
    return _components(classes, indices.cpu().numpy(), *values.cpu().numpy())


def select_blocks(features, rows, cols):
    h, w = features.shape[:2]
    c = CORE
    # Packed channel 4 is clip(round(10*(R - best non-R))+128).
    # Current R pixels always pass. S/background cannot become R in the guarded rule.
    cls = features[..., 3]
    risk = torch.where((cls == 1) | (cls == 3), features[..., 4], 0)
    risk = F.pad(risk, (0, cols * c - w, 0, rows * c - h))
    peaks = risk.reshape(rows, c, cols, c).amax((1, 3))
    # Margin encoded in tenths. Select cores with a peak of at least -2.0.
    return (peaks.flatten() >= 108).nonzero().flatten()


def sparse_batches(features, ids, cols):
    h, w = features.shape[:2]
    offset = torch.arange(-HALO, CORE + HALO, device=features.device)
    y = (ids.div(cols, rounding_mode="floor")[:, None] * CORE + offset).clamp_(0, h - 1)
    x = (ids.remainder(cols)[:, None] * CORE + offset).clamp_(0, w - 1)
    for i in range(0, len(ids), BATCH_SIZE):
        sl = slice(i, i + BATCH_SIZE)
        yield ids[sl], features[y[sl, :, None], x[sl, None, :]]


@torch.inference_mode()
def head_maps(head, features):
    h, w = features.shape[:2]
    c, p = CORE, HALO
    rows, cols = math.ceil(h / c), math.ceil(w / c)
    ids = select_blocks(features, rows, cols)
    # A finite negative score is below the guard's cutoff for any possible
    # packed margin. No original R pixel may be skipped by the selection rule.
    scores = features.new_full((rows * cols, c, c), -32, dtype=torch.float16)
    locations = features.new_zeros((rows * cols, c // 4, c // 4), dtype=torch.float16)
    core = slice(p, p + c)
    quarter = slice(p // 4, (p + c) // 4)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
        for idx, tiles in sparse_batches(features, ids, cols):
            margin, raw, loc = head(tiles)
            scores.index_copy_(0, idx, margin[:, 0, core, core].half())
            locations.index_copy_(0, idx, loc[:, 0, quarter, quarter].half())
            del margin, raw, loc, tiles
    return (
        _stitch(scores, rows, cols, h, w),
        _stitch(locations, rows, cols, (h + 3) // 4, (w + 3) // 4),
        len(ids),
    )
