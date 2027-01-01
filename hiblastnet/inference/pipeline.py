"""HiBlastNet on a native, RGB leaf ROI. The default is stage E of Table 5(b)."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from ..models.rloc import LocalRHHead, RLoc
from ..utils.release import DEFAULT_WEIGHTS, SEEDS, resolve_weight, state_digest
from . import rloc
from .folded import CoreDecoder, OutputOnly, WindowLocal, fold_batchnorm
from .sliding_window import build_tile_geometries, hann_weight

STAGES = {
    "A": ("hiblastnet_h0",),
    "B": ("hiblastnet_h0", "L"),
    "C": ("hiblastnet_h0", "RLoc"),
    "D": ("hiblastnet_h0", "L", "RLoc"),
    "E": ("hiblastnet_h0", "L", "RLoc"),
}
TILING = dict(tile_height=1024, tile_width=640, stride_y=768, stride_x=480, hann_min_weight=1e-3)


@dataclass
class LeafPrediction:
    mask: np.ndarray
    base: np.ndarray
    debug: dict


def _frozen(net, device, dtype):
    net = fold_batchnorm(net.to(device).eval())
    if device.type == "cuda":
        for module in net.modules():
            if isinstance(module, nn.Conv2d):
                module.to(dtype=dtype)
    return net


def load_predictor(weights_dir=DEFAULT_WEIGHTS, *, seed=100, stage="E", device="auto", custom=False):
    """Construct a worker once, then call predict(rgb) serially for each leaf."""
    from ..inference.network import model_from_checkpoint

    if stage not in STAGES or seed not in SEEDS:
        raise ValueError(f"Expected stage A–E and seed in {SEEDS}")
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type not in ("cuda", "cpu") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Device unavailable: {device}. Use --device cpu for the CPU implementation.")
    if device.type == "cuda":
        if "RLoc" in STAGES[stage] and not torch.cuda.is_bf16_supported():
            raise ValueError("The CUDA RLoc path requires BF16 support. Use --device cpu on this system.")
        torch.backends.cudnn.benchmark = False
    else:
        warnings.warn(
            "Running the complete requested stage on CPU with FP32 convolutions. "
            "Numerics and speed may differ from the CUDA benchmark.",
            stacklevel=2,
        )
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    files = {key: resolve_weight(weights_dir, key, seed, custom=custom) for key in STAGES[stage]}

    def load(key):
        return torch.load(files[key][0], map_location="cpu", weights_only=True)

    checkpoint = load("hiblastnet_h0")
    if not checkpoint.get("model_deploy") or checkpoint.get("seed", seed) != seed:
        raise ValueError("Expected the seed-matched deployed GCNet-S checkpoint.")
    h0 = model_from_checkpoint(checkpoint, "cpu").requires_grad_(False)
    if getattr(h0, "multiscale_detail_refinement", None) is None:
        raise ValueError("HiBlastNet requires a deployed main network with BC-MSRR.")
    local = head = None
    if "L" in files:
        weights = load("L")
        if (weights.get("name"), weights.get("updates"), weights.get("seed", 100)) != ("L", 5000, seed):
            raise ValueError("Expected the matching L EMA at update 5000.")
        if weights.get("h0") != state_digest(h0):
            raise ValueError("L was trained against a different main network.")
        local = LocalRHHead()
        local.load_state_dict(weights["ema"], strict=True)
        local = local.to(device).eval().requires_grad_(False)
    if "RLoc" in files:
        weights = load("RLoc")
        if (weights.get("stage"), weights.get("steps"), weights.get("seed")) != ("full", 7680, seed):
            raise ValueError("Expected the matching full RLoc EMA at update 7680.")
        head = RLoc()
        head.load_state_dict(weights["ema"], strict=True)
        head = head.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        head = CoreDecoder(_frozen(head, device, torch.bfloat16), rloc.HALO).eval()
    main = OutputOnly(_frozen(h0, device, torch.float16)).eval()
    model = WindowLocal(main, local, core=32).eval() if local is not None else main
    metadata = dict(
        stage=stage,
        seed=seed,
        local_refiner=local is not None,
        rloc=head is not None,
        component_guard=stage in ("C", "E"),
        device=str(device),
        custom=custom,
        precision=("fp16/bf16/fp32" if head is not None else "fp16/fp32")
        if device.type == "cuda"
        else "fp32-convolutions",
        checkpoints={path.name: digest for path, digest in files.values()},
    )
    return HiBlastNetPredictor(model, main, head, device, metadata)


class HiBlastNetPredictor:
    def __init__(self, model, main, head, device, metadata):
        self.model, self.main, self.head = model, main, head
        self.device, self.metadata = device, metadata
        self.batch_size = 4
        self.tile_height, self.tile_width = TILING["tile_height"], TILING["tile_width"]
        self.stride_y, self.stride_x = TILING["stride_y"], TILING["stride_x"]
        self.hann_min_weight = TILING["hann_min_weight"]
        self.weight = torch.from_numpy(
            hann_weight(self.tile_height, self.tile_width, self.hann_min_weight)
        ).to(device)
        self.scale = torch.tensor(255.0, device=device)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device)

    def _windows(self, rgb, batch):
        tiles = rgb.new_zeros((len(batch), self.tile_height, self.tile_width, 3), dtype=torch.float32)
        for tile, geometry in zip(tiles, batch):
            tx, ty, tx1, ty1 = geometry.valid_rect_in_tile_xyxy
            x, y, x1, y1 = geometry.leaf_rect_xyxy
            tile[ty:ty1, tx:tx1].copy_(rgb[y:y1, x:x1])
        return tiles.div_(self.scale).sub_(self.mean).div_(self.std).permute(0, 3, 1, 2)

    def _valid_logits(self, rgb, geometries):
        for offset in range(0, len(geometries), self.batch_size):
            batch = geometries[offset : offset + self.batch_size]
            tiles = self._windows(rgb, batch)
            with torch.autocast("cuda", dtype=torch.float16, enabled=rgb.is_cuda):
                logits = self.model(tiles)
            del tiles
            for i, geometry in enumerate(batch):
                tx, ty, tx1, ty1 = geometry.valid_rect_in_tile_xyxy
                yield logits[i, :, ty:ty1, tx:tx1].contiguous()
            del logits

    @torch.inference_mode()
    def segment(self, rgb):
        h, w = rgb.shape[:2]
        geometries = build_tile_geometries(
            h,
            w,
            self.tile_height,
            self.tile_width,
            self.stride_y,
            self.stride_x,
        )
        outputs = self._valid_logits(rgb, geometries)
        # For native R5 tiling, storing only unpadded AMP outputs is cheaper
        # than keeping the full FP32 accumulator alive throughout H0 + L.
        # Stream into the accumulator instead for heavily overlapping grids.
        pixels = sum((x1 - x) * (y1 - y) for x, y, x1, y1 in (g.leaf_rect_xyxy for g in geometries))
        if rgb.is_cuda and pixels <= 2 * h * w:
            outputs = list(outputs)
        total = self.weight.new_zeros((4, h, w))
        weights = self.weight.new_zeros((h, w))
        # Keep the original order and separate FP32 multiply and add. A fused
        # multiply-add can change labels at a decision boundary.
        for logits, geometry in zip(outputs, geometries):
            tx, ty, tx1, ty1 = geometry.valid_rect_in_tile_xyxy
            x, y, x1, y1 = geometry.leaf_rect_xyxy
            window = self.weight[ty:ty1, tx:tx1]
            total[:, y:y1, x:x1].add_(logits.float() * window)
            weights[y:y1, x:x1].add_(window)
        del outputs, logits
        total.div_(weights)
        prediction = total.max(0).indices.byte()
        lo, hi = torch.aminmax(weights)
        bounds = torch.stack((lo, hi, *torch.aminmax(total))).tolist()
        if bounds[0] <= 0 or not np.isfinite(bounds).all():
            raise FloatingPointError("Invalid Hann coverage or non-finite full-leaf logits")
        debug = {
            "tiles": [g.to_dict() for g in geometries],
            "tile_count": len(geometries),
            "tile_height": self.tile_height,
            "tile_width": self.tile_width,
            "stride_y": self.stride_y,
            "stride_x": self.stride_x,
            "overlap_y": self.tile_height - self.stride_y,
            "overlap_x": self.tile_width - self.stride_x,
            "blend": "hann_logits",
            "hann_min_weight": self.hann_min_weight,
            "min_weight_sum": bounds[0],
            "max_weight_sum": bounds[1],
        }
        return prediction, total, debug

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> LeafPrediction:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Expected a non-empty uint8 RGB image in HWC order")
        start = time.perf_counter()
        # Trim padded detail activations only. Global semantic features see the full window.
        self.main.skip = max(0, (self.tile_width - image.shape[1]) // 2 - 32) // 32 * 32
        rgb = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
        pred, total, debug = self.segment(rgb)
        count = 0
        if self.head is None:
            mask = base = pred.cpu().numpy()
        else:
            features, base = rloc.prepare_inputs(rgb, total, pred)
            del rgb, total, pred
            margin, loc, count = rloc.head_maps(self.head, features)
            mask = rloc.refine_mask(base, features, margin, loc, guarded=self.metadata["component_guard"])
        debug.update(
            self.metadata,
            crops=count,
            detail_skip=self.main.skip,
            inference_seconds=time.perf_counter() - start,
        )
        return LeafPrediction(mask, base, debug)
