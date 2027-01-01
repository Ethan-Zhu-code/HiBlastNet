"""Table 3 whole-leaf strategy and nearest-label retention diagnostic."""

from __future__ import annotations

import time

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ..utils.checkpoint import extract_logits
from ..data import FullLeafOnlineDataset
from ..inference.sliding_window import build_tile_geometries


def letterbox_arrays(rgb, mask=None, target_hw=(1024, 640)):
    """Aspect-preserving bilinear RGB / nearest labels; ignore padded labels."""
    height, width = rgb.shape[:2]
    target_h, target_w = target_hw
    scale = min(target_h / height, target_w / width)
    resized_h = max(1, round(height * scale))
    resized_w = max(1, round(width * scale))
    top, left = (target_h - resized_h) // 2, (target_w - resized_w) // 2
    output = np.zeros((target_h, target_w, 3), np.uint8)
    output[top : top + resized_h, left : left + resized_w] = np.asarray(
        Image.fromarray(rgb).resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    )
    target = None
    if mask is not None:
        target = np.full((target_h, target_w), -1, np.int64)
        target[top : top + resized_h, left : left + resized_w] = np.asarray(
            Image.fromarray(mask.astype(np.int32)).resize((resized_w, resized_h), Image.Resampling.NEAREST),
            np.int64,
        )
    return (
        output,
        target,
        dict(
            scale=scale,
            resized_hw=[resized_h, resized_w],
            top=top,
            left=left,
            original_hw=[height, width],
            target_hw=list(target_hw),
        ),
    )


class WholeLeafLetterboxDataset(FullLeafOnlineDataset):
    """Keep the original leaf draw and RNG stream. Replace the view just before augmentation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.enable_augmentation or self.small_instance_weighting or self.component_supervision:
            raise ValueError("The paired whole-leaf comparison uses the augmented GCNet-S baseline")
        self._native_augment = self.augment
        self.augment = self._replace_view

    def _load(self, leaf):
        rgb, mask = super()._load(leaf)
        self._selected = (leaf["sample_id"], rgb, mask)
        return rgb, mask

    def _replace_view(self, image, mask, rng):
        _, rgb, truth = self._selected
        view, target, self._geometry = letterbox_arrays(rgb, truth, (self.tile_height, self.tile_width))
        return self._native_augment(view, target, rng)

    def __getitem__(self, index):
        row = super().__getitem__(index)
        if row["sample_id"] != self._selected[0]:
            raise ValueError("Selected leaf differs from its letterboxed view")
        row.update(input_strategy="whole_leaf_letterbox", whole_leaf_scale=self._geometry["scale"])
        return row


@torch.inference_mode()
def reconstruct_whole_leaf(
    model,
    image,
    device,
    *,
    num_classes=4,
    tile_height=1024,
    tile_width=640,
    amp_enabled=False,
    return_logits=False,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    **unused,
):
    started = time.perf_counter()
    rgb, _, meta = letterbox_arrays(image, target_hw=(tile_height, tile_width))
    array = rgb.astype(np.float32).transpose(2, 0, 1) / 255
    array = (array - np.asarray(mean, np.float32)[:, None, None]) / np.asarray(std, np.float32)[:, None, None]
    tensor = torch.from_numpy(array[None]).to(device)
    model.eval()
    with torch.amp.autocast(device_type=device.type, enabled=amp_enabled and device.type == "cuda"):
        logits, _ = extract_logits(model(tensor))
        if logits.shape[-2:] != (tile_height, tile_width):
            logits = F.interpolate(
                logits, size=(tile_height, tile_width), mode="bilinear", align_corners=False
            )
    logits = logits.float().cpu()
    inferred = time.perf_counter()
    top, left = meta["top"], meta["left"]
    resized_h, resized_w = meta["resized_hw"]
    logits = logits[:, :, top : top + resized_h, left : left + resized_w]
    restored = F.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)[0].numpy()
    prediction = restored.argmax(0).astype(np.uint8)
    height, width = image.shape[:2]
    geometry = build_tile_geometries(height, width, height, width, height, width)
    debug = dict(
        tiles=[g.to_dict() for g in geometry],
        tile_count=1,
        tile_height=tile_height,
        tile_width=tile_width,
        inference_seconds=inferred - started,
        fusion_seconds=time.perf_counter() - inferred,
        input_strategy="whole_leaf_letterbox",
        preprocessing=meta,
    )
    return prediction, restored if return_logits else None, debug


def small_targets(mask):
    """Count the pixels retained for each original <=32 px component, including zeros."""
    height, width = mask.shape
    scale = min(1024 / height, 640 / width)
    shape = (max(1, round(width * scale)), max(1, round(height * scale)))
    for label in (2, 3):
        _, ids, stats, _ = cv2.connectedComponentsWithStats((mask == label).astype(np.uint8), connectivity=8)
        projected = np.asarray(Image.fromarray(ids).resize(shape, Image.Resampling.NEAREST))
        retained = np.bincount(projected.ravel(), minlength=len(stats))
        for i in range(1, len(stats)):
            size = int(stats[i, cv2.CC_STAT_AREA])
            if size <= 32:
                yield dict(
                    class_id=label,
                    gt_component=i,
                    original_area=size,
                    resized_label_pixels=int(retained[i]),
                    retained=int(retained[i] > 0),
                )
