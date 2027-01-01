"""Evaluate released models without consulting the training pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data import load_full_leaf_manifest
from ..prediction import make_predictor
from ..utils.release import DEFAULT_WEIGHTS, ROOT
from .paper_metrics import measure, summarize

SCHEMA = "hiblastnet.metrics.v2"
DEFAULT_OUTPUT = ROOT / "outputs" / "evaluation"
DEFAULT_DATA = ROOT / "data" / "blastleaf"


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(image):
    return hashlib.sha256(np.ascontiguousarray(image)).hexdigest()


def decode(path, *, rgb=False):
    arr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.dtype != np.uint8 or (rgb and arr.ndim != 3) or (not rgb and arr.ndim != 2):
        raise ValueError(f"Expected 8-bit {'RGB' if rgb else 'label'} image: {path}")
    if rgb:
        if arr.shape[2] != 3:
            raise ValueError(f"Expected three channels: {path}")
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


def save_png(path, image):
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"PNG encode failed for {path}")
    buf.tofile(path)


def _score(record, result, run, split, visualize):
    label = decode(record.mask_path)
    mask = result.mask
    if not np.array_equal(np.bincount(label.ravel(), minlength=4), record.class_counts):
        raise ValueError(f"Reference/manifest mismatch: {record.sample_id}")
    values = measure(label, mask)
    name = record.sample_id
    save_png(run / "full_leaf_predictions" / split / (name + ".png"), mask)
    write_json(run / "full_leaf_tile_debug" / split / (name + ".json"), result.debug)
    if visualize:
        palette = np.array([[0, 0, 0], [40, 170, 60], [230, 170, 20], [220, 40, 60]], np.uint8)
        panel = np.concatenate([decode(record.image_path, rgb=True), palette[label], palette[mask]], axis=1)
        save_png(run / "full_leaf_visualizations" / split / (name + "_panel.png"), panel[:, :, ::-1])
    return dict(
        sample_id=name,
        source_image_id=record.source_image_id,
        split=split,
        mask_sha256=digest(mask),
        tile_count=result.debug["tile_count"],
        crops=result.debug["crops"],
        **values,
    )


def _fraction(value):
    return None if value is None else value / 100.0


def report_metrics(metrics):
    """Report ratios in fractional units alongside the paper percentages."""
    return dict(
        lesion_mean_dice=_fraction(metrics["Dice"]),
        dice_per_class=[_fraction(metrics[f"{c}_Dice"]) for c in ("bg", "healthy", "S", "R")],
        component={
            "combined": dict(
                small_component_survival_recall=_fraction(metrics["Small_survival"]),
                matched_component_recall=_fraction(metrics["Any_R10"]),
                false_positive_components_per_leaf=metrics["FP_leaf"],
            )
        },
        boundary={"combined_lesion_boundary_f1": _fraction(metrics["Boundary_F1"])},
    )


def dataset(root, split):
    records, fingerprint = load_full_leaf_manifest(root, split, validate_pixels=False)
    for record in records:
        if Path(record.sample_id).name != record.sample_id or record.sample_id in ("", ".", ".."):
            raise ValueError("A sample_id must be a safe filename stem")
    return records, fingerprint


def run_evaluation(
    method,
    seed,
    split,
    records,
    fingerprint,
    *,
    weights_dir=DEFAULT_WEIGHTS,
    output_dir=DEFAULT_OUTPUT,
    device="auto",
    custom=False,
    model_path=None,
    visualize=False,
    workers=2,
):
    """Run a single configuration. A completed metrics.json is always written last."""
    if workers < 1 or not records or any(row.split != split for row in records):
        raise ValueError("Expected at least one worker and a nonempty single split")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net = make_predictor(method, weights_dir, seed=seed, device=device, custom=custom, model_path=model_path)
    label = "custom" if custom or model_path else "release"
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = (
        Path(output_dir)
        / label
        / method
        / (f"seed{seed}" if model_path is None else "standalone")
        / f"{split}_{tag}"
    )
    run.mkdir(parents=True, exist_ok=False)
    for kind in ("full_leaf_predictions", "full_leaf_tile_debug", "full_leaf_visualizations"):
        if kind != "full_leaf_visualizations" or visualize:
            (run / kind / split).mkdir(parents=True)
    info = dict(
        schema=SCHEMA,
        split=split,
        **net.metadata,
        dataset=fingerprint,
        system=platform.system(),
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        gpu=torch.cuda.get_device_name(net.device) if net.device.type == "cuda" else None,
    )
    write_json(run / "full_leaf_inference_config.json", info)
    write_json(run / "dataset_fingerprint.json", fingerprint)
    rows = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for i, record in enumerate(records, 1):
            result = net.predict(decode(record.image_path, rgb=True))
            pending.append(pool.submit(_score, record, result, run, split, visualize))
            if len(pending) >= workers + 1:
                rows.append(pending.pop(0).result())
            if i % 25 == 0 or i == len(records):
                print(f"{method} seed {seed} {split}: {i}/{len(records)}", flush=True)
        rows.extend(job.result() for job in pending)
    seconds = time.perf_counter() - started
    metrics = summarize(rows)
    write_csv(run / "per_leaf_metrics.csv", rows)
    write_csv(
        run / "component_metrics.csv",
        [
            dict(
                sample_id=row["sample_id"],
                lesion=c,
                **{k[2:]: v for k, v in row.items() if k.startswith(c + "_")},
            )
            for row in rows
            for c in "SR"
        ],
    )
    write_json(
        run / "metrics.json",
        dict(
            **info,
            metrics=report_metrics(metrics),
            paper=metrics,
            runtime=dict(
                leaf_count=len(rows),
                tile_count=sum(i["tile_count"] for i in rows),
                elapsed_seconds_including_scoring=seconds,
            ),
        ),
    )
    print(f"Dice {metrics['Dice']}%, Small Recall@0.10 {metrics['Small_R10']}%  -> {run}", flush=True)
    return run
