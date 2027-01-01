"""Seed-100 validation timing from file read through synchronized native CPU labels."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hiblastnet.inference.pipeline import HiBlastNetPredictor
from hiblastnet.metrics.benchmark import (
    DEFAULT_DATA,
    dataset,
    decode,
    digest,
    write_csv,
    write_json,
)
from hiblastnet.prediction import STAGE_IDS, make_predictor
from hiblastnet.utils.checkpoint import extract_logits
from hiblastnet.utils.records import METHOD_NAMES, PROTOCOL, expected_dataset, read_csv
from hiblastnet.utils.release import DEFAULT_WEIGHTS

# Keep the original training controls available individually. They are
# outside the ten-model comparison and four inference controls in Table S8.
TRAINING_CONTROLS = {
    "gcnet": ("Baseline", 9_757_673),
    "gcnet_bc": ("C0", 9_800_974),
    "hiblastnet_h0": ("H0", 9_800_974),
}


class Logits(nn.Module):
    """Use the same CUDA window extraction and FP32 Hann accumulation for every timing arm."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = extract_logits(self.net(x))[0]
        if out.shape[-2:] != x.shape[-2:]:
            out = nn.functional.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out


def runner(method, weights):
    worker = make_predictor(method, weights, device="cuda", seed=100)
    if method in STAGE_IDS:
        return worker
    # Accuracy for the archived controls uses the original evaluation path.
    # Timing brings their logits into the common GPU fusion implementation.
    module = Logits(worker.model).eval().requires_grad_(False)
    return HiBlastNetPredictor(module, module, None, worker.device, worker.metadata)


def timed(net, record):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    image = decode(record.image_path, rgb=True)
    decoded = time.perf_counter_ns()
    result = net.predict(image)
    torch.cuda.synchronize()
    stop = time.perf_counter_ns()
    if result.mask.shape != (record.height, record.width):
        raise ValueError("Timing requires a native-resolution CPU label map")
    return dict(
        sample_id=record.sample_id,
        source_image_id=record.source_image_id,
        windows=result.debug["tile_count"],
        crops=result.debug["crops"],
        decode_ms=(decoded - start) / 1e6,
        ms=(stop - start) / 1e6,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        mask_sha256=digest(result.mask),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=["all", *METHOD_NAMES, *TRAINING_CONTROLS], default="hiblastnet",
        help="Use all for the 14 configurations in Table S8 or select an individual model.",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/latency")
    parser.add_argument(
        "--smoke", action="store_true", help="Only two leaves per pass. Do not cite these timings."
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required. Use reproduction/tables.py for the original timing series.")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    leaves, fingerprint = dataset(args.dataset_root, "val")
    if fingerprint != expected_dataset():
        parser.error("Expected the original validation split")
    if args.smoke:
        leaves = [leaves[0], max(leaves, key=lambda rec: rec.height * rec.width)]
    reference = {row["model"]: row for row in read_csv(PROTOCOL / "timing_summary.csv")}
    labels = dict(METHOD_NAMES)
    names = {v: k for k, v in labels.items()}
    methods = [names[k] for k in reference] if args.method == "all" else [args.method]
    for key, (label, count) in TRAINING_CONTROLS.items():
        labels[key] = label
        reference[label] = {"parameters": count}
    dest = args.output_dir / ("smoke" if args.smoke else "validation") / args.method
    dest.mkdir(parents=True, exist_ok=True)
    measured = []
    seen = {}
    for order in ("forward", "reverse"):
        for method in methods if order == "forward" else methods[::-1]:
            gc.collect()
            torch.cuda.empty_cache()
            net = runner(method, args.weights_dir)
            model = labels[method]
            params = sum(
                p.numel() for part in (net.model, net.head) if part is not None for p in part.parameters()
            )
            if params != int(reference[model]["parameters"]):
                raise ValueError(f"Parameter count differs for {model}: {params}")
            for collect in (False, True):
                for idx, rec in enumerate(leaves if order == "forward" else leaves[::-1], 1):
                    result = timed(net, rec)
                    if (
                        seen.setdefault((method, rec.sample_id), result["mask_sha256"])
                        != result["mask_sha256"]
                    ):
                        raise RuntimeError(
                            f"Prediction changed across repeated timing passes: {model}, {rec.sample_id}"
                        )
                    if collect:
                        measured.append(
                            dict(
                                model=model, seed=100, order=order, position=idx, parameters=params, **result
                            )
                        )
            del net
            print(f"{model} {order}: measured {len(leaves)} leaves after one warm-up pass", flush=True)
    summary = []
    for method in methods:
        model = labels[method]
        group = [row for row in measured if row["model"] == model]
        ms = np.array([row["ms"] for row in group])
        summary.append(
            dict(
                model=model,
                seed=100,
                n=len(ms),
                leaves=len(leaves),
                parameters=group[0]["parameters"],
                median_ms=float(np.median(ms)),
                P95_ms=float(np.percentile(ms, 95)),
                mean_ms=float(ms.mean()),
                peak_MiB=max(row["peak_MiB"] for row in group),
                forward_median_ms=float(np.median(ms[: len(leaves)])),
                reverse_median_ms=float(np.median(ms[len(leaves) :])),
            )
        )
    write_csv(dest / "measured.csv", measured)
    write_csv(dest / "summary.csv", summary)
    write_json(
        dest / "environment.json",
        dict(
            smoke=args.smoke,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            opencv=cv2.__version__,
            dataset=fingerprint,
        ),
    )
    print(f"Local results (hardware dependent): {dest}")


if __name__ == "__main__":
    main()
