"""Shared, seed-aware entry points for leaf, photograph and evaluation commands."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .inference.pipeline import STAGES, TILING, LeafPrediction, load_predictor
from .inference.sliding_window import reconstruct_full_leaf
from .utils.checkpoint import read_checkpoint
from .utils.release import DEFAULT_WEIGHTS, SEEDS, file_digest, resolve_weight

STAGE_IDS = {"hiblastnet": "E", **{f"stage_{k.lower()}": k for k in STAGES}}
CONTROLS = ("hiblastnet_h0", "gcnet", "gcnet_bc", "gcnet_lcjs")
COMPARATORS = (
    "unet", "deeplabv3_resnet50", "segformer_b1", "pidnet_s", "sctnet_b", "efficientvit_b2",
    "segman_s", "lrformer_s", "c2bpnet_small",
)
METHODS = (*STAGE_IDS, *CONTROLS, *COMPARATORS)


def add_arguments(parser: argparse.ArgumentParser, *, multi_seed=False):
    parser.add_argument("--method", choices=METHODS, help="Default: hiblastnet")
    parser.add_argument(
        "--stage", choices=tuple(STAGES), help="A–E inference ablation (E is the complete model)"
    )
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    if multi_seed:
        parser.add_argument(
            "--seed", type=lambda x: x if x == "all" else int(x), choices=(*SEEDS, "all"), default=100
        )
    else:
        parser.add_argument("--seed", type=int, choices=SEEDS, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--custom-weights",
        action="store_true",
        help="Load your own seed-matched exports without checking reference hashes",
    )


def resolve_method(method=None, stage=None, model_path=None):
    if stage is not None:
        if method and STAGE_IDS.get(method) != stage:
            raise ValueError("Conflicting --method and --stage")
        method = f"stage_{stage.lower()}"
    if model_path is not None:
        if method in STAGE_IDS:
            raise ValueError("A single --model-path cannot specify a folded stage. Use --weights-dir.")
        return method or "custom"
    return "hiblastnet" if method in (None, "stage_e") else method


class SingleNetwork:
    """Original non-folded path for training ablations, comparators and user checkpoints."""

    def __init__(
        self,
        path,
        device,
        *,
        seed=None,
        method="custom",
        digest=None,
        tiling=None,
        batch_size=4,
        model_name=None,
        num_classes=4,
        weights="selected",
        allow_override=False,
    ):
        from .inference.network import model_from_checkpoint, resolve_tiling

        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if str(device) == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Use --device cpu or --device auto.")
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        self.num_classes = num_classes
        ck = read_checkpoint(path, "cpu", weights_only=True)
        self.tiling = resolve_tiling(ck, tiling or {}, allow_override=allow_override)
        self.batch_size = batch_size
        self.model = model_from_checkpoint(ck, self.device, model_name, num_classes, weights)
        self.metadata = dict(
            method=method,
            seed=seed,
            device=str(self.device),
            stage=None,
            precision="fp16/fp32" if self.device.type == "cuda" else "fp32",
            custom=digest is None,
            checkpoints={path.name: digest or file_digest(path)},
        )

    def predict(self, image):
        mask, _, debug = reconstruct_full_leaf(
            self.model,
            image,
            self.device,
            num_classes=self.num_classes,
            batch_size=self.batch_size,
            amp_enabled=self.device.type == "cuda",
            **self.tiling,
        )
        debug.update(self.metadata, crops=0)
        return LeafPrediction(mask, mask, debug)


def make_predictor(
    method="hiblastnet",
    weights_dir=DEFAULT_WEIGHTS,
    *,
    seed=100,
    device="auto",
    model_path=None,
    custom=False,
    batch_size=4,
    tiling=None,
    model_name=None,
    num_classes=4,
    weights="selected",
    allow_override=False,
):
    method = resolve_method(method, model_path=model_path)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if method in STAGE_IDS:
        if (
            any(value is not None and value != TILING[k] for k, value in (tiling or {}).items())
            or batch_size != 4
        ):
            raise ValueError("Folded stages use the fixed 1024 x 640 geometry and batch size 4.")
        if weights != "selected" or model_name or num_classes != 4 or allow_override:
            raise ValueError("Single-network overrides do not apply to folded stages.")
        worker = load_predictor(weights_dir, seed=seed, stage=STAGE_IDS[method], device=device, custom=custom)
        worker.metadata["method"] = method
        return worker
    if model_path is not None:
        if custom:
            raise ValueError("Use --model-path or --custom-weights, not both.")
        path, digest = Path(model_path), None
    else:
        path, digest = resolve_weight(weights_dir, method, seed, custom=custom)
    return SingleNetwork(
        path,
        device,
        method=method,
        seed=seed if not model_path else None,
        digest=None if custom else digest,
        batch_size=batch_size,
        tiling=tiling,
        model_name=model_name,
        num_classes=num_classes,
        weights=weights,
        allow_override=allow_override,
    )


def from_args(args, **kwargs):
    method = resolve_method(args.method, args.stage, args.model_path)
    return make_predictor(
        method,
        args.weights_dir,
        seed=args.seed,
        device=args.device,
        model_path=args.model_path,
        custom=args.custom_weights,
        batch_size=args.batch_size,
        **kwargs,
    )
