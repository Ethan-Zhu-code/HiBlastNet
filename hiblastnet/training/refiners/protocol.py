"""Validate source-photo partitions and replay the RLoc sampling plan without training."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import torch

from ... import train
from ...data import load_full_leaf_manifest
from ...utils.records import PROTOCOL, SAMPLING, read_csv, require_records
from ...utils.release import ROOT, SEEDS, state_digest
from .heads import LocalFit, RLocFit
from .sampling import EPOCHS, KINDS, samples


def provenance():
    return json.loads((PROTOCOL / "additional_checkpoints.json").read_text(encoding="utf-8"))


def training_args(root, work, seed):
    # B0 has the same active architecture, crop, loss and optimization options as H0.
    args = train.parse_args(
        [
            "--config",
            str(ROOT / "configs/hiblastnet.yaml"),
            "--dataset-root",
            str(root),
            "--seed",
            str(seed),
        ]
    )
    args.output_dir = str(work)
    args.metadata_cache_dir = str(work / "metadata")
    return args


def assignments():
    photos = read_csv(PROTOCOL / "oof_folds.csv")
    folds = {item["source_image_id"]: int(item["fold"]) for item in photos}
    if len(photos) != 198 or Counter(folds.values()) != {1: 66, 2: 66, 3: 66}:
        raise ValueError("The three held-out groups must each contain 66 unique training photographs")
    cases = read_csv(PROTOCOL / "refiner_inputs.csv")
    if len(cases) != 503 or len({case["sample_id"] for case in cases}) != 503:
        raise ValueError("Expected 503 unique training leaves")
    inner = {}
    for item in cases:
        source = item["source_image_id"]
        if folds[source] != int(item["fold"]):
            raise ValueError(f"Leaf and source-photo fold disagree: {source}")
        if inner.setdefault(source, item["part"]) != item["part"]:
            raise ValueError(f"Photograph crosses the development split: {source}")
    if Counter(inner.values()) != {"fit": 153, "dev": 45} or Counter(i["part"] for i in cases) != {
        "fit": 388,
        "dev": 115,
    }:
        raise ValueError("Invalid development partition")
    return folds, cases


def training_records(dataset_root):
    folds, cases = assignments()
    leaves, _ = load_full_leaf_manifest(dataset_root, "train", validate_pixels=False, selected_only=True)
    by_id = {rec.sample_id: rec for rec in leaves}
    if {(i.sample_id, i.source_image_id) for i in leaves} != {
        (c["sample_id"], c["source_image_id"]) for c in cases
    }:
        raise ValueError("The training manifest does not match the original source groups")
    # Use the historical training order for the per-leaf RNG seed.
    return [(by_id[item["sample_id"]], item) for item in cases]


def make_pool(cases, coordinates):
    index = {row["sample_id"]: i for i, row in enumerate(cases)}
    pool = {k: [] for k in KINDS}
    for row in coordinates:
        pool[row["kind"]].append((index[row["sid"]], int(row["y"]), int(row["x"])))
    if any(not sites for sites in pool.values()):
        raise ValueError("Empty RLoc sampling stratum")
    return {key: np.asarray(sites, np.int32) for key, sites in pool.items()}


def _portable_uniform(module, seed):
    """Replay Conv2d's FP32 uniform initialization with a single rounding step.

    Some CPU builds round the multiply before adding the negative bound. Evaluate
    the affine transform in float64, then cast once to reproduce the archived bits.
    The generator is local so this does not change subsequent augmentation RNGs.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for layer in module.modules():
            if not isinstance(layer, torch.nn.Conv2d):
                continue
            fan_in = layer.weight[0].numel()
            bound = float(np.float32(1 / np.sqrt(fan_in)))
            for tensor in (layer.weight, layer.bias):
                if tensor is not None:
                    random = torch.rand(tensor.shape, generator=generator, dtype=torch.float32)
                    tensor.copy_(random.double().mul_(2 * bound).sub_(bound))
    return module


def local_head():
    """All local-refiner runs share the same fixed initialization."""
    with torch.random.fork_rng(devices=[]):
        seed = 202612210100
        torch.random.default_generator.manual_seed(seed)
        head = _portable_uniform(LocalFit(), seed)
        torch.nn.init.zeros_(head.out.weight)
        return head


def rloc_head(seed):
    head = _portable_uniform(RLocFit(), seed)
    torch.nn.init.constant_(head.appearance.bias, -2.0)
    torch.nn.init.constant_(head.place[-1].bias, -2.0)
    torch.nn.init.constant_(head.combine[-1].bias, -0.5)
    return head


def check_protocol(*, replay_sampling=False):
    _, cases = assignments()
    if replay_sampling:
        require_records(SAMPLING, "rloc_centers.csv.gz", "rloc_plans.csv")
        sites = read_csv(SAMPLING / "rloc_centers.csv.gz")
        pool = make_pool(cases, sites)
        plans = {
            (int(row["seed"]), int(row["epoch"])): row["plan_sha256"]
            for row in read_csv(SAMPLING / "rloc_plans.csv")
        }
        for seed in SEEDS:
            for epoch in range(1, EPOCHS + 1):
                plan = samples(pool, epoch, seed)
                if hashlib.sha256(plan.tobytes()).hexdigest() != plans[seed, epoch]:
                    raise ValueError(f"Sampling plan differs at seed {seed}, epoch {epoch}")
        print(f"Checked 198 photos, 503 leaves, {len(sites)} sampling sites and {len(plans)} epoch plans.")
    else:
        print(f"Verified assignments for {len(cases)} leaves in 198 training photographs.")
    expected = provenance()["initial_states"]
    found = {"L": state_digest(local_head())}
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            torch.random.default_generator.manual_seed(seed)
            found[f"RLoc_{seed}"] = state_digest(rloc_head(seed))
        torch.random.default_generator.manual_seed(100)
        found["B0"] = state_digest(train.build_training_model(training_args(ROOT, ROOT, 100)))
    mismatch = [key for key in expected if expected[key] != found[key]]
    if mismatch:
        print(
            f"Initialization fingerprints differ on torch {torch.__version__}: {mismatch}. See docs/training.md."
        )
    else:
        print("All five initial state fingerprints match the archive.")
    return mismatch
