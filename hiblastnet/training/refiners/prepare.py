"""Fold prediction, label-free packing, target construction and standalone checkpoint export."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from ... import train
from ...metrics.benchmark import decode, write_csv, write_json
from ...utils.records import read_csv
from ...inference.sliding_window import reconstruct_full_leaf
from ...inference.network import model_from_checkpoint
from ...utils.release import file_digest
from .protocol import make_pool, provenance, training_args, training_records
from .sampling import features, pack, targets


def save_new(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Use a new output directory to keep the existing file: {path}")
    temp = path.with_suffix(".partial")
    torch.save(obj, temp)
    temp.replace(path)


def main_export(checkpoint, seed, *, whole_leaf=False):
    """Convert the selected main-network EMA to a single GCNet deploy checkpoint."""
    cfg = checkpoint["model_config"]
    if (
        checkpoint["model_name"] != "gcnet_s"
        or bool(cfg.get("gcnet_multiscale_detail_refinement")) == whole_leaf
    ):
        raise ValueError("Unexpected GCNet-S training configuration")
    if checkpoint.get("sampler_config", {}).get("seed", seed) != seed or checkpoint.get("seed", seed) != seed:
        raise ValueError("Requested seed differs from the main-network training seed")
    net = model_from_checkpoint(checkpoint, "cpu", weights="ema")
    net.switch_to_deploy()
    result = dict(
        model_name="gcnet_s",
        model_deploy=True,
        model_config=cfg,
        seed=seed,
        epoch=checkpoint["epoch"],
        state_dict=net.state_dict(),
        selection_weight_kind="raw",
        converted_weight_source="ema",
    )
    model_from_checkpoint(result, "cpu")
    return result


def load_fold(path, fold, model_args, *, custom=False):
    if not custom and file_digest(path) != provenance()["oof"][str(fold)]:
        raise ValueError(
            f"Unexpected server checkpoint for fold {fold}. Use --custom-folds for your own exports."
        )
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["init"]["fold"], ck["epoch"], ck["ema"]["updates"]) != (fold, 40, 20000):
        raise ValueError(f"Expected the fixed epoch-40 EMA for fold {fold}")
    net = train.build_training_model(model_args)
    net.load_state_dict(ck["ema"]["ema"], strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def prepare_bank(dataset_root, folds_dir, bank_dir, *, custom=False, device="cuda"):
    """Compute OOF logits without labels. Targets use the training mask only after the forward pass."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA for the original OOF inference is unavailable. CPU mode uses FP32.")
    args = training_args(dataset_root, bank_dir, 100)
    cases = training_records(dataset_root)
    paths = {i: folds_dir / f"OOF-{i}/latest.pth" for i in (1, 2, 3)}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    bank_dir.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    bank, sites = {}, {}
    for fold, path in paths.items():
        net = load_fold(path, fold, args, custom=custom).to(device)
        for index, (rec, ref) in enumerate(cases):
            if int(ref["fold"]) != fold:
                continue
            name = rec.sample_id
            rgb = decode(rec.image_path, rgb=True)
            pred, logits, meta = reconstruct_full_leaf(
                net, rgb, torch.device(device), amp_enabled=device == "cuda", return_logits=True
            )
            if meta["tile_count"] != int(ref["tiles"]) or meta["min_weight_sum"] <= 0:
                raise ValueError(f"Unexpected fusion geometry: {name}")
            packed = pack(pred, logits)
            fields = features(rgb, packed)
            label = decode(rec.mask_path)
            code, points = targets(label, packed, 100 + index)
            if not np.array_equal((code & 7) > 0, label == 3):
                raise ValueError(f"Invalid core target: {name}")
            data = np.concatenate((fields, label[:, :, None], code[:, :, None]), axis=2)
            dest = bank_dir / (name + ".npy")
            np.save(dest, data, allow_pickle=False)
            digest = file_digest(dest)
            bank[name] = dict(
                sample_id=name,
                source_image_id=rec.source_image_id,
                fold=fold,
                sha256=digest,
                archive_match=digest == ref["bank_sha256"],
            )
            sites[name] = [dict(sid=name, kind=k, y=int(y), x=int(x)) for k, y, x in points]
        del net
        print(f"OOF-{fold}: {len(bank)} / {len(cases)} training leaves ready", flush=True)
    ordered = [bank[rec.sample_id] for rec, _ in cases]
    points = [row for rec, _ in cases for row in sites[rec.sample_id]]
    write_csv(bank_dir / "bank.csv", ordered)
    write_csv(bank_dir / "centers.csv", points)
    write_json(
        bank_dir / "provenance.json",
        dict(
            device=device,
            custom=custom,
            folds={str(f): file_digest(path) for f, path in paths.items()},
            positions=file_digest(bank_dir / "centers.csv"),
            bank=file_digest(bank_dir / "bank.csv"),
        ),
    )
    print(
        f"Identical archived feature arrays: {sum(item['archive_match'] for item in ordered)}/{len(ordered)}"
    )


def load_bank(bank_dir):
    from .protocol import assignments

    expected = assignments()[1]
    info = json.loads((bank_dir / "provenance.json").read_text(encoding="utf-8"))
    for column, name in [("positions", "centers.csv"), ("bank", "bank.csv")]:
        if file_digest(bank_dir / name) != info[column]:
            raise ValueError(f"Changed bank manifest: {name}")
    items = read_csv(bank_dir / "bank.csv")
    fields = ("sample_id", "source_image_id", "fold")
    if [[row[k] for k in fields] for row in items] != [[row[k] for k in fields] for row in expected]:
        raise ValueError("Bank order or training folds differ")
    files = []
    for row in items:
        path = bank_dir / (row["sample_id"] + ".npy")
        if file_digest(path) != row["sha256"]:
            raise ValueError(f"Inconsistent training array: {path}")
        files.append(path)
    return files, make_pool(items, read_csv(bank_dir / "centers.csv"))
