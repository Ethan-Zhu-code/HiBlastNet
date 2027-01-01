"""Check either a source checkpoint or its tensor-equivalent deployment export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "weights"
SEEDS = (100, 101, 102)


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for buf in iter(lambda: stream.read(2**20), b""):
            value.update(buf)
    return value.hexdigest()


def checkpoint_index():
    return json.loads((ROOT / "configs/checkpoints.json").read_text(encoding="utf-8"))


def resolve_weight(directory, method, seed, *, custom=False):
    candidates = [
        (name, entry)
        for name, entry in checkpoint_index().items()
        if entry["method"] == method and entry["seed"] == seed
    ]
    if len(candidates) != 1:
        raise ValueError(f"No checkpoint indexed for {method} seed {seed}")
    filename, expected = candidates[0]
    path = Path(directory) / filename
    if not path.is_file():
        hint = (
            "Extract the HiBlastNet weights into the project root or pass --weights-dir. See README.md."
            if method in {"hiblastnet_h0", "L", "RLoc"}
            else "Supply your own checkpoint for this experiment. See docs/reproduction.md."
        )
        raise FileNotFoundError(f"Missing {method} seed {seed}: {path}. {hint}")
    digest = file_digest(path)
    if not custom and digest not in (expected["sha256"], expected["source_sha256"]):
        raise ValueError(
            f"SHA-256 mismatch for {path.name}. Check the file and seed before running inference."
        )
    return path, digest


def state_digest(module):
    """The L training checkpoint binds to H0 tensors, independent of the .pth container."""
    value = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()
