"""Read small protocol files and optional tabular records for the paper."""

import csv
import gzip
import json
from pathlib import Path

from .release import ROOT

PROTOCOL = ROOT / "reproduction/protocol"


def record_directory(section, root=ROOT):
    """Use one archive consistently, even if a section is missing."""
    merged = root / "HiBlastNet_supporting_data"
    previous = root / "reproduction/records"
    if not merged.exists() and previous.is_dir():
        return previous
    return merged / section


SEGMENTATION = record_directory("segmentation")
ABLATIONS = record_directory("ablations")
TIMING = record_directory("timing")
SAMPLING = PROTOCOL
METHOD_NAMES = {
    "stage_a": "A",
    "stage_b": "B",
    "stage_c": "C",
    "stage_d": "D",
    "hiblastnet": "E",
    "unet": "U-Net",
    "segformer_b1": "SegFormer",
    "deeplabv3_resnet50": "DeepLabV3",
    "pidnet_s": "PIDNet",
    "sctnet_b": "SCTNet",
    "efficientvit_b2": "EfficientViT",
    "segman_s": "SegMAN-S",
    "lrformer_s": "LRFormer-S",
    "c2bpnet_small": "C2BPNet-Small",
}


def read_csv(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def expected_dataset():
    return json.loads((PROTOCOL / "blastleaf.json").read_text(encoding="utf-8"))


def require_records(directory, *names):
    missing = [name for name in names if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing records: {', '.join(missing)}. Extract HiBlastNet_supporting_data.zip "
            "into the project root. See docs/reproduction.md."
        )
