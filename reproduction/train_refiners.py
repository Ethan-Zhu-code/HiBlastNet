"""Fit exactly one L, B0 fold or RLoc checkpoint. See docs/training.md for the fixed protocol."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hiblastnet.metrics.benchmark import DEFAULT_DATA
from hiblastnet.utils.release import DEFAULT_WEIGHTS, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    local = commands.add_parser("local", help="Fit L with the selected H0 frozen")
    local.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    local.add_argument("--custom-weights", action="store_true", help="Use your own deployed H0")
    fold = commands.add_parser(
        "fold", help="Fit a 40-epoch model for one held-out group of training photographs"
    )
    fold.add_argument("--fold", type=int, choices=(1, 2, 3), required=True)
    rloc = commands.add_parser("rloc", help="Fit RLoc on the full training bank")
    rloc.add_argument("--bank-dir", type=Path, required=True)
    rloc.add_argument("--workers", type=int, default=4)
    for cmd in (local, fold, rloc):
        cmd.add_argument("--output-dir", type=Path, required=True)
    for cmd in (local, fold):
        cmd.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA)
    for cmd in (local, rloc):
        cmd.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    from hiblastnet.training.refiners.fit import fit_fold, fit_local, fit_rloc

    if args.action == "fold":
        fit_fold(args.dataset_root, args.output_dir, args.fold)
    else:
        stem = "L" if args.action == "local" else "RLoc"
        filename = args.output_dir / f"{stem}_{args.seed}.pth"
        if filename.exists():
            parser.error(f"Output already exists: {filename}")
        if args.action == "local":
            fit_local(
                args.dataset_root, args.weights_dir, args.output_dir, args.seed, custom=args.custom_weights
            )
        else:
            if args.workers < 0:
                parser.error("Expected non-negative workers")
            fit_rloc(args.bank_dir, args.output_dir, args.seed, args.workers)


if __name__ == "__main__":
    main()
