"""Validate branch provenance or prepare RLoc data with fixed fold checkpoints. No fitting."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hiblastnet.metrics.benchmark import DEFAULT_DATA
from hiblastnet.training.refiners.protocol import check_protocol, training_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check", help="Verify fold partitions, crop schedules and initial tensors")
    check.add_argument(
        "--replay-sampling",
        action="store_true",
        help="Also check all archived crop locations and schedules (requires HiBlastNet_supporting_data.zip)",
    )
    check.add_argument("--dataset-root", type=Path, help="Also check the 503 training records")
    check.add_argument(
        "--strict-init", action="store_true", help="Fail for CPU-dependent deviations in initialization"
    )
    folds = commands.add_parser("folds", help="Rebuild the 198 training-photo assignments from manifest.csv")
    folds.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA)
    folds.add_argument("--output", type=Path, default=ROOT / "outputs/refiners/oof_folds.csv")
    bank = commands.add_parser("bank", help="Build a new feature bank from all three held-out folds")
    bank.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA)
    bank.add_argument("--folds-dir", type=Path, required=True, help="Contains OOF-{1,2,3}/latest.pth")
    bank.add_argument("--bank-dir", type=Path, required=True, help="New output directory")
    bank.add_argument("--custom-folds", action="store_true", help="Accept your own fixed-epoch checkpoints")
    bank.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.action == "folds":
        from hiblastnet.metrics.benchmark import write_csv
        from hiblastnet.training.refiners.folds import make_folds
        from hiblastnet.utils.records import PROTOCOL, read_csv

        result = make_folds(read_csv(args.dataset_root / "manifest.csv"))
        stored = read_csv(PROTOCOL / "oof_folds.csv")
        if [{k: str(v) for k, v in row.items()} for row in result] != stored:
            parser.error("Training fold assignment differs from the published protocol")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        write_csv(args.output, result)
        print("All 198 training photographs assigned to the original folds.")
        return 0
    if args.action == "check":
        differences = check_protocol(replay_sampling=args.replay_sampling)
        if args.dataset_root:
            records = training_records(args.dataset_root)
            print(f"Verified {len(records)} training entries and their original source assignments")
        return int(args.strict_init and bool(differences))
    from hiblastnet.training.refiners.prepare import prepare_bank

    prepare_bank(
        args.dataset_root, args.folds_dir, args.bank_dir, custom=args.custom_folds, device=args.device
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
