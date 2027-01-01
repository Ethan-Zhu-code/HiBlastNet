"""Evaluate a model on one BlastLeaf split. Use --seed all for three independent runs."""

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from hiblastnet.inference.pipeline import STAGES
from hiblastnet.prediction import (
    COMPARATORS,
    CONTROLS,
    STAGE_IDS,
    add_arguments,
    resolve_method,
)
from hiblastnet.utils.release import ROOT, SEEDS, checkpoint_index, resolve_weight


def summarize_runs(paths):
    """Average per-seed scores, leaving undefined statistics empty."""
    results = [json.loads((p / "metrics.json").read_text(encoding="utf-8")) for p in paths]
    fields = ("method", "stage", "split", "dataset", "custom", "precision")
    if [row["seed"] for row in results] != list(SEEDS) or any(
        row[key] != results[0][key] for key in fields for row in results
    ):
        raise ValueError("Expected matching results for seeds 100, 101 and 102")
    output = []
    for key in results[0]["paper"]:
        values = [row["paper"][key] for row in results]
        complete = all(value is not None for value in values)
        output.append(
            dict(
                metric=key,
                **{f"seed{s}": v for s, v in zip(SEEDS, values)},
                mean=statistics.mean(values) if complete else None,
                sample_sd=statistics.stdev(values) if complete else None,
            )
        )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/blastleaf")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/evaluation")
    add_arguments(parser, multi_seed=True)
    parser.add_argument("--model-path", type=Path, help="Evaluate a standalone network without refiners")
    parser.add_argument("--visualize", action="store_true", help="Save image, label and prediction panels")
    parser.add_argument("--workers", type=int, default=2, help="CPU scoring workers")
    parser.add_argument("--list", action="store_true", help="List the available experiments")
    parser.add_argument("--dry-run", action="store_true", help="Show the weight paths without loading them")
    args = parser.parse_args(argv)
    if args.list:
        print("Full model: hiblastnet")
        print("Inference stages: A (main), B (+L), C (+RLoc), D (both, no guard), E (full)")
        print("Training controls:", ", ".join(CONTROLS))
        print("Comparisons:", ", ".join(COMPARATORS))
        return
    if args.workers < 1:
        parser.error("Expected positive workers")
    if args.model_path and (args.custom_weights or args.seed == "all"):
        parser.error("A standalone checkpoint is a single run. Omit --custom-weights and --seed all.")
    try:
        method = resolve_method(args.method, args.stage, args.model_path)
        seeds = SEEDS if args.seed == "all" else (args.seed,)
        components = STAGES[STAGE_IDS[method]] if method in STAGE_IDS else (method,)
        if args.dry_run:
            files = (
                [args.model_path]
                if args.model_path
                else [
                    args.weights_dir / name
                    for name, row in checkpoint_index().items()
                    if row["method"] in components and row["seed"] in seeds
                ]
            )
            print(json.dumps(dict(method=method, split=args.split, checkpoints=files), default=str, indent=2))
            return
        if not args.model_path:
            for seed in seeds:
                for key in components:
                    resolve_weight(args.weights_dir, key, seed, custom=args.custom_weights)
        from hiblastnet.metrics.benchmark import (
            dataset,
            run_evaluation,
            write_csv,
            write_json,
        )

        records, fingerprint = dataset(args.dataset_root, args.split)
        paths = [
            run_evaluation(
                method,
                seed,
                args.split,
                records,
                fingerprint,
                weights_dir=args.weights_dir,
                output_dir=args.output_dir,
                device=args.device,
                custom=args.custom_weights,
                model_path=args.model_path,
                visualize=args.visualize,
                workers=args.workers,
            )
            for seed in seeds
        ]
        if len(paths) > 1:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            dest = paths[0].parents[1] / f"{args.split}_summary_{stamp}"
            dest.mkdir()
            write_csv(dest / "summary.csv", summarize_runs(paths))
            write_json(dest / "runs.json", [p.relative_to(dest.parent).as_posix() for p in paths])
            print(f"Three-seed means and sample SDs: {dest / 'summary.csv'}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Install requirements-research.txt for dataset evaluation.")


if __name__ == "__main__":
    main()
