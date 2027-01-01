"""Segment one calibrated leaf or all leaves on an A4 reference board."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from hiblastnet.leaf_grading import measure_leaf
from hiblastnet.prediction import add_arguments, from_args
from hiblastnet.visualization.rendering import DEFAULT_PALETTE


def predict_leaf(args):
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose a new or empty output directory: {output}")
    with Image.open(args.image) as handle:
        image = np.array(handle.convert("RGB"))
    result = from_args(args).predict(image)
    summary, lesions = measure_leaf(result.mask, 60, min_component_area_px=args.min_component_area_px)
    result.debug.update(px_per_mm=60, min_component_area_px=args.min_component_area_px)
    report = dict(sample_id=args.image.stem, px_per_mm=60, summary=summary, retained_lesions=lesions)
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.mask).save(output / "mask.png")
    Image.fromarray(DEFAULT_PALETTE[result.mask]).save(output / "preview.png")
    for name, item in (("measurements", report), ("tiles", result.debug)):
        (output / f"{name}.json").write_text(
            json.dumps(item, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"{args.image.name} -> {output}")
    print(
        f"Grade {summary['grade']} | S {summary['susceptible_count']} | R {summary['resistant_count']} | "
        f"Raw lesion area {summary['raw_lesion_area_fraction']:.3%}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="One upright leaf image at 60 px/mm")
    source.add_argument("--photo", type=Path, help="Raw photo of the A4 ArUco board")
    parser.add_argument(
        "--output-dir", type=Path, help="New or empty folder. Default: a new folder in outputs/"
    )
    parser.add_argument(
        "--min-component-area-px",
        type=int,
        choices=(24, 72),
        default=24,
        help="Measurement cutoff. Raw masks are preserved.",
    )
    add_arguments(parser)
    parser.add_argument("--model-path", type=Path, help="A standalone single-network checkpoint")
    args = parser.parse_args(argv)
    args.batch_size = 4
    args.image = args.image or args.photo
    if not args.image.is_file():
        parser.error(f"Input file not found: {args.image}")
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = Path("outputs") / f"{args.image.stem}_{stamp}"
    try:
        if args.photo:
            from hiblastnet.inference.photo import run

            run(args)
        else:
            predict_leaf(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
