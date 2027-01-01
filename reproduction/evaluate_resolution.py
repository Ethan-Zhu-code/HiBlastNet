"""Table 3. Measure label retention or compare native GCNet-S with the single-view control."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hiblastnet.inference.network import model_from_checkpoint
from hiblastnet.metrics.benchmark import (
    DEFAULT_DATA,
    dataset,
    decode,
    save_png,
    write_csv,
    write_json,
)
from hiblastnet.metrics.paper_metrics import measure, summarize
from hiblastnet.metrics.resolution import reconstruct_whole_leaf, small_targets
from hiblastnet.prediction import make_predictor
from hiblastnet.training.refiners.protocol import provenance
from hiblastnet.utils.records import PROTOCOL, expected_dataset, read_csv
from hiblastnet.utils.release import DEFAULT_WEIGHTS, file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("targets", "native", "resized", "both"), default="targets")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/resolution")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--resized-model", type=Path, help="Separate GCNet-S whole-leaf checkpoint, seed 100")
    parser.add_argument(
        "--custom-weights", action="store_true", help="Accept new checkpoints and mark results custom"
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    native = args.arm in ("native", "both")
    resized = args.arm in ("resized", "both")
    if resized and not args.resized_model:
        parser.error(
            "Supply --resized-model for inference, or run reproduction/tables.py to replay archived statistics."
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    records, fingerprint = dataset(args.dataset_root, "test")
    if fingerprint != expected_dataset():
        parser.error("Expected the BlastLeaf benchmark fingerprint")
    out = args.output_dir / ("custom" if args.custom_weights else "release")
    out.mkdir(exist_ok=True, parents=True)
    arms = {}
    if native:
        net = make_predictor("gcnet", args.weights_dir, seed=100, device=device, custom=args.custom_weights)
        arms["native_tiled"] = (
            lambda rgb: net.predict(rgb).mask,
            next(iter(net.metadata["checkpoints"].values())),
        )
    if resized:
        digest = file_digest(args.resized_model)
        if digest != provenance()["resolution"] and not args.custom_weights:
            parser.error(
                "Whole-leaf checkpoint SHA-256 differs. Use --custom-weights for your own trained model."
            )
        ck = torch.load(args.resized_model, map_location="cpu", weights_only=True)
        if (
            ck.get("model_config", {}).get("gcnet_multiscale_detail_refinement")
            or ck.get("model_name") != "gcnet_s"
        ):
            parser.error("Expected plain GCNet-S for the resized arm")
        model = model_from_checkpoint(ck, device)
        arms["whole_leaf_letterbox"] = (
            lambda rgb: reconstruct_whole_leaf(model, rgb, device, amp_enabled=device.type == "cuda")[0],
            digest,
        )
    targets = []
    results = {arm: [] for arm in arms}
    for arm in arms:
        (out / arm).mkdir(exist_ok=True)
    for rec in records:
        ref = decode(rec.mask_path)
        targets.extend(
            dict(sample_id=rec.sample_id, source_image_id=rec.source_image_id, **row)
            for row in small_targets(ref)
        )
        if arms:
            rgb = decode(rec.image_path, rgb=True)
            for arm, (predict, _) in arms.items():
                pred = predict(rgb)
                save_png(out / arm / (rec.sample_id + ".png"), pred)
                results[arm].append(
                    dict(sample_id=rec.sample_id, source_image_id=rec.source_image_id, **measure(ref, pred))
                )

    def histogram(rows):
        return Counter(
            (
                row["sample_id"],
                int(row["class_id"]),
                int(row["original_area"]),
                int(row["resized_label_pixels"]),
            )
            for row in rows
        )

    if histogram(targets) != histogram(read_csv(PROTOCOL / "small_targets.csv")):
        raise ValueError("Nearest-label resizing changed the per-leaf target footprints")
    write_csv(out / "small_targets.csv", targets)
    print(f"Small targets retained: {sum(row['retained'] for row in targets)}/{len(targets)}")
    for arm, values in results.items():
        metrics = summarize(values)
        write_csv(out / arm / "per_leaf_metrics.csv", values)
        write_json(
            out / arm / "metrics.json",
            dict(
                arm=arm,
                seed=100,
                device=str(device),
                custom=args.custom_weights,
                checkpoint=arms[arm][1],
                paper=metrics,
            ),
        )
        print(f"{arm}: Dice {metrics['Dice']:.4f}%   total area MAE {metrics['total_area_MAE']:.4f} pp")


if __name__ == "__main__":
    main()
