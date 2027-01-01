"""Recalculate the fixed-mask reference results, without loading weights or running inference."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
from collections import defaultdict

import numpy as np

from hiblastnet.metrics.benchmark import write_csv, write_json
from hiblastnet.metrics.paper_metrics import aggregate, weights
from hiblastnet.prediction import COMPARATORS
from hiblastnet.utils.records import (
    METHOD_NAMES,
    PROTOCOL,
    SEGMENTATION,
    TIMING,
    read_csv,
    require_records,
)
from hiblastnet.utils.release import SEEDS

DRAWS = 10000
FORMAL = {"E", *(METHOD_NAMES[name] for name in COMPARATORS)}


def compare(tag, result, expected):
    for key, value in result.items():
        if not np.isclose(value, float(expected[key]), atol=1e-8, rtol=1e-10):
            raise ValueError(f"{tag}: {key} = {value}, reference {expected[key]}")


def group_test(rows):
    """Require exactly the same leaves and the same cluster mapping in every cell."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["key"], int(row["seed"])].append(row)
    cases = None
    for key, group in groups.items():
        group.sort(key=lambda row: row["sample_id"])
        pairs = [(row["sample_id"], row["source_image_id"]) for row in group]
        if len(pairs) != 100 or len({p[0] for p in pairs}) != 100 or len({p[1] for p in pairs}) != 42:
            raise ValueError(f"Invalid 100-leaf/42-photo test group: {key}")
        if cases is not None and pairs != cases:
            raise ValueError(f"Unpaired test group: {key}")
        cases = pairs
    if set(groups) != {(m, s) for m in FORMAL for s in SEEDS}:
        raise ValueError("Expected 10 formal models x 3 seeds")
    return groups, [pair[1] for pair in cases]


def seed_summary(values, paired=False):
    avg = values.mean(axis=0)
    out = {f"seed{seed}": float(x) for seed, x in zip(SEEDS, values[:, 0])}
    out.update(mean=float(avg[0]), sd=float(values[:, 0].std(ddof=1)))
    if paired:
        draws = avg[1 : DRAWS + 1]
        lo, hi = np.nanpercentile(draws, (2.5, 97.5))
        out.update(ci025=float(lo), ci975=float(hi), valid_draws=int(np.isfinite(draws).sum()))
    return out


def reproduce_test(ref=SEGMENTATION, *, points_only=False):
    targets = [row for row in read_csv(ref / "test_by_seed.csv") if row["prediction_set"] == "formal"]
    contrasts = read_csv(ref / "paired_test_contrasts.csv")
    groups, sources = group_test(read_csv(ref / "per_leaf.csv"))
    w = np.ones((1, len(sources))) if points_only else weights(sources, 20261030, DRAWS)[0][: DRAWS + 1]
    needed = {row["metric"] for row in targets + contrasts}
    expected = {(model, metric) for model in FORMAL for metric in needed}
    expected_pairs = {(f"E - {model}", metric) for model, metric in expected if model != "E"}
    if (len(needed) != 52 or len(targets) != len(expected) or len(contrasts) != len(expected_pairs)
            or {(r["model"], r["metric"]) for r in targets} != expected
            or {(r["contrast"], r["metric"]) for r in contrasts} != expected_pairs):
        raise ValueError("Expected 52 measures for all ten models and nine paired comparisons")
    scores = {}
    for model in sorted(FORMAL):
        results = [aggregate(groups[model, s], w) for s in SEEDS]
        scores[model] = {metric: np.stack([m[metric] for m in results]) for metric in needed}
    tables = []
    for row in targets:
        result = seed_summary(scores[row["model"]][row["metric"]], paired=not points_only)
        compare((row["model"], row["metric"]), result, row)
        labels = {key: row[key] for key in ("prediction_set", "model", "architecture", "metric", "unit")}
        tables.append({**labels, **result})
    pairs = []
    for row in contrasts:
        left, right = row["contrast"].split(" - ", 1)
        diff = scores[left][row["metric"]] - scores[right][row["metric"]]
        result = seed_summary(diff, paired=not points_only)
        compare((row["contrast"], row["metric"]), result, row)
        labels = {key: row[key] for key in ("family", "contrast", "metric", "unit")}
        pairs.append({**labels, **result})
    return tables, pairs


def reproduce_resolution(ref=PROTOCOL, *, points_only=False):
    """The earlier resolution experiment drew multinomial counts with a different seed."""
    rows = read_csv(ref / "resolution.csv")
    small = read_csv(PROTOCOL / "small_targets.csv")
    expected = json.loads((ref / "resolution_expected.json").read_text(encoding="utf-8"))
    kept = sum(int(row["resized_label_pixels"]) > 0 for row in small)
    if (len(small), kept) != (351, 104):
        raise ValueError("Unexpected label-retention totals")
    report = {"tiny_targets": len(small), "retained": kept}
    scores = {}
    order = None
    for arm in ("whole_leaf_letterbox", "native_tiled"):
        group = sorted((a for a in rows if a["arm"] == arm), key=lambda a: a["sample_id"])
        ids = [(a["sample_id"], a["source_image_id"]) for a in group]
        if len(group) != 100 or len(set(ids)) != 100 or (order is not None and ids != order):
            raise ValueError("Mismatched resolution controls")
        order = ids
        photos, index = np.unique([pair[1] for pair in ids], return_inverse=True)
        n = len(photos)
        if n != 42:
            raise ValueError("Expected 42 paired photographs")
        draws = np.random.default_rng(20261016).multinomial(
            n, np.full(n, 1 / n), size=0 if points_only else DRAWS
        )
        w = np.vstack([np.ones((1, n)), draws])[:, index]

        def col(key, items=group):
            return np.array([float(item[key]) for item in items])

        sd, rd = [2 * (w @ col(c + "_tp")) / (w @ (col(c + "_gt") + col(c + "_pred"))) for c in "SR"]
        scores[arm] = (sd + rd) / 2
        area = {k: (col("S_" + k) + col("R_" + k)) / col(k + "_support") for k in ("gt", "pred")}
        result = dict(
            lesion_dice=float(scores[arm][0]),
            susceptible_dice=float(sd[0]),
            resistant_dice=float(rd[0]),
            fraction_mae_pp=float(100 * np.mean(abs(area["pred"] - area["gt"]))),
        )
        compare(arm, result, expected[arm])
        hits = [int(col(k).sum()) for k in ("survival", "recall10", "recall50")]
        if hits != ([190, 105, 8] if arm == "native_tiled" else [3, 0, 0]) or col("tiny").sum() != len(small):
            raise ValueError(f"Small-component totals changed: {arm}")
        report[arm] = dict(
            **result,
            **{k: 100 * h / len(small) for k, h in zip(("Small_survival", "Small_R10", "Small_R50"), hits)},
        )
    diff = scores["native_tiled"] - scores["whole_leaf_letterbox"]
    result = dict(delta=float(diff[0]))
    if not points_only:
        lo, hi = np.percentile(diff[1:], (2.5, 97.5))
        result.update(ci95_low=float(lo), ci95_high=float(hi))
    compare("native_minus_global", result, expected["native_minus_global"])
    report["native_minus_global"] = result
    return report


def reproduce_times(ref=TIMING):
    rows = read_csv(ref / "measured.csv")
    if len(rows) != 208 * len(METHOD_NAMES) or {row["key"] for row in rows} != set(METHOD_NAMES.values()):
        raise ValueError("Expected 14 timing series with 208 observations each")
    out = []
    for expected in read_csv(PROTOCOL / "timing_summary.csv"):
        model = expected["model"]
        group = [row for row in rows if row["key"] == model]
        passes = [[row for row in group if row["order"] == k] for k in ("forward", "reverse")]
        ids = [{row["sample_id"] for row in items} for items in passes]
        if (
            len(group) != 208
            or len(ids[0]) != 104
            or ids[0] != ids[1]
            or any(int(row["seed"]) != 100 for row in group)
        ):
            raise ValueError(f"Unexpected timing passes: {model}")
        ms = np.asarray([float(row["ms"]) for row in group])
        medians = [np.median([float(row["ms"]) for row in items]) for items in passes]
        result = dict(
            median_ms=np.median(ms),
            P95_ms=np.percentile(ms, 95),
            mean_ms=ms.mean(),
            forward_median_ms=medians[0],
            reverse_median_ms=medians[1],
        )
        compare(model, result, expected)
        out.append(dict(model=model, seed=100, n=len(ms), leaves=len(ids[0]), **result))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reference")
    parser.add_argument("--points-only", action="store_true", help="Skip resampling and confidence limits")
    args = parser.parse_args()
    try:
        require_records(
            SEGMENTATION,
            "test_by_seed.csv",
            "paired_test_contrasts.csv",
            "per_leaf.csv",
        )
        require_records(TIMING, "measured.csv")
    except FileNotFoundError as exc:
        parser.error(str(exc))
    dest = args.output_dir / ("points" if args.points_only else "full")
    dest.mkdir(parents=True, exist_ok=True)
    test, paired = reproduce_test(points_only=args.points_only)
    resolution = reproduce_resolution(points_only=args.points_only)
    timing = reproduce_times()
    write_csv(dest / "test_by_seed.csv", test)
    write_csv(dest / "paired_test_contrasts.csv", paired)
    write_csv(dest / "timing_summary.csv", timing)
    write_json(dest / "resolution.json", resolution)
    print(
        f"Verified {len(test)} test summaries, {len(paired)} paired contrasts, both resolution controls and {len(timing)} timing series."
    )
    if not args.points_only:
        print("Paired 95% intervals verified with 10,000 source-photo draws.")
    print(f"Results: {dest}")


if __name__ == "__main__":
    main()
