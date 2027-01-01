"""Fast, training-free checks for the open release. No external checkpoints required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from hiblastnet import train
from hiblastnet.inference.pipeline import STAGES, load_predictor
from hiblastnet.inference.rloc import pack_logits, refine_mask, select_blocks
from hiblastnet.leaf_grading import grade_leaf, measure_leaf
from hiblastnet.metrics.paper_metrics import measure, summarize, weights
from hiblastnet.metrics.resolution import letterbox_arrays, reconstruct_whole_leaf
from hiblastnet.models.rloc import LocalRHHead, RLoc
from hiblastnet.prediction import COMPARATORS, CONTROLS, resolve_method
from hiblastnet.training.refiners.fit import learning_rate
from hiblastnet.training.refiners.protocol import (
    assignments,
    local_head,
    make_pool,
    provenance,
    rloc_head,
)
from hiblastnet.training.refiners.sampling import pack, samples, targets
from hiblastnet.utils.records import (
    ABLATIONS, METHOD_NAMES, PROTOCOL, SAMPLING, SEGMENTATION, read_csv, record_directory, require_records,
)
from hiblastnet.utils.release import (
    ROOT,
    SEEDS,
    checkpoint_index,
    resolve_weight,
    state_digest,
)
from reproduction.tables import (
    reproduce_resolution,
    reproduce_test,
    reproduce_times,
)


class ReleaseTests(unittest.TestCase):
    def test_default_and_legacy(self):
        self.assertEqual(resolve_method(), "hiblastnet")
        self.assertEqual(resolve_method(stage="E"), "hiblastnet")
        self.assertEqual(resolve_method(stage="C"), "stage_c")
        self.assertEqual(resolve_method(model_path="one.pth"), "custom")
        self.assertEqual(STAGES["E"], ("hiblastnet_h0", "L", "RLoc"))
        self.assertNotIn("L", STAGES["C"])
        with self.assertRaises(ValueError):
            resolve_method("hiblastnet", model_path="one.pth")
        with self.assertRaises(ValueError):
            resolve_method("stage_c", stage="D")

    def test_index_and_fingerprints(self):
        index = checkpoint_index()
        expected = {(m, s) for m in (*CONTROLS, *COMPARATORS, "L", "RLoc") for s in SEEDS}
        self.assertEqual(len(index), len(expected))
        self.assertEqual({(v["method"], v["seed"]) for v in index.values()}, expected)
        self.assertEqual(len(COMPARATORS), 9)
        for row in read_csv(PROTOCOL / "checkpoint_ids.csv"):
            method = "hiblastnet_h0" if row["model"] == "H0" else row["model"]
            files = [v for v in index.values() if v["method"] == method and v["seed"] == int(row["seed"])]
            self.assertEqual([v["source_sha256"] for v in files], [row["sha256"]])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                resolve_weight(folder, "L", 100)
            (Path(folder) / "L_100.pth").write_bytes(b"wrong seed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resolve_weight(folder, "L", 100)
            with self.assertRaises(ValueError):
                load_predictor(folder, stage="unknown")

    def test_inference_imports(self):
        import subprocess
        import sys

        script = """
import sys
import predict
from hiblastnet.inference import network
assert not any(key.startswith(('hiblastnet.training', 'hiblastnet.data', 'hiblastnet.metrics',
                               'hiblastnet.models.segformer', 'hiblastnet.models.unet',
                               'hiblastnet.models.sctnet', 'hiblastnet.models.pidnet',
                               'hiblastnet.models.efficientvit', 'hiblastnet.models.segman',
                               'hiblastnet.models.lrformer', 'hiblastnet.models.c2bpnet',
                               'natten', 'selective_scan_cuda_oflex')) for key in sys.modules)
"""
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, check=True)

    def test_summary_rejects_mixed_inputs(self):
        from evaluate import summarize_runs

        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for seed in SEEDS:
                path = Path(folder) / str(seed)
                path.mkdir()
                paths.append(path)
                record = dict(
                    method="hiblastnet",
                    stage="E",
                    seed=seed,
                    split="test",
                    dataset={"sha": "demo"},
                    custom=False,
                    precision="fp32",
                    paper={"Dice": seed - 20, "missing": None},
                )
                (path / "metrics.json").write_text(json.dumps(record), encoding="utf8")
            scores = summarize_runs(paths)
            self.assertEqual(scores[0]["mean"], 81)
            self.assertEqual(scores[0]["sample_sd"], 1)
            self.assertIsNone(scores[1]["mean"])
            record["split"] = "val"
            (paths[-1] / "metrics.json").write_text(json.dumps(record), encoding="utf8")
            with self.assertRaises(ValueError):
                summarize_runs(paths)

    def test_training_configs(self):
        paths = list((ROOT / "configs").rglob("*.yaml"))
        self.assertEqual({p.stem for p in paths if p.parent.name == "baselines"}, set(COMPARATORS))
        self.assertEqual(len(paths), 19)
        for path in paths:
            args = train.parse_args(["--config", str(path)])
            train.validate_args(args)
            self.assertEqual(bool(args.whole_leaf_resize), path.stem == "gcnet_resize")

    def test_evaluation_options(self):
        import io
        from contextlib import redirect_stdout

        import evaluate

        for stage in STAGES:
            out = io.StringIO()
            with redirect_stdout(out):
                evaluate.main(["--stage", stage, "--seed", "all", "--dry-run"])
            data = json.loads(out.getvalue())
            self.assertEqual(len(data["checkpoints"]), 3 * len(STAGES[stage]))
            self.assertEqual(data["method"], resolve_method(stage=stage))
        for method in (*CONTROLS, *COMPARATORS):
            self.assertEqual(sum(m["method"] == method for m in checkpoint_index().values()), 3)

    def test_leaf_cli(self):
        from types import SimpleNamespace

        from PIL import Image

        import predict

        with tempfile.TemporaryDirectory() as folder:
            leaf = Path(folder) / "demo.png"
            expected = np.ones((20, 11), np.uint8)
            expected[2:6, :6] = 3
            expected[0, :2] = [0, 2]
            Image.fromarray(np.zeros((20, 11, 3), np.uint8)).save(leaf)
            dest = Path(folder) / "results"
            with patch.object(predict, "from_args") as factory:
                factory.return_value.predict.return_value = SimpleNamespace(mask=expected, debug={})
                predict.main(["--image", str(leaf), "--output-dir", str(dest)])
            with Image.open(dest / "mask.png") as labels:
                np.testing.assert_array_equal(np.array(labels), expected)
            data = json.loads((dest / "measurements.json").read_text(encoding="utf8"))
            self.assertEqual(data["summary"]["resistant_count"], 1)
            self.assertEqual(data["summary"]["susceptible_count"], 0)
            colors = np.array([[217, 217, 217], [78, 167, 46], [192, 0, 0], [255, 192, 0]], np.uint8)
            with Image.open(dest / "preview.png") as preview:
                np.testing.assert_array_equal(np.asarray(preview), colors[expected])

    def test_overlay_preserves_background(self):
        from hiblastnet.visualization.rendering import blend_overlay, colorize_mask

        rgb = np.full((1, 3, 3), 75, dtype=np.uint8)
        colors = colorize_mask(np.array([[-1, 0, 2]]))
        overlay = np.asarray(blend_overlay(rgb, colors, alpha=1.0))
        np.testing.assert_array_equal(overlay[:, :2], rgb[:, :2])
        np.testing.assert_array_equal(overlay[0, 2], [192, 0, 0])


class RecordLayoutTests(unittest.TestCase):
    @unittest.skipUnless((SEGMENTATION / "per_leaf.csv").is_file(), "Optional supporting data")
    def test_comparator_checkpoint_provenance(self):
        rows = read_csv(record_directory("reproducibility") / "comparator_checkpoints.csv")
        expected = {
            (METHOD_NAMES[entry["method"]], entry["seed"]): entry["source_sha256"]
            for entry in checkpoint_index().values() if entry["method"] in COMPARATORS
        }
        self.assertEqual(len(rows), len(COMPARATORS) * len(SEEDS))
        self.assertEqual({(r["key"], int(r["seed"])): r["sha256"] for r in rows}, expected)

    def test_archive_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            previous = root / "reproduction/records"
            previous.mkdir(parents=True)
            self.assertEqual(record_directory("ablations", root), previous)
            merged = root / "HiBlastNet_supporting_data"
            merged.mkdir()
            for section in ("ablations", "segmentation", "reproducibility"):
                self.assertEqual(record_directory(section, root), merged / section)
            # Incomplete extractions must not silently mix in earlier results.
            (previous / "training_counts.csv").touch()
            with self.assertRaisesRegex(FileNotFoundError, "HiBlastNet_supporting_data.zip"):
                require_records(record_directory("ablations", root), "training_counts.csv")


class MetricTests(unittest.TestCase):
    def test_one_to_one_and_prediction_only_cutoff(self):
        ref = np.ones((40, 40), np.uint8)
        ref[8:11, 5:8] = 3
        ref[8:11, 11:14] = 3
        pred = ref.copy()
        pred[8:11, 8:11] = 3
        pred[30, 30] = 2
        vals = measure(ref, pred)
        summary = summarize([vals])
        self.assertEqual(vals["R_tiny"], 2)
        self.assertEqual(summary["Any_R10"], 100)
        self.assertEqual(summary["Small_R10"], 50)
        self.assertEqual(summary["Small_R10_24"], 50)
        self.assertEqual(summary["FP_leaf"], 1)
        self.assertEqual(summary["FP_leaf_24"], 0)
        self.assertEqual(vals["pred_R_n"], 1)
        self.assertEqual(vals["ref_R_n"], 0)

    def test_reporting_threshold_preserves_raw_area(self):
        sample = np.ones((48, 48), np.uint8)
        sample[2:6, 2:8] = 3
        sample[10:19, 10:18] = 2
        before = sample.copy()
        primary, _ = measure_leaf(sample, 60)
        secondary, _ = measure_leaf(sample, 60, min_component_area_px=72)
        self.assertEqual(primary["resistant_count"], 1)
        self.assertEqual(secondary["resistant_count"], 0)
        self.assertEqual(primary["susceptible_count"], secondary["susceptible_count"])
        self.assertEqual(primary["raw_lesion_area_fraction"], secondary["raw_lesion_area_fraction"])
        np.testing.assert_array_equal(sample, before)
        self.assertIsNone(measure_leaf(np.zeros_like(sample), 60)[0]["grade"])
        with self.assertRaises(ValueError):
            measure_leaf(sample, 0)

    def test_grading_boundaries(self):
        self.assertEqual(grade_leaf(0, 0, 0, 0, 0), 0)
        self.assertEqual(grade_leaf(1, 0, 1.0, 0, 0), 2)
        self.assertEqual(grade_leaf(1, 1, 1.0, 1.999, 0.03), 3)
        self.assertEqual(grade_leaf(0, 1, 0, 2, 0.02), 4)
        self.assertEqual(grade_leaf(0, 1, 0, 2, 0.751), 9)

    def test_boundary_disjoint_and_label_validation(self):
        gt = np.ones((24, 24), np.uint8)
        pred = gt.copy()
        gt[3:7, 3:7] = 2
        pred[14:19, 14:19] = 2
        vals = measure(gt, pred)
        self.assertEqual(vals["S_bf"], 0)
        self.assertEqual(vals["R_bf"], 1)
        only_one = np.ones_like(gt)
        self.assertEqual(measure(gt, only_one)["S_bf"], 0)
        self.assertEqual(measure(only_one, pred)["S_bf"], 0)
        self.assertEqual(measure(gt, gt)["S_bf"], 1)
        pred[0, 0] = 255
        with self.assertRaises(ValueError):
            measure(gt, pred)

    @unittest.skipUnless((ABLATIONS / "training_counts.csv").is_file(), "Training records")
    def test_training_ablation(self):
        from reproduction.training_ablation import verify
        summaries, pairs = verify()
        self.assertEqual((len(summaries),len(pairs)),(56,16))
        metrics = {(r["model"],r["metric"]):r for r in summaries}
        row = metrics["lc","Boundary_F1"]
        self.assertEqual([round(row[k],2) for k in ("mean","sd")],[71.68,0.68])
        self.assertEqual(round(metrics["A","F1_50"]["mean"],2),67.68)
        self.assertEqual(round(metrics["A","Small_R10"]["mean"],2),39.98)

    def test_clusters_and_paper_statistics(self):
        w, photos, _ = weights(["a", "a", "b"], 20261030, 100)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        self.assertEqual(len(photos), 2)

    @unittest.skipUnless((SEGMENTATION / "per_leaf.csv").is_file(), "Optional supporting data")
    def test_paper_statistics(self):
        summaries, pairs = reproduce_test(points_only=True)
        self.assertEqual((len(summaries), len(pairs)), (520, 468))
        self.assertNotIn("ci025", summaries[0])
        self.assertNotIn("ci025", pairs[0])
        self.assertEqual(reproduce_resolution()["retained"], 104)
        self.assertEqual(len(reproduce_times()), 14)


class InferenceTests(unittest.TestCase):
    def test_guard_anchor_near_far_and_exclusions(self):
        base = np.ones((16, 32), np.uint8)
        base[1, 1] = 3
        base[7, 1] = 3
        base[8:10, 22:24] = 2
        base[:1, :] = 0
        fields = torch.zeros((16, 32, 11), dtype=torch.uint8)
        fields[..., 3] = torch.from_numpy(base)
        fields[..., 4] = 128
        scores = torch.full((16, 32), -8.0)
        scores[1, 1] = 0
        scores[7:9, 2:6] = 2  # Adjacent to the old component, without overlapping it.
        scores[2:4, 14:18] = 2  # Eight confident isolated candidates.
        scores[12, 1:8] = 2  # Seven are too few.
        scores[12:14, 14:18] = 0  # Weak confidence.
        scores[8:10, 22:24] = 3
        scores[0, 0] = 3
        loc = torch.zeros((4, 8))
        protected = refine_mask(base, fields, scores, loc, guarded=True)
        raw = refine_mask(base, fields, scores, loc, guarded=False)
        self.assertEqual(int((protected == 3).sum()), 9)
        self.assertEqual(int((raw == 3).sum()), 32)
        self.assertEqual(protected[1, 1], 3)
        self.assertEqual(protected[7, 2], 1)
        self.assertEqual(protected[0, 0], 0)
        self.assertEqual(protected[8, 22], 2)

    def test_sparse_partial_block_and_margin(self):
        data = torch.zeros((193, 195, 11), dtype=torch.uint8)
        data[..., 3] = 1
        data[..., 4] = 107
        data[192, 194, 4] = 108
        data[191, 191, 4] = 199
        data[191, 191, 3] = 2
        self.assertEqual(select_blocks(data, 2, 2).tolist(), [3])
        z = torch.randn((4, 8, 9))
        labels = z.argmax(0).byte()
        np.testing.assert_array_equal(pack(labels.numpy(), z.numpy()), pack_logits(labels, z).numpy())

    def test_resize_geometry(self):
        im = np.full((30, 10, 3), 210, np.uint8)
        gt = np.full((30, 10), 2, np.uint8)
        rgb, labels, meta = letterbox_arrays(im, gt, (24, 24))
        self.assertEqual(meta["resized_hw"], [24, 8])
        self.assertEqual(np.unique(labels).tolist(), [-1, 2])
        self.assertEqual(rgb[0, 0, 0], 0)

        class Dummy(torch.nn.Module):
            def forward(self, x):
                out = x.new_zeros((1, 4, *x.shape[-2:]))
                out[:, 2] = 1
                return {"out": out}

        pred, _, debug = reconstruct_whole_leaf(
            Dummy(), im, torch.device("cpu"), tile_height=24, tile_width=24
        )
        np.testing.assert_array_equal(pred, gt)
        self.assertEqual(debug["tile_count"], 1)


class RecipeTests(unittest.TestCase):
    def test_three_disjoint_folds_and_plans(self):
        folds, cases = assignments()
        self.assertEqual([list(folds.values()).count(i) for i in (1, 2, 3)], [66] * 3)
        self.assertEqual(len(cases), 503)

    def test_sampling_records(self):
        _, cases = assignments()
        pool = make_pool(cases, read_csv(SAMPLING / "rloc_centers.csv.gz"))
        import hashlib

        expected = read_csv(SAMPLING / "rloc_plans.csv")
        for row in expected:
            plan = samples(pool, int(row["epoch"]), int(row["seed"]))
            self.assertEqual(hashlib.sha256(plan.tobytes()).hexdigest(), row["plan_sha256"])

    def test_head_init_and_schedules_without_fitting(self):
        init = provenance()["initial_states"]
        local = local_head()
        self.assertEqual(state_digest(local), init["L"])
        LocalRHHead().load_state_dict(local.state_dict(), strict=True)
        for seed in SEEDS:
            model = rloc_head(seed)
            self.assertEqual(state_digest(model), init[f"RLoc_{seed}"])
            RLoc().load_state_dict(model.state_dict(), strict=True)
        kw = dict(warmup=500, total=5000, initial=0.1, peak=1e-4, minimum=1e-6)
        for step, value in [(0, 1e-5), (499, 1e-4), (500, 1e-4), (4999, 1e-6)]:
            self.assertAlmostEqual(learning_rate(step, **kw), value, places=10)
        gt = np.ones((64, 64), dtype=np.uint8)
        gt[10:18, 10:18] = 3
        packed = np.zeros((64, 64, 4), np.uint8)
        packed[..., 0] = 1
        encoded, picks = targets(gt, packed, 100)
        self.assertTrue(any(row[0] == "miss" for row in picks))
        self.assertTrue(np.any((encoded & 16) > 0))


if __name__ == "__main__":
    unittest.main()
