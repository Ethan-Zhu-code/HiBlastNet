"""CPU checks for SegMAN-S, LRFormer-S and C2BPNet-Small."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import evaluate
from hiblastnet import train
from hiblastnet.training.factories import build_loss
from hiblastnet.utils.checkpoint import extract_state_dict, read_checkpoint
from hiblastnet.utils.release import ROOT, SEEDS


class ComparisonTests(unittest.TestCase):
    def test_ema_export_for_standalone_evaluation(self):
        checkpoint = {
            "model_name": "lrformer_s",
            "model_config": {"drop_path_rate": 0.2},
            "inference_tiling": {"tile_width": 640},
            "epoch": 5,
            "sampler_config": {"seed": 101},
            "selection_weight_kind": "ema",
            "state_dict": {"weight": torch.tensor([1.0])},
            "ema_state": {"ema": {"weight": torch.tensor([2.0])}},
            "rng_state": object(),
            "optimizer_state": {},
        }
        buffer = io.BytesIO()
        torch.save(train.comparison_ema_export(checkpoint), buffer)
        buffer.seek(0)
        export = read_checkpoint(buffer, "cpu", weights_only=True)
        self.assertEqual(export["seed"], 101)
        self.assertEqual(export["converted_weight_source"], "ema")
        for field in ("model_name", "model_config", "inference_tiling", "epoch"):
            self.assertEqual(export[field], checkpoint[field])
        for field in ("rng_state", "optimizer_state", "ema_state"):
            self.assertNotIn(field, export)
        torch.testing.assert_close(extract_state_dict(export), extract_state_dict(checkpoint))

    def test_three_seed_paths(self):
        for name, folder in (
            ("segman_s", "SegMAN-S"), ("lrformer_s", "LRFormer-S"), ("c2bpnet_small", "C2BPNet-Small")
        ):
            with self.subTest(model=name), redirect_stdout(io.StringIO()) as out:
                evaluate.main(["--method", name, "--weights-dir", "weights", "--seed", "all", "--dry-run"])
                paths = json.loads(out.getvalue())["checkpoints"]
                self.assertEqual(
                    [Path(p) for p in paths],
                    [Path("weights", str(seed), folder, "checkpoint_best_ema.pth") for seed in SEEDS],
                )

    def test_reference_training_without_extensions(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(min(old_threads, 4))
        blocked = {module: None for module in ("natten", "natten.functional", "selective_scan_cuda_oflex")}
        with patch.dict(os.environ), patch.dict(sys.modules, blocked), torch.random.fork_rng(devices=[]):
            os.environ.pop("BLASTSEG_SEGMAN_BACKEND", None)
            os.environ.pop("BLASTSEG_C2BPNET_ATTENTION", None)
            for name, count, rate in (
                ("lrformer_s", 32_167_460, 0.2),
                ("c2bpnet_small", 25_787_178, 0.1),
                ("segman_s", 29_403_466, 0.0),
            ):
                with self.subTest(model=name):
                    self.check_training_step(name, count, rate)

    def check_training_step(self, name, count, rate):
        torch.manual_seed(100)
        args = train.parse_args(["--config", str(ROOT / "configs/baselines" / f"{name}.yaml")])
        train.validate_args(args)
        self.assertEqual((args.model_name, args.loss, args.drop_path_rate), (name, "ce_dice", rate))
        model = train.build_training_model(args).train()
        self.assertEqual(sum(p.numel() for p in model.parameters()), count)
        if name == "segman_s":
            for layer in model.backbone.layers[::2]:
                self.assertTrue(all(isinstance(b.drop_path, torch.nn.Identity) for b in layer.blocks))
        else:
            self.assertAlmostEqual(model.backbone.block4[-1].drop_path.drop_prob, rate)
        logits = model(torch.randn(2, 3, 65, 73))
        self.assertEqual(logits.shape, (2, 4, 65, 73))
        labels = torch.randint(4, (2, 65, 73))
        labels[:, :2] = args.ignore_index
        loss = build_loss(args.loss, ignore_index=args.ignore_index)(logits, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for key, p in model.named_parameters():
            self.assertIsNotNone(p.grad, key)
            self.assertTrue(torch.isfinite(p.grad).all(), key)
