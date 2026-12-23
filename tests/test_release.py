"""Regression tests for the LaRS release. No data, weights or GPU required."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import yaml

from airs_sam3 import weights
from airs_sam3.training import install_schedule, lr_for_update, STEPS
from scripts.eval_semantic import (
    PALETTE,
    decode_rgb,
    boundary_counts,
    update_confusion,
    metrics_from_counts,
)


class ReleaseTests(unittest.TestCase):
    def test_budget(self):
        cfg = yaml.safe_load((weights.ROOT / "configs/airs_sam3.yaml").read_text())[
            "trainer"
        ]
        self.assertEqual(
            (cfg["max_epochs"], cfg["progress_horizon"], cfg["seed_horizon"]),
            (21, 60, 6),
        )
        self.assertEqual(cfg["max_epochs"] * STEPS, 21357)
        self.assertIn(21, cfg["checkpoint"]["save_list"])
        self.assertTrue(cfg["model"]["freeze_sam3"])
        self.assertIsNone(cfg["data"]["val"])
        self.assertEqual(cfg["gradient_accumulation_steps"], 2)
        self.assertEqual(cfg["mode"], "train_only")

    def test_absolute_lr(self):
        for n in (1, 12204, 12205):
            self.assertAlmostEqual(lr_for_update(n), 5e-5, places=16)
        self.assertAlmostEqual(lr_for_update(21357), 3.487756500798345e-05, places=16)
        self.assertEqual(lr_for_update(36612), 1e-6)
        with self.assertRaises(ValueError):
            lr_for_update(0)

    def test_resume_uses_update_count(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.AdamW([p])
        trainer = SimpleNamespace(
            epoch=12, optim=SimpleNamespace(optimizer=opt, schedulers=None)
        )
        with self.assertRaises(ValueError):
            install_schedule(trainer)
        p.grad = torch.ones(1)
        opt.step()
        opt.state[p]["step"].fill_(12204)
        count = install_schedule(trainer)
        opt.step()
        opt.step()
        self.assertEqual(count, [12206])
        self.assertEqual(opt.param_groups[0]["lr"], lr_for_update(12206))

    def test_state_boundaries(self):
        model = torch.nn.Module()
        model.base = torch.nn.Linear(3, 2)
        model.airs_module = torch.nn.Linear(2, 2)
        d = {
            k: torch.ones_like(v)
            for k, v in model.state_dict().items()
            if k.startswith("airs_module.")
        }
        weights.install(model, d)
        self.assertTrue(torch.equal(model.airs_module.weight, d["airs_module.weight"]))
        for bad in [
            model.state_dict(),
            {},
            dict(d, extra=torch.zeros(1)),
            {k: v.double() for k, v in d.items()},
        ]:
            with self.assertRaises(ValueError):
                weights.install(model, bad)

    def test_reject_backbone(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "AIRS.pth"
            torch.save({"airs": {}, "sam3": {}}, path)
            with self.assertRaises(ValueError):
                weights.load_weights(path)

    def test_semantic(self):
        gt = np.array([[0, 1], [2, 255]], np.uint8)
        pred = decode_rgb(PALETTE[gt % 3])
        cm = np.zeros((3, 3), np.int64)
        update_confusion(cm, gt, pred)
        self.assertEqual(cm.trace(), 3)
        metrics, _ = metrics_from_counts(cm, *boundary_counts(gt, pred))
        self.assertEqual(metrics["mIoU"], 1.0)
        self.assertEqual(metrics["BoundaryF"], 1.0)
        with self.assertRaises(ValueError):
            decode_rgb(np.zeros((2, 2, 3), np.uint8))
