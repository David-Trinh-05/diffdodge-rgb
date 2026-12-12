import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from diffdodge.depth_error import (ErrorModel, features, fit_rho, loss, main, miss_probability,
                                   residual_labels, sample_field)


class DepthErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_features_heads_and_invalid_mask(self):
        gt = torch.full((2, 12, 16), 2.0)
        gt[0, 1, 1] = torch.inf
        da2 = gt.clone()
        da2[:, 0, 0] = 3.1
        x = features(gt)
        self.assertEqual(x.shape, (2, 6, 12, 16))
        self.assertTrue(x.isfinite().all())
        self.assertEqual(x[0, 3, 1, 1], 0)
        self.assertEqual(x[0, 4, 4, 0], -1)
        self.assertEqual(x[0, 5, -1, 4], 1)
        model = ErrorModel()
        out = model(x)
        self.assertTrue(all(field.shape == gt.shape for field in out))
        self.assertTrue(((out.log_sigma >= -5) & (out.log_sigma <= 1)).all())
        r, miss, valid = residual_labels(gt, da2)
        self.assertTrue(miss[:, 0, 0].all())
        self.assertFalse(valid[0, 1, 1])
        step = loss(out, r, miss, valid)
        self.assertTrue(step.isfinite())
        step.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))

    def test_training_cli_on_synthetic_residuals(self):
        rng = np.random.default_rng(71)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, n in (("train", 128), ("dev", 48)):
                log_gt = rng.uniform(-0.9, 2.5, (n, 1, 1)) + rng.normal(0, 0.06, (n, 12, 16))
                gt = np.exp(log_gt).astype(np.float32)
                da2 = (gt * np.exp(0.1 * log_gt + rng.normal(0, 0.025, gt.shape))).astype(np.float32)
                np.savez(root / f"{split}.npz", gt_m=gt, da2_m=da2, split=split, da2_sha="da2",
                         manifest_sha="manifest", world_id=np.full(n, split), seq_id=np.full(n, -1),
                         t=np.zeros(n))
            main(["train", "--train", str(root / "train.npz"), "--dev", str(root / "dev.npz"),
                  "--out", tmp, "--epochs", "28", "--lr", "0.003", "--batch-size", "16"])
            metrics = json.loads((root / "err.json").read_text())
            self.assertLess(metrics["nll"], metrics["gauss_nll"] - 0.25)
            self.assertEqual(metrics["da2_sha"], "da2")
            self.assertEqual(metrics["rho"], 0.0)
            model = ErrorModel()
            model.load_state_dict(torch.load(root / "err_model.pt", map_location="cpu", weights_only=True))
            with torch.inference_mode():
                d = torch.from_numpy(gt)
                mu = model(features(d)).mu
                self.assertLess(float((mu - 0.1 * d.log()).square().mean().sqrt()), 0.045)

    def test_sampling_time_correlation_and_near_gate(self):
        rho = 0.78
        gen = torch.Generator().manual_seed(7)
        mu = torch.zeros((256, 12, 16))
        gt = torch.full_like(mu, 3)
        gt[:, 0, 0], gt[:, 0, 2] = 2, torch.inf
        p = torch.ones_like(mu)
        _, _, prev = sample_field(mu, p, p, None, rho, gen, gt_m=gt)
        eps, miss, z = sample_field(mu, p, p, prev, rho, gen, gt_m=gt)
        corr = float(torch.corrcoef(torch.stack((prev.flatten(), z.flatten())))[0, 1])
        self.assertAlmostEqual(corr, rho, delta=0.025)
        torch.testing.assert_close(eps, z)
        torch.testing.assert_close(miss, gt < 3)
        masked_p = miss_probability(p * 100, gt)
        _, masked, _ = sample_field(mu, p, masked_p, prev, rho, gen)
        torch.testing.assert_close(masked, miss)

    def test_fit_rho_sorts_sequences_and_excludes_static_frames(self):
        rng = np.random.default_rng(70)
        rho, frames = 0.65, 20
        z = [rng.normal(size=(4, 12, 16))]
        for _ in range(frames - 1):
            z.append(rho * z[-1] + np.sqrt(1 - rho**2) * rng.normal(size=z[-1].shape))
        z = np.asarray(z).reshape(-1, 12, 16)
        gt = np.full_like(z, 2)
        order = rng.permutation(len(z))
        labels = dict(gt_m=gt[order], da2_m=(gt * np.exp(0.1 * z))[order],
                      world_id=np.tile(["A", "A", "B", "B"], frames)[order],
                      seq_id=np.tile([0, -1, 0, 1], frames)[order],
                      t=np.repeat(np.arange(frames), 4)[order])
        self.assertAlmostEqual(fit_rho(labels), rho, delta=0.025)

    def test_v2_mixture_is_finite_and_split_at_1p5(self):
        import math
        from diffdodge.depth_error import fit_miss_calibration
        gen = torch.Generator().manual_seed(0)
        mu = torch.zeros(2, 12, 16)
        gt = torch.full_like(mu, 1.0)
        gt[:, :, 8:] = 10
        p = miss_probability(torch.full_like(mu, 10.0), gt)
        eps, miss, _ = sample_field(mu, torch.full_like(mu, 0.5), p, None, 0.0, gen, gt_m=gt, miss_lr=(0.6, 0.2))
        self.assertTrue(torch.isfinite(eps).all())
        self.assertTrue((eps[miss] >= math.log(1.5) - 1e-6).all())
        self.assertTrue((eps[(gt < 3) & ~miss] <= math.log(1.5) + 1e-6).all())
        self.assertFalse(miss[gt >= 3].any())
        # Platt undoes a constant logit shift: balanced-BCE logits offset by +2 map back to the base rate
        y = (torch.rand(20000, generator=gen) < 0.05).float()
        logit = torch.where(y > 0, 1.0, -1.0) + 2.0
        a, b = fit_miss_calibration(logit, y)
        self.assertAlmostEqual(float(torch.sigmoid(a * logit + b).mean()), float(y.mean()), delta=0.005)
