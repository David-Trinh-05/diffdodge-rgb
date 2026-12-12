from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.io import savemat
import torch

from diffdodge.ext_eval import load_ibims1, load_nyuv2, main, prepare, run


def constant_depth(rgb):
    return np.full(rgb.shape[:2], 2.0, dtype=np.float32)


class ZeroError(torch.nn.Module):
    def forward(self, x):
        mu = torch.zeros_like(x[:, 0])
        return mu, mu - 1, mu - x[:, 0]


class ExtEvalTests(unittest.TestCase):
    def test_crop_and_resize_both_landscape_and_portrait(self):
        for shape, crop in [((6, 12), np.s_[:, 2:10]), ((8, 8), np.s_[1:7, :])]:
            depth = np.full(shape, 99, dtype=np.float32)
            depth[crop] = np.where(np.indices((6, 8))[1] < 4, 2, 5)
            rgb = np.repeat((depth != 99)[:, :, None], 3, axis=2).astype(np.uint8) * 100
            a, b = prepare(rgb, depth)
            self.assertEqual(a.shape, (240, 320, 3))
            self.assertEqual(b.shape, (240, 320))
            np.testing.assert_array_equal(a, 100)
            np.testing.assert_array_equal(b[:, :160], 2)
            np.testing.assert_array_equal(b[:, 160:], 5)

    def test_nyu_indices_and_matlab_axes(self):
        rgb = np.arange(3 * 6 * 8 * 3, dtype=np.uint8).reshape(3, 6, 8, 3)
        depth = np.arange(3 * 6 * 8, dtype=np.float32).reshape(3, 6, 8) / 17
        arrays = {"images": rgb.transpose(0, 3, 2, 1), "depths": depth.transpose(0, 2, 1)}
        with tempfile.TemporaryDirectory() as directory:
            splits = Path(directory) / "splits.mat"
            savemat(splits, {"testNdxs": [[3], [1]]})
            with patch.dict(sys.modules, {"h5py": SimpleNamespace(File=lambda *_: nullcontext(arrays))}):
                samples = list(load_nyuv2("fixture.mat", splits))
        self.assertEqual(len(samples), 2)
        for (a, b), idx in zip(samples, (2, 0)):
            np.testing.assert_array_equal(a, rgb[idx])
            np.testing.assert_array_equal(b, depth[idx])

    def test_ibims_uint16_scale_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rgb").mkdir()
            (root / "depth").mkdir()
            Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(root / "rgb" / "one.png")
            Image.fromarray(np.full((6, 8), 2621, dtype=np.uint16)).save(root / "depth" / "one.png")  # 2621*50/65535 = 2.0 m
            [(rgb, depth)] = list(load_ibims1(root))
            np.testing.assert_allclose(depth, 2.0, atol=1e-3)
            self.assertEqual(depth.dtype, np.float32)
            self.assertEqual(rgb.dtype, np.uint8)
            out = root / "metrics.json"
            main(["--dataset", "ibims1", "--root", directory, "--model-fn",
                  "diffdodge.tests.test_ext_eval:constant_depth", "--out", str(out)])
            metrics = json.loads(out.read_text())
            self.assertEqual(metrics["environment"], "ext")
            self.assertAlmostEqual(metrics["pixel_bands"]["0-3"]["abs_rel"], 0, places=3)
            self.assertEqual(metrics["near_f1"], 1)

    def test_metrics_calibration_and_gazebo_w1(self):
        grid = np.tile([2, 2, 2, 3, 4, 5, 10, 0], (12, 2)).astype(np.float32)
        pred_grid = np.tile([2, 4, 2, 2, 5, 6, 10, 2], (12, 2)).astype(np.float32)
        gt = grid.repeat(20, axis=0).repeat(20, axis=1)
        depth = pred_grid.repeat(20, axis=0).repeat(20, axis=1)
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        gazebo = {"gt_m": torch.where(torch.from_numpy(grid) > 0, torch.from_numpy(grid), torch.inf)[None],
                  "da2_m": pred_grid[None]}
        metrics = run(lambda image: depth, [(rgb, gt)], ZeroError(), gazebo_labels=gazebo)
        bands = metrics["pixel_bands"]
        self.assertAlmostEqual(bands["0-3"]["abs_rel"], 1 / 3)
        self.assertAlmostEqual(bands["0-3"]["delta1"], 2 / 3)
        self.assertEqual(bands["3-5"]["delta1"], 0)
        self.assertAlmostEqual(bands["5-10"]["abs_rel"], 0.1)
        self.assertEqual(bands["5-10"]["delta1"], 1)
        self.assertEqual(metrics["near_counts"], {"tp": 48, "fp": 24, "fn": 24})
        self.assertAlmostEqual(metrics["near_f1"], 2 / 3)
        self.assertAlmostEqual(metrics["residual_w1"], 0, delta=1e-6)
        self.assertEqual(metrics["residual_histogram"]["ext"], metrics["residual_histogram"]["gazebo"])
        model = metrics["error_model"]
        self.assertAlmostEqual(model["coverage_1sigma"], 5 / 7)
        self.assertEqual(model["coverage_2sigma"], 1)
        self.assertAlmostEqual(model["miss_auroc"], 5 / 6)
