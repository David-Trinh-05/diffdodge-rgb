import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from diffdodge import failure_modes as fm


class FailureModeTests(unittest.TestCase):
    def test_collision_classes_and_trace_metrics(self):
        obstacle = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 2, 0.5, 2, 0, 0]])
        cases = {
            "frontal": [(-2, 0, 1.5), (-1.2, 0, 1.5), (-0.5, 0, 1.5)],
            "side_seen": [(-2, -1, 1.5), (0, -1, 1.5), (0, -0.5, 1.5)],
            "side_unseen": [(0, -2, 1.5), (0, -1, 1.5), (0, -0.5, 1.5)],
            "overhead": [(0, 0, 5), (0, 0, 4.6), (0, 0, 4.1)],
            "ground": [(-2, 0, 1), (-2, 0, 0.4), (-2, 0, 0.05)],
            "timeout": [(-2, 0, 1.5), (-2, 0, 1.5), (-2, 0, 1.5)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for expected, poses in cases.items():
                with self.subTest(expected=expected):
                    samples = [dict(t_sim=t, p_gt=p, yaw_enu=0, a_cmd=[6, 0, 0], v=[3, 4, -0.5])
                               for t, p in enumerate(poses)]
                    (run / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in samples))
                    outcome = "timeout" if expected == "timeout" else "collision"
                    row = fm.analyze_run(run, {"t0_sim": 0}, outcome, obstacle, math.pi / 2, (0.33, 0, 0.02))
                    self.assertEqual(row["class"], expected)
                    self.assertEqual(row["horizontal_speed_mps"], 5)
                    self.assertEqual(row["vz_mps"], -0.5)
                    self.assertEqual(row["mean_accel_mps2"], 6)
                    self.assertTrue(row["saturated"])
                    self.assertEqual(row["yaw_source"], "trace.yaw_enu")
                    if expected == "frontal":
                        self.assertEqual(row["obstacle_index"], 1)
                        self.assertAlmostEqual(row["t_sim"], 1 + 0.4 / 0.7)
                        self.assertAlmostEqual(row["obstacle_sdf_m"], 0.3, places=6)
                        self.assertTrue(row["in_fov"])
                    if expected == "side_seen":
                        self.assertTrue(row["seen_prior"])
                        self.assertAlmostEqual(row["bearing_deg"], 90)
                    if expected == "ground":
                        self.assertTrue(row["ground_contact"])
                        self.assertAlmostEqual(row["z_m"], 0.1)
                    if expected == "timeout":
                        self.assertIsNone(row["in_fov"])

    def test_visibility_includes_shapes_clipping_the_edge(self):
        origin = np.array([[0, 0, 1.5]])
        yaws = np.zeros(1)
        # All three shapes have their closest point outside the wedge and
        # intersect its left edge farther from the camera.
        for obstacle in ([1, 2.5, 3.5, 2, 1.5, 2, 0, 0],
                         [2, 2.5, 3.5, 1.5, 1.5, 1.5, 1, 0],
                         [3, 2.5, 3.5, 1.5, 1.5, 0, 0, 0]):
            shape = torch.tensor(obstacle)
            self.assertTrue(fm._seen_in_range(origin, yaws, shape, math.pi / 2))
            self.assertFalse(fm._seen_in_range(origin - [5, 0, 0], yaws, shape, math.pi / 2))

    def test_cli_uses_scored_attempt_and_reports_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "runs/dev_0000_b1/attempt_1"
            trial.mkdir(parents=True)
            (trial / "node_summary.json").write_text(json.dumps({"t0_sim": 1, "end_reason": "goal"}))
            (trial / "trace.jsonl").write_text(
                '{"t_sim":1,"p_gt":[0,0,1],"a_cmd":[0,0,0]}\n'
                '{"t_sim":2,"p_gt":[1,0,1],"a_cmd":[0,0,0]}\n'
            )
            results = root / "results"
            results.mkdir()
            (results / "trial.json").write_text(json.dumps(dict(
                run_dir=str(trial.relative_to(root)), run_id="chosen", outcome="timeout", system="b1",
                world_id="dev_0000")))
            pool, out, md = (root / name for name in ("pool.pt", "report.json", "report.md"))
            torch.save(dict(ids=["dev_0000"], obstacles=torch.zeros(1, 1, 8)), pool)
            fm.main([str(root), "--pool", str(pool), "--out", str(out), "--md", str(md)])
            report = json.loads(out.read_text())
            self.assertEqual(report["runs"][0]["run_id"], "chosen")
            self.assertEqual(report["runs"][0]["yaw_source"], "commanded_yaw")
            self.assertEqual(report["totals"]["b1"]["timeout"], 1)
            self.assertIn("| b1 | 0 | 0 | 0 | 0 | 0 | 1 |", md.read_text())
