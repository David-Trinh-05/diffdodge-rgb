import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts import make_figs


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def result(system, environment, world="dev_a", outcome="success", **extra):
    return dict(schema="dd-result-v1", run_id=f"{world}__{system}", git="git",
                environment=environment, world_id=world, split="dev", system=system,
                train_seed=3, cmd_mode="acceleration", manifest_sha="manifest", config_sha="cfg",
                policy_sha=system, da2_sha="da2" if system.startswith("rgb") else None,
                outcome=outcome, t_sim=1, t_wall=2, min_clearance=0.5, path_len=2,
                lat_p50=10, lat_p95=30, hz=dict(img=30, policy=15, pub=30),
                infra_retries=0) | extra


class FigureTests(unittest.TestCase):
    def test_evaluate_all_writes_tables_and_figures_from_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "report"
            write_json(data / "runs/sim/results/clean.json", result("bptt_clean", "sim"))
            batch = data / "runs/d5/sitl"
            world = dict(start=[0, 0, 1.5], goal=[4, 0, 1.5], bounds=[-1, 6, -2, 2, 0, 4],
                         obstacles=[dict(type="cyl", xy=[1, 0], r=0.1, h=4),
                                    dict(type="box", c=[3, 1, 1], size=[0.4, 0.6, 2], yaw=0.7)])
            write_json(data / "worlds/dev/dev_a.json", world)
            for system, y, outcome in (("rgb_clean", 0, "collision"), ("rgb_bridge", 1, "success")):
                run_dir = Path("runs") / system / "attempt_0"
                write_json(batch / "results" / f"{system}.json",
                           result(system, "sitl", outcome=outcome, run_dir=str(run_dir)))
                write_json(batch / run_dir / "node_summary.json",
                           dict(t0_sim=4, latency_ms=[10, 30] if y else None, lat_p50=14, lat_p95=20))
                write_jsonl(batch / run_dir / "trace.jsonl", [
                    dict(t_sim=3, p_gt=[-1, 0, 0], img_age=0.01),
                    dict(t_sim=4, p_gt=[0, 0, 1.5], img_age=0.02, latency_ms=12),
                    dict(t_sim=4.5, p_gt=[1, y, 1.5], img_age=0.03),
                    dict(t_sim=5.5, p_gt=[3, y, 1.5], img_age=0.04),
                ])
            self.assertEqual(make_figs.latency_samples(batch / "runs/rgb_clean/attempt_0"), [12])
            np.testing.assert_allclose(
                make_figs.flight_path(batch / "runs/rgb_bridge/attempt_0", 1)[-1], [2, 1, 1.5])

            d1 = data / "runs/d1/sA"
            write_jsonl(d1 / "log.jsonl", [dict(u=1, t=10, dev_rate=0), dict(u=12, t=25, dev_rate=0.7)])
            write_json(d1 / "policy.json", dict(seed=21, guide=0, loss_cfg={"coef_v": 4}))
            write_jsonl(data / "ckpt/bptt_s0/log.jsonl", [dict(t=50, dev_rate=0.5)])
            write_jsonl(data / "ckpt/ppo_s0/log.jsonl", [dict(t=50, dev_rate=0.6, transitions=1000)])
            write_json(data / "runs/ext_eval/nyu.json", dict(
                environment="ext", dataset="nyuv2", model_fn="my_model:base",
                images=5, limit=5, error_model=dict(coverage_1sigma=0.7, coverage_2sigma=0.94),
                residual_histogram={"edges": [-1, 0, 1], "ext": [12, 5]}))
            err = data / "err"
            err.mkdir()
            np.savez(err / "labels_dev.npz", gt_m=[1.0, 2.0, np.nan], da2_m=[1.1, 1.8, 3.0],
                     da2_sha="da2", manifest_sha="manifest")
            write_json(err / "err.json", dict(da2_sha="da2", manifest_sha="manifest",
                                              coverage_1sigma=0.65, coverage_2sigma=0.93))

            subprocess.run(["bash", str(make_figs.ROOT / "scripts/evaluate_all.sh")], cwd=tmp,
                           env={**os.environ, "DATA": str(data), "PY": sys.executable, "RESULTS_DIR": str(out)},
                           check=True, capture_output=True, text=True)
            table = (out / "TABLES.md").read_text(encoding="utf-8")
            self.assertIn("## T6.", table)
            self.assertIn("rgb_bridge", table)
            labels = (
                ("sA", "seed=21"),
                ("SIM · dev", "SITL · dev", "0/1", "1/1"),
                ("Trụ mảnh", "chưa chấm"),
                ("BPTT · bptt_s0", "PPO · ppo_s0", "Transitions"),
                ("RGB-clean (n=1)", "RGB-cầu nối (n=2)"),
                ("dev_a", "RGB-clean", "RGB-cầu nối"),
                ("Gazebo dev", "NYUv2", "smoke (5 ảnh)", "1σ", "2σ"),
            )
            for i, expected in enumerate(labels):
                with self.subTest(figure=i):
                    svg = (out / f"fig/F{i}.svg").read_text(encoding="utf-8")
                    for label in expected:
                        self.assertIn(label, svg)
                    with Image.open(out / f"fig/F{i}.png") as png:
                        self.assertEqual(png.format, "PNG")
                        self.assertAlmostEqual(png.info["dpi"][0], 200, places=1)

    def test_latency_without_raw_samples_and_ladder_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_json(run / "node_summary.json", dict(lat_p50=14, lat_p95=20))
            write_jsonl(run / "trace.jsonl", [dict(img_age=0.02, inf_age=0.01)])
            self.assertEqual(make_figs.latency_samples(run), [])
        rows = [result("b1", "sim", world, outcome) for world, outcome in
                (("a", "success"), ("b", "safety_abort"), ("c", "infra_error"))]
        fig = make_figs.plot_ladder(rows)
        self.addCleanup(make_figs.plt.close, fig)
        bars = fig.axes[0].collections[0].get_segments()[0]
        np.testing.assert_allclose(bars[:, 1], make_figs.wilson(1, 2))


if __name__ == "__main__":
    unittest.main()
