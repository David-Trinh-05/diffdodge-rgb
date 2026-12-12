import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from diffdodge import evaluate


def result(system="oracle", world_id="dev_0000", outcome="success", seed=0):
    return dict(schema="dd-result-v1", run_id=f"{system}-{world_id}-{seed}", git="git",
                world_id=world_id, split="dev", system=system, train_seed=seed, cmd_mode="acceleration",
                policy_sha="clean", da2_sha="locked" if system.lower().startswith("rgb") else None,
                manifest_sha="manifest", config_sha="config", outcome=outcome, t_sim=2.0, t_wall=3.0,
                min_clearance=0.1, path_len=25.0, lat_p50=1.0, lat_p95=2.0,
                hz=dict(img=30, policy=15, pub=30), infra_retries=0)


class EvaluatorTests(unittest.TestCase):
    def test_swept_through_primitives(self):
        shapes = [
            dict(type="cyl", xy=[0, 0], r=0.5, h=4),
            dict(type="sph", c=[0, 0, 2], r=0.5),
            dict(type="box", c=[0, 0, 2], size=[1, 1, 1], yaw=math.pi / 4),
        ]
        for obstacle in shapes:
            with self.subTest(shape=obstacle["type"]):
                hit, at, clearance = evaluate.swept_collision(
                    [[-3, 0, 2], [3, 0, 2]], {"obstacles": [obstacle]})
                self.assertTrue(hit)
                edge = math.sqrt(0.5) if obstacle["type"] == "box" else 0.5
                self.assertAlmostEqual(at, (3 - edge - 0.3) / 6)
                self.assertAlmostEqual(clearance, -0.8)

    def test_swept_near_miss_and_contact(self):
        world = {"obstacles": [dict(type="cyl", xy=[0, 0], r=0.5, h=4)]}
        hit, at, clearance = evaluate.swept_collision([[-3, 0.81, 2], [3, 0.81, 2]], world)
        self.assertFalse(hit)
        self.assertIsNone(at)
        self.assertAlmostEqual(clearance, 0.01)
        self.assertTrue(evaluate.swept_collision([[-3, 0.8, 2], [3, 0.8, 2]], world)[0])
        self.assertFalse(evaluate.swept_collision([[0, 0, 4.31]], world)[0])

    def test_ground_threshold_and_interpolation(self):
        world = {"obstacles": []}
        self.assertFalse(evaluate.swept_collision([[0, 0, 0.1]], world)[0])
        hit, at, clearance = evaluate.swept_collision([[0, 0, 0.15], [1, 0, 0.05]], world)
        self.assertTrue(hit)
        self.assertAlmostEqual(at, 0.5)
        self.assertAlmostEqual(clearance, -0.05)

    def test_goal_hold_and_deadline(self):
        world = {"obstacles": [], "goal": [2, 0, 2]}
        poses = [[0, 0, 2], [4, 0, 2]]
        self.assertEqual(evaluate.outcome_from_trace([5, 6], poses, world), "success")
        self.assertEqual(evaluate.outcome_from_trace([5, 5.4], poses, world), "timeout")
        self.assertEqual(evaluate.outcome_from_trace([5, 6], poses, world, t_max=0.5), "timeout")
        self.assertEqual(evaluate.outcome_from_trace([5, 6], poses, world, t_max=0.55), "success")

    def test_collision_wins_goal_tie(self):
        poses = [[0, 0, 2], [2, 0, 2]]
        world = {"goal": [2, 0, 2], "obstacles": [dict(type="sph", c=[2, 0, 2], r=0.1)]}
        self.assertEqual(evaluate.outcome_from_trace([0, 1], poses, world), "collision")
        self.assertEqual(evaluate.outcome_from_trace([0, 1], poses, world, hold=0.2), "success")
        self.assertEqual(evaluate.outcome_from_trace([0, 1], poses, world, t_max=0.7), "timeout")

    def test_wilson(self):
        np.testing.assert_allclose(evaluate.wilson(5, 10), (0.23659, 0.76341), atol=5e-6)
        self.assertEqual(evaluate.wilson(0, 0), (None, None))

    def test_mcnemar_missing_pairs_and_reference(self):
        pairs = [(True, False)] * 5 + [(False, True)] * 2 + [(True, True), (True, None)]
        self.assertEqual(evaluate.mcnemar_exact(pairs), (5, 2, 0.453125, 8))
        self.assertEqual(evaluate.mcnemar_exact([]), (0, 0, 1.0, 0))

    def test_mcnemar_matches_scipy(self):
        try:
            from scipy.stats import binomtest
        except ImportError:
            self.skipTest("scipy unavailable")
        for b, c in ((9, 2), (0, 10), (8, 8)):
            pairs = [(True, False)] * b + [(False, True)] * c
            self.assertAlmostEqual(evaluate.mcnemar_exact(pairs)[2], binomtest(b, b + c, 0.5).pvalue)

    def test_world_bootstrap_and_sitl_pairs(self):
        rows = [result("oracle"), result("RGB-clean", outcome="timeout"),
                result("oracle", "dev_0001"), result("RGB-clean", "dev_0001", outcome="infra_error")]
        self.assertEqual(evaluate.bootstrap_by_world(rows, n=100), (1.0, 1.0))
        rows[1].update(train_seed=2)
        self.assertEqual(evaluate.bootstrap_by_world(rows, n=100), (None, None))
        for row in rows:
            row.update(environment="sitl")
        self.assertEqual(evaluate.bootstrap_by_world(rows, n=100), (1.0, 1.0))

    def test_paired_inference_and_holm(self):
        self.assertEqual(evaluate.holm_adjust([0.04, 0.01, 0.03, 0.001]), [0.06, 0.03, 0.06, 0.004])
        rows = [dict(result("rgb_clean", f"dev_{i:04}"), environment="sitl") for i in range(10)]
        rows.extend(dict(row, system="rgb_gauss", outcome="timeout", train_seed=5) for row in rows[:8])
        rows.append(dict(rows[8], system="rgb_gauss", outcome="infra_error"))
        rows.extend(dict(row, system="rgb_bridge", train_seed=6) for row in rows[:10])
        tests = evaluate._paired_tests(rows, evaluate.ABLATION_PAIRS["sitl"], "sitl")
        clean_gauss = tests["rgb_clean", "rgb_gauss"]
        self.assertEqual(clean_gauss, dict(n=8, worlds=8, missing=1, infra=1, b=8, c=0, delta=1.0,
                                           ci=(1.0, 1.0), p=2 / 256, holm=6 / 256))
        self.assertEqual(tests["rgb_gauss", "rgb_bridge"]["delta"], -1.0)

    def test_sim_bootstrap_weights_worlds_equally(self):
        rows = []
        for world, seed, a, b in (("w0", 0, "success", "collision"), ("w0", 1, "success", "collision"),
                                  ("w1", 0, "collision", "success"), ("w2", 0, "success", "success")):
            rows.extend(dict(result(system, world, outcome, seed), environment="sim")
                        for system, outcome in (("bptt_clean", a), ("ppo", b)))
        pair = ("bptt_clean", "ppo")
        test = evaluate._paired_tests(rows, [pair], "sim")[pair]
        self.assertEqual((test["n"], test["worlds"], test["delta"], test["p"]), (4, 3, 0.0, 1.0))
        self.assertEqual(test, evaluate._paired_tests(list(reversed(rows)), [pair], "sim")[pair])

    def test_validate_and_locks(self):
        oracle, clean, gauss = [result(system) for system in ("oracle", "RGB-clean", "rgb_gauss")]
        for row in (oracle, clean, gauss):
            self.assertEqual(evaluate.validate_result(row), row)
        evaluate.check_locks([oracle, clean, gauss])
        with self.assertRaisesRegex(ValueError, "policy_sha"):
            evaluate.check_locks([oracle, dict(clean, policy_sha="changed")])
        seed_one = [dict(row, train_seed=1, policy_sha="clean-1") for row in (oracle, clean)]
        evaluate.check_locks([oracle, clean, *seed_one])
        with self.assertRaisesRegex(ValueError, "policy_sha"):
            evaluate.check_locks([oracle, clean, *seed_one, dict(oracle, environment="sitl"),
                                  dict(seed_one[1], environment="sitl")])
        with self.assertRaisesRegex(ValueError, "da2_sha"):
            evaluate.check_locks([oracle, clean, dict(gauss, da2_sha="changed")])
        with self.assertRaisesRegex(ValueError, "img"):
            evaluate.validate_result(dict(clean, hz={"policy": 15, "pub": 30}))

    def test_cli_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "sitl_dev"
            runs.mkdir()
            rows = [result(), result("RGB-clean", outcome="safety_abort"), result("oracle", "dev_0001")]
            for i, row in enumerate(rows):
                (runs / f"{i}.json").write_text(json.dumps(row))
            report = root / "TABLE.md"
            evaluate.main(["--runs", str(runs), "--out", str(report)])
            summary = report.read_text()
            self.assertIn("## sitl / dev", summary)
            self.assertIn("| oracle | rgb_clean | 1 | 1 | 1 | 0 | 1 |", summary)

    def test_protocol_tables_read_nested_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            out = root / "TABLES.md"
            args = ["--tables", "--runs", str(runs), "--out", str(out)]
            evaluate.main(args)
            self.assertIn("## T3b. Parity sai số DA2 khi bay\n\nchưa chấm", out.read_text())
            results = runs / "d6" / "sim_batch" / "results"
            results.mkdir(parents=True)
            (runs / "outside.json").write_text("ignored")
            rows = [
                dict(result("bptt_clean"), environment="sim"),
                dict(result("ppo"), environment="sim", training=dict(transitions=2048, best_dev_rate=0.7)),
                dict(result("oracle"), environment="sitl"),
                dict(base_dev=dict(absrel_0_3=0.1), best_dev=dict(absrel_0_3=0.09)),
                dict(schema="dd-inventory-v1", module="sim", file="sim.py", own_lines=20,
                     license="BSD-3-Clause", changes="ray casting"),
                dict(environment="ext", dataset="nyuv2", model_fn="fixture:predict",
                     pixel_bands={"0-3": dict(abs_rel=0.2, delta1=0.7)}, residual_w1=0.1),
            ]
            for i, row in enumerate(rows):
                (results / f"{i}.json").write_text(json.dumps(row))
            evaluate.main(args)
            report = out.read_text()
            self.assertEqual(report.count("\n## T"), 7)
            for term in ("sai số tổng hợp", "DA2 thật", "2048", "chưa chạm", "DA2 tinh chỉnh",
                         "BSD-3-Clause", "nyuv2"):
                self.assertIn(term, report)

    def test_protocol_tests_use_declared_pairs_and_reuse_adjustment(self):
        rows = []
        for cohort in ("ftL", "s0"):
            for world in ("dev_0000", "dev_0001"):
                rows.extend(dict(result(system, world), environment="sitl", cohort=cohort, policy_sha=cohort)
                            for system in ("oracle", "rgb_clean", "rgb_gauss", "rgb_bridge", "b1"))
        report = evaluate._protocol_tables(rows, [])
        self.assertIn("sitl / dev (DA2 thật cho các hệ RGB) · ftL", report)
        self.assertNotIn("| oracle | b1 |", report)
        self.assertNotIn("| oracle | rgb_gauss |", report)
        self.assertEqual(report.count("| oracle | rgb_clean | 2 |"), 2)
        self.assertEqual(report.count("| rgb_clean | rgb_gauss | 2 | 0 | 0 | 0 | 1 | 1 |"), 4)

    def test_sitl_repeat_table_counts_category_changes_and_excludes_infra(self):
        system, before, after = evaluate.SITL_DEV_REPEATS[0]
        first = [dict(result(system, f"dev_{i:04}", outcome), environment="sitl", batch=before)
                 for i, outcome in enumerate(("collision", "success", "success"))]
        repeats = [dict(row, outcome=outcome, batch=after)
                   for row, outcome in zip(first, ("timeout", "success", "infra_error"), strict=True)]
        report = evaluate._sitl_repeat_table(first + repeats)
        self.assertIn(f"| {system} | {before} | {after} | 2 | 1 | 50.0% | [9.5%, 90.5%] |", report)
        ladder = evaluate._table(first + repeats)
        self.assertIn("SITL repeats", ladder)
        self.assertIn("| rgb_clean | 0 | 2 | 1 | 0 | 0 | 1 | 66.7% | [20.8%, 93.9%] | 2 |", ladder)


if __name__ == "__main__":
    unittest.main()
