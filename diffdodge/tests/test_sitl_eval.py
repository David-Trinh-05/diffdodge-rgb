from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import random
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diffdodge import evaluate, worlds
from diffdodge_ros import eval as sitl_eval


class SitlEvalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.manifest = self.root / "manifest.lock"
        self.worlds = [dict(schema="dd-world-v1", world_id=f"dev_{i:04d}", split="dev", seed=200000 + i,
                            start=[1, 0, 1.5], goal=[26, 0, 1.5], obstacles=[]) for i in range(2)]
        (self.root / "dev").mkdir()
        for world in self.worlds:
            (self.root / "dev" / f"{world['world_id']}.json").write_text(worlds.canonical_json(world))
        self.manifest.write_text(json.dumps({w["world_id"]: worlds.sha256_world(w) for w in self.worlds}))
        self.argv = ["--manifest", str(self.manifest), "--split", "dev", "--out", str(self.out),
                     "--seed", "52", "--block-size", "1", "--dry-run"]

    def results(self):
        return list(evaluate._read_results(self.out / "results"))

    def test_dry_run_creates_paired_results_in_seeded_block_order(self):
        sitl_eval.main(self.argv)
        rows = self.results()
        self.assertEqual(len(rows), 2 * len(sitl_eval.SYSTEMS))
        rng = random.Random(52)
        for block, world in enumerate(self.worlds):
            expected = list(sitl_eval.SYSTEMS)
            rng.shuffle(expected)
            ordered = sorted((row for row in rows if row["block"] == block), key=lambda row: row["block_order"])
            self.assertEqual([row["system"] for row in ordered], expected)
            for row in ordered:
                self.assertEqual(row["outcome"], "success")
                self.assertEqual(row["environment"], "sitl")
                self.assertEqual(row["world_seed"], world["seed"])
                self.assertEqual(row["infra_retries"], 0)
                self.assertTrue((self.out / row["run_dir"] / "trace.jsonl").is_file())
        table = self.root / "table.md"
        evaluate.main(["--runs", str(self.out / "results"), "--out", str(table)])
        self.assertIn("rgb_bridge", table.read_text())

    def test_retries_missing_trace_twice_and_preserves_world(self):
        original = sitl_eval._stub_attempt
        attempts = []

        def incomplete(world, run, lock, mode, t_max):
            attempts.append((world["seed"], run.name))
            original(world, run, lock, mode, t_max)
            if run.name != "attempt_2" or world["seed"] == 200001:
                (run / "trace.jsonl").unlink()

        with patch.object(sitl_eval, "_stub_attempt", side_effect=incomplete):
            sitl_eval.main(self.argv + ["--systems", "b1"])
        rows = self.results()
        self.assertEqual([row["outcome"] for row in rows], ["success", "infra_error"])
        self.assertEqual([row["infra_retries"] for row in rows], [2, 2])
        self.assertEqual([len(row["infra_errors"]) for row in rows], [2, 3])
        self.assertEqual(attempts, [(seed, f"attempt_{n}") for seed in (200000, 200001) for n in range(3)])

    def test_mismatched_policy_locks_stop_before_any_trial(self):
        entries = []
        for system in ("oracle", "rgb_clean"):
            ckpt = self.root / system
            ckpt.mkdir()
            (ckpt / "policy.json").write_text(json.dumps({"sha256": system, "seed": 1}))
            entries += ["--policy", f"{system}={ckpt}"]
        with patch.object(sitl_eval, "_stub_attempt") as stub, redirect_stderr(io.StringIO()) as error:
            with self.assertRaises(SystemExit):
                sitl_eval.main(self.argv + entries)
        stub.assert_not_called()
        self.assertIn("policy_sha lock mismatch", error.getvalue())

    def test_scoring_starts_at_t0_uses_true_pose_and_honors_abort(self):
        world = self.worlds[0]
        lock = {"policy_sha": "clean", "da2_sha": None}
        summary = dict(**lock, cmd_mode="accel", lat_p50=0.01, lat_p95=0.02,
                       hz=dict(img=30, policy=15, pub=30), t0_sim=4, safety_abort=False)
        rows = [dict(t_sim=t, p_gt=pose, v=[0, 0, 0], a_cmd=[0, 0, 0], p_ekf=[26, 0, 1.5])
                for t, pose in [(0, [1, 0, 0]), (4, world["start"]), (5, world["goal"]),
                                (5.4, world["goal"]), (7, [26, 0, 0])]]
        (self.root / "trace.jsonl").write_text("\n".join(map(json.dumps, rows)))
        for abort, expected in ((False, "success"), (True, "safety_abort")):
            summary["safety_abort"] = abort
            (self.root / "node_summary.json").write_text(json.dumps(summary))
            result = sitl_eval._score(self.root, world, lock, "accel", 2)
            self.assertEqual(result["outcome"], expected)
            self.assertEqual(result["t_sim"], 2)
            self.assertGreater(result["min_clearance"], 0)
        self.assertEqual(sitl_eval._score(self.root, world, lock, "accel", 0.5)["t_sim"], 0.5)
        summary["t0_sim"] = None
        (self.root / "node_summary.json").write_text(json.dumps(summary))
        early_abort = sitl_eval._score(self.root, world, lock, "accel", 2)
        self.assertEqual((early_abort["outcome"], early_abort["t_sim"]), ("safety_abort", 0))

    def test_failed_start_still_calls_teardown(self):
        args = SimpleNamespace(timeout=1)
        (self.root / "world.json").write_text(json.dumps(dict(start=[1.0, 0.0, 1.5])))
        with patch.object(sitl_eval, "_command",
                          side_effect=[subprocess.CalledProcessError(1, ["up"]), None]) as command:
            with self.assertRaises(subprocess.CalledProcessError):
                sitl_eval._sitl_attempt(args, "b1", self.root, self.root / "world.json", self.root)
        self.assertEqual([Path(call.args[0][1]).name for call in command.call_args_list],
                         ["sitl_up.sh", "sitl_down.sh"])

    def test_real_batch_commands_use_fresh_sitl_and_current_node_flags(self):
        for world in self.worlds:
            (self.root / "dev" / f"{world['world_id']}.sdf").touch()
        policy = self.root / "policy"
        policy.mkdir()
        (policy / "policy.json").write_text(json.dumps(dict(seed=0, sha256="clean")))
        (policy / "best.pt").touch()
        da2 = self.root / "da2.pt"
        da2.write_bytes(b"DA2")

        def fake_command(argv, log, timeout=None):
            if "diffdodge_ros.node" not in argv:
                return
            options = dict(zip(argv[3::2], argv[4::2], strict=True))
            system = options["--system"]
            world = json.loads(Path(options["--world"]).read_text())
            lock = dict(policy_sha="clean" if system == "rgb_clean" else "b1:potential_field",
                        da2_sha=sitl_eval.file_sha256(da2) if system == "rgb_clean" else None)
            self.assertEqual(options["--policy"], str(policy))
            self.assertEqual(options["--da2"], str(da2))
            self.assertNotIn("--log-io", options)
            self.assertEqual(options["--ekf-settle"], "4.0")
            self.assertEqual(options["--t-max"], "5")
            self.assertEqual(timeout, 200)
            sitl_eval._stub_attempt(world, Path(options["--run-dir"]), lock, "acceleration", 5)

        argv = self.argv[:-1] + ["--systems", "b1", "rgb_clean", "--policy", f"rgb_clean={policy}",
                                 "--da2", str(da2), "--t-max", "5", "--ekf-settle", "4"]
        with patch.object(sitl_eval, "_command", side_effect=fake_command) as command:
            sitl_eval.main(argv)
        self.assertEqual(len(command.call_args_list), 12)
        sitl_dirs = set()
        for up, node, down in zip(*[iter(command.call_args_list)] * 3, strict=True):
            up, node, down = (call.args[0] for call in (up, node, down))
            self.assertTrue(up[1].endswith("/sitl_up.sh"))
            self.assertTrue(down[1].endswith("/sitl_down.sh"))
            self.assertEqual(up[up.index("--run-dir") + 1], down[-1])
            sitl_dirs.add(down[-1])
            self.assertEqual("--no-depth-bridge" in up, "rgb_clean" in node)
        self.assertEqual(len(sitl_dirs), 4)
        self.assertTrue(all(row["outcome"] == "success" for row in self.results()))

    def test_smoke_node_uses_ros_environment_and_timeout(self):
        with patch.object(sitl_eval.subprocess, "run") as run:
            sitl_eval._command(["python", "-m", "diffdodge_ros.node", "--t-max", "20"],
                               self.root / "node.log", 200)
        command = run.call_args.args[0]
        for fragment in ("source /opt/ros/jazzy/setup.bash", "source ~/ws_px4/install/setup.bash",
                         "export ROS_DOMAIN_ID=78"):
            self.assertIn(fragment, command[2])
        self.assertEqual(command[4:], ["timeout", "200", "python", "-m", "diffdodge_ros.node", "--t-max", "20"])

    def test_resume_recovers_valid_summary_and_retries_invalid_summary(self):
        argv = self.argv + ["--systems", "b1"]
        sitl_eval.main(argv)
        good, bad = self.results()
        (self.out / "results" / f"{good['run_id']}.json").unlink()
        (self.out / bad["run_dir"] / "node_summary.json").write_text("{")
        with patch.object(sitl_eval, "_stub_attempt", wraps=sitl_eval._stub_attempt) as stub:
            sitl_eval.main(argv + ["--resume"])
        stub.assert_called_once()
        self.assertEqual(stub.call_args.args[0]["world_id"], bad["world_id"])
        recovered, retried = self.results()
        self.assertEqual(recovered["run_dir"], good["run_dir"])
        self.assertEqual(recovered["outcome"], good["outcome"])
        self.assertTrue(retried["run_dir"].endswith("/attempt_1"))

    def test_dev_accepts_da2_base_identity(self):
        sitl_eval.main(self.argv + ["--systems", "rgb_clean", "--da2", "base", "--limit", "1"])
        row, = self.results()
        self.assertEqual(row["da2_sha"], sitl_eval.BASE_SHA)
