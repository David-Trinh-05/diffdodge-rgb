from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from diffdodge import eval_sim
from diffdodge.da2.infer import file_sha256
from diffdodge.evaluate import validate_result
from diffdodge.policy import Actor
from diffdodge.train_bptt import sha256_state


class SimEvalTests(unittest.TestCase):
    def test_seal_checked_before_loading_files(self):
        args = ["--policy", "missing", "--pool", "missing.pt", "--split", "test",
                "--system", "ppo", "--train-seed", "0", "--out", "missing"]
        with redirect_stderr(StringIO()) as stderr, patch.object(eval_sim.torch, "load") as load:
            with self.assertRaises(SystemExit):
                eval_sim.main(args)
            load.assert_not_called()
            self.assertIn("--unseal", stderr.getvalue())
        with redirect_stderr(StringIO()) as stderr, patch.object(
                eval_sim.torch, "load", side_effect=FileNotFoundError("pool fixture missing")) as load:
            with self.assertRaises(SystemExit):
                eval_sim.main([*args, "--unseal"])
            load.assert_called_once()
            self.assertIn("pool fixture missing", stderr.getvalue())

    def test_dev_label_cannot_open_a_test_pool(self):
        with self.assertRaisesRegex(ValueError, "does not match --split dev"):
            eval_sim.pool_ids({"ids": ["test_0000"]}, "dev")

    def test_eval_writes_one_locked_result_per_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actor = Actor()
            with torch.no_grad():
                for param in actor.parameters():
                    param.zero_()
            torch.save(actor.state_dict(), root / "best.pt")
            meta = dict(schema="dd-policy-v1", a_max=[6., 3.], dt=1 / 15, pool=1, render_hw=[12, 16],
                        sha256=sha256_state(actor.state_dict()), seed=3, transitions=12, wall_s=4)
            (root / "policy.json").write_text(json.dumps(meta))
            (root / "log.jsonl").write_text('{"u":1,"dev_rate":0.9,"t":1,"transitions":6}\n')
            ids = ["dev_0000", "dev_0001"]
            start = torch.tensor([[1., 0., 1.5], [1., 0., 1.5]])
            torch.save(dict(ids=ids, obstacles=torch.zeros(2, 64, 8), start=start,
                            goal=torch.tensor([[1., 0., 1.5], [26., 0., 1.5]])), root / "dev_pool.pt")
            manifest = root / "manifest.lock"
            manifest.write_text(json.dumps(dict.fromkeys(ids, "fixture")))
            out = root / "results"
            eval_sim.main(["--policy", str(root), "--pool", str(root / "dev_pool.pt"), "--split", "dev",
                           "--system", "ppo", "--train-seed", "3", "--out", str(out), "--device", "cpu",
                           "--noise", "gauss", "--gauss-sigma", "0.15"])
            rows = [validate_result(json.loads(file.read_text())) for file in sorted(out.glob("*.json"))]
            self.assertEqual([r["world_id"] for r in rows], ids)
            self.assertEqual([r["world_seed"] for r in rows], [200000, 200001])
            self.assertEqual([r["outcome"] for r in rows], ["success", "timeout"])
            for row in rows:
                self.assertEqual((row["environment"], row["system"], row["train_seed"]), ("sim", "ppo", 3))
                self.assertEqual(row["manifest_sha"], file_sha256(manifest))
                self.assertEqual(row["policy_sha"], meta["sha256"])
                self.assertLess(row["path_len"], 1e-4)
                self.assertAlmostEqual(row["min_clearance"], 1.4)
                self.assertEqual(row["config"]["noise"]["kind"], "gauss")
                self.assertEqual(row["training"]["transitions_to_80"], 6)
            self.assertAlmostEqual(rows[0]["t_sim"], 5 / 15)
            self.assertEqual(rows[1]["t_sim"], 20)

            baseline = root / "baseline"
            eval_sim.main(["--policy", str(root), "--pool", str(root / "dev_pool.pt"), "--split", "dev",
                           "--system", "b1", "--train-seed", "0", "--out", str(baseline)])
            row = validate_result(json.loads((baseline / "dev_0001__b1__s0.json").read_text()))
            self.assertEqual(row["policy_sha"], "b1:potential_field")
            self.assertEqual(row["outcome"], "success")
            self.assertEqual(row["training"], {})
            self.assertGreater(row["path_len"], 24)


if __name__ == "__main__":
    unittest.main()
