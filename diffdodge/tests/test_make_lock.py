from contextlib import redirect_stderr
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from diffdodge.experiment_lock import validate_lock
from diffdodge_ros import eval as sitl_eval
from scripts import make_lock


class ExperimentLockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "worlds" / "manifest.lock"
        self.da2 = self.root / "da2" / "da2_locked.pt"
        self.err = self.root / "err" / "err_model.pt"
        self.lock = self.root / "LOCK.json"
        for path in (self.da2, self.err):
            path.parent.mkdir()
            path.write_bytes(path.name.encode())
        self.err_json = self.err.with_name("err.json")
        self.err_json.write_text("{}")
        self.manifest.parent.mkdir()
        self.manifest.write_text(json.dumps({"test_0000": "fixture"}))
        for name in ("clean_s{}f", "gauss_s{}", "bridge_s{}", "ppo_s{}"):
            for seed in range(3):
                policy = self.root / "ckpt" / name.format(seed)
                policy.mkdir(parents=True)
                (policy / "best.pt").write_bytes(policy.name.encode())
                (policy / "policy.json").write_text(json.dumps(dict(seed=seed, sha256=policy.name)))
        self.generate = ["--data", str(self.root), "--out", str(self.lock)]

    def test_hashes_real_files_for_all_seeds_and_preserves_existing_lock(self):
        make_lock.main(self.generate)
        raw = self.lock.read_bytes()
        lock = json.loads(raw)
        template = json.loads((make_lock.ROOT / "results" / "LOCK.template.json").read_text())
        self.assertEqual(lock.keys(), template.keys())
        self.assertEqual(lock["policy_sha"].keys(), template["policy_sha"].keys())
        self.assertEqual(lock["policy_sha"]["oracle"], lock["policy_sha"]["rgb_clean"])
        self.assertEqual(lock["policy_sha"]["ppo"]["2"], hashlib.sha256(b"ppo_s2").hexdigest())
        self.assertEqual(lock["test_manifest_sha"], hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(lock["da2_sha"], hashlib.sha256(self.da2.read_bytes()).hexdigest())
        self.assertEqual(lock["err_model_sha"], hashlib.sha256(self.err.read_bytes()).hexdigest())
        self.assertEqual(lock["err_json_sha"], hashlib.sha256(self.err_json.read_bytes()).hexdigest())
        self.assertEqual(lock["err_dir"], str(self.err.parent))
        self.assertEqual(lock["bridge_version"], 1)
        self.assertEqual(lock["policy_dirs"]["rgb_bridge"]["2"], str(self.root / "ckpt" / "bridge_s2"))
        self.assertIsNotNone(datetime.fromisoformat(lock["locked_at"]).utcoffset())
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            make_lock.main(self.generate)
        self.assertEqual(self.lock.read_bytes(), raw)

    def test_missing_artifact_keeps_output_absent(self):
        (self.root / "ckpt" / "bridge_s1" / "best.pt").unlink()
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            make_lock.main(self.generate)
        self.assertFalse(self.lock.exists())

    def test_custom_bridge_and_error_directory(self):
        err = self.root / "err_v3w"
        shutil.copytree(self.err.parent, err)
        (err / "err.json").write_text('{"bridge_version": 3}')
        for seed in range(3):
            (self.root / "ckpt" / f"bridge_s{seed}").rename(self.root / "ckpt" / f"bridge3_s{seed}")
        make_lock.main(self.generate + ["--bridge-pattern", "bridge3_s{seed}", "--err-dir", str(err)])
        lock = json.loads(self.lock.read_text())
        self.assertEqual(lock["err_dir"], str(err))
        self.assertEqual(lock["bridge_version"], 3)
        self.assertEqual(lock["policy_dirs"]["rgb_bridge"]["1"], str(self.root / "ckpt" / "bridge3_s1"))
        for field, invalid in (("err_dir", "err_v3w"), ("bridge_version", True),
                               ("err_json_sha", "invalid"), ("policy_dirs", {"rgb_bridge": {}})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                validate_lock(lock | {field: invalid})

    def test_test_batch_requires_flag_valid_lock_and_matching_artifacts(self):
        policy = self.root / "ckpt" / "clean_s0f"
        out = self.root / "out"
        argv = ["--manifest", str(self.manifest), "--split", "test", "--out", str(out),
                "--systems", "oracle", "--policy", f"oracle={policy}", "--da2", str(self.da2), "--dry-run"]
        unseal = argv + ["--unseal-test"]

        def blocked(args, message="sealed"):
            with patch.object(sitl_eval, "_locked_worlds") as load, redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit):
                    sitl_eval.main(args)
            load.assert_not_called()
            self.assertIn(message, error.getvalue())
            self.assertFalse(out.exists())

        with patch.object(sitl_eval, "LOCK_PATH", self.lock):
            blocked(unseal)
            self.lock.write_text("{}")
            blocked(unseal)
            self.lock.unlink()
            make_lock.main(self.generate)
            blocked(argv)
            for path, field in ((self.da2, "da2_sha"), (self.err, "err_model_sha"), (self.err_json, "err_json_sha"),
                                (self.manifest, "test_manifest_sha"), (policy / "best.pt", "policy_sha")):
                with self.subTest(field=field):
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    blocked(unseal, field)
                    path.write_bytes(original)
            alternate_policy, alternate_err = self.root / "copy_policy", self.root / "copy_err"
            shutil.copytree(policy, alternate_policy)
            shutil.copytree(self.err.parent, alternate_err)
            blocked(unseal + ["--err-dir", str(alternate_err)], "err_dir")
            alternate_args = unseal.copy()
            alternate_args[alternate_args.index(f"oracle={policy}")] = f"oracle={alternate_policy}"
            blocked(alternate_args, "policy_dirs")
            lock = json.loads(self.lock.read_text())
            self.lock.write_text(json.dumps(lock | {"bridge_version": 7}))
            blocked(unseal, "bridge_version")
            self.lock.write_text(json.dumps(lock))
            with patch.object(sitl_eval, "_locked_worlds", return_value=[]) as load:
                sitl_eval.main(unseal)
            load.assert_called_once_with(self.manifest, "test", 30, True)
