import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from diffdodge import worlds


class WorldTests(unittest.TestCase):
    def test_deterministic_hash(self):
        first, second = (worlds.generate(200003, "dev", "normal", "medium") for _ in range(2))
        self.assertEqual(worlds.sha256_world(first), worlds.sha256_world(second))
        self.assertEqual(first["world_id"], "dev_0003")
        self.assertEqual(worlds.canonical_json({"z": 1.23456, "a": -0.00001}), '{"a":0.0,"z":1.2346}')

    def test_splits_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "dev", "test"):
                worlds.main(["--split", split, "--n", "40", "--out", tmp])
            self.assertEqual(worlds.check_overlap(root), [])
            lock = json.loads((root / "manifest.lock").read_text())
            self.assertEqual(len(lock), 120)
            for file in root.glob("*/*.json"):
                world = json.loads(file.read_text())
                self.assertEqual(lock[world["world_id"]], worlds.sha256_world(world))
                self.assertTrue(file.with_suffix(".sdf").exists())
            train_id = "train_normal_medium_0000"
            duplicate = json.loads((root / "train" / f"{train_id}.json").read_text())
            duplicate.update(world_id="test_duplicate", split="test")
            (root / "test/test_duplicate.json").write_text(worlds.canonical_json(duplicate))
            self.assertIn(("test_duplicate", train_id), worlds.check_overlap(root))

    def test_train_namespaces(self):
        cases = [
            ("normal", "sparse", 100000), ("normal", "medium", 110000),
            ("thin", "medium", 120000), ("thin", "sparse", 130000),
            ("ood", "sparse", 140000), ("ood", "medium", 150000), ("ood", "dense", 160000),
        ]
        expected = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for family, density, base in cases:
                worlds.main(["--split", "train", "--family", family, "--density", density,
                             "--n", "2", "--out", tmp])
                for offset in range(2):
                    expected[f"train_{family}_{density}_{offset:04d}"] = base + offset
            actual = {p.stem: json.loads(p.read_text())["seed"] for p in (root / "train").glob("*.json")}
            self.assertEqual(actual, expected)
            self.assertEqual(set(json.loads((root / "manifest.lock").read_text())), set(expected))
        with self.assertRaises(ValueError):
            worlds.generate(110000, "train", "normal", "sparse")

    def test_eval_worlds_keep_locked_hashes(self):
        cases = {
            "dev": (200000, "3637a812ca4341a2d3b28ded5fc893742c27e2c96af60f72b5cdf9a532ea4048"),
            "test": (300000, "9f86233bbd06dbf435ed31764a4f44f7203fa1b2e477b80685da4a93c26e34f5"),
            "ood": (400000, "1c401f5d50603a46f2b24d5517deeaeef8d12312d5a7156294a8a3d3a7b96818"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, (seed, _) in cases.items():
                args = ["--density", "dense"] if split == "ood" else []
                worlds.main(["--split", split, "--out", tmp, *args])
                world = json.loads((root / split / f"{split}_0000.json").read_text())
                self.assertEqual(world["seed"], seed)
            lock = json.loads((root / "manifest.lock").read_text())
            self.assertEqual(lock, {f"{split}_0000": digest for split, (_, digest) in cases.items()})
            worlds.main(["--split", "train", "--out", tmp])
            with_train = json.loads((root / "manifest.lock").read_text())
            self.assertEqual({key: with_train[key] for key in lock}, lock)

    def test_corridor_and_endpoint_exclusion(self):
        for i, (family, density) in enumerate(zip(worlds.FAMILIES, worlds.DENSITIES)):
            world = worlds.generate(200000 + i, "dev", family, density)
            path = np.asarray(worlds.corridor_path(world))
            np.testing.assert_allclose(path[[0, -1]], [world["start"], world["goal"]])
            np.testing.assert_allclose(np.linalg.norm(np.diff(path, axis=0), axis=1), 0.2)
            for obstacle in world["obstacles"]:
                for x, y, _ in (world["start"], world["goal"]):
                    self.assertGreaterEqual(worlds._footprint_distance(obstacle, x, y), 1.5)
        world["obstacles"] = [dict(type="box", c=[14, 0, 2], size=[1, 12, 4], yaw=0)]
        self.assertEqual(worlds.corridor_path(world), [])

    def test_tensor(self):
        world = worlds._layout("one-pillar", 23)
        world["obstacles"] += [
            dict(type="box", c=[4, 2, 1], size=[2, 4, 2], yaw=0.5),
            dict(type="sph", c=[7, 2, 3], r=0.6),
        ]
        tensor = worlds.to_tensor([world, world])
        self.assertEqual(tuple(tensor.shape), (2, 64, 8))
        np.testing.assert_allclose(tensor[0, :3], [
            [1, 8, 0, 2, 0.15, 2, 0, 0],
            [2, 4, 2, 1, 1, 2, 1, 0.5],
            [3, 7, 2, 3, 0.6, 0, 0, 0],
        ])
        self.assertFalse(tensor[:, 3:].any())

    def test_thin_family(self):
        for seed in range(200000, 200010):
            obstacles = worlds.generate(seed, "dev", "thin", "medium")["obstacles"]
            thin = sum(o["type"] == "cyl" and 0.05 <= o["r"] <= 0.10 for o in obstacles)
            self.assertGreaterEqual(thin / len(obstacles), 0.4)

    def test_calibration_layouts(self):
        pillar = worlds._layout("one-pillar", 23)
        self.assertEqual(pillar["obstacles"][0]["xy"], [8.0, 0.0])
        self.assertEqual(pillar["obstacles"][0]["r"], 0.15)
        board = worlds._layout("calib-board", 0)
        box = board["obstacles"][0]
        self.assertAlmostEqual(box["c"][0] - box["size"][0] / 2 - board["start"][0] - 0.1, 2.0)
        self.assertEqual(box["size"][1:], [2.0, 2.0])
        thin = worlds._layout("thin-test", 0)
        np.testing.assert_allclose([o["xy"][0] - 1.1 for o in thin["obstacles"]], [3, 8])

    @unittest.skipUnless(shutil.which("gz"), "gz unavailable")
    def test_sdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            tests = [worlds._layout(name, 0) for name in worlds.LAYOUTS]
            tests.append(worlds.generate(400000, "ood", "ood", "dense"))
            for world in tests:
                with self.subTest(world=world["world_id"]):
                    sdf = worlds.to_sdf(world)
                    self.assertEqual(ET.fromstring(sdf).find("world").attrib["name"], "dd")
                    file = Path(tmp) / "dd.sdf"
                    file.write_text(sdf)
                    result = subprocess.run(["gz", "sdf", "-k", str(file)], capture_output=True,
                                            text=True, check=False)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
