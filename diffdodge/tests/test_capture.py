import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from diffdodge import capture, worlds
from diffdodge.evaluate import _obstacle_distance


class CaptureTests(unittest.TestCase):
    def test_pose_sampling(self):
        world = worlds.generate(110000, "train", "normal", "medium")
        poses = capture.sample_poses(world, 20, seed=8)
        self.assertEqual(poses, capture.sample_poses(world, 20, seed=8))
        for i, pose in enumerate(poses):
            x, y, z, roll, pitch, yaw = pose
            self.assertTrue(0.8 <= z <= 2.5)
            np.testing.assert_array_less(abs(np.rad2deg([roll, pitch, yaw])), [10, 10, 20])
            if i < 10:
                self.assertTrue(1 <= x <= 26 and abs(y) <= 2)
            else:
                distance = min(_obstacle_distance(capture._camera_xyz(pose), o)
                               for o in world["obstacles"])
                self.assertTrue(0.5 <= distance <= 5.0)

    def test_write_frame(self):
        from PIL import Image

        world = worlds._layout("calib-board", 0)
        rgb = np.full((240, 320, 3), [3, 42, 199], dtype=np.uint8)
        depth = np.full((240, 320), 2.0)
        depth[0, 0] = np.inf
        K = [[160, 0, 159.5], [0, 160, 119.5], [0, 0, 1]]
        pose = (*world["start"], 0, 0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "000000"
            capture.write_frame(path, world, pose, 123, K, rgb, depth)
            with Image.open(path / "rgb.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved), rgb)
            measured = np.load(path / "depth.npy", allow_pickle=False)
            self.assertEqual(measured.dtype, np.float32)
            np.testing.assert_array_equal(measured, depth)
            meta = json.loads((path / "meta.json").read_text())
            self.assertEqual(meta["stamp"], 123)
            self.assertEqual(meta["K"], K)
            self.assertEqual(meta["pose"], [1.1, 0, 1.5, 0, 0, 0])
            self.assertEqual(meta["world_id"], "calib-board")
            self.assertEqual(meta["split"], "calib")
            with self.assertRaises(FileExistsError):
                capture.write_frame(path, world, pose, 124, K, rgb, depth)


if __name__ == "__main__":
    unittest.main()
