import math
import unittest

import torch

from diffdodge.baseline import FollowGap, PotentialField


class PotentialFieldTests(unittest.TestCase):
    def test_obstacle_on_left_accelerates_right(self):
        state = torch.zeros(1, 17)
        state[:, 3] = 1
        depth = torch.full((1, 1, 12, 16), -0.45)
        depth[0, 0, 5, 7] = 3 / 0.8 - 0.6
        command = PotentialField({}).act(depth, state)
        self.assertLess(command[0, 1].item(), 0)
        self.assertLess(command[0, 0].item(), 3)

    def test_empty_depth_steers_for_goal(self):
        state = torch.zeros(2, 17)
        state[0, :6] = torch.tensor([0.0, 0.2, 0.0, 0.6, 0.8, 0.0])
        state[1, :6] = torch.tensor([2.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        depth = torch.full((2, 1, 12, 16), -0.45)
        command = PotentialField().act(depth, state)
        torch.testing.assert_close(command, torch.tensor([[1.8, 2.2, 0.0], [1.0, 0.0, 0.0]]))

    def test_acceleration_limits(self):
        state = torch.zeros(1, 17)
        state[0, 3:6] = torch.tensor([1.0, 1.0, -1.0]) / math.sqrt(3)
        depth = torch.full((1, 1, 12, 16), -0.45)
        command = PotentialField({"v_cruise": 20}).act(depth, state)
        self.assertAlmostEqual(command[0, :2].norm().item(), 6, places=5)
        self.assertEqual(command[0, 2].item(), -3)


class FollowGapTests(unittest.TestCase):
    def _state(self):
        state = torch.zeros(1, 17)
        state[0, 3], state[0, 7] = 1.0, 1.5  # goal straight ahead, at z_ref
        return state

    def test_free_path_flies_to_goal_and_holds_altitude(self):
        command = FollowGap().act(torch.full((1, 1, 12, 16), -0.45), self._state())
        self.assertGreater(command[0, 0].item(), 0)
        self.assertAlmostEqual(command[0, 1].item(), 0, places=5)
        self.assertAlmostEqual(command[0, 2].item(), 0, places=5)

    def test_wall_ahead_with_gap_on_left_turns_left(self):
        depth = torch.full((1, 1, 12, 16), 3 / 1.5 - 0.6)  # everything at 1.5 m ...
        depth[0, 0, :, :3] = -0.45                         # ... except the left edge, which is open
        command = FollowGap().act(depth, self._state())
        self.assertGreater(command[0, 1].item(), 0)


if __name__ == "__main__":
    unittest.main()
