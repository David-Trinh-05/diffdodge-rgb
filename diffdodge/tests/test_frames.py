import math
import unittest

from diffdodge.frames import enu_ned, enu_yaw_to_ned, local_ned_to_world_enu


class FrameTest(unittest.TestCase):
    def test_basis_and_round_trip(self):
        self.assertEqual(enu_ned((1, 0, 0)), (0, 1, 0))
        self.assertEqual(enu_ned((0, 1, 0)), (1, 0, 0))
        self.assertEqual(enu_ned((0, 0, 1)), (0, 0, -1))
        self.assertEqual(enu_ned(enu_ned((2, -3, 5))), (2, -3, 5))

    def test_spawn_origin(self):
        origin = (4.0, -2.0, 0.0)
        self.assertEqual(local_ned_to_world_enu((0, 0, 0), origin), origin)
        self.assertEqual(local_ned_to_world_enu((1, 3, -1.5), origin), (7.0, -1.0, 1.5))

    def test_yaw(self):
        self.assertAlmostEqual(enu_yaw_to_ned(0), math.pi / 2)
        self.assertAlmostEqual(enu_yaw_to_ned(math.pi / 2), 0)
        self.assertAlmostEqual(enu_yaw_to_ned(math.pi), -math.pi / 2)
