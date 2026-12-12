import unittest

import numpy as np
import torch

from diffdodge.replay_parity import replay
from diffdodge.sim import DodgeSim, SimCfg


class ReplayParityTest(unittest.TestCase):
    def test_sim_generated_log(self):
        # Use native 60 Hz samples to isolate replay correctness from log resampling.
        sim = DodgeSim(1, SimCfg(ctl_hz=60, substeps=1, a_max_z=3.1, dr=False), device="cpu")
        start = torch.tensor([[3.0, -1.0, 1.5]])
        sim.reset(torch.zeros(1, 1, 8), start, start)
        sim.v = torch.tensor([[0.4, -0.2, 0.3]])
        samples, phases = [], []
        # Distinct commands on all axes, including damping before and after the pulses.
        phases_and_commands = [
            (60, "damp0", (0.1, -0.3, 0.25)), (30, "pulse0", (0.0, 2.0, 0.0)),
            (24, "post0", (0.0, 0.0, 0.0)), (66, "damp2", (-0.2, -0.5, -0.3)),
            (30, "pulse2", (0.0, 0.0, 1.5)), (24, "post2", (0.0, 0.0, 0.0)),
            (67, "damp_end", (0.3, -0.1, -3.1)),
        ]
        with torch.no_grad():
            for count, phase, (east, north, up) in phases_and_commands:
                for _ in range(count):
                    x, y, z = sim.p[0].tolist()
                    vx, vy, vz = sim.v[0].tolist()
                    samples.append([4 + len(samples) * sim.dt, north, east, -up,
                                    y, x, -z, vy, vx, -vz, 0, 0, 0, 14])
                    phases.append(phase)
                    sim.step(torch.tensor([[east, north, up]]))

        result = replay(np.asarray(samples), phases)
        self.assertEqual([row["phase"] for row in result["windows"]], ["pulse0", "pulse2"])
        self.assertEqual(result["skipped"], [])
        self.assertEqual(result["n_windows_over_action_limits"], 1)
        self.assertTrue(result["passes_2s"])
        np.testing.assert_allclose(result["position_rmse_m"], 0, atol=1e-4)
        np.testing.assert_allclose(result["velocity_rmse_m_s"], 0, atol=1e-4)
