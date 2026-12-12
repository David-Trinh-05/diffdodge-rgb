import math
import unittest

import torch

from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.geometry import camera_rays, raycast, raycast_groups, obstacle_sdf
from diffdodge.sim import DodgeSim, SimCfg, sample_worlds, grad_decay
from diffdodge.policy import Actor
from diffdodge.losses import bptt_loss
from diffdodge.train_bptt import rollout, evaluate


def one(typ, p, s, yaw=0.0, n=4):
    o = torch.zeros(1, n, 8)
    o[0, 0] = torch.tensor([typ, *p, *s, yaw])
    return o


class TestDepthProc(unittest.TestCase):
    def test_values_and_masks(self):
        d = torch.full((1, 240, 320), 5.0)
        d[0, :20, :20] = float("nan")       # whole cell NaN -> +Inf -> 20 m
        d[0, 20:40, :20] = 0.1               # too close -> 0.3
        d[0, 40, 40] = 2.0                   # single near pixel dominates its cell (min-pool)
        d[0, 60:80, 0:20] = float("-inf")
        o = depth_proc(d, 20)
        self.assertEqual(tuple(o.shape), (1, 1, 12, 16))
        self.assertAlmostEqual(float(o[0, 0, 0, 0]), 3 / 20 - 0.6, places=5)
        self.assertAlmostEqual(float(o[0, 0, 1, 0]), 3 / 0.3 - 0.6, places=4)
        self.assertAlmostEqual(float(o[0, 0, 2, 2]), 3 / 2 - 0.6, places=5)
        self.assertAlmostEqual(float(o[0, 0, 3, 0]), 3 / 0.3 - 0.6, places=4)
        self.assertAlmostEqual(float(o[0, 0, 5, 5]), 3 / 5 - 0.6, places=5)
        self.assertTrue(torch.allclose(obs_to_depth(o)[0, 0, 5, 5], torch.tensor(5.0)))


class TestRaycast(unittest.TestCase):
    def setUp(self):
        self.rays = camera_rays(48, 64)

    def centre_t(self, obs, o=(0.0, 0.0, 1.5), ground=False):
        d = torch.tensor([[1.0, 0.0, 0.0]])[None]
        return float(raycast(torch.tensor([o]), d, obs, ground=ground)[0, 0])

    def test_cylinder(self):
        self.assertAlmostEqual(self.centre_t(one(1, (8, 0, 2), (0.15, 2, 0))), 7.85, places=4)
        self.assertEqual(self.centre_t(one(1, (8, 0.5, 2), (0.15, 2, 0))), float("inf"))
        # above the cap -> miss
        self.assertEqual(self.centre_t(one(1, (8, 0, 0.5), (0.15, 0.5, 0))), float("inf"))

    def test_box_yaw(self):
        self.assertAlmostEqual(self.centre_t(one(2, (5, 0, 1.5), (0.5, 0.5, 1.0))), 4.5, places=4)
        t = self.centre_t(one(2, (5, 0, 1.5), (0.5, 0.5, 1.0), yaw=math.pi / 4))
        self.assertAlmostEqual(t, 5 - 0.5 * math.sqrt(2), places=4)

    def test_sphere_ground(self):
        self.assertAlmostEqual(self.centre_t(one(3, (6, 0, 1.5), (1.0, 0, 0))), 5.0, places=4)
        d = torch.tensor([[[1.0, 0.0, -0.5]]])
        t = raycast(torch.tensor([[0.0, 0.0, 1.5]]), d, torch.zeros(1, 4, 8))
        self.assertAlmostEqual(float(t[0, 0]), 3.0, places=4)

    def test_zdepth_offaxis(self):
        # Legacy scalar offset for a flat wall at x=4.
        obs = one(2, (4.5, 0, 1.5), (0.5, 50, 50))
        sim = DodgeSim(1, SimCfg(dr=False, cam_offset=0.10), "cpu")
        sim.reset(obs, torch.tensor([[0.0, 0.0, 1.5]]), torch.tensor([[20.0, 0, 1.5]]))
        img = sim.render()[:, :24]          # rows above the horizon (lower rays see the ground first)
        fin = img[torch.isfinite(img)]
        self.assertTrue(torch.allclose(fin, torch.full_like(fin, 3.9), atol=1e-3))

    def test_zero_camera_offset_matches_centered_raycast_bit_exact(self):
        self.assertEqual(SimCfg().cam_offset, 0.10)   # default keeps D1-D6 render
        cfg = SimCfg(dr=True, render_hw=(12, 16), inflate_thin=False, cam_offset=(0.0, 0.0, 0.0))
        sim = DodgeSim(1, cfg, "cpu")
        start = torch.tensor([[0.0, 0.0, 1.5]])
        sim.reset(one(1, (4, 0, 2), (0.4, 2, 0)), start, start)
        sim.a_act[:] = torch.tensor([2.0, -1.0, 0.5])
        rotation = sim.body_R()
        rays = torch.einsum("bij,rj->bri", rotation, sim.rays)
        expected = raycast_groups(sim.p + 0.0 * rotation[:, :, 0], rays, sim.obs_groups)
        self.assertTrue(torch.equal(sim.render().flatten(1), expected))
        cfg.cam_offset = 0.10
        legacy = raycast_groups(sim.p + 0.10 * rotation[:, :, 0], rays, sim.obs_groups)
        self.assertTrue(torch.equal(sim.render().flatten(1), legacy))

    def test_camera_offset_reduces_wall_depth_and_leaves_collision_unchanged(self):
        start = torch.tensor([[0.0, 0.0, 1.5]])
        for yaw, obs in ((0.0, one(2, (4.5, 0, 1.5), (0.5, 50, 50))),
                         (math.pi / 2, one(2, (0, 4.5, 1.5), (50, 0.5, 50)))):
            with self.subTest(yaw=yaw):
                cfg = SimCfg(dr=False, render_hw=(1, 1), cam_offset=(0.0, 0.0, 0.0))
                sim = DodgeSim(1, cfg, "cpu")
                sim.reset(obs, start, start)
                sim.yaw = yaw
                before = sim.render().item()
                centered_clearance = sim.step(torch.zeros_like(start))
                cfg.cam_offset = (0.33, 0.0, 0.02)
                after = sim.render().item()
                self.assertAlmostEqual(before, 4.0, places=6)
                self.assertAlmostEqual(before - after, 0.33, places=6)
                self.assertTrue(torch.equal(centered_clearance, sim.step(torch.zeros_like(start))))

    def test_thin_pillar_visibility(self):
        """Documents whether r=0.05 m pillars survive the 64x48 grid (K2 risk) at 3 m and 8 m."""
        res = {}
        for hw, infl in (((48, 64), False), ((96, 128), False), ((48, 64), True)):
            for dist in (3.0, 8.0, 12.0):
                vis = 0
                for dy in torch.linspace(-0.3, 0.3, 13).tolist():
                    obs = one(1, (dist + 0.1, dy, 2.0), (0.05, 2.0, 0))
                    sim = DodgeSim(1, SimCfg(dr=False, render_hw=hw, inflate_thin=infl), "cpu")
                    sim.reset(obs, torch.tensor([[0.0, 0.0, 1.5]]), torch.tensor([[20.0, 0, 1.5]]))
                    g = depth_proc(sim.render(), hw[0] // 12)
                    vis += int((obs_to_depth(g)[..., :6, :] < dist + 0.2).any())   # above horizon only
                res[(hw, infl, dist)] = round(vis / 13, 2)
        print("thin-pillar visibility", res)
        self.assertEqual(res[((48, 64), False, 3.0)], 1.0)
        for dist in (3.0, 8.0, 12.0):
            self.assertEqual(res[((48, 64), True, dist)], 1.0)


class TestSDF(unittest.TestCase):
    def test_sdf_and_grad(self):
        obs = one(1, (5, 0, 2), (0.2, 2, 0))
        p = torch.tensor([[5.0, 1.0, 1.5]], requires_grad=True)
        d = obstacle_sdf(p, obs)
        self.assertAlmostEqual(float(d), 0.8, places=4)
        d.sum().backward()
        self.assertGreater(float(p.grad[0, 1]), 0.99)
        box = one(2, (0, 0, 1), (1, 1, 1), yaw=0.3)
        self.assertAlmostEqual(float(obstacle_sdf(torch.tensor([[0.0, 0, 1]]), box)), -1.0, places=4)
        self.assertAlmostEqual(float(obstacle_sdf(torch.tensor([[0.0, 0, 3]]), box)), 1.0, places=4)


class TestDynamics(unittest.TestCase):
    def test_delay_and_lag(self):
        cfg = SimCfg(dr=False, delay_s=(0.05, 0.05, 0.05), tau=(0.07, 0.07, 0.07), K=(1.0, 1.0, 1.0))
        sim = DodgeSim(1, cfg, "cpu")
        sim.reset(torch.zeros(1, 4, 8), torch.tensor([[0.0, 0, 1.5]]), torch.tensor([[20.0, 0, 1.5]]))
        d = round(0.05 / sim.dt)
        sim.cfg.substeps = 1
        acts = []
        for k in range(12):
            sim.step(torch.tensor([[2.0, 0, 0]]))
            acts.append(float(sim.a_act[0, 0]))
        self.assertEqual(acts[d - 1], 0.0)
        self.assertGreater(acts[d], 0.0)
        self.assertLess(acts[-1], 2.0)

    def test_grad_decay_identity(self):
        x = torch.tensor([3.0], requires_grad=True)
        y = grad_decay(x, 0.5)
        self.assertEqual(float(y), 3.0)
        y.backward()
        self.assertAlmostEqual(float(x.grad), 0.5)

    def test_gradient_reaches_old_actions(self):
        torch.manual_seed(0)
        cfg = SimCfg(dr=False)
        sim = DodgeSim(2, cfg, "cpu")
        obs = one(1, (4, 0, 2), (0.3, 2, 0)).repeat(2, 1, 1)
        sim.reset(obs, torch.tensor([[0.0, 0, 1.5]] * 2), torch.tensor([[20.0, 0, 1.5]] * 2))
        a0 = torch.tensor([[2.0, 0.0, 0.0]] * 2, requires_grad=True)
        clr = [sim.step(a0)]
        for _ in range(10):
            clr.append(sim.step(torch.tensor([[2.0, 0, 0]] * 2)))
        clr = torch.cat(clr, 0)
        clr[-1].sum().backward()
        self.assertTrue(torch.isfinite(a0.grad).all())
        self.assertGreater(float(a0.grad.abs().sum()), 0.0)


class TestTrainSmoke(unittest.TestCase):
    def test_rollout_loss_backward_eval(self):
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(1)
        obs, s, gl = sample_worlds(4, g, "cpu")
        self.assertEqual(tuple(obs.shape), (4, 64, 8))
        sim = DodgeSim(4, SimCfg(), "cpu")
        sim.reset(obs, s, gl)
        pol = Actor()
        r = rollout(sim, pol, 12, 3.0)
        loss, parts = bptt_loss(r["v"], r["tv"], r["clr"], r["a"], r["p"], 15.0, 4)
        loss.backward()
        gsum = sum(float(p.grad.abs().sum()) for p in pol.parameters() if p.grad is not None)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(gsum, 0.0)
        ev = evaluate(pol, obs, s, gl, "cpu", t_max=1.0)
        self.assertEqual(len(ev["outcomes"]), 4)


if __name__ == "__main__":
    unittest.main()
