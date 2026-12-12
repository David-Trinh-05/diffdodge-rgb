import math
import unittest

import torch

from diffdodge.policy import Actor
from diffdodge.sim import SimCfg
from diffdodge.train_ppo import PPO, TrainingEnv, gae


class PPOTests(unittest.TestCase):
    def test_gae_bootstraps_timeout_without_crossing_reset(self):
        reward = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
        value = torch.tensor([[4., 4., 4.], [3., 3., 3.]])
        next_value = torch.tensor([[17., 19., 3.], [20., 20., 20.]])
        terminal = torch.tensor([[False, True, False], [True, True, True]])
        timeout = torch.tensor([[True, False, False], [False, False, False]])
        adv, returns = gae(reward, value, next_value, terminal, timeout, gamma=0.5, lam=0.8)
        torch.testing.assert_close(returns, torch.tensor([[9.5, 1., 2.1], [2., 2., 2.]]))
        torch.testing.assert_close(adv, returns - value)

    def test_two_cpu_updates_with_partial_resets(self):
        torch.manual_seed(11)
        cfg = SimCfg(render_hw=(12, 16))
        env = TrainingEnv(2, cfg, "cpu", seed=11, episode_s=3 / cfg.ctl_hz)
        self.assertTrue(env.sim.cfg.dr)
        field = torch.zeros(1, 2, 128, 40, dtype=torch.float16)
        field[:, 0] = 1
        pool = dict(obs=torch.zeros(1, 64, 8), start=torch.tensor([[1., 0., 1.5]]),
                    goal=torch.tensor([[26., 0., 1.5]]), guide=field, w=1.)
        pools = [pool]
        env.reset(pools, 2.)
        env.step(torch.zeros(2, 3), 2.)
        env.reset(pools, 2., torch.tensor([1]))
        old_gain = env.sim.K.clone()
        ppo = PPO(env, rollout=3, epochs=2)
        initial_log_std = ppo.ac.log_std.detach().clone()
        for _ in range(2):
            self.assertTrue(all(math.isfinite(v) for v in ppo.update(pools, 2.).values()))
        self.assertEqual(ppo.transitions, 12)
        self.assertEqual(env.steps.tolist(), [1, 0])
        self.assertFalse(torch.equal(env.sim.K, old_gain))
        self.assertFalse(torch.equal(ppo.ac.log_std, initial_log_std))
        self.assertFalse(env.sim.p.requires_grad)
        actor = Actor()
        actor.load_state_dict(ppo.ac.actor.state_dict())
        depth, state = env.observe()
        with torch.no_grad():
            distribution, _ = ppo.ac(depth, state)
            torch.testing.assert_close(actor(depth, state), distribution.mean * actor.a_scale)


if __name__ == "__main__":
    unittest.main()
