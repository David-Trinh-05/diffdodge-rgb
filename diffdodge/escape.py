"""v6 inference-time deadlock breaker for planar flight (shared by sim evaluation and diffdodge_ros/node.py).

The policy sees one frame and has no memory. With the altitude held it can stop in front of an obstacle that
sits on the straight line to the goal (symmetric deadlock: speed ~0, clearance 0.1-0.3 m, sim dev v6p_s0).
When the horizontal speed stays below `v_stall` for `t_stall` seconds far from the goal, the goal direction
fed to the policy (state[3:5]) is rotated by `angle_deg` towards the more open image half for `t_hold`
seconds. The policy then flies to a side goal, a task it was trained on. Nothing else in the state changes.
"""
import math

import torch

from .depth_proc import obs_to_depth


class Escape:
    def __init__(self, B: int, device, ctl_hz: float = 15.0, v_stall: float = 0.25, t_stall: float = 1.0,
                 t_hold: float = 2.0, angle_deg: float = 70.0, goal_free: float = 1.5, rows=(4, 8), d_cap: float = 8.0):
        self.v_stall, self.goal_free, self.rows, self.d_cap = v_stall, goal_free, rows, d_cap
        self.n_stall_max = int(round(t_stall * ctl_hz))
        self.n_hold_max = int(round(t_hold * ctl_hz))
        self.angle = math.radians(angle_deg)
        self.n_stall = torch.zeros(B, dtype=torch.long, device=device)
        self.n_hold = torch.zeros(B, dtype=torch.long, device=device)
        self.side = torch.zeros(B, device=device)
        self.n_triggers = torch.zeros(B, dtype=torch.long, device=device)

    def side_from_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """+1 = left (+y body, image columns 0..W/2-1) is more open, -1 = right. obs [B,1,12,16]."""
        d = obs_to_depth(obs[:, 0, self.rows[0]:self.rows[1]]).clamp(max=self.d_cap)
        W = d.shape[-1]
        left, right = d[..., : W // 2].mean((-1, -2)), d[..., W // 2:].mean((-1, -2))
        return torch.where(left >= right, 1.0, -1.0)

    def __call__(self, obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        speed = state[:, 0:2].norm(dim=-1)
        dist = state[:, 6] * 10
        stalled = (speed < self.v_stall) & (dist > self.goal_free) & (self.n_hold == 0)
        self.n_stall = torch.where(stalled, self.n_stall + 1, torch.zeros_like(self.n_stall))
        start = self.n_stall >= self.n_stall_max
        if bool(start.any()):
            self.side = torch.where(start, self.side_from_obs(obs), self.side)
            self.n_hold = torch.where(start, torch.full_like(self.n_hold, self.n_hold_max), self.n_hold)
            self.n_stall = torch.where(start, torch.zeros_like(self.n_stall), self.n_stall)
            self.n_triggers = self.n_triggers + start.long()
        active = self.n_hold > 0
        if not bool(active.any()):
            return state
        ang = self.side * self.angle
        c, s = torch.cos(ang), torch.sin(ang)
        gx, gy = state[:, 3], state[:, 4]
        rx, ry = c * gx - s * gy, s * gx + c * gy
        out = state.clone()
        out[:, 3] = torch.where(active, rx, gx)
        out[:, 4] = torch.where(active, ry, gy)
        self.n_hold = (self.n_hold - 1).clamp(min=0)
        return out
