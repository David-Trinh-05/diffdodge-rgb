"""B1 potential-field policy for pooled optical-axis depth and ENU state."""

import torch
from torch import nn


class PotentialField(nn.Module):
    """B1 policy with configurable k_att, k_rep, d0, and v_cruise."""

    def __init__(self, cfg=None):
        super().__init__()
        cfg = {} if cfg is None else cfg
        self.k_att = float(cfg.get("k_att", 1.0))
        self.k_rep = float(cfg.get("k_rep", 1.0))
        self.d0 = float(cfg.get("d0", 4.0))
        self.v_cruise = float(cfg.get("v_cruise", 3.0))
        # Spring back into the same altitude band the learned policies are trained in (loss_box z 0.8-2.5 m).
        # Without it B1 is pushed up by obstacles below the optical axis and flies over the 4 m field (test 1).
        self.k_band = float(cfg.get("k_band", 0.0))  # 0 = B1 as evaluated on test 1
        self.z_band = tuple(cfg.get("z_band", (0.8, 2.5)))
        if self.d0 <= 0:
            raise ValueError("d0 must be positive")

        # Each pooled cell spans 20 pixels in the H2 camera. Image right/down
        # correspond to negative FLU y/z with the camera facing along +x.
        u = 20 * torch.arange(16, dtype=torch.float32) + 9.5
        v = 20 * torch.arange(12, dtype=torch.float32) + 9.5
        y, z = (159.5 - u) / 160, (119.5 - v) / 160
        zz, yy = torch.meshgrid(z, y, indexing="ij")
        rays = torch.stack((torch.ones_like(yy), yy, zz), dim=-1)
        self.register_buffer("rays", rays / rays.norm(dim=-1, keepdim=True), persistent=False)

    def act(self, depth_obs, state):
        """Return [B, 3] acceleration for [B, 1, 12, 16] depth and [B, 17] state."""
        distance = 3 / (depth_obs[:, 0] + 0.6)
        weights = torch.where(distance < self.d0,
                              self.k_rep * (distance.reciprocal() - 1 / self.d0) / distance.square(),
                              0.0)
        repulsion = (weights[..., None] * self.rays.to(depth_obs)).sum(dim=(1, 2))
        acceleration = self.k_att * (self.v_cruise * state[:, 3:6] - state[:, :3]) - repulsion
        z = state[:, 7]
        lo, hi = self.z_band
        acceleration[:, 2] += self.k_band * ((lo - z).clamp_min(0) - (z - hi).clamp_min(0))
        xy = acceleration[:, :2]
        xy = xy * (6 / xy.norm(dim=1, keepdim=True).clamp_min(6))
        return torch.cat((xy, acceleration[:, 2:3].clamp(-3, 3)), dim=1)


class FollowGap(nn.Module):
    """B2 reactive follow-the-gap: steer to the clearest horizon column near the goal bearing, hold altitude.

    Defaults tuned on sim dev only (2026-11-30, 19 configs): 62/100 vs B1 4/100."""

    def __init__(self, cfg=None):
        super().__init__()
        cfg = {} if cfg is None else cfg
        self.v_cruise = float(cfg.get("v_cruise", 2.0))
        self.d_safe = float(cfg.get("d_safe", 5.0))      # clearance (m) treated as fully free
        self.w_goal = float(cfg.get("w_goal", 1.0))      # metres of clearance traded per radian off the goal bearing
        self.k_v = float(cfg.get("k_v", 6.0))
        self.r_safe = float(cfg.get("r_safe", 0.4))      # drone radius 0.3 m + margin
        self.k_z = float(cfg.get("k_z", 2.0))
        self.z_ref = float(cfg.get("z_ref", 1.5))
        self.rows = tuple(cfg.get("rows", (4, 8)))         # horizon rows: rows below see the ground in Gazebo
        u = 20 * torch.arange(16, dtype=torch.float32) + 9.5
        self.register_buffer("bearing", torch.atan((159.5 - u) / 160), persistent=False)  # +left (FLU y)

    def act(self, depth_obs, state):
        depth = 3 / (depth_obs[:, 0, self.rows[0]:self.rows[1]] + 0.6)        # [B,rows,16] metres
        d = depth.amin(1)                                                     # [B,16] nearest per column
        bearing = self.bearing.to(depth_obs)
        # heading j is blocked by column k when k lies within the half-angle a body of radius r_safe subtends at d_k
        sep = (bearing[:, None] - bearing[None, :]).abs()                     # [16 headings, 16 columns]
        blocks = sep[None] < torch.atan(self.r_safe / d)[:, None, :]
        col = torch.where(blocks, d[:, None, :], torch.full_like(blocks, 1e3, dtype=d.dtype)).amin(-1)
        goal = torch.atan2(state[:, 4], state[:, 3])                          # camera faces +x ENU (yaw fixed)
        score = col.clamp(max=self.d_safe) - self.w_goal * (bearing[None] - goal[:, None]).abs()
        best = score.argmax(1)
        goal_col = (bearing[None] - goal[:, None]).abs().argmin(1)
        goal_free = col.gather(1, goal_col[:, None])[:, 0] >= self.d_safe
        heading = torch.where(goal_free, goal.clamp(-0.8, 0.8), bearing[best])
        free = col.gather(1, best[:, None])[:, 0]
        speed = self.v_cruise * (free / self.d_safe).clamp(0.2, 1.0)
        v_des = torch.stack((speed * torch.cos(heading), speed * torch.sin(heading)), -1)
        a_xy = self.k_v * (v_des - state[:, :2])
        a_xy = a_xy * (6 / a_xy.norm(dim=1, keepdim=True).clamp_min(6))
        a_z = (self.k_z * (self.z_ref - state[:, 7]) - self.k_v * state[:, 2]).clamp(-3, 3)
        return torch.cat((a_xy, a_z[:, None]), 1)


# system name -> (policy_sha recorded in results, class); both run on the same depth grid as the policies
BASELINES = {"b1": ("b1:potential_field", PotentialField), "b2": ("b2:follow_gap", FollowGap)}
