"""Batched differentiable point-mass quadrotor sim with depth rendering (CONTRACT H1/H2).

Control at 15 Hz with 4 physics substeps (60 Hz). Commanded acceleration (ENU, gravity excluded)
goes through a pure delay of `delay` substeps and a first-order lag tau with gain K.
Gradients are attenuated per control step by grad_decay**dt (DiffPhysDrone Table S1: 0.4).
Rendering has no gradient (as in DiffPhysDrone).
"""
import argparse
import math
from dataclasses import dataclass, field

import torch

from .geometry import camera_rays, raycast, raycast_groups, split_by_type, obstacle_sdf

G = 9.81
Z_CEIL = 4.0  # worlds.BOUNDS ceiling: flying above it is a collision in PPO training and sim evaluation


@dataclass
class SimCfg:
    ctl_hz: float = 15.0
    substeps: int = 4
    render_hw: tuple = (48, 64)
    hfov: float = math.pi / 2
    cam_offset: object = 0.10   # float: metres along the (pitched) camera axis, all D1-D6 checkpoints; tuple (x,y,z): body-yaw frame, e.g. 0.33,0,0.02 = Gazebo x500_diffdodge
    a_max_xy: float = 6.0
    a_max_z: float = 3.0
    grad_decay: float = 0.4
    r_drone: float = 0.30
    r_margin: float = 0.0        # v3: extra safety margin used only while training (evaluate() forces 0)
    z_ceil_train: float = 0.0    # v4: >0 adds a ceiling plane at this height to the clearance (training only)
    # nominal actuator model per ENU axis, from D1 PX4 calibration (runs/d1/calib.json, NED x<->ENU y, z flipped)
    # xy: K~1.0, d 85-110 ms, tau 0.09-0.11 s; z: K~1.57, d 45 ms, tau 0.03 s; +~30 ms camera/inference latency
    K: tuple = (1.0, 1.0, 1.5)
    delay_s: tuple = (0.125, 0.125, 0.075)
    tau: tuple = (0.10, 0.10, 0.04)
    drag: float = 0.15
    dr: bool = True
    dr_K: tuple = (0.85, 1.15)
    dr_delay_steps: int = 2
    dr_extra_delay_s: float = 0.0          # extra one-sided latency U(0, this) on all axes (SITL: +50..+120 ms)
    acc_bias: tuple = (0.05, 0.05, 0.15)   # constant per-episode bias (open-loop z drift 0.8 m / 5 s in SITL)
    dr_tau: float = 0.3
    dr_drag: tuple = (0.05, 0.3)
    wind_sigma: float = 0.3
    wind_tc: float = 2.0
    cam_pitch_sigma_deg: float = 2.0
    inflate_thin: bool = True     # see geometry.raycast(min_ang)
    # v6 planar flight: the policy's az is ignored; a PD altitude hold (same law as node.py --planar, 30 Hz)
    # keeps z at the goal height. Every world is feasible at fixed altitude (worlds.corridor_path).
    planar: bool = False
    z_kp: float = 3.0
    z_kd: float = 2.5
    z_hold_hz: float = 30.0


def parse_cam_offset(value):
    try:
        x, y, z = map(float, value.split(","))
        if all(map(math.isfinite, (x, y, z))):
            return x, y, z
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected three finite coordinates X,Y,Z in metres")


def altitude_hold(z_ref, z, vz, kp, kd, a_max_z):
    """v6 planar mode: ENU vertical acceleration command (gravity excluded). Shared with diffdodge_ros/node.py."""
    az = kp * (z_ref - z) - kd * vz
    return az.clamp(-a_max_z, a_max_z) if hasattr(az, "clamp") else max(-a_max_z, min(a_max_z, az))


def grad_decay(x: torch.Tensor, g: float) -> torch.Tensor:
    """Forward identity, backward gradient scaled by g."""
    return g * x + (1 - g) * x.detach()


class DodgeSim:
    def __init__(self, B: int, cfg: SimCfg = SimCfg(), device="cuda", seed: int = 0):
        self.B, self.cfg, self.dev = B, cfg, device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.dt_ctl = 1.0 / cfg.ctl_hz
        self.dt = self.dt_ctl / cfg.substeps
        self.rays = camera_rays(*cfg.render_hw, cfg.hfov, device)  # [R,3] FLU, x=1
        self.yaw = 0.0  # fixed ENU heading for the episode, in radians
        self.L = 24  # substep command history length (up to 0.4 s)

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.dev)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.dev)

    def reset(self, obstacles: torch.Tensor, start: torch.Tensor, goal: torch.Tensor):
        c, B = self.cfg, self.B
        self.obs = obstacles.to(self.dev)
        self.obs_groups = split_by_type(self.obs)
        self.p = start.to(self.dev).clone().float()
        self.goal = goal.to(self.dev).float()
        self.v = torch.zeros(B, 3, device=self.dev)
        self.a_act = torch.zeros(B, 3, device=self.dev)
        self.hist = torch.zeros(B, self.L, 3, device=self.dev)
        self.wind = torch.zeros(B, 3, device=self.dev)
        K0 = torch.tensor(c.K, device=self.dev).expand(B, 3)
        d0 = torch.tensor([round(x / self.dt) for x in c.delay_s], device=self.dev).expand(B, 3)
        tau0 = torch.tensor(c.tau, device=self.dev).expand(B, 3)
        if c.dr:
            lo, hi = c.dr_K
            self.K = K0 * (lo + (hi - lo) * self._rand(B, 3))
            jitter = torch.randint(-c.dr_delay_steps, c.dr_delay_steps + 1, (B, 1), generator=self.gen, device=self.dev)
            extra = (self._rand(B, 1) * c.dr_extra_delay_s / self.dt).round().long()
            self.delay = (d0 + jitter + extra).clamp(0, self.L - 1).long()
            self.tau = tau0 * (1 + c.dr_tau * (2 * self._rand(B, 3) - 1))
            lo, hi = c.dr_drag
            self.drag = lo + (hi - lo) * self._rand(B, 1)
            self.bias = torch.tensor(c.acc_bias, device=self.dev) * (2 * self._rand(B, 3) - 1)
            self.cam_pitch = math.radians(c.cam_pitch_sigma_deg) * self._randn(B)
        else:
            self.K = K0.clone()
            self.delay = d0.clamp(0, self.L - 1).long().clone()
            self.tau = tau0.clone()
            self.drag = torch.full((B, 1), c.drag, device=self.dev)
            self.bias = torch.zeros(B, 3, device=self.dev)
            self.cam_pitch = torch.zeros(B, device=self.dev)
        self.min_clear = torch.full((B,), float("inf"), device=self.dev)
        self.noise_state = None   # AR(1) state of the bridge noise (noise.py)
        self.z_ref = self.goal[:, 2].clone()

    def clip_action(self, a: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        axy = a[:, :2]
        n = axy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        axy = axy * (c.a_max_xy / n).clamp(max=1.0)
        return torch.cat([axy, a[:, 2:].clamp(-c.a_max_z, c.a_max_z)], -1)

    def step(self, a_cmd: torch.Tensor):
        """Advance one control period. Returns per-substep clearance [S,B] (differentiable)."""
        c = self.cfg
        a_cmd = self.clip_action(a_cmd)
        clears = []
        hold_every = max(1, round(c.substeps * c.ctl_hz / c.z_hold_hz))
        for k in range(c.substeps):
            if c.planar:
                if k % hold_every == 0:
                    az = altitude_hold(self.z_ref, self.p[:, 2], self.v[:, 2], c.z_kp, c.z_kd, c.a_max_z)
                a_cmd = torch.cat([a_cmd[:, :2], az[:, None]], -1)
            self.hist = torch.cat([self.hist[:, 1:], a_cmd[:, None]], 1)
            a_del = torch.gather(self.hist, 1, (self.L - 1 - self.delay)[:, None, :]).squeeze(1)
            alpha = (self.dt / self.tau).clamp(max=1.0)
            self.a_act = self.a_act + alpha * (self.K * a_del - self.a_act)
            if c.dr and c.wind_sigma > 0:
                k = self.dt / c.wind_tc
                self.wind = (1 - k) * self.wind + c.wind_sigma * math.sqrt(2 * k) * self._randn(self.B, 3)
            acc = self.a_act - self.drag * self.v + self.wind + self.bias
            self.v = self.v + acc * self.dt
            self.p = self.p + self.v * self.dt
            clr = obstacle_sdf(self.p, self.obs) - c.r_drone - c.r_margin
            if c.z_ceil_train > 0:
                clr = torch.minimum(clr, c.z_ceil_train - self.p[:, 2])
            clears.append(clr)
            self.min_clear = torch.minimum(self.min_clear, clr.detach())
        g = c.grad_decay ** self.dt_ctl
        self.p, self.v, self.a_act = grad_decay(self.p, g), grad_decay(self.v, g), grad_decay(self.a_act, g)
        return torch.stack(clears)

    def body_R(self) -> torch.Tensor:
        """Attitude from thrust direction, heading and camera pitch. [B,3,3] cols = FLU axes."""
        f = self.a_act.detach() + torch.tensor([0.0, 0.0, G], device=self.dev)
        z = f / f.norm(dim=-1, keepdim=True)
        x0 = torch.tensor([math.cos(self.yaw), math.sin(self.yaw), 0.0], device=self.dev).expand_as(z)
        y = torch.linalg.cross(z, x0)
        y = y / y.norm(dim=-1, keepdim=True)
        x = torch.linalg.cross(y, z)
        R = torch.stack([x, y, z], -1)
        cp, sp = torch.cos(self.cam_pitch), torch.sin(self.cam_pitch)
        Ry = torch.zeros(self.B, 3, 3, device=self.dev)
        Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 1, 1], Ry[:, 2, 0], Ry[:, 2, 2] = cp, sp, 1, -sp, cp
        return R @ Ry

    @torch.no_grad()
    def render(self) -> torch.Tensor:
        """z-depth image [B,H,W] in metres (INF on miss / beyond range)."""
        R = self.body_R()
        o = self.p.detach()
        offset = self.cfg.cam_offset
        if isinstance(offset, (int, float)):
            # Older checkpoints stored a scalar along the pitched camera axis.
            o = o + offset * R[:, :, 0]
        elif any(offset):
            x, y, z = offset
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            o = o + o.new_tensor((c * x - s * y, s * x + c * y, z))
        d = torch.einsum("bij,rj->bri", R, self.rays)
        min_ang = 2 * math.tan(self.cfg.hfov / 2) / self.cfg.render_hw[1] if self.cfg.inflate_thin else 0.0  # ray spacing (tan space)
        t = raycast_groups(o, d, self.obs_groups, min_ang=min_ang)  # rays have x=1 in camera frame -> t is z-depth
        H, W = self.cfg.render_hw
        return t.reshape(self.B, H, W)

    def state_vec(self, last_actions: torch.Tensor, a_max: float) -> torch.Tensor:
        """CONTRACT H5 state [B,17]: v, goal_dir, min(dist,10)/10, z, 3 last actions / a_max."""
        to_goal = self.goal - self.p
        dist = to_goal.norm(dim=-1, keepdim=True)
        gd = to_goal / dist.clamp_min(1e-6)
        return torch.cat([self.v, gd.detach(), (dist.clamp(max=10) / 10).detach(), self.p[:, 2:3],
                          last_actions.reshape(self.B, -1) / a_max], -1)


# ----------------------------------------------------------------------------------------------
# Fast GPU world sampler for training (train split only; dev/test come from worlds.py manifests)

def sample_worlds(B: int, gen: torch.Generator, device, density: float = 0.15, thin_frac: float = 0.15,
                  nmax: int = 64, x_range=(3.0, 24.0), y_half: float = 6.0, start_x: float = 1.0, goal_x: float = 26.0):
    """Random obstacle fields [B,nmax,8] plus start/goal [B,3]. Obstacles avoid 1.5 m around start/goal."""
    area = (x_range[1] - x_range[0]) * 2 * y_half
    n = min(nmax, int(round(density * area)))
    r = lambda *s: torch.rand(*s, generator=gen, device=device)
    obs = torch.zeros(B, nmax, 8, device=device)
    kind = r(B, n)
    x = x_range[0] + (x_range[1] - x_range[0]) * r(B, n)
    y = (2 * r(B, n) - 1) * y_half
    is_cyl = kind < 0.6
    is_box = (kind >= 0.6) & (kind < 0.85)
    is_sph = kind >= 0.85
    thin = r(B, n) < thin_frac
    rc = torch.where(thin, 0.05 + 0.05 * r(B, n), 0.12 + 0.33 * r(B, n))
    hc = 4.0 + 2.0 * r(B, n)
    bs = 0.2 + 0.8 * r(B, n, 3) * torch.tensor([1.0, 1.0, 2.5], device=device)  # half sizes
    zs = 0.6 + 2.4 * r(B, n)
    rs = 0.25 + 0.5 * r(B, n)
    obs[:, :n, 0] = torch.where(is_cyl, 1.0, torch.where(is_box, 2.0, 3.0))
    obs[:, :n, 1], obs[:, :n, 2] = x, y
    obs[:, :n, 3] = torch.where(is_cyl, hc / 2, torch.where(is_box, bs[..., 2], zs))
    obs[:, :n, 4] = torch.where(is_cyl, rc, torch.where(is_box, bs[..., 0], rs))
    obs[:, :n, 5] = torch.where(is_cyl, hc / 2, torch.where(is_box, bs[..., 1], 0.0))
    obs[:, :n, 6] = torch.where(is_box, bs[..., 2], 0.0)
    obs[:, :n, 7] = torch.where(is_box, math.pi * r(B, n), 0.0)
    start = torch.stack([torch.full((B,), start_x, device=device), 0.6 * (2 * r(B) - 1), 1.2 + 0.6 * r(B)], -1)
    goal = torch.stack([torch.full((B,), goal_x, device=device), 2.0 * (2 * r(B) - 1), 1.2 + 0.6 * r(B)], -1)
    # clear 1.5 m (+ obstacle size) around start/goal
    keep = torch.ones(B, nmax, dtype=torch.bool, device=device)
    for q in (start, goal):
        dxy = (obs[..., 1:3] - q[:, None, :2]).norm(dim=-1) - obs[..., 4]
        keep &= dxy > 1.5
    obs[~keep] = 0.0
    return obs, start, goal
