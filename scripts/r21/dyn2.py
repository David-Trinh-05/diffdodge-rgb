"""R21: second version of the simulator's motion model, matched to how PX4 1.15 turns an acceleration command into thrust and tilt.

Differences from diffdodge/sim.py (which stays as it is, the sealed sets depend on it); no new fitted number:
  1. lift from tilting: PX4 divides the collective thrust by cos(commanded tilt) and the motors answer kappa = K_z = 1.57 times stronger than PX4
     assumes, so T/m = g + kappa * g * (r - 1) with r = (1 + a_z/g) / cos(commanded tilt); the thrust acts along the real, lagging body axis;
  2. the tilt follows a_xy / g only (MPC_ACC_DECOUPLE default), not a_xy / (g + a_z);
  3. the drone is a rigid body that leans about its centre of mass, 0.24 m above the model's foot (x500 model file). sim.p stays "foot of the level
     drone", so the centre of mass is p + (0, 0, 0.24) and everything else hangs on it:
       camera          com + R (0.33, 0, 0.02)                      (old: p + (0.33, 0, 0.26), not turned)
       scored point    com - R (0, 0, 0.24) = the logged p_gt      (old: p; when the drone leans away from an obstacle its foot swings towards it, 0.12 m at 30 deg)
       rotors          com + R (+-0.174, +-0.174, 0.06), radius 0.14: they reach 0.31-0.39 m sideways, more than the scored 0.30 m sphere.
     In 11 of 99 logged RGB flights the drone was thrown off while p_gt still had 0.31-0.45 m to the obstacle, 9 of them crashed afterwards.
Checked on logged dev flights in thrust_model.py (1). Active only with the environment variable R21_DYN = 2 (motion and camera) or 3 (also foot and rotors).

python -m scripts.r21.dyn2        self-test: level flight equals the old model, tilted flight equals thrust_model.rollout"""
import math, os

import torch

from diffdodge import sim as S

ON, BODY = os.environ.get("R21_DYN", "1") in ("2", "3"), os.environ.get("R21_DYN", "1") == "3"
COM = 0.24
ROTORS, R_ROTOR = torch.tensor([[x, y, 0.06] for x in (0.174, -0.174) for y in (0.174, -0.174)]), 0.1396
M_ROTOR = float(os.environ.get("R21_ROTOR_MARGIN", "0.10"))                                          # added to the rotor radius while training (r_margin > 0); 0 in evaluation
G = S.G
_old = dict(step=S.DodgeSim.step, body_R=S.DodgeSim.body_R, render=S.DodgeSim.render)


def axes(self):
    """Body axes x, y, z [B,3] of the leaning drone, heading 0 (differentiable through the lagged tilt)."""
    z = torch.cat([self.a_act[:, :2], torch.full_like(self.a_act[:, :1], G)], -1); z = z / z.norm(dim=-1, keepdim=True)
    y = torch.linalg.cross(z, torch.tensor([1.0, 0, 0], device=self.dev).expand_as(z)); y = y / y.norm(dim=-1, keepdim=True)
    return torch.linalg.cross(y, z), y, z


def body_clearance(self):
    """-> distance of the scored sphere (around the foot), of the nearest rotor sphere, and the foot itself."""
    x, y, z = axes(self); com = self.p + torch.tensor([0, 0, COM], device=self.dev); foot = com - COM * z; c = ROTORS.to(self.dev)
    q = com[:, None] + c[None, :, :1] * x[:, None] + c[None, :, 1:2] * y[:, None] + c[None, :, 2:] * z[:, None]                                     # [B,4,3]
    d = S.obstacle_sdf(torch.cat([foot[:, None], q], 1).reshape(-1, 3), self.obs.repeat_interleave(5, 0)).reshape(self.B, 5); m = self.cfg.r_margin
    return d[:, 0] - self.cfg.r_drone - m, d[:, 1:].min(1).values - R_ROTOR - (M_ROTOR if m > 0 else 0.0), foot


def step(self, a_cmd):
    """a_act = (lagged a_x, lagged a_y, T/m - g); everything else as DodgeSim.step."""
    c = self.cfg
    if c.planar:
        return _old["step"](self, a_cmd)
    a_cmd = self.clip_action(a_cmd); clears = []; b = torch.arange(self.B, device=self.dev)
    for _ in range(c.substeps):
        self.hist = torch.cat([self.hist[:, 1:], a_cmd[:, None]], 1)
        seen = self.hist[b[:, None], self.L - 1 - self.delay]                                     # [B,3,3]: the whole command as axis j sees it
        cz = seen[:, 2]; r = (1 + cz[:, 2:] / G) * torch.sqrt(1 + (cz[:, :2] ** 2).sum(-1, keepdim=True) / G ** 2)
        goal = torch.cat([self.K[:, :1] * seen[:, 0, :1], self.K[:, 1:2] * seen[:, 1, 1:2], self.K[:, 2:] * G * (r - 1)], -1)
        self.a_act = self.a_act + (self.dt / self.tau).clamp(max=1.0) * (goal - self.a_act)
        if c.dr and c.wind_sigma > 0:
            k = self.dt / c.wind_tc
            self.wind = (1 - k) * self.wind + c.wind_sigma * math.sqrt(2 * k) * self._randn(self.B, 3)
        f = (G + self.a_act[:, 2:]) / torch.sqrt(G ** 2 + (self.a_act[:, :2] ** 2).sum(-1, keepdim=True))    # T/m along the real body axis (a_x, a_y, g)
        acc = torch.cat([self.a_act[:, :2] * f, G * f - G], -1) - self.drag * self.v + self.wind + self.bias
        self.v = self.v + acc * self.dt
        self.p = self.p + self.v * self.dt
        if not BODY:
            clr = S.obstacle_sdf(self.p, self.obs) - c.r_drone - c.r_margin
        else:
            clr, rot, _ = body_clearance(self); self.touch = getattr(self, "touch", torch.zeros(0, device=self.dev, dtype=torch.bool))
            if len(self.touch) != self.B: self.touch = torch.zeros(self.B, device=self.dev, dtype=torch.bool)
            self.touch = self.touch | ((rot.detach() <= 0) & (clr.detach() > 0) & (self.min_clear > 0)); clr = torch.minimum(clr, rot)   # touch: the rotors came first
        if c.z_ceil_train > 0:
            clr = torch.minimum(clr, c.z_ceil_train - self.p[:, 2])
        clears.append(clr)
        self.min_clear = torch.minimum(self.min_clear, clr.detach())
    g = c.grad_decay ** self.dt_ctl
    self.p, self.v, self.a_act = S.grad_decay(self.p, g), S.grad_decay(self.v, g), S.grad_decay(self.a_act, g)
    return torch.stack(clears)


def body_R(self):
    keep = self.a_act
    self.a_act = torch.cat([keep[:, :2], torch.zeros_like(keep[:, 2:])], -1)                       # tilt = a_xy / g
    try:
        return _old["body_R"](self)
    finally:
        self.a_act = keep


@torch.no_grad()
def render(self):
    keep, off = self.p, self.cfg.cam_offset
    if isinstance(off, (int, float)):
        return _old["render"](self)
    self.p, self.cfg.cam_offset = cam(self), (0.0, 0.0, 0.0)
    try:
        return _old["render"](self)
    finally:
        self.p, self.cfg.cam_offset = keep, off


def cam(sim, k=None, R=None, off=None):
    """Camera position for the worlds k (all if None): turned with the body in version 2, fixed offset in version 1."""
    o = torch.as_tensor(sim.cfg.cam_offset if off is None else off, dtype=torch.float32, device=sim.dev); p = sim.p.detach() if k is None else sim.p[k].detach()
    if not ON:
        return p + o
    R = (sim.body_R() if k is None else sim.body_R()[k]) if R is None else R; h = torch.tensor([0, 0, COM], device=sim.dev)
    return p + h + (R @ (o - h)[:, None])[..., 0]


if ON:
    S.DodgeSim.step, S.DodgeSim.body_R, S.DodgeSim.render = step, body_R, render


def main():
    import json
    from types import SimpleNamespace
    import numpy as np
    from scripts.r21 import thrust_model as tm
    cfg = S.SimCfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.load(open("/home/sup/data/diffdodge/ckpt/r19_camz26c38_s0/policy.json"))["sim_cfg"].items()}); cfg.dr = False
    torch.manual_seed(0); B, n = 64, 25; cmd = 12 * torch.rand(n, B, 3) - 6; cmd[..., 2] /= 2; far = torch.zeros(B, 1, S.DodgeSim(1, cfg, "cpu").obs.shape[-1] if hasattr(S.DodgeSim(1, cfg, "cpu"), "obs") else 8)
    from diffdodge.worlds import to_tensor
    import pathlib
    w = json.loads(next(iter(sorted(pathlib.Path("/home/sup/data/diffdodge/worlds_devI/dev").glob("*.json")))).read_text()); o = to_tensor([w]).expand(B, -1, -1); st = torch.tensor([w["start"]] * B, dtype=torch.float32)
    def run(fn, cmd):
        s = S.DodgeSim(B, cfg, "cpu", 0); s.reset(o, st, st + 25)
        for a in cmd: fn(s, a)
        return s
    level = cmd.clone(); level[..., :2] = 0
    a, b = run(_old["step"], level), run(step, level); print("level flight, old against new: max |dv| %.4f m/s" % (a.v - b.v).abs().max())
    s = run(step, cmd); c = s.clip_action(cmd.reshape(-1, 3)).reshape(n, B, 3).permute(1, 0, 2).numpy()                                     # the same commands through the numpy model
    t = (np.arange(tm.H + tm.WARM) - tm.WARM) * tm.DT; N = n * 4
    d = [round(x * 60) for x in cfg.delay_s]; idx = lambda j: ((np.arange(N) - d[j]) // 4)
    pick = lambda j: np.where((np.arange(N) - d[j] >= 0)[None, :, None], c[:, idx(j).clip(0)], 0.0)
    K, tau = np.array(cfg.K), np.array(cfg.tau); act = np.zeros((B, 2)); T = np.full(B, tm.G); v = np.zeros((B, 3))
    for k in range(N):
        for j in (0, 1): act[:, j] += min(tm.DT / tau[j], 1) * (K[j] * pick(j)[:, k, j] - act[:, j])
        z = pick(2)[:, k]; r = (1 + z[:, 2] / tm.G) * np.sqrt(1 + (z[:, :2] ** 2).sum(1) / tm.G ** 2); T += min(tm.DT / tau[2], 1) * (tm.G + K[2] * tm.G * (r - 1) - T)
        f = T / np.sqrt(tm.G ** 2 + (act ** 2).sum(1)); v += (np.c_[act * f[:, None], tm.G * f - tm.G] - cfg.drag * v) * tm.DT
    print("tilted flight, torch against numpy: max |dv| %.4f m/s" % np.abs(s.v.numpy() - v).max(), "| old model differs by (mean z) %+.2f m/s after %.1f s" % ((s.v - run(_old["step"], cmd).v)[:, 2].mean(), n / 15))
    g = cmd.clone().requires_grad_(True); q = run(step, g); (q.p.sum() + q.v.sum()).backward(); print("gradient finite:", bool(torch.isfinite(g.grad).all()), "mean size %.3f" % g.grad.abs().mean())


if __name__ == "__main__":
    main()
