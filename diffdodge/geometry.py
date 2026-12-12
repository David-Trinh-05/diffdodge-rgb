"""Analytic ray-cast (no grad) and differentiable signed distance for the obstacle set.

Obstacle tensor rows follow CONTRACT H4: [type, p0, p1, p2, s0, s1, s2, yaw],
type 0 = empty, 1 = vertical capped cylinder, 2 = yaw-rotated box, 3 = sphere.
Ray/box slab and ray/sphere formulas are the standard ones (cf. DiffAero, BSD-3).
"""
import math
import torch

INF = float("inf")
FAR = 1e3


def camera_rays(h: int, w: int, hfov: float = math.pi / 2, device="cpu") -> torch.Tensor:
    """Unnormalised FLU rays with x = 1, so ray parameter t equals z-depth. [h*w, 3]."""
    f = (w / 2) / math.tan(hfov / 2)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    v, u = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    d = torch.stack([torch.ones_like(u), -(u - cx) / f, -(v - cy) / f], -1)
    return d.reshape(-1, 3)


def _yaw_rot(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return c, s


@torch.no_grad()
def raycast(o: torch.Tensor, d: torch.Tensor, obs: torch.Tensor, ground: bool = True, min_ang: float = 0.0) -> torch.Tensor:
    """o [B,3] origins, d [B,R,3] directions (any length), obs [B,N,8] -> t [B,R] (INF on miss).

    min_ang > 0 inflates thin cylinders to radius >= 0.6*dist*min_ang (dist = horizontal range to the axis) so a
    pillar always spans at least one ray column, matching what a 320 px camera + min-pool sees (test_sim).
    """
    B, R, _ = d.shape
    typ = obs[..., 0]
    t_best = torch.full((B, R), INF, device=d.device)
    O = o[:, None, None, :]           # B,1,1,3
    D = d[:, :, None, :]              # B,R,1,3
    P = obs[:, None, :, 1:4]          # B,1,N,3
    s0, s1, s2, yaw = (obs[:, None, :, k] for k in (4, 5, 6, 7))
    oc = O - P                        # B,1,N,3

    # sphere
    m = (typ == 3)[:, None, :]
    if m.any():
        a = (D * D).sum(-1)
        b = 2 * (D * oc).sum(-1)
        c = (oc * oc).sum(-1) - s0 ** 2
        disc = b * b - 4 * a * c
        sq = disc.clamp_min(0).sqrt()
        t1 = (-b - sq) / (2 * a)
        t2 = (-b + sq) / (2 * a)
        t = torch.where(t1 > 1e-4, t1, t2)
        ok = m & (disc >= 0) & (t > 1e-4)
        t_best = torch.minimum(t_best, torch.where(ok, t, torch.full_like(t, INF)).min(-1).values)

    # vertical capped cylinder (side + caps), centre P, radius s0, half-height s1
    m = (typ == 1)[:, None, :]
    if m.any():
        if min_ang > 0:
            rng = oc[..., :2].norm(dim=-1)
            s0 = torch.where(typ[:, None, :] == 1, torch.maximum(s0, 0.6 * rng * min_ang), s0)
        dx, dy, dz = D[..., 0], D[..., 1], D[..., 2]
        ox, oy, oz = oc[..., 0], oc[..., 1], oc[..., 2]
        a = dx * dx + dy * dy
        b = 2 * (dx * ox + dy * oy)
        c = ox * ox + oy * oy - s0 ** 2
        disc = b * b - 4 * a * c
        sq = disc.clamp_min(0).sqrt()
        a_safe = a.clamp_min(1e-9)
        t1 = (-b - sq) / (2 * a_safe)
        t2 = (-b + sq) / (2 * a_safe)
        best = torch.full_like(t1, INF)
        for t in (t1, t2):
            z = oz + t * dz
            ok = m & (disc >= 0) & (a > 1e-9) & (t > 1e-4) & (z.abs() <= s1)
            best = torch.minimum(best, torch.where(ok, t, torch.full_like(t, INF)))
        for zc in (s1, -s1):  # caps
            dz_safe = torch.where(dz.abs() < 1e-9, torch.full_like(dz, 1e-9), dz)
            t = (zc - oz) / dz_safe
            x, y = ox + t * dx, oy + t * dy
            ok = m & (t > 1e-4) & (x * x + y * y <= s0 ** 2)
            best = torch.minimum(best, torch.where(ok, t, torch.full_like(t, INF)))
        t_best = torch.minimum(t_best, best.min(-1).values)

    # yaw-rotated box, half extents (s0, s1, s2): slab test in local frame
    m = (typ == 2)[:, None, :]
    if m.any():
        c, s = _yaw_rot(yaw)
        lox = c * oc[..., 0] + s * oc[..., 1]
        loy = -s * oc[..., 0] + c * oc[..., 1]
        ldx = c * D[..., 0] + s * D[..., 1]
        ldy = -s * D[..., 0] + c * D[..., 1]
        lo = torch.stack([lox, loy, oc[..., 2].expand_as(lox)], -1)
        ld = torch.stack([ldx, ldy, D[..., 2].expand_as(ldx)], -1)
        half = torch.stack([s0, s1, s2], -1)
        ld_safe = torch.where(ld.abs() < 1e-9, torch.full_like(ld, 1e-9), ld)
        ta = (-half - lo) / ld_safe
        tb = (half - lo) / ld_safe
        tmin = torch.minimum(ta, tb).max(-1).values
        tmax = torch.maximum(ta, tb).min(-1).values
        t = torch.where(tmin > 1e-4, tmin, tmax)
        ok = m & (tmax >= tmin) & (t > 1e-4)
        t_best = torch.minimum(t_best, torch.where(ok, t, torch.full_like(t, INF)).min(-1).values)

    if ground:
        dz = d[..., 2]
        t = -o[:, None, 2] / torch.where(dz.abs() < 1e-9, torch.full_like(dz, -1e-9), dz)
        t_best = torch.minimum(t_best, torch.where((dz < 0) & (t > 1e-4), t, torch.full_like(t, INF)))
    return t_best


def obstacle_sdf(p: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Differentiable signed distance from points p [B,3] to the nearest obstacle (ground excluded). [B]."""
    typ = obs[..., 0]
    P = obs[..., 1:4]
    s0, s1, s2, yaw = obs[..., 4], obs[..., 5], obs[..., 6], obs[..., 7]
    q = p[:, None, :] - P                                   # B,N,3
    # sphere
    d_sph = q.norm(dim=-1) - s0
    # capped cylinder
    dxy = (q[..., :2].pow(2).sum(-1) + 1e-12).sqrt() - s0
    dz = q[..., 2].abs() - s1
    w = torch.stack([dxy, dz], -1)
    d_cyl = (w.clamp_min(0).pow(2).sum(-1) + 1e-12).sqrt() * (w.max(-1).values > 0) + w.max(-1).values.clamp_max(0)
    # box
    c, s = torch.cos(yaw), torch.sin(yaw)
    lx = c * q[..., 0] + s * q[..., 1]
    ly = -s * q[..., 0] + c * q[..., 1]
    lq = torch.stack([lx, ly, q[..., 2]], -1).abs() - torch.stack([s0, s1, s2], -1)
    d_box = (lq.clamp_min(0).pow(2).sum(-1) + 1e-12).sqrt() * (lq.max(-1).values > 0) + lq.max(-1).values.clamp_max(0)
    d = torch.where(typ == 1, d_cyl, torch.where(typ == 2, d_box, torch.where(typ == 3, d_sph, torch.full_like(d_sph, FAR))))
    return d.min(-1).values


def _ray_sph(O, D, g, min_ang: float):
    oc = O - g[:, None, :, 1:4]
    s0 = g[:, None, :, 4]
    a = (D * D).sum(-1)
    b = 2 * (D * oc).sum(-1)
    c = (oc * oc).sum(-1) - s0 ** 2
    disc = b * b - 4 * a * c
    sq = disc.clamp_min(0).sqrt()
    t1 = (-b - sq) / (2 * a)
    t2 = (-b + sq) / (2 * a)
    t = torch.where(t1 > 1e-4, t1, t2)
    ok = (g[:, None, :, 0] == 3) & (disc >= 0) & (t > 1e-4)
    return torch.where(ok, t, torch.full_like(t, INF)).amin(-1)


def _ray_cyl(O, D, g, min_ang: float):
    oc = O - g[:, None, :, 1:4]
    s0, s1 = g[:, None, :, 4], g[:, None, :, 5]
    if min_ang > 0:
        s0 = torch.maximum(s0, 0.6 * oc[..., :2].norm(dim=-1) * min_ang)
    m = g[:, None, :, 0] == 1
    dx, dy, dz = D[..., 0], D[..., 1], D[..., 2]
    ox, oy, oz = oc[..., 0], oc[..., 1], oc[..., 2]
    a = (dx * dx + dy * dy).clamp_min(1e-9)
    b = 2 * (dx * ox + dy * oy)
    c = ox * ox + oy * oy - s0 ** 2
    disc = b * b - 4 * a * c
    sq = disc.clamp_min(0).sqrt()
    t1 = (-b - sq) / (2 * a)
    t2 = (-b + sq) / (2 * a)
    inf = torch.full_like(t1, INF)
    best = torch.where(m & (disc >= 0) & (t1 > 1e-4) & ((oz + t1 * dz).abs() <= s1), t1, inf)
    best = torch.minimum(best, torch.where(m & (disc >= 0) & (t2 > 1e-4) & ((oz + t2 * dz).abs() <= s1), t2, inf))
    dz_safe = torch.where(dz.abs() < 1e-9, torch.full_like(dz, 1e-9), dz)
    for zc in (1.0, -1.0):
        t = (zc * s1 - oz) / dz_safe
        x, y = ox + t * dx, oy + t * dy
        best = torch.minimum(best, torch.where(m & (t > 1e-4) & (x * x + y * y <= s0 ** 2), t, inf))
    return best.amin(-1)


def _ray_box(O, D, g, min_ang: float):
    oc = O - g[:, None, :, 1:4]
    s0, s1, s2, yaw = g[:, None, :, 4], g[:, None, :, 5], g[:, None, :, 6], g[:, None, :, 7]
    c, s = torch.cos(yaw), torch.sin(yaw)
    lo = torch.stack([c * oc[..., 0] + s * oc[..., 1], -s * oc[..., 0] + c * oc[..., 1], oc[..., 2] + 0 * c], -1)
    ld = torch.stack([c * D[..., 0] + s * D[..., 1], -s * D[..., 0] + c * D[..., 1], D[..., 2] + 0 * c], -1)
    half = torch.stack([s0, s1, s2], -1)
    ld = torch.where(ld.abs() < 1e-9, torch.full_like(ld, 1e-9), ld)
    ta = (-half - lo) / ld
    tb = (half - lo) / ld
    tmin = torch.minimum(ta, tb).amax(-1)
    tmax = torch.maximum(ta, tb).amin(-1)
    t = torch.where(tmin > 1e-4, tmin, tmax)
    ok = (g[:, None, :, 0] == 2) & (tmax >= tmin) & (t > 1e-4)
    return torch.where(ok, t, torch.full_like(t, INF)).amin(-1)


_RAY = {1: _ray_cyl, 2: _ray_box, 3: _ray_sph}
_COMPILED = {}


def _ray_fn(k):
    if k not in _COMPILED:
        try:
            _COMPILED[k] = torch.compile(_RAY[k], dynamic=True)
        except Exception:
            _COMPILED[k] = _RAY[k]
    return _COMPILED[k]


def split_by_type(obs: torch.Tensor):
    """Compact obstacles per type so each ray-cast kernel only touches its own rows. -> list of (k, [B,Nk,8])."""
    groups = []
    for k in (1, 2, 3):
        mask = obs[..., 0] == k
        nk = int(mask.sum(-1).max())
        if nk == 0:
            continue
        order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :nk]
        g = torch.gather(obs, 1, order[..., None].expand(-1, -1, obs.shape[-1])).clone()
        g[..., 0] = torch.where(g[..., 0] == k, g[..., 0], torch.zeros_like(g[..., 0]))
        groups.append((k, g))
    return groups


COMPILE = True


@torch.no_grad()
def raycast_groups(o, d, groups, ground=True, min_ang=0.0):
    O, D = o[:, None, None, :], d[:, :, None, :]
    t = torch.full(d.shape[:2], INF, device=d.device)
    for k, g in groups:
        f = _ray_fn(k) if (COMPILE and d.is_cuda) else _RAY[k]
        t = torch.minimum(t, f(O, D, g, float(min_ang)))
    if ground:
        dz = d[..., 2]
        tg = -o[:, None, 2] / torch.where(dz.abs() < 1e-9, torch.full_like(dz, -1e-9), dz)
        t = torch.minimum(t, torch.where((dz < 0) & (tg > 1e-4), tg, torch.full_like(tg, INF)))
    return t
