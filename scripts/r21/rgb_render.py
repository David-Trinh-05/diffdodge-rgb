"""R21 pilot: RGB rendering of DiffDodge worlds in PyTorch, matched to the Gazebo camera.

Gazebo worlds here are flat-coloured primitives, one directional sun with shadows, a grey ground plane and a constant
background, so ray casting gives the same picture. Geometry is exact (Gazebo drops everything beyond a 20 m range, not
z-depth). The shade of a pixel is a small MLP of (material, sun term, view and half-vector angles) fitted once on static
Gazebo captures (fit_shade.py).

render(...) returns uint8 RGB [B,240,320,3] and z-depth [B,240,320] for camera poses (origin, rotation FLU->world).
No gradient (like the depth renderer of diffdodge/sim.py).
"""
import math

import torch

H, W, FAR = 240, 320, 20.0
SUN = torch.tensor([-0.001, -0.625, 0.78]); SUN = SUN / SUN.norm()      # direction TO the light (worlds.to_sdf)
N_MAT, GROUND, SKY = 8, 8, 9                                            # 0..7 obstacle colours, 8 ground, 9 background
NB = 33                                                                 # diffuse table bins over [0, 1]


def rays(h=H, w=W, hfov=math.pi / 2, ss=1, device="cpu"):
    """FLU pixel-centre rays with x = 1 (t = z-depth); ss x ss sub-samples per pixel. [h*w*ss*ss, 3]"""
    hh, ww = h * ss, w * ss
    f = (ww / 2) / math.tan(hfov / 2)
    v, u = torch.meshgrid(torch.arange(hh, device=device, dtype=torch.float32),
                          torch.arange(ww, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack([torch.ones_like(u), -(u + 0.5 - ww / 2) / f, -(v + 0.5 - hh / 2) / f], -1).reshape(-1, 3)


def _inf(x):
    return torch.full_like(x, float("inf"))


def group(obs):
    """obs [B,N,8] -> [(type, rows [B,Nk,8], index of each row in obs [B,Nk])], so a kernel only sees its own type."""
    out = []
    for k in (1, 2, 3):
        mask = obs[..., 0] == k
        nk = int(mask.sum(-1).max())
        if nk:
            order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :nk]
            g = torch.gather(obs, 1, order[..., None].expand(-1, -1, 8)).clone()
            g[..., 0] = torch.where(g[..., 0] == k, g[..., 0], torch.zeros_like(g[..., 0]))
            out.append((k, g, order))
    return out


def _t_group(k, o, d, g, tmin):
    """o, d [B,R,3], g [B,Nk,8] of one type -> t [B,R,Nk] of the first hit beyond tmin (inf = miss)."""
    oc = o[:, :, None, :] - g[:, None, :, 1:4]
    D = d[:, :, None, :]
    s0, s1, s2, yaw = (g[:, None, :, i] for i in (4, 5, 6, 7))
    m = g[:, None, :, 0] == k
    inf = _inf(oc[..., 0])
    if k == 1:                                                          # capped vertical cylinder
        a = (D[..., 0] ** 2 + D[..., 1] ** 2).clamp_min(1e-9)
        b = D[..., 0] * oc[..., 0] + D[..., 1] * oc[..., 1]
        disc = b * b - a * (oc[..., 0] ** 2 + oc[..., 1] ** 2 - s0 ** 2)
        sq = disc.clamp_min(0).sqrt()
        hit = m & (disc >= 0)
        t = inf
        for sg in (-1.0, 1.0):
            tt = (-b + sg * sq) / a
            t = torch.minimum(t, torch.where(hit & (tt > tmin) & ((oc[..., 2] + tt * D[..., 2]).abs() <= s1), tt, inf))
        dz = torch.where(D[..., 2].abs() < 1e-9, torch.full_like(D[..., 2], 1e-9), D[..., 2])
        for sg in (1.0, -1.0):
            tt = (sg * s1 - oc[..., 2]) / dz
            x, y = oc[..., 0] + tt * D[..., 0], oc[..., 1] + tt * D[..., 1]
            t = torch.minimum(t, torch.where(m & (tt > tmin) & (x * x + y * y <= s0 ** 2), tt, inf))
        return t
    if k == 2:                                                          # yaw-rotated box, slab test
        c, s = torch.cos(yaw), torch.sin(yaw)
        t0, t1 = _inf(inf) * -1, inf
        for oo, dd, h in ((c * oc[..., 0] + s * oc[..., 1], c * D[..., 0] + s * D[..., 1], s0),
                          (-s * oc[..., 0] + c * oc[..., 1], -s * D[..., 0] + c * D[..., 1], s1),
                          (oc[..., 2], D[..., 2], s2)):
            dd = torch.where(dd.abs() < 1e-9, torch.full_like(dd, 1e-9), dd)
            ta, tb = (-h - oo) / dd, (h - oo) / dd
            t0, t1 = torch.maximum(t0, torch.minimum(ta, tb)), torch.minimum(t1, torch.maximum(ta, tb))
        tt = torch.where(t0 > tmin, t0, t1)
        return torch.where(m & (t1 >= t0) & (tt > tmin), tt, inf)
    a = (D * D).sum(-1); b = (D * oc).sum(-1)                           # sphere
    disc = b * b - a * ((oc * oc).sum(-1) - s0 ** 2)
    sq = disc.clamp_min(0).sqrt()
    t = inf
    for sg in (-1.0, 1.0):
        tt = (-b + sg * sq) / a
        t = torch.minimum(t, torch.where(m & (disc >= 0) & (tt > tmin), tt, inf))
    return t


_FN = {}


def _kernel(k):
    """Per-type kernel returning (t, argmin), compiled on first use."""
    if k not in _FN:
        def f(o, d, g, tmin, k=k):
            return _t_group(k, o, d, g, tmin).min(-1)
        _FN[k] = torch.compile(f, dynamic=True) if torch.cuda.is_available() else f
    return _FN[k]


def _first(o, d, groups, tmin):
    """First hit over all groups -> t [B,R], obstacle index [B,R]."""
    best, idx = None, None
    for k, g, order in groups:
        t, j = _kernel(k)(o, d, g, tmin)
        i = torch.gather(order, 1, j)
        if best is None:
            best, idx = t, i
        else:
            idx = torch.where(t < best, i, idx); best = torch.minimum(best, t)
    if best is None:
        best, idx = _inf(d[..., 0]), torch.zeros(d.shape[:2], dtype=torch.long, device=d.device)
    return best, idx


def _normals(p, d, idx, obs):
    """Outward normal at hit points p [B,R,3] on obstacle idx [B,R]."""
    ob = torch.gather(obs, 1, idx[..., None].expand(-1, -1, 8))
    q = p - ob[..., 1:4]
    typ, s0, s1, s2, yaw = ob[..., 0], ob[..., 4], ob[..., 5], ob[..., 6], ob[..., 7]
    z = torch.zeros_like(s0)
    r = q[..., :2].norm(dim=-1).clamp_min(1e-9)
    side = torch.stack([q[..., 0] / r, q[..., 1] / r, z], -1)
    cap = torch.stack([z, z, torch.sign(q[..., 2])], -1)
    n_cyl = torch.where(((q[..., 2].abs() - s1).abs() < 1e-3)[..., None] & (r < s0 - 1e-4)[..., None], cap, side)
    c, s = torch.cos(yaw), torch.sin(yaw)
    l = torch.stack([c * q[..., 0] + s * q[..., 1], -s * q[..., 0] + c * q[..., 1], q[..., 2]], -1)
    k = (l.abs() - torch.stack([s0, s1, s2], -1)).argmax(-1)
    ln = torch.nn.functional.one_hot(k, 3).float() * torch.sign(l)
    n_box = torch.stack([c * ln[..., 0] - s * ln[..., 1], s * ln[..., 0] + c * ln[..., 1], ln[..., 2]], -1)
    n_sph = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    n = torch.where((typ == 1)[..., None], n_cyl, torch.where((typ == 2)[..., None], n_box, n_sph))
    return n


def _hit(oo, d, t_o, idx, obs, sun):
    """Ground plane, 20 m range cut, normals and the view/half-vector cosines of the first hit."""
    tg = -oo[..., 2] / torch.where(d[..., 2].abs() < 1e-9, torch.full_like(d[..., 2], -1e-9), d[..., 2])
    tg = torch.where((d[..., 2] < 0) & (tg > 1e-4), tg, _inf(tg))
    ground = tg < t_o
    t = torch.minimum(t_o, tg)
    dn = d.norm(dim=-1)
    sky = ~(t * dn <= FAR)
    p = oo + torch.where(sky, torch.zeros_like(t), t)[..., None] * d
    n = _normals(p, d, idx, obs)
    n = torch.where(ground[..., None], torch.stack([torch.zeros_like(t), torch.zeros_like(t), torch.ones_like(t)], -1), n)
    v = -d / dn[..., None]
    h = v + sun; h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ang = torch.stack([(n * sun).sum(-1).clamp(0, 1), (n * v).sum(-1).clamp(0, 1), (n * h).sum(-1).clamp(0, 1), (v * h).sum(-1).clamp(0, 1)], -1)
    return torch.where(sky, _inf(t), t), ground, sky, p + 2e-3 * n, ang


def _light(ts, ang, idx, mat, ground, sky):
    m = torch.gather(mat, 1, idx)
    m = torch.where(ground, torch.full_like(m, GROUND), m)
    m = torch.where(sky, torch.full_like(m, SKY), m)
    return m, torch.cat([torch.where(torch.isfinite(ts), torch.zeros_like(ts), ang[..., 0])[..., None], ang[..., 1:]], -1)


def _jit(name, f):
    if name not in _FN:
        _FN[name] = torch.compile(f, dynamic=True) if torch.cuda.is_available() else f
    return _FN[name]


@torch.no_grad()
def gbuffer(o, R, obs, mat, ss=1):
    """o [B,3] camera origins, R [B,3,3] columns = FLU axes, obs [B,N,8], mat [B,N] colour index.
    -> z-depth [B,P] (inf beyond FAR), material [B,P], [n.l x visible, n.v, n.h, v.h] [B,P,4] in [0,1]."""
    d = torch.einsum("bij,rj->bri", R, rays(ss=ss, device=o.device))
    oo = o[:, None, :].expand_as(d)
    groups = group(obs)
    sun = SUN.to(o.device)
    t_o, idx = _first(oo, d, groups, 1e-4)
    t, ground, sky, q, ang = _jit("hit", _hit)(oo, d, t_o, idx, obs, sun)
    ts, _ = _first(q, sun.expand_as(q), groups, 1e-3)                    # shadow rays
    m, x = _jit("light", _light)(ts, ang, idx, mat, ground, sky)
    return t, m, x


class Shade(torch.nn.Module):
    """(material, [n.l x visible, n.v, n.h, v.h]) -> RGB 0..255. Grazing-angle features matter: DA2 fine-tuned on
    Gazebo reads the scale of an empty scene from the specular falloff of the ground near the horizon."""
    def __init__(self, k=64):
        super().__init__()
        self.emb = torch.nn.Embedding(10, 12)
        self.net = torch.nn.Sequential(torch.nn.Linear(23, k), torch.nn.SiLU(), torch.nn.Linear(k, k), torch.nn.SiLU(),
                                       torch.nn.Linear(k, k), torch.nn.SiLU(), torch.nn.Linear(k, 3))

    def forward(self, m, x):
        nl, nv, nh, vh = x.unbind(-1)
        f = torch.stack([nl, nv, nh, vh, (nl > 0).float(), nv.sqrt(), (nv + 0.01).log() / 4, (1 - nv) ** 5, (1 - vh) ** 5,
                         nh ** 8, (1 - nh).clamp_min(0).sqrt()], -1)
        return self.net(torch.cat([self.emb(m), f], -1)) * 64 + 110


_SHADE = {}


def _paint(shade, m, x):
    """Shade MLP in half precision, compiled once per network (it dominated the frame time)."""
    if id(shade) not in _SHADE:
        def f(m, x):
            with torch.autocast("cuda", dtype=torch.float16):
                c = shade(m, x)
            return torch.where((m == SKY)[..., None], torch.full_like(c, 218.0), c)
        _SHADE[id(shade)] = torch.compile(f, dynamic=True)
    return _SHADE[id(shade)](m, x)


@torch.no_grad()
def render(o, R, obs, mat, shade, ss=1):
    B = o.shape[0]
    t, m, x = gbuffer(o, R, obs, mat, ss)
    c = _paint(shade, m, x).float()
    rgb = c.reshape(B, H, ss, W, ss, 3).mean((2, 4)) if ss > 1 else c.reshape(B, H, W, 3)
    if ss > 1:
        t = t.reshape(B, H, ss, W, ss)[:, :, ss // 2, :, ss // 2]
    return rgb.round().clamp(0, 255).to(torch.uint8), t.reshape(B, H, W)


@torch.no_grad()
def depth_only(o, R, obs):
    """z-depth [B,240,320] with the same 20 m range cut."""
    d = torch.einsum("bij,rj->bri", R, rays(device=o.device))
    oo = o[:, None, :].expand_as(d)
    t, _ = _first(oo, d, group(obs), 1e-4)
    tg = -oo[..., 2] / torch.where(d[..., 2].abs() < 1e-9, torch.full_like(d[..., 2], -1e-9), d[..., 2])
    t = torch.minimum(t, torch.where((d[..., 2] < 0) & (tg > 1e-4), tg, _inf(tg)))
    return torch.where(t * d.norm(dim=-1) <= FAR, t, _inf(t)).reshape(len(o), H, W)


def rpy_R(roll, pitch, yaw):
    """Rotation FLU->ENU, Z-Y-X order (Gazebo pose). Tensors [B] -> [B,3,3]."""
    cr, sr, cp, sp, cy, sy = roll.cos(), roll.sin(), pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin()
    return torch.stack([torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                        torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                        torch.stack([-sp, cp * sr, cp * cr], -1)], -2)


def mats(worlds, nmax=64):
    out = torch.zeros(len(worlds), nmax, dtype=torch.long)
    for i, w in enumerate(worlds):
        for j, ob in enumerate(w["obstacles"]):
            out[i, j] = ob["mat"]
    return out
