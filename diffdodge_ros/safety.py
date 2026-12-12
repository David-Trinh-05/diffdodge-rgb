"""v5 runtime safety filter (dev only): second-order CBF on a short-term world-frame point memory.

Each policy frame's depth image (z-depth, metres, H x W) is min-pooled into blocks, back-projected through the
body-fixed camera (Gazebo x500_diffdodge: pose 0.33 0 0.02, no pitch, hfov 90 deg) with the Gazebo pose (mocap)
and kept for `mem_s` seconds, so obstacles that leave the field of view (e.g. a box top while climbing over it)
still constrain the command. The policy's ENU acceleration is projected onto

    n_i . a >= -|v_perp|^2 / d_i - (k1 + k2) n_i . v - k1 k2 (d_i - r_safe)        (points, h_i = d_i - r_safe)
    a_z     <= -(k1 + k2) v_z + k1 k2 (z_hi - z)                                        (ceiling, h = z_hi - z)

by a minimum-norm change (Hildreth dual coordinate ascent), evaluated at the position predicted `lead` s ahead
to cover inference latency and the 15 Hz zero-order hold, then clipped to the actuator box.
"""
import math
from collections import deque

import numpy as np


def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def parse_cfg(text):
    """'r=0.6,k1=2,k2=2' -> dict of floats (empty / '0' -> None = filter off)."""
    if not text or text in ("0", "off"):
        return None
    out = {}
    for item in text.split(","):
        k, v = item.split("=")
        out[k.strip()] = float(v)
    return out


class CbfFilter:
    KEYS = ("r", "k1", "k2", "mem", "pool", "dmax", "zg", "zhi", "rq", "ncon", "lead", "vox", "vote", "vvox")

    def __init__(self, r=0.6, k1=2.0, k2=2.0, mem=3.0, pool=8, dmax=8.0, zg=0.2, zhi=3.9, rq=3.0, ncon=32,
                 lead=0.1, vox=0.1, vote=1, vvox=0.25, hw=(240, 320), hfov=math.pi / 2, cam_offset=(0.33, 0.0, 0.02),
                 a_max=6.0, a_max_z=3.0):
        self.r, self.k1, self.k2, self.mem, self.pool = r, k1, k2, mem, int(pool)
        self.dmax, self.zg, self.zhi, self.rq, self.ncon, self.lead, self.vox = dmax, zg, zhi, rq, int(ncon), lead, vox
        self.a_max, self.a_max_z = a_max, a_max_z
        self.vote, self.vvox = int(vote), vvox
        self.cfg = dict(r=r, k1=k1, k2=k2, mem=mem, pool=pool, dmax=dmax, zg=zg, zhi=zhi, rq=rq, ncon=ncon,
                        lead=lead, vox=vox, vote=vote, vvox=vvox)
        H, W = hw
        if H % self.pool or W % self.pool:
            raise ValueError("pool must divide the image size")
        f = (W / 2) / math.tan(hfov / 2)
        u = (np.arange(W // self.pool) + 0.5) * self.pool - W / 2
        v = (np.arange(H // self.pool) + 0.5) * self.pool - H / 2
        uu, vv = np.meshgrid(u, v)
        self.rays = np.stack([np.ones_like(uu), -uu / f, -vv / f], -1).reshape(-1, 3)   # FLU, x = 1 (z-depth)
        self.cam = np.asarray(cam_offset, float)
        self.frames = deque()
        self.n_active = self.n_calls = 0
        self.max_dev = 0.0

    def add(self, depth, stamp, p, R):
        """depth [H, W] metres (NaN/Inf allowed), p world ENU (3,), R world<-body (3, 3)."""
        d = np.asarray(depth, np.float32)
        H, W = d.shape
        d = np.where(np.isfinite(d) & (d >= 0.2), d, np.inf)       # < near clip: invalid, not a phantom contact
        k = self.pool
        d = d.reshape(H // k, k, W // k, k).min(axis=(1, 3)).reshape(-1)
        m = d < self.dmax
        pts = (self.cam + d[m, None] * self.rays[m]) @ R.T + np.asarray(p, float)
        pts = pts[pts[:, 2] > self.zg]                              # ground handled by the policy / evaluator
        if len(pts) and self.vox > 0:
            _, idx = np.unique(np.floor(pts / self.vox).astype(np.int64), axis=0, return_index=True)
            pts = pts[idx]
        h = self._hash(pts) if self.vote > 1 else None
        self.frames.append((stamp, pts, h, None if h is None else np.unique(h)))
        while self.frames and self.frames[0][0] < stamp - self.mem:
            self.frames.popleft()

    def _hash(self, pts):
        k = np.floor(pts / self.vvox).astype(np.int64) + (1 << 20)
        return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]

    def points(self):
        """Remembered points; with vote > 1 only those whose vvox voxel was hit in >= vote distinct frames
        (DA2 phantoms flicker between frames, real surfaces persist)."""
        if not self.frames:
            return np.zeros((0, 3))
        P = np.concatenate([f[1] for f in self.frames], 0)
        if self.vote <= 1 or not len(P):
            return P
        H = np.concatenate([f[2] for f in self.frames], 0)
        U = np.concatenate([f[3] for f in self.frames], 0)          # per-frame unique voxel keys
        uk, cnt = np.unique(U, return_counts=True)
        return P[np.isin(H, uk[cnt >= self.vote])]

    def __call__(self, a_nom, p, v):
        """ENU acceleration command a_nom (3,), position p, velocity v -> (filtered a, info)."""
        self.n_calls += 1
        a_nom = np.asarray(a_nom, float)
        p = np.asarray(p, float) + self.lead * np.asarray(v, float)
        v = np.asarray(v, float)
        P = self.points()
        G, b = [], []
        h_min, near = math.inf, None
        if len(P):
            diff = p - P
            d = np.linalg.norm(diff, axis=1)
            sel = np.flatnonzero(d < self.rq)
            if len(sel):
                sel = sel[np.argsort(d[sel])[:self.ncon]]
                dd = np.maximum(d[sel], 1e-3)
                n = diff[sel] / dd[:, None]
                h = dd - self.r
                hd = n @ v
                vperp2 = np.maximum(v @ v - hd * hd, 0.0)
                G.append(n)
                b.append(-vperp2 / dd - (self.k1 + self.k2) * hd - self.k1 * self.k2 * h)
                h_min = float(h.min())
                near = (P[sel[0]] - p).round(2).tolist()
        if self.zhi > 0:
            G.append(np.array([[0.0, 0.0, -1.0]]))
            b.append(np.array([(self.k1 + self.k2) * v[2] - self.k1 * self.k2 * (self.zhi - p[2])]))
        a = a_nom.copy()
        if G:
            G, b = np.concatenate(G, 0), np.concatenate(b, 0)
            if (G @ a < b - 1e-9).any():
                lam = np.zeros(len(b))
                gn = (G * G).sum(1)
                for _ in range(60):
                    moved = 0.0
                    for i in range(len(b)):
                        new = max(0.0, lam[i] + (b[i] - G[i] @ a) / gn[i])
                        step = new - lam[i]
                        if step:
                            a += step * G[i]
                            lam[i] = new
                            moved = max(moved, abs(step))
                    if moved < 1e-4:
                        break
        a[:2] *= self.a_max / max(np.linalg.norm(a[:2]), self.a_max)
        a[2] = np.clip(a[2], -self.a_max_z, self.a_max_z)
        dev = float(np.linalg.norm(a - a_nom))
        if dev > 1e-6:
            self.n_active += 1
            self.max_dev = max(self.max_dev, dev)
        return a, dict(h_min=h_min, dev=dev, n_pts=int(len(P)), near=near)

    def summary(self):
        return dict(cfg=self.cfg, n_calls=self.n_calls, n_active=self.n_active, max_dev=self.max_dev)
