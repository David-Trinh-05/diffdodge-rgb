"""Privileged guidance field for the BPTT velocity loss (training only; never a policy input).

Problem found on D1 (probe runs): with target velocity = straight to goal, the policy stops ~0.5 m in front
of box faces (barrier gradient has no lateral component) -> 75-85 % timeouts. Fix: the velocity-tracking
target follows the negative gradient of a clearance-weighted cost-to-go field (8-connected Dijkstra on a
0.25 m grid at flight altitude). The policy still only sees depth + goal direction (CONTRACT H5).

python -m diffdodge.guide --pool $DATA/worlds/train_medium_pool.pt --worlds-dir $DATA/worlds/train_medium/train
"""
import argparse
import glob
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

RES = 0.25
X0, X1, Y0, Y1 = 0.0, 32.0, -5.0, 5.0
NX, NY = int((X1 - X0) / RES), int((Y1 - Y0) / RES)   # 128 x 40
Z_FLIGHT = 1.5
R_BLOCK = 0.40          # drone radius 0.30 + 0.10 margin
CLR_SOFT = 1.2          # extra cost inside this clearance


def clearance_grid(world):
    from .worlds import _footprint_distance, _height_interval
    xs = X0 + (np.arange(NX) + 0.5) * RES
    ys = Y0 + (np.arange(NY) + 0.5) * RES
    clr = np.full((NX, NY), 50.0)
    for o in world["obstacles"]:
        lo, hi = _height_interval(o)
        if lo - 0.3 <= Z_FLIGHT <= hi + 0.3:
            clr = np.minimum(clr, _footprint_distance(o, xs[:, None], ys[None, :]))
    return clr


def cost_to_go(world):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    clr = clearance_grid(world)
    free = clr > R_BLOCK
    cell_cost = 1.0 + 4.0 * np.clip(CLR_SOFT - clr, 0, None)
    idx = np.arange(NX * NY).reshape(NX, NY)
    rows, cols, w = [], [], []
    pairs = {(1, 0): (idx[:-1, :], idx[1:, :]), (0, 1): (idx[:, :-1], idx[:, 1:]),
             (1, 1): (idx[:-1, :-1], idx[1:, 1:]), (1, -1): (idx[:-1, 1:], idx[1:, :-1])}
    fr, cc = free.reshape(-1), cell_cost.reshape(-1)
    for (di, dj), (a, b) in pairs.items():
        a, b = a.reshape(-1), b.reshape(-1)
        ok = fr[a] & fr[b]
        ww = 0.5 * (cc[a] + cc[b]) * RES * math.hypot(di, dj)
        rows += [a[ok], b[ok]]
        cols += [b[ok], a[ok]]
        w += [ww[ok], ww[ok]]
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(NX * NY,) * 2).tocsr()
    gx, gy = world["goal"][0], world["goal"][1]
    gi = int(np.clip((gx - X0) / RES, 0, NX - 1)); gj = int(np.clip((gy - Y0) / RES, 0, NY - 1))
    T = dijkstra(G, indices=gi * NY + gj).reshape(NX, NY)
    finite = np.isfinite(T)
    tmax = T[finite].max() if finite.any() else 0.0
    T = np.where(finite, T, tmax + 20.0 + 10.0 * np.clip(R_BLOCK - clr, 0, None) / R_BLOCK)
    return T, bool(finite[int((world["start"][0] - X0) / RES), int((world["start"][1] - Y0) / RES)])


def direction_field(world):
    T, reach = cost_to_go(world)
    dTx, dTy = np.gradient(T, RES)
    d = np.stack([-dTx, -dTy])
    n = np.linalg.norm(d, axis=0, keepdims=True)
    d = np.where(n > 1e-6, d / np.maximum(n, 1e-6), 0.0)
    return d.astype(np.float16), reach


def _one(path):
    w = json.load(open(path))
    return direction_field(w)


def build(worlds_dir, out, workers=16):
    files = sorted(glob.glob(os.path.join(worlds_dir, "*.json")))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, files, chunksize=8))
    field = torch.from_numpy(np.stack([r[0] for r in res]))      # [W,2,NX,NY]
    reach = [r[1] for r in res]
    torch.save(dict(field=field, ids=[os.path.basename(f)[:-5] for f in files], reach=reach,
                    grid=dict(res=RES, x0=X0, x1=X1, y0=Y0, y1=Y1)), out)
    return field.shape, sum(reach)


def sample_dir(field, p, goal):
    """field [B,2,NX,NY] (per-env), p/goal [B,3] -> unit 3-D target direction [B,3] (no grad)."""
    u = (p[:, 0] - X0) / (X1 - X0) * 2 - 1          # along NX
    v = (p[:, 1] - Y0) / (Y1 - Y0) * 2 - 1          # along NY
    grid = torch.stack([v, u], -1)[:, None, None, :]  # grid_sample: x indexes last dim (NY), y indexes NX
    d = F.grid_sample(field.float(), grid, align_corners=False, padding_mode="border")[:, :, 0, 0]
    to_goal = goal - p
    gdir = to_goal[:, :2] / to_goal[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    n = d.norm(dim=-1, keepdim=True)
    dxy = torch.where(n > 0.3, d / n.clamp_min(1e-6), gdir)
    near_goal = to_goal[:, :2].norm(dim=-1, keepdim=True) < 1.5
    dxy = torch.where(near_goal, gdir, dxy)
    dz = (to_goal[:, 2:3] / 3.0).clamp(-1, 1)
    out = torch.cat([dxy, dz], -1)
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(build(a.worlds_dir, a.out))
