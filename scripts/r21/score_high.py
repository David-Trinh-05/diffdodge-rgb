"""R21: score RGB networks on the real Gazebo pictures of capture_high.py, by flight altitude (body altitude = camera - 0.26 m).

python -m scripts.r21.score_high NAME=PERC[:MARGIN] ...          PERC and MARGIN as in rgb_loop.py
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.r21 import rgb_loop as L, rgb_render as rr

BANDS = ((0, 2.0), (2.0, 3.0), (3.0, 3.4), (3.4, 4.5))
fs = sorted((L.D / "capture_high/dev").glob("*/*/rgb.png")); M = [json.loads((f.parent / "meta.json").read_text()) for f in fs]
X = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in fs]))
Z = torch.from_numpy(np.stack([np.load(f.parent / "depth.npy") for f in fs])).float()
G = obs_to_depth(depth_proc(Z, 20))[:, 0].flatten(1).numpy()
pose = torch.tensor([m["pose"] for m in M]).float(); alt = pose[:, 2].numpy() - 0.26; wid = np.array([m["world_id"] for m in M])
R = rr.rpy_R(*pose[:, 3:].T)
print(f"{len(fs)} pictures, {len(set(wid))} worlds; altitude 5/50/95 {np.quantile(alt, [.05, .5, .95]).round(2)}")
out = {}
for arm in sys.argv[1:]:
    name, _, spec = arm.partition("="); pk, _, al = spec.partition(":"); f, mg = L.perception(pk), L.margin(al); P = []
    for k in torch.arange(len(X)).split(16):
        x = X[k].cuda(); d = f(x, None, R[k].cuda(), pose[k, 2].cuda()) if getattr(f, "state", False) else f(x, None)
        P.append((mg(d, pose[k, 2].cuda() - .26) if getattr(mg, "alt", False) else mg(d)).flatten(1).cpu().numpy())
    r = np.concatenate(P) / G; m = G < 4; out[name] = (r, m); rng = np.random.default_rng(0); W = sorted(set(wid))
    print(f"== {name} {spec}")
    for lo, hi in BANDS + ((0, 9),):
        k = (alt >= lo) & (alt < hi); x = r[k][m[k]]
        if len(x) < 100:
            continue
        per = {w: (r[k & (wid == w)][m[k & (wid == w)]]) for w in W}; per = {w: v for w, v in per.items() if len(v)}
        B = [np.mean(np.concatenate([per[w] for w in rng.choice(list(per), len(per))]) > 1.2) for _ in range(500)]
        print(f"  z {lo:.1f}-{hi:.1f}: {k.sum():4d} pictures {len(x):6d} near cells | coverage {np.mean(x <= 1):.3f}  >1.2x {np.mean(x > 1.2):.3f} [{np.quantile(B, .025):.3f}, {np.quantile(B, .975):.3f}]"
              f"  >1.5x {np.mean(x > 1.5):.3f}  median {np.median(x):.2f}  over-shrunk {np.mean(x < .5):.3f}")
print("\nSame coverage (0.90 of the near cells not read too far), one margin table per network, fitted on the other half of the worlds:")
W = np.array(sorted(set(wid))); half = [np.isin(wid, W[::2]), np.isin(wid, W[1::2])]
for name, (r, m) in out.items():
    q = np.empty_like(r); e = L.CONF["bins"]; pred = r * G
    b = np.clip(np.digitize(np.minimum(pred, 98.0), e) - 1, 0, len(e) - 2)
    for fit_, use in ((half[0], half[1]), (half[1], half[0])):
        for i in range(len(e) - 1):                                      # 90th percentile of prediction / truth in every distance bin, not below 1
            s = (b == i) & fit_[:, None] & (G < 20); t = max(1.0, float(np.quantile(r[s], .9))) if s.sum() > 50 else 1.0
            q[(b == i) & use[:, None]] = t
    x = r / q; f = lambda k: f"coverage {np.mean(x[k][m[k]] <= 1):.3f}  >1.5x {np.mean(x[k][m[k]] > 1.5):.3f}  over-shrunk {np.mean(x[k][m[k]] < .5):.3f}  median {np.median(x[k][m[k]]):.2f}"
    print(f"  {name:14s} all: {f(alt > 0)} | above 3 m: {f(alt >= 3)}")
