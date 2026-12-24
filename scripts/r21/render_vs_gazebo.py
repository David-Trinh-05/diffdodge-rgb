"""R21: does our renderer trigger the same depth errors as Gazebo at altitude? Same dev poses (capture_high), both pictures, same network.

python -m scripts.r21.render_vs_gazebo NAME=PERC ...
"""
import json, sys

import numpy as np
import torch
from PIL import Image

from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.worlds import to_tensor
from scripts.r21 import rgb_loop as L, rgb_render as rr
from scripts.r21.fit_shade import load_shade

BANDS = ((0, 2.0), (2.0, 3.0), (3.0, 3.4), (3.4, 4.5))
fs = sorted((L.D / "capture_high/dev").glob("*/*/rgb.png")); M = [json.loads((f.parent / "meta.json").read_text()) for f in fs]; shade = load_shade()
pose = torch.tensor([m["pose"] for m in M]).float(); alt = pose[:, 2].numpy() - 0.26; R = rr.rpy_R(*pose[:, 3:].T); A, B, G, Y = [], [], [], []
W = {}
for i, (f, m) in enumerate(zip(fs, M)):
    w = W.setdefault(m["world_id"], json.loads((L.D / f"worlds_devI/dev/{m['world_id']}.json").read_text()))
    rgb, z = rr.render(pose[i:i + 1, :3].cuda(), R[i:i + 1].cuda(), to_tensor([w]).cuda(), rr.mats([w]).cuda(), shade)
    A.append(np.asarray(Image.open(f).convert("RGB"))); B.append(rgb[0].cpu().numpy())
    G.append(obs_to_depth(depth_proc(torch.from_numpy(np.load(f.parent / "depth.npy").astype(np.float32))[None], 20))[0, 0].numpy()); Y.append(obs_to_depth(depth_proc(z, 20))[0, 0].cpu().numpy())
A, B, G, Y = np.stack(A), np.stack(B), np.stack(G), np.stack(Y)
print(f"{len(fs)} poses; grey-level difference: mean {np.abs(A.astype(float) - B).mean():.1f}, median {np.median(np.abs(A.astype(float) - B)):.1f} of 255; true grids within 5 %: {np.mean(np.abs(Y / G - 1)[G < 10] < .05):.3f}")
out = {}
for arm in sys.argv[1:]:
    name, _, spec = arm.partition("="); f = L.perception(spec); D = []
    for X in (A, B):
        P = []
        for k in torch.arange(len(X)).split(16):
            x = torch.from_numpy(X[k.numpy()]).cuda(); P.append((f(x, None, R[k].cuda(), pose[k, 2].cuda()) if getattr(f, "state", False) else f(x, None)).cpu().numpy())
        D.append(np.concatenate(P))
    out[name] = {}
    print("==", name)
    for lo, hi in BANDS:
        k = (alt >= lo) & (alt < hi); m = G[k] < 4; g, r = (D[0][k] / G[k])[m], (D[1][k] / Y[k])[m]
        s = lambda x: f"coverage {np.mean(x <= 1):.3f}  >1.2x {np.mean(x > 1.2):.3f}  >1.5x {np.mean(x > 1.5):.3f}  median {np.median(x):.2f}"
        print(f"  z {lo:.1f}-{hi:.1f} ({k.sum()} pictures) | Gazebo: {s(g)} | our renderer: {s(r)} | correlation of log error {np.corrcoef(np.log(g), np.log(r))[0, 1]:.2f}")
        out[name][f"{lo}-{hi}"] = dict(n=int(k.sum()), gazebo=[float(np.mean(g > 1.2)), float(np.mean(g > 1.5))], render=[float(np.mean(r > 1.2)), float(np.mean(r > 1.5))])
json.dump(out, open(L.D / "runs/r21/render_vs_gazebo.json", "w"), indent=1)
