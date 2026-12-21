"""R20 SITL arm: per-bin margins for anchored DA2 depth, fitted like the stored margins of the RGB system.

scripts/v7/conformal_depth.py fitted da2/conformal_ft_v3b_a02.json on capture_flight/train (seed-0 shuffle, first
2500 frames; DA2 on CUDA with fp16 autocast, which is also the flight node's path; near cells GT < 4 m). The same
frames and the same predictions are used twice here:
  raw      -> refit; must reproduce the stored file (regression check of this pipeline);
  anchored -> scripts/r20/anchor.py first (anchor key: the frame's path), then the same fit.
Writes $D/da2/conformal_ft_v3b_anchor150.json (same format; read by the node's --depth-conformal FILE:ALPHA) and
results/r20_sitl_calib.json (regression, anchors per frame, margins, capture_flight/dev description).

python -m scripts.r20.calib_anchor
"""
import glob
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from diffdodge.da2 import infer
from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.r20 import anchor as A
from scripts.v7.conformal_depth import BINS, C, apply, fit

D = Path("/home/sup/data/diffdodge")
DA2 = D / "da2/ft_v3b/best.pt"
STORED = D / "da2/conformal_ft_v3b_a02.json"
OUT = D / "da2/conformal_ft_v3b_anchor150.json"
REPORT = Path(__file__).resolve().parents[2] / "results/r20_sitl_calib.json"
ALPHAS = ("0.1", "0.05", "0.02")
N_CAL = 2500


def frames():
    cal = sorted(glob.glob(f"{C}/train/*/*/rgb.png"))
    random.Random(0).shuffle(cal)
    return cal[:N_CAL], sorted(glob.glob(f"{C}/dev/*/*/rgb.png"))


def grid(depth):
    return obs_to_depth(depth_proc(torch.from_numpy(np.ascontiguousarray(depth, np.float32))[None], 20))[0, 0].numpy()


def run(model, files, tag):
    P, PA, G, pts, ok = [], [], [], [], 0
    t0 = time.time()
    for i, f in enumerate(files):
        rgb = np.array(Image.open(f).convert("RGB"))
        gt = np.load(f.replace("rgb.png", "depth.npy")).astype(np.float32)
        with torch.no_grad():
            pred = infer.predict(model, rgb)[0].float().cpu().numpy()
        al, good, n = A.anchor(pred, rgb, gt, f)
        P.append(grid(pred))
        PA.append(grid(al))
        G.append(grid(gt))
        pts.append(n)
        ok += good
        if (i + 1) % 500 == 0:
            print(f"{tag}: {i + 1}/{len(files)}, {time.time() - t0:.0f} s", flush=True)
    return np.stack(P), np.stack(PA), np.stack(G), np.array(pts), ok


def describe(p, g):
    near, close = g < 4.0, g < 2.0
    r = p[near] / g[near]
    return dict(coverage=float(np.mean(r <= 1.0)), shrink=float(np.mean(r < 0.5)),
                absrel=float(np.mean(np.abs(r - 1.0))), over_1_2=float(np.mean(r > 1.2)),
                miss=float(np.mean(p[close] >= 4.0)), n_cells=int(near.sum()))


def main():
    torch.set_num_threads(4)
    cal, dev = frames()
    model = infer.load_model(str(DA2))
    pc, pac, gc, nc, okc = run(model, cal, "cal")
    pd, pad, gd, nd, okd = run(model, dev, "dev")
    stored = json.loads(STORED.read_text())
    q_raw = {a: fit(pc, gc, float(a)) for a in ALPHAS}
    q_anc = {a: fit(pac, gc, float(a)) for a in ALPHAS}
    reg = {a: dict(refit=q_raw[a].tolist(), stored=stored[a],
                   max_abs_diff=float(np.max(np.abs(q_raw[a] - np.asarray(stored[a]))))) for a in ALPHAS}
    out = {"bins": BINS.tolist(), **{a: q_anc[a].tolist() for a in ALPHAS},
           "source": dict(script="scripts/r20/calib_anchor.py", da2=infer.file_sha256(str(DA2)), frames=N_CAL,
                          anchor=A.CONFIG)}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    dev_rows = dict(raw=describe(pd, gd), anchored=describe(pad, gd))
    for a in ALPHAS:
        dev_rows[f"raw+stored_{a}"] = describe(apply(pd, np.asarray(stored[a])), gd)
        dev_rows[f"anchored+anchor_{a}"] = describe(apply(pad, q_anc[a]), gd)
    rep = dict(schema="dd-r20-sitl-calib-v1", da2_sha=infer.file_sha256(str(DA2)), stored=str(STORED),
               stored_sha=infer.file_sha256(str(STORED)), out=str(OUT), out_sha=infer.file_sha256(str(OUT)),
               anchor=A.CONFIG, n_cal=len(cal), n_dev=len(dev),
               anchors=dict(cal_median=float(np.median(nc)), cal_min=int(nc.min()), cal_unanchored=int(len(cal) - okc),
                            dev_median=float(np.median(nd)), dev_min=int(nd.min()), dev_unanchored=int(len(dev) - okd)),
               regression=reg, q_anchor={a: q_anc[a].tolist() for a in ALPHAS}, dev=dev_rows)
    REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(dict(regression={a: r["max_abs_diff"] for a, r in reg.items()}, anchors=rep["anchors"],
                          q_stored_01=stored["0.1"], q_anchor_01=q_anc["0.1"].tolist()), indent=1))
    for k, v in dev_rows.items():
        print(f"{k:22s} " + " ".join(f"{m}={v[m]:.3f}" for m in ("coverage", "shrink", "absrel", "over_1_2", "miss")))


if __name__ == "__main__":
    main()
