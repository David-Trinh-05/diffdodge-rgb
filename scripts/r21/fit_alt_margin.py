"""R21: safety margin per altitude band (group-conditional conformal), fitted in simulated RGB flights over TRAIN worlds.

python -m scripts.r21.fit_alt_margin OUTNAME PERC [POLICY] [N]   -> $DATA/runs/r21/OUTNAME.json  (alpha 0.1; also prints one table for all altitudes)
"""
import json, sys

import numpy as np
import torch

from diffdodge import eval_sim
from scripts.r21 import rgb_loop as L
from scripts.r21.fit_shade import load_shade
from scripts.v7.conformal_depth import BINS, fit

ALT, ALPHA = (2.0, 3.0), 0.1


def main():
    out, pk = sys.argv[1:3]; ck = sys.argv[3] if len(sys.argv) > 3 else "r19_camz26c38_s0"; n = int(sys.argv[4]) if len(sys.argv) > 4 else 80
    ck, _, v = ck.partition("*")
    W = L.load_worlds("worlds/train_medium/train")[:n]; shade = load_shade(); perc = L.perception(pk); raw = []; A, P, G = [], [], []

    def spy(*x):
        raw.append(perc(*x)); return raw[-1]
    spy.extra, spy.rgb, spy.state = perc.extra, perc.rgb, getattr(perc, "state", False)

    def keep(t, k, grid, gt, sim):
        A.append(sim.p[k, 2].cpu().numpy()); P.append(raw.pop().flatten(1).cpu().numpy()); G.append(gt.flatten(1).cpu().numpy())
    actor, cfg, _, _ = eval_sim.load_policy(L.D / "ckpt" / ck, "cuda"); O = []
    for i in range(0, len(W), 40):
        O += L.fly(W[i:i + 40], actor, cfg, spy, L.margin("0.1"), shade, keep=keep, v_cmd=float(v or 3))[0]
    A, P, G = np.concatenate(A), np.concatenate(P), np.concatenate(G); band = np.digitize(A, ALT)
    q = [fit(P[band == b].ravel(), G[band == b].ravel(), ALPHA).tolist() for b in range(len(ALT) + 1)]; one = fit(P.ravel(), G.ravel(), ALPHA).tolist()
    json.dump(dict(bins=np.asarray(BINS).tolist(), alt=list(ALT), q=q, one=one, alpha=ALPHA, perc=pk, policy=ck, n_worlds=len(W), ticks=len(A)), open(L.D / f"runs/r21/{out}.json", "w"), indent=1)
    print(f"{len(W)} train worlds, {len(A)} ticks, success {O.count('success')}; share of ticks per band {np.bincount(band, minlength=3) / len(A)}")
    for n_, x in (("< 2 m", q[0]), ("2-3 m", q[1]), ("> 3 m", q[2]), ("one table", one), ("deployed", L.CONF["0.1"])):
        print(f"  {n_:10s}", np.round(x, 2))


if __name__ == "__main__":
    main()
