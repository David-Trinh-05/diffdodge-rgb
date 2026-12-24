"""R21: RGB grid error against flight altitude, inside the simulated RGB flights (same table as for the SITL logs).

python -m scripts.r21.altitude SET N NAME=CKPT:PERC[:MARGIN] ...
"""
import sys

import numpy as np
import torch

from diffdodge import eval_sim
from scripts.r21 import rgb_loop as L
from scripts.r21.fit_shade import load_shade

BINS = ((0, 1.2), (1.2, 1.8), (1.8, 2.4), (2.4, 3.0), (3.0, 3.4), (3.4, 4.5))


def table(A, P, G, name):
    m = G < 4; r = P / G
    print(f"== {name}: {len(A)} ticks, altitude quantiles 5/50/95 {np.quantile(A, [.05, .5, .95]).round(2)}, share above 3 m {np.mean(A > 3):.2f}")
    for lo, hi in BINS:
        k = (A >= lo) & (A < hi)
        if k.sum() > 50:
            x = r[k][m[k]]; print(f"  z {lo:.1f}-{hi:.1f} m: share {k.mean():.2f}  coverage {np.mean(x <= 1):.3f}  >1.2x {np.mean(x > 1.2):.3f}  >1.5x {np.mean(x > 1.5):.3f}  median {np.median(x):.2f}  over-shrunk {np.mean(x < .5):.3f}")


def main():
    W = L.load_worlds(sys.argv[1])[: int(sys.argv[2])]; shade = load_shade()
    for arm in sys.argv[3:]:
        name, _, spec = arm.partition("="); ck, pk, al = (spec.split(":") + [""])[:3]; ck, _, v = ck.partition("*")
        actor, cfg, _, _ = eval_sim.load_policy(L.D / "ckpt" / ck, "cuda"); perc = L.perception(pk); A, P, G = [], [], []

        def keep(t, k, grid, gt, sim):
            A.append(sim.p[k, 2].cpu().numpy()); P.append(grid.flatten(1).cpu().numpy()); G.append(gt.flatten(1).cpu().numpy())
        O = []
        for i in range(0, len(W), 40):
            O += L.fly(W[i:i + 40], actor, cfg, perc, L.margin(al), shade, keep=keep, v_cmd=float(v or 3))[0]
        table(np.concatenate(A), np.concatenate(P), np.concatenate(G), f"{name} {spec} | " + " ".join(f"{q} {O.count(q)}" for q in ("success", "collision", "timeout", "ceiling")))


if __name__ == "__main__":
    main()
