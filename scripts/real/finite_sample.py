"""R15 §4: CPU-only, descriptive quantile sensitivity on capture_flight/train -> dev.

Run with python -m scripts.real.finite_sample. This never updates the v10 table.
Frame scores are maxima within each occupied near-depth prediction bin. Frames
from the same world may be dependent. No finite-sample guarantee is asserted.
"""
from collections import defaultdict
from fractions import Fraction
import glob
import json
import math
from pathlib import Path
import random

import numpy as np

from diffdodge.da2 import infer
from scripts.real.score_real import ALPHA, DA2, load_da2, sim_table
from scripts.v7.conformal_depth import BINS, C, P_MAX, apply, fit, grids

QUANTILE = 1 - Fraction(str(ALPHA))


def ranked_fit(p, g, by_frame=False):
    """Use the 1-based ceil((n+1)*.95) rank, with the v10 minimum of 30 units."""
    p, g = np.asarray(p), np.asarray(g)
    if p.shape != g.shape or p.ndim < 2 or not len(p):
        raise ValueError("Expected aligned nonempty batches of grids")
    q = np.ones(len(BINS) - 1)
    counts = []
    for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        mask = (g < 4.) & (p >= lo) & (p < hi)
        if by_frame:
            ratios = np.divide(p, g, out=np.full(p.shape, -np.inf), where=mask)
            maxima = ratios.reshape(len(p), -1).max(axis=1)
            scores = maxima[maxima > -np.inf]
        else:
            scores = p[mask] / g[mask]
        n = len(scores)
        counts.append(n)
        if n >= 30 and lo < P_MAX:
            rank = math.ceil((n + 1) * QUANTILE)
            q[i] = max(1., np.partition(scores, rank - 1)[rank - 1])
    return np.maximum.accumulate(q[::-1])[::-1], counts


def coverage(p, g, worlds):
    """Report the old pooled-cell number and equal-weight cell -> frame -> world."""
    near, far = g < 4, g >= 6
    covered = p <= g
    frames = defaultdict(list)
    for world, m, hit in zip(worlds, near, covered, strict=True):
        if m.any():
            frames[world].append(hit[m].mean())
    return dict(cells=int(near.sum()), frames=sum(map(len, frames.values())), worlds=len(frames),
                pooled=float(covered[near].mean()) if near.any() else None,
                hierarchical=float(np.mean([np.mean(x) for x in frames.values()])) if frames else None,
                far_n=int(far.sum()), far_shrink=float((p[far] < .5*g[far]).mean()) if far.any() else None,
                far_median_ratio=float(np.median(p[far] / g[far])) if far.any() else None)


def analyze(pc, gc, pd, gd, worlds, fixed):
    q_cell, cells = ranked_fit(pc, gc)
    q_frame, frames = ranked_fit(pc, gc, by_frame=True)
    refit = fit(pc, gc, ALPHA)
    tables = {"q_sim": fixed, "v10_refit_cpu": refit,
              "rank_cell": q_cell, "rank_frame_max": q_frame}
    return dict(alpha=ALPHA, bins=BINS.tolist(), cal_frames=len(pc), cal_cells_by_bin=cells,
                cal_frames_by_bin=frames, dev_frames=len(pd),
                max_abs_q_refit_minus_sim=float(np.max(np.abs(refit - fixed))),
                dev={key: dict(q=q.tolist(), **coverage(apply(pd, q), gd, worlds))
                     for key, q in tables.items()})


def main():
    # Match conformal_depth.main's string ordering before shuffling.
    train = sorted(glob.glob(f"{C}/train/*/*/rgb.png"))
    random.Random(0).shuffle(train)
    train = train[:2500]
    dev = sorted(glob.glob(f"{C}/dev/*/*/rgb.png"))
    worlds = [Path(f).parent.parent.name for f in dev]
    if not train or not dev or set(worlds).intersection(Path(f).parent.parent.name for f in train):
        raise ValueError("Need nonempty world-disjoint train/dev splits")
    weights = DA2 / "ft_v3b/best.pt"
    model = load_da2("ft_v3b")

    def predict(rgb):
        return infer.predict(model, rgb, device="cpu", fp16=False)

    pc, gc = grids(predict, train)
    pd, gd = grids(predict, dev)
    result = analyze(pc, gc, pd, gd, worlds, sim_table())
    result["weights_sha256"] = infer.file_sha256(weights)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
