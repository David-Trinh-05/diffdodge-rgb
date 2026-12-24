"""R21: how hard are the DiffDodge worlds compared with the forests used in the literature? (CPU, dev worlds)
Mean free path of a 0.30 m drone at z = 1.5 m, straight lines from random free points in random forward directions
(+-45 deg around the course), and the density of an equivalent Poisson forest of 0.3 m trees with the same mean free path."""
import json, math, pathlib
import numpy as np
from diffdodge.worlds import _footprint_distance, _height_interval, _sample_obstacle, START, GOAL
D = pathlib.Path("/home/sup/data/diffdodge"); R = 0.30
rng = np.random.default_rng(0)


def free_paths(obstacles, n=300, z=1.5, smax=60.0, ds=0.05):
    obs = [o for o in obstacles if _height_interval(o)[0] - R <= z <= _height_interval(o)[1] + R]
    out = []
    s = np.arange(0, smax, ds)
    while len(out) < n:
        x, y = rng.uniform(2, 14), rng.uniform(-4, 4)
        if any(_footprint_distance(o, x, y) <= R for o in obs):
            continue
        a = rng.uniform(-math.pi / 4, math.pi / 4)
        X, Y = x + s * math.cos(a), y + s * math.sin(a)
        hit = np.full(len(s), False)
        for o in obs:
            hit |= _footprint_distance(o, X, Y) <= R
        inside = (X <= 26) & (np.abs(Y) <= 5)                       # censored when the ray leaves the obstacle field
        k = np.argmax(hit) if hit.any() else len(s)
        m = np.argmax(~inside) if (~inside).any() else len(s)
        out.append((min(k, m) * ds, k <= m))
    return out


def mfp(P):                                                          # exponential MLE with censoring: total length / hits
    d = np.array([p[0] for p in P]); h = np.array([p[1] for p in P])
    return d.sum() / max(h.sum(), 1)


eq = lambda lam, r=0.3: 1 / (lam * 2 * (r + R))
for s in ("worlds_devI", "worlds_devF", "worlds_devG", "worlds_devH"):
    W = [json.loads(p.read_text()) for p in sorted((D / s / "dev").glob("*.json"))]
    P = [q for w in W for q in free_paths(w["obstacles"], 60)]
    lam = mfp(P); n = np.mean([len(w["obstacles"]) for w in W])
    print(f"{s}: {n:.0f} obstacles on 25 x 10 m = {n / 250:.3f} /m2, mean free path {lam:.2f} m, equivalent 0.3 m-tree forest {eq(lam):.3f} /m2")
for rho in (0.02, 0.04, 0.08, 0.16, 0.25):
    print(f"literature forest rho={rho}: mean free path {1 / (rho * 2 * 0.6):.1f} m (tree radius 0.3 m assumed)")
