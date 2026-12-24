"""R21: how good is the velocity the policy receives (PX4 EKF) in the logged flights, by arm? (dev flights, CPU only)

True velocity = derivative of the Gazebo position over +-40 ms. Printed: error size, best constant lag, error at small and large commands,
and how many flights leave the filter by more than 1 m/s before any crash. python -m scripts.r21.ekf_check ROOT ARM[,ARM]"""
import json, sys
from pathlib import Path

import numpy as np

from scripts.r19.analyze_devI import load


def series(run, cut):
    T = [x for x in map(json.loads, open(run / "trace.jsonl")) if x.get("p_gt") is not None and x.get("v") is not None and x["mode"] == "policy"]
    t, p, v, a = (np.array([x[k] for x in T], float) for k in ("t_sim", "p_gt", "v", "a_cmd")); k = np.r_[True, np.diff(t) > 0]; t, p, v, a = t[k], p[k], v[k], a[k]
    g = np.arange(t[0] + .1, t[-1] - cut - .1, .02); f = lambda q, y: np.stack([np.interp(q, t, y[:, i]) for i in range(3)], -1)
    return g, (f(g + .04, p) - f(g - .04, p)) / .08, lambda d: f(g + d, v), f(g, a), f(g, p)


def main():
    root = Path(sys.argv[1])
    for arm in sys.argv[2].split(","):
        E, A, S, big, n, Z = {d: [] for d in (0, .02, .04, .06, .08, .1, .14)}, [], [], 0, 0, []
        for w, r in sorted(load(root)[arm].items()):
            if r["outcome"] == "infra_error" or r["t_sim"] < 3: continue
            g, vt, ve, a, p = series(root / r["run_dir"], 1.0 if r["outcome"] == "collision" else 0.0); n += 1
            for d in E: E[d].append(ve(d) - vt)
            e = np.linalg.norm(E[0][-1][:, :2], axis=1); big += e.max() > 1.0; A.append(np.linalg.norm(a[:, :2], axis=1)); Z.append(p[:, 2])
        A = np.concatenate(A); Z = np.concatenate(Z); C = {d: np.concatenate(x) for d, x in E.items()}; h = {d: np.sqrt((x[:, :2] ** 2).sum(1)) for d, x in C.items()}; e = h[0]; ez = C[0][:, 2]
        print(f"== {root.name} {arm}: {n} flights | horizontal velocity error median {np.median(e):.2f}, p90 {np.percentile(e, 90):.2f}, p99 {np.percentile(e, 99):.2f} m/s; vertical mean {ez.mean():+.2f}, p90 |.| {np.percentile(np.abs(ez), 90):.2f} | flights with error > 1 m/s: {big}")
        print("   rms with the estimate shifted earlier by:", ", ".join(f"{1000 * d:.0f} ms {np.sqrt((x ** 2).mean()):.3f}" for d, x in h.items()))
        print("   median error by horizontal command:", ", ".join(f"{lo}-{hi}: {np.median(e[(A >= lo) & (A < hi)]):.2f}" for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 7))), "| above 3 m:", round(float(np.median(e[Z > 3])), 2))


if __name__ == "__main__":
    main()
