"""R21: what makes PX4 climb more than the simulator's motion model in the RGB flights? (logged dev flights, CPU only)

Same 1 s open-loop windows as openloop_check.py. Least squares of the vertical velocity left over after 1 s on simple features of the
commands sent in the window. Fitted on one arm, tested on the other. python -m scripts.r21.lift_fit ROOT ARM_FIT ARM_TEST [ROOT2:ARM ...]"""
import sys
from pathlib import Path

import numpy as np

from scripts.r19.analyze_devI import load
from scripts.r21.openloop_check import C, DT, H, flight

NAMES = ("1", "mean a_z", "mean a_z^2", "mean |a_xy|^2", "mean |d a_xy|^2", "mean |d a_z|^2", "mean |v_xy|^2", "mean v_z")


def windows(root, arm, axis=2):
    X, Y, Z = [], [], []; K = np.array(C.K); tau = np.array(C.tau)
    for w, r in sorted(load(root)[arm].items()):
        if r["outcome"] == "infra_error": continue
        tc, st, a, t, p, v = flight(Path(root) / r["run_dir"])
        a = np.c_[a[:, :2] * np.minimum(1, C.a_max_xy / np.maximum(np.linalg.norm(a[:, :2], axis=1), 1e-6))[:, None], a[:, 2].clip(-C.a_max_z, C.a_max_z)]
        end = min(t[-1], tc[-1]) - (1.0 if r["outcome"] == "collision" else 0.0); da = np.diff(a, axis=0, prepend=a[:1])
        for i in range(8, len(tc), 6):
            t0 = tc[i]
            if t0 + H * DT > end - .15: break
            g = np.arange(H + 40) * DT + t0 - 40 * DT; act = 0.0; vz = np.interp(t0, t, v[:, axis])
            u = a[(np.searchsorted(tc, g - (C.delay_s[axis] - 0.030), side="right") - 1).clip(0), axis]
            for k in range(len(g)):
                act += min(DT / tau[axis], 1.0) * (K[axis] * u[k] - act)
                if k >= 40: vz += (act - C.drag * vz) * DT
            m = slice(i - 1, i + 14); q = (t >= t0) & (t <= t0 + 1); vv = v[q]
            X.append([1, a[m, 2].mean(), (a[m, 2] ** 2).mean(), (a[m, :2] ** 2).sum(1).mean(), (da[m, :2] ** 2).sum(1).mean(), (da[m, 2] ** 2).mean(), (vv[:, :2] ** 2).sum(1).mean(), vv[:, 2].mean()])
            Y.append(np.interp(t0 + H * DT, t, v[:, axis]) - vz); Z.append(np.interp(t0, t, p[:, 2]))
    return np.array(X), np.array(Y), np.array(Z)


def main():
    root, fa, ta = sys.argv[1:4]; F, T = windows(root, fa), windows(root, ta)
    for n, cols in (("all features", range(8)), ("constant + a_z", (0, 1)), ("+ |a_xy|^2", (0, 1, 3)), ("+ |d a|^2", (0, 1, 4, 5)), ("+ both", (0, 1, 3, 4, 5))):
        cols = list(cols); s = F[0][:, cols].std(0) + 1e-9; w, *_ = np.linalg.lstsq(F[0][:, cols], F[1], rcond=None)
        r2 = lambda D: 1 - np.mean((D[1] - D[0][:, cols] @ w) ** 2) / np.var(D[1])
        print(f"{n:16s} R2 fit on {fa} {r2(F):.2f}, on {ta} {r2(T):.2f} | " + ", ".join(f"{NAMES[c]}: {x:+.3f} (x sd {x * q:+.2f})" for c, x, q in zip(cols, w, s)))
    for D, n in ((F, fa), (T, ta)):
        print(n, "mean residual", round(float(D[1].mean()), 3), " feature means", dict(zip(NAMES, np.round(D[0].mean(0), 2))))


if __name__ == "__main__":
    main()
