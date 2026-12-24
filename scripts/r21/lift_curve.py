"""R21: measured vertical acceleration against the lean of the drone, next to the old and the new motion model (logged flights, CPU only).

Along every logged flight both models are driven with the logged commands (calibrated delays and lags); the measured value is the derivative of
the EKF vertical velocity over +-60 ms. Printed per bin of the lagged horizontal command: mean vertical acceleration minus the old model
(K_z a_z - drag v_z), and what the new model (dyn2.py) adds there. python -m scripts.r21.lift_curve ROOT ARM[,ARM] [OUT.json]"""
import json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.r19.analyze_devI import D, load
from scripts.r21.openloop_check import flight

G = 9.81


def one(run, cfg, cut, dt=.01):
    tc, st, a, t, p, v = flight(run); n = np.linalg.norm(a[:, :2], axis=1); a = a.copy(); a[:, :2] *= np.minimum(1, 6 / np.maximum(n, 1e-6))[:, None]; a[:, 2] = a[:, 2].clip(-3, 3)
    g = np.arange(tc[3], min(t[-1], tc[-1]) - cut, dt)
    if len(g) < 80: return None
    U = np.stack([a[(np.searchsorted(tc, g - (cfg.delay_s[j] - .03), side="right") - 1).clip(0), :] for j in range(3)], 1)       # [T, axis j, command as axis j sees it]
    K, tau = np.array(cfg.K), np.array(cfg.tau); goal = np.c_[K[0] * U[:, 0, 0], K[1] * U[:, 1, 1], K[2] * U[:, 2, 2]]
    r = (1 + U[:, 2, 2] / G) * np.sqrt(1 + (U[:, 2, :2] ** 2).sum(1) / G ** 2); new = goal.copy(); new[:, 2] = K[2] * G * (r - 1)
    s, q = np.zeros_like(goal), np.zeros_like(goal); y = np.zeros(3); w = np.zeros(3)
    for k in range(len(g)):
        y = y + np.minimum(dt / tau, 1) * (goal[k] - y); w = w + np.minimum(dt / tau, 1) * (new[k] - w); s[k], q[k] = y, w
    vz = lambda x: np.interp(x, t, v[:, 2]); meas = (vz(g + .06) - vz(g - .06)) / .12; drag = cfg.drag * vz(g)
    axy = np.linalg.norm(s[:, :2], axis=1); az_new = G * (G + q[:, 2]) / np.sqrt(G ** 2 + (q[:, :2] ** 2).sum(1)) - G
    m = slice(30, -8, 3); return axy[m], (meas - (s[:, 2] - drag))[m], (az_new - s[:, 2])[m], s[m, 2]


def main():
    cfg = SimpleNamespace(**json.load(open(D / "ckpt/r19_camz26c38_s0/policy.json"))["sim_cfg"]); X = []
    for arm in sys.argv[2].split(","):
        for w, r in load(sys.argv[1])[arm].items():
            if r["outcome"] == "infra_error" or r["t_sim"] < 3: continue
            o = one(Path(sys.argv[1]) / r["run_dir"], cfg, 1.5 if r["outcome"] == "collision" else .2)
            if o is not None: X.append(np.stack(o, 1))
    A = np.concatenate(X); print(f"{Path(sys.argv[1]).name} {sys.argv[2]}: {len(X)} flights, {len(A)} samples")
    J = []
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6.2)):
        B = A[(A[:, 0] >= lo) & (A[:, 0] < hi)]
        print(f"  horizontal {lo}-{hi} m/s2 (n={len(B):6d}): measured minus old model {B[:, 1].mean():+.2f} (median {np.median(B[:, 1]):+.2f}); new model minus old model {B[:, 2].mean():+.2f}; still unexplained {(B[:, 1] - B[:, 2]).mean():+.2f} m/s2")
        J.append(dict(lo=lo, hi=hi, samples=len(B), at=round(float(B[:, 0].mean()), 2), measured=round(float(B[:, 1].mean()), 3), measured_median=round(float(np.median(B[:, 1])), 3), new_model=round(float(B[:, 2].mean()), 3)))
    if len(sys.argv) > 3: Path(sys.argv[3]).write_text(json.dumps(dict(source=f"{Path(sys.argv[1]).name}, {len(X)} logged PX4 flights", unit="m/s2, above the first motion model", bins=J), indent=1))
    b = A[A[:, 0] >= 4]
    for lo, hi in ((-9, -1), (-1, 1), (1, 3), (3, 9)):
        c = b[(b[:, 3] >= lo) & (b[:, 3] < hi)]
        if len(c) > 50: print(f"  strong lean (>= 4), vertical command x K_z in [{lo}, {hi}) (n={len(c)}): measured minus old {c[:, 1].mean():+.2f}, new minus old {c[:, 2].mean():+.2f}")


if __name__ == "__main__":
    main()
