"""R21: does the logged point p_gt swing with the tilt as a foot 0.24 m below the centre of mass? (dev flights, CPU only)

Velocity of p_gt (derivative of the Gazebo position) minus the EKF velocity (IMU, at the centre of mass) should equal -L * d/dt (horizontal part of
the body axis). The body axis comes from the commands through the calibrated delay and lag. The slope L is fitted freely; the model file says 0.24.
python -m scripts.r21.lever_check ROOT ARM[,ARM]"""
import json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.r19.analyze_devI import D, load
from scripts.r21.openloop_check import flight


def main():
    cfg = SimpleNamespace(**json.load(open(D / "ckpt/r19_camz26c38_s0/policy.json"))["sim_cfg"]); dt = .01
    for arm in sys.argv[2].split(","):
        X, Y = [], []
        for w, r in sorted(load(sys.argv[1])[arm].items()):
            if r["outcome"] == "infra_error" or r["t_sim"] < 3: continue
            tc, st, a, t, p, v = flight(Path(sys.argv[1]) / r["run_dir"]); n = np.linalg.norm(a[:, :2], axis=1); a = a[:, :2] * np.minimum(1, 6 / np.maximum(n, 1e-6))[:, None]
            g = np.arange(tc[3], min(t[-1], tc[-1]) - (1.5 if r["outcome"] == "collision" else .2), dt); s = np.zeros((len(g), 2))
            for j in (0, 1):
                u = a[(np.searchsorted(tc, g - (cfg.delay_s[j] - .03), side="right") - 1).clip(0), j]; y = 0.0
                for k in range(len(g)): y += dt / cfg.tau[j] * (u[k] - y); s[k, j] = y
            s = s / np.sqrt(9.81 ** 2 + (s ** 2).sum(1))[:, None]                                         # horizontal part of the body axis
            f = lambda q, y: np.stack([np.interp(q, t, y[:, j]) for j in (0, 1)], -1); m = slice(20, len(g) - 10, 2); q = g[m]
            rate = (s[24:len(g) - 6:2] - s[16:len(g) - 14:2]) / (8 * dt); vf = (f(q + .04, p) - f(q - .04, p)) / .08; e = vf - f(q, v); k = min(len(rate), len(e)); X.append(-rate[:k]); Y.append(e[:k])
        X, Y = np.concatenate(X), np.concatenate(Y); ok = np.linalg.norm(Y, axis=1) < 1.0; X, Y = X[ok], Y[ok]
        print(f"{Path(sys.argv[1]).name} {arm}: lever arm fitted x {float((X[:, 0] * Y[:, 0]).sum() / (X[:, 0] ** 2).sum()):.3f} m, y {float((X[:, 1] * Y[:, 1]).sum() / (X[:, 1] ** 2).sum()):.3f} m (model file 0.24); "
              f"correlation {np.corrcoef(X.ravel(), Y.ravel())[0, 1]:.2f}; rms of the difference {np.sqrt((Y ** 2).sum(1).mean()):.3f} m/s, after removing the swing {np.sqrt(((Y - .24 * X) ** 2).sum(1).mean()):.3f} m/s")


if __name__ == "__main__":
    main()
