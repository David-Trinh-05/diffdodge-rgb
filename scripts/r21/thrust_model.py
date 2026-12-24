"""R21: the motion model of the simulator with PX4's collective thrust, and its check on logged dev flights (CPU only).

PX4 (PositionControl::_accelerationControl, tilt decoupled from a_z) turns an acceleration command into
    tilt:   tan(theta_cmd) = |a_xy| / g            collective: r = (1 + a_z / g) / cos(theta_cmd)   in units of the hover thrust,
and the x500 motors answer with T / (m g) = (c0 + (1 - c0) r)^2, capped at full throttle: rotor speed is 150 + 850 u rad/s, hover near
770 rad/s, so c0 = 0.195, r <= 1.372 and the slope at hover is 1.61 (1.567 measured in D1). The simulator so far used
a_z = 1.567 a_z,cmd and let a_xy produce no lift. With the real curve a tilt command lifts the drone: 0.03 a_xy^2 when the attitude has settled,
more while the attitude still lags behind the command (flickering commands).

python -m scripts.r21.thrust_model ROOT ARM[,ARM]       open-loop error after 1 s, old model against new model"""
import json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

G, C0, RMAX = 9.81, 0.195, 1.372
DT, H, WARM = 1 / 60, 60, 40


def thrust(r, c0=C0, rmax=RMAX):
    """collective command in hover units -> real thrust / m [m/s2]"""
    return G * (c0 + (1 - c0) * np.minimum(r, rmax)) ** 2


def windows(root, arm, cfg, every=6):
    """Command seen by each axis on a 60 Hz clock, start velocity, logged change after 1 s, for all windows of all flights of one arm."""
    from scripts.r19.analyze_devI import load
    from scripts.r21.openloop_check import flight
    U, V0, V1, DP, M = [], [], [], [], []
    for w, r in sorted(load(root)[arm].items()):
        if r["outcome"] == "infra_error": continue
        tc, st, a, t, p, v = flight(Path(root) / r["run_dir"])
        a = np.c_[a[:, :2] * np.minimum(1, cfg.a_max_xy / np.maximum(np.linalg.norm(a[:, :2], axis=1), 1e-6))[:, None], a[:, 2].clip(-cfg.a_max_z, cfg.a_max_z)]
        end = min(t[-1], tc[-1]) - (1.0 if r["outcome"] == "collision" else 0.0)
        i = np.arange(8, len(tc), every); i = i[tc[i] + H * DT <= end - .15]
        if not len(i): continue
        g = tc[i][:, None] + (np.arange(H + WARM) - WARM) * DT
        look = lambda delay: (np.searchsorted(tc, (g - (delay - 0.030)).ravel(), side="right") - 1).clip(0).reshape(g.shape)      # 30 ms of the model's delay is picture -> command, already in tc
        U.append(dict(x=a[look(cfg.delay_s[0]), 0], y=a[look(cfg.delay_s[1]), 1], T=a[look(cfg.delay_s[2])]))
        f = lambda q, y: np.stack([np.interp(q, t, y[:, j]) for j in range(3)], -1)
        V0.append(f(tc[i], v)); V1.append(f(tc[i] + H * DT, v)); DP.append(f(tc[i] + H * DT, p) - f(tc[i], p)); M.append(np.c_[f(tc[i], p)[:, 2], [np.linalg.norm(np.diff(a[max(j - 2, 0): j + 15], axis=0), axis=1).mean() for j in i]])
    return {k: np.concatenate([u[k] for u in U]) for k in ("x", "y", "T")}, *(np.concatenate(q) for q in (V0, V1, DP, M))


def rollout(U, V0, cfg, model):
    K, tau = np.array(cfg.K), np.array(cfg.tau); n = len(V0); v, dp = V0.copy(), np.zeros((n, 3)); act = np.zeros((n, 3)); Tm = np.full(n, G)
    for k in range(H + WARM):
        for j, q in ((0, U["x"]), (1, U["y"])): act[:, j] += min(DT / tau[j], 1.0) * (K[j] * q[:, k] - act[:, j])
        c = U["T"][:, k]
        if model == "old":
            act[:, 2] += min(DT / tau[2], 1.0) * (K[2] * c[:, 2] - act[:, 2]); a = act.copy()
        else:
            r = (1 + c[:, 2] / G) * np.sqrt(1 + (c[:, :2] ** 2).sum(1) / G ** 2)                              # 1 / cos of the commanded tilt
            goal = thrust(r) if model == "curve" else G + K[2] * G * (r - 1)
            Tm = Tm + min(DT / tau[2], 1.0) * (goal - Tm); b = Tm / np.sqrt(G ** 2 + (act[:, :2] ** 2).sum(1))    # real thrust along the real (lagging) body axis
            a = np.c_[act[:, 0] * b, act[:, 1] * b, G * b - G]
        if k >= WARM: v = v + (a - cfg.drag * v) * DT; dp = dp + v * DT
    return v, dp


def main():
    from scripts.r19.analyze_devI import D
    cfg = SimpleNamespace(**json.load(open(D / "ckpt/r19_camz26c38_s0/policy.json"))["sim_cfg"])
    for arm in sys.argv[2].split(","):
        U, V0, V1, DP, M = windows(sys.argv[1], arm, cfg); jerky = M[:, 1] > np.quantile(M[:, 1], .67)
        print(f"== {Path(sys.argv[1]).name} {arm}: {len(V0)} windows of 1 s")
        for model in ("old", "linear", "curve"):
            v, dp = rollout(U, V0, cfg, model); e, d = V1 - v, DP - dp; q = lambda x: " ".join(f"{y:+.2f}" for y in x)
            print(f"   {model:7s} velocity error: mean {q(e.mean(0))} | rms {q(np.sqrt((e ** 2).mean(0)))} | median abs {q(np.median(np.abs(e), 0))} || jerkiest third: mean z {e[jerky, 2].mean():+.2f}, calm: {e[~jerky, 2].mean():+.2f} || displacement rms {q(np.sqrt((d ** 2).mean(0)))}")


if __name__ == "__main__":
    main()
