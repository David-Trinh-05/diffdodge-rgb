"""R21: does PX4 answer the commands of the RGB flights as the simulator assumes? (logged dev flights, CPU only)

Every policy tick of a logged flight starts an open-loop roll-out of the simulator's own motion model (delay, gain, lag, drag of SimCfg)
with the commands that were really sent; after 1 s the predicted velocity and displacement are compared with the logged ones.
Also: time from the picture's stamp to the command, by arm. Printed per arm: bias and spread per axis, split by the vertical command.
python -m scripts.r21.openloop_check ROOT ARM[,ARM]"""
import json, sys
from pathlib import Path

import numpy as np

from types import SimpleNamespace

from scripts.r19.analyze_devI import D as DATA, load

C = SimpleNamespace(**json.load(open(DATA / "ckpt/r19_camz26c38_s0/policy.json"))["sim_cfg"]); DT = 1 / 60; H = 60


def flight(run):
    P = [json.loads(l) for l in open(run / "policy_io.jsonl")]; T = [t for t in map(json.loads, open(run / "trace.jsonl")) if t.get("p_gt") is not None and t.get("v") is not None]
    t, p, v = (np.array([r[k] for r in T], float) for k in ("t_sim", "p_gt", "v")); keep = np.r_[True, np.diff(t) > 0]; t, p, v = t[keep], p[keep], v[keep]
    return np.array([q["t"] for q in P]), np.array([q["stamp"] for q in P]), np.array([q["a_raw"] for q in P], float).reshape(len(P), -1)[:, :3], t, p, v


def main():
    root = Path(sys.argv[1]); K = np.array(C.K); print("gain", K, "delay", C.delay_s, "tau", C.tau, "drag", C.drag)
    for arm in sys.argv[2].split(","):
        E, D, Z, lat, J = [], [], [], [], []
        for w, r in sorted(load(root)[arm].items()):
            if r["outcome"] == "infra_error": continue
            tc, st, a, t, p, v = flight(root / r["run_dir"]); lat += list(1000 * (tc - st))
            a = np.c_[a[:, :2] * np.minimum(1, C.a_max_xy / np.maximum(np.linalg.norm(a[:, :2], axis=1), 1e-6))[:, None], a[:, 2].clip(-C.a_max_z, C.a_max_z)]
            end = min(t[-1], tc[-1]) - (1.0 if r["outcome"] == "collision" else 0.0); jerk = np.linalg.norm(np.diff(a, axis=0), axis=1)   # last second of a crash left out: contact forces
            for i in range(8, len(tc), 6):
                t0 = tc[i]
                if t0 + H * DT > end - .15: break
                f = lambda q, y: np.stack([np.interp(q, t, y[:, j]) for j in range(3)], -1)
                g = np.arange(H + 40) * DT + t0 - 40 * DT                                                     # command seen by each axis, warm-up of 40 substeps for the lag state
                act = np.zeros(3); vv = f(np.array([t0]), v)[0].copy(); pp = np.zeros(3); v0 = vv.copy()
                cmd = np.stack([a[(np.searchsorted(tc, g - (C.delay_s[j] - 0.030), side="right") - 1).clip(0), j] for j in range(3)], -1)   # 30 ms of the model's delay is picture -> command, already in tc
                for k in range(len(g)):
                    act = act + np.minimum(DT / np.array(C.tau), 1.0) * (K * cmd[k] - act)
                    if k >= 40: vv = vv + (act - C.drag * vv) * DT; pp = pp + vv * DT
                q1 = np.array([t0, t0 + H * DT]); d = f(q1, p); vr = f(q1, v)[1]
                E.append(vr - vv); D.append(d[1] - d[0] - pp); Z.append([a[i, 2], d[0][2], vr[2] - v0[2]]); J.append(jerk[max(i - 2, 0): i + 14].mean())
        E, D, Z, J = map(np.array, (E, D, Z, J)); lat = np.array(lat); q = np.quantile(J, [.33, .67])
        print(f"== {root.name} {arm}: change of command per tick, median {np.median(J):.2f} m/s2; {len(E)} windows of 1 s; picture stamp -> command: median {np.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms")
        for n, m in (("all", np.ones(len(E), bool)), ("command up (a_z > 1)", Z[:, 0] > 1), ("command down (a_z < -1)", Z[:, 0] < -1), ("above 3 m", Z[:, 1] > 3), (f"calm commands (< {q[0]:.2f})", J < q[0]), (f"jerky commands (> {q[1]:.2f})", J > q[1])):
            if m.sum() < 50: continue
            print(f"   {n:28s} n={m.sum():5d}  velocity error after 1 s (logged - model) mean {np.round(E[m].mean(0), 2)} rms {np.round(np.sqrt((E[m] ** 2).mean(0)), 2)} median|.| {np.round(np.median(np.abs(E[m]), 0), 2)} | displacement mean {np.round(D[m].mean(0), 2)} rms {np.round(np.sqrt((D[m] ** 2).mean(0)), 2)}")


if __name__ == "__main__":
    main()
