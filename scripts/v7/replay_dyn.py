"""v7 direction 2: how well does the sim's calibrated actuator model predict SITL flights?

For oracle flights (trace.jsonl, 50 Hz, policy phase) take 1 s windows, start the model from the measured v and
measured acceleration, drive it with the logged a_cmd through per-axis delay / first-order lag / gain / drag
(diffdodge.sim.DodgeSim.step without DR), and compare positions after 1 s. Optional grid search per axis.
python scripts/v7/replay_dyn.py RUN_ROOT [--fit]
"""
import glob
import json
import sys

import numpy as np

K0, DELAY0, TAU0, DRAG0 = [0.991, 0.999, 1.567], [0.115, 0.14, 0.075], [0.11, 0.09, 0.03], 0.15
DT = 1 / 60


def windows(root, win=1.0, step=0.5):
    out = []
    for f in glob.glob(f"{root}/runs/*oracle*/attempt_*/trace.jsonl") + glob.glob(f"{root}/runs/*rgb*/attempt_*/trace.jsonl"):
        L = [json.loads(l) for l in open(f)]
        L = [r for r in L if r.get("mode") == "policy"]
        if len(L) < 100:
            continue
        t = np.array([r["t_sim"] for r in L]); p = np.array([r["p_gt"] for r in L])
        v = np.array([r["v"] for r in L]); a = np.array([r["a_cmd"] for r in L])
        for ts in np.arange(t[0] + 0.6, t[-1] - win, step):
            out.append((t, p, v, a, ts))
    return out


def predict(t, p, v, a, ts, K, delay, tau, drag, win=1.0):
    i0 = np.searchsorted(t, ts)
    j = np.searchsorted(t, ts - 0.1)
    acc = (v[i0] - v[j]) / max(t[i0] - t[j], 1e-3) + drag * v[i0]   # measured actuator state
    pp, vv, aa = p[i0].copy(), v[i0].copy(), acc.copy()
    for k in range(int(round(win / DT))):
        tk = ts + k * DT
        cmd = np.array([a[max(np.searchsorted(t, tk - delay[ax]) - 1, 0), ax] for ax in range(3)])
        aa = aa + np.minimum(DT / np.asarray(tau), 1.0) * (np.asarray(K) * cmd - aa)
        vv = vv + (aa - drag * vv) * DT
        pp = pp + vv * DT
    i1 = np.searchsorted(t, ts + win)
    return pp - p[min(i1, len(t) - 1)], p[i0] + v[i0] * win - p[min(i1, len(t) - 1)]


def err(ws, **kw):
    e = np.array([predict(*w, **kw)[0] for w in ws])
    return e


def main():
    ws = windows(sys.argv[1])
    print("windows", len(ws))
    e = np.array([predict(*w, K=K0, delay=DELAY0, tau=TAU0, drag=DRAG0) for w in ws])
    m, cv = e[:, 0], e[:, 1]
    for name, x in (("model", m), ("const-v", cv)):
        print(name, "abs err after 1 s, median / p90 per axis (x, y, z):",
              np.round(np.median(np.abs(x), 0), 3), np.round(np.percentile(np.abs(x), 90, 0), 3),
              "bias", np.round(x.mean(0), 3))
    if "--fit" in sys.argv:
        rng = np.random.default_rng(0)
        sub = [ws[i] for i in rng.choice(len(ws), min(300, len(ws)), replace=False)]
        best = {}
        for ax in range(3):
            res = []
            for K in (0.8, 0.9, 1.0, 1.1, 1.3, 1.567):
                for d in (0.05, 0.1, 0.15, 0.2, 0.25):
                    for ta in (0.03, 0.1, 0.2, 0.3):
                        kk, dd, tt = list(K0), list(DELAY0), list(TAU0)
                        kk[ax], dd[ax], tt[ax] = K, d, ta
                        ee = np.array([predict(*w, K=kk, delay=dd, tau=tt, drag=DRAG0)[0][ax] for w in sub])
                        res.append((np.sqrt((ee ** 2).mean()), K, d, ta))
            res.sort()
            cur = [r for r in res if r[1] == K0[ax] or True][:3]
            best[ax] = res[0]
            print("axis", ax, "best rmse/K/delay/tau", [tuple(round(x, 3) for x in r) for r in cur])
        print(json.dumps({str(k): v for k, v in best.items()}))


if __name__ == "__main__":
    main()
