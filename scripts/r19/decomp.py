"""How much of the near-field DA2 log-error is a per-frame scale (motion-observable) vs per-cell?"""
import numpy as np
F = list(np.load("/home/sup/data/diffdodge/runs/r19/ticks.npy", allow_pickle=True))
rows = []
for f in F:
    dx = np.array([np.interp(gs, f["stamp"], f["p"][:, 0]) for gs in f["gt_stamp"]]) - f["p"][:, 0]  # x(st)-x(stamp)
    g = f["gt"] + dx[:, None, None]                     # GT z-depth moved to the RGB time (pure translation along x)
    f["g"] = g
    for i in range(len(g)):
        m = (g[i] < 4.0) & (g[i] > 0.4) & (f["da2"][i] < 19.9)
        if m.sum() >= 4 and abs(dx[i]) < 0.25:
            rows.append((f["rnd"], f["world"], i, np.log(f["da2"][i][m] / g[i][m])))
allv = np.concatenate([r[3] for r in rows]); fm = np.array([np.median(r[3]) for r in rows])
within = np.concatenate([r[3] - np.median(r[3]) for r in rows])
print(f"frames {len(rows)} cells {allv.size}")
print(f"near-cell log(da2/gt): median {np.median(allv):+.3f}  ratio p50 {np.exp(np.median(allv)):.3f} p90 {np.exp(np.quantile(allv,.9)):.3f} p10 {np.exp(np.quantile(allv,.1)):.3f}")
print(f"var total {allv.var():.4f}  between-frame (frame medians) {fm.var():.4f}  within-frame {within.var():.4f}")
print(f"MAD total {np.median(np.abs(allv-np.median(allv))):.4f}  MAD within {np.median(np.abs(within)):.4f}")
# coverage-style: after dividing by the TRUE frame median ratio (oracle frame scale), what spread remains?
for q in (0.9, 0.95):
    print(f"q{q}: total ratio {np.exp(np.quantile(allv,q)):.3f}  within-frame ratio {np.exp(np.quantile(within,q)):.3f}")
np.save("/home/sup/data/diffdodge/runs/r19/flights_g.npy", np.array(F, dtype=object), allow_pickle=True)
