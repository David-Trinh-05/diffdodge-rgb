"""Per-cell ego-motion consistency of DA2 as a predictor of its own overestimation (train worlds, ft_v3b)."""
import numpy as np
F = list(np.load("/home/sup/data/diffdodge/runs/r19/flights_g.npy", allow_pickle=True))

def auc(score, label):
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

for k in (2, 3, 5):
    S, L, E, D = [], [], [], []
    for f in F:
        d, g, x = f["da2"], f["g"], f["p"][:, 0]
        for i in range(k, len(d)):
            dxf = x[i] - x[i - k]
            if dxf < 0.25 or f["stamp"][i] - f["stamp"][i - k] > 0.6:
                continue
            m = (g[i] < 4) & (g[i] > 0.4) & (d[i] < 4) & (d[i - k] < 6)
            if m.sum() == 0:
                continue
            pred = d[i - k][m] - dxf                 # static-scene prediction from DA2's own earlier frame
            S.append(np.abs(d[i][m] - pred) / dxf)    # motion residual, in units of distance flown
            ell = np.log(d[i][m] / g[i][m]); E.append(ell); L.append(ell > np.log(1.2)); D.append(d[i][m])
    S, L, E, D = map(np.concatenate, (S, L, E, D))
    print(f"k={k}: cells {S.size}, overest>1.2 rate {L.mean():.3f}, AUC(motion residual -> overest) {auc(S, L):.3f}, "
          f"AUC(-da2 depth -> overest) {auc(-D, L):.3f}")
    # does the residual separate the tail? ratio quantile 0.95 in low/high residual halves
    med = np.median(S)
    for name, sel in (("low-resid", S <= med), ("high-resid", S > med)):
        print(f"    {name}: ratio p95 {np.exp(np.quantile(E[sel], .95)):.3f}  overest rate {L[sel].mean():.3f}")
