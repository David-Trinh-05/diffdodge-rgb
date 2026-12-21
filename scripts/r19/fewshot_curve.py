"""R19: how many scenes does the per-bin quantile calibration need? Sim analog for the D435 protocol (real_cal = 8 layouts).
Data: policy-grid pairs (DA2 ft_v3b vs Gazebo GT, GT moved to the RGB time) logged in DAgger flights on TRAIN worlds
(runs/v7/r0..r4). Fit flights = rounds r0-r2, held-out flights = r3-r4 (different worlds). alpha = 0.05, v10 fit()."""
import sys
import numpy as np
sys.path.insert(0, "/home/sup/DA2/scripts/v7")
from conformal_depth import fit, apply
F = list(np.load(sys.argv[1], allow_pickle=True))

def frames(f):
    ok = np.abs(f["stamp"] - f["gt_stamp"]) < 0.25
    return f["da2"][ok], f["g"][ok]

fitF = [frames(f) for f in F if f["rnd"] in ("r0", "r1", "r2")]
P_te = np.concatenate([frames(f)[0] for f in F if f["rnd"] in ("r3", "r4")]); G_te = np.concatenate([frames(f)[1] for f in F if f["rnd"] in ("r3", "r4")])
m = G_te < 4.0
def score(q):
    d = apply(P_te, q); r = d[m] / G_te[m]
    return np.mean(r <= 1.0), np.median(r)
qa = fit(np.concatenate([x[0] for x in fitF]), np.concatenate([x[1] for x in fitF]), 0.05)
ca, sa = score(qa)
print(f"fit flights {len(fitF)}, held-out frames {len(P_te)}; all-fit q={np.round(qa, 2)} coverage {ca:.3f} median d'/g {sa:.3f}")
rng = np.random.default_rng(15)
print("n_flights  frames~  coverage mean [p5, p95]   P(coverage>=0.90)   median d'/g mean")
for n in (1, 2, 3, 5, 8, 12, 20, 40):
    cov, shr, fr = [], [], []
    for _ in range(200):
        idx = rng.choice(len(fitF), n, replace=False)
        p = np.concatenate([fitF[i][0] for i in idx]); g = np.concatenate([fitF[i][1] for i in idx])
        c, s = score(fit(p, g, 0.05)); cov.append(c); shr.append(s); fr.append(len(p))
    cov = np.array(cov)
    print(f"{n:9d}  {int(np.mean(fr)):7d}  {cov.mean():.3f} [{np.quantile(cov,.05):.3f}, {np.quantile(cov,.95):.3f}]      {np.mean(cov >= .90):.2f}               {np.mean(shr):.3f}")
