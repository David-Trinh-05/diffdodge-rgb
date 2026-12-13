"""v10: conformal calibration of DA2 depth on the 12x16 policy grid (in-flight RGB/GT pairs).

Calibrate on capture_flight/train, test on capture_flight/dev. For each DA2-depth bin, the multiplicative margin
q_b = (1-alpha) quantile of r = DA2/GT over near cells (GT < 4 m); flight-time correction d' = d / q_b(d).
python scripts/v7/conformal_depth.py --da2 FILE [--n-cal 2500] [--out JSON]
"""
import argparse, glob, json, random, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from diffdodge.da2 import infer
from diffdodge.depth_proc import depth_proc, obs_to_depth

C = "/home/sup/data/diffdodge/capture_flight"
BINS = np.array([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 99.0])
P_MAX = 4.0


def grids(predict, files):
    P, G = [], []
    for f in files:
        rgb = np.array(Image.open(f).convert("RGB"))
        gt = np.load(f.replace("rgb.png", "depth.npy")).astype(np.float32)
        with torch.no_grad():
            pr = predict(rgb)[0].float().cpu()
        P.append(obs_to_depth(depth_proc(pr[None], 20))[0, 0].numpy())
        G.append(obs_to_depth(depth_proc(torch.from_numpy(gt)[None], 20))[0, 0].numpy())
    return np.stack(P), np.stack(G)


def fit(p, g, alpha):
    m = g < 4.0
    q = np.ones(len(BINS) - 1)
    for i in range(len(BINS) - 1):
        s = m & (p >= BINS[i]) & (p < BINS[i + 1])
        # bins whose prediction is >= P_MAX are DA2 misses (obstacle read as background): a multiplicative margin
        # cannot fix them without shrinking all free space, so they keep q = 1 and are reported as the miss rate
        if s.sum() >= 30 and BINS[i] < P_MAX:
            q[i] = max(1.0, np.quantile(p[s] / g[s], 1 - alpha))
    # the flight node needs q non-increasing (so d/q(d) commutes with min-pool): raise q to the max of farther bins
    return np.maximum.accumulate(q[::-1])[::-1]


def apply(p, q):
    idx = np.clip(np.digitize(p, BINS) - 1, 0, len(q) - 1)
    return p / q[idx]


def report(name, p, g):
    m = g < 4.0
    r = p[m] / g[m]
    near = g < 2.0
    print(f"{name:22s} coverage(d'<=GT, GT<4m)={np.mean(r <= 1.0):.3f}  over>1.2={np.mean(r > 1.2):.3f}  "
          f"median ratio={np.median(r):.3f}  coverage GT<2m={np.mean(p[near] <= g[near]):.3f}  "
          f"free-space shrink (GT>=6m, median d'/GT)={np.median(p[g >= 6] / g[g >= 6]):.3f}  "
          f"miss (GT<2m, d'>=4m)={np.mean(p[near] >= 4.0):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.2, 0.1, 0.05])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--da2")
    src.add_argument("--tinygrid", help="v10 TinyGrid checkpoint (diffdodge/tinygrid.py)")
    ap.add_argument("--n-cal", type=int, default=2500)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.tinygrid:
        from diffdodge import tinygrid
        tg = tinygrid.load(a.tinygrid)
        predict = lambda rgb: tinygrid.predict_depth(tg, rgb)
    else:
        model = infer.load_model(a.da2)
        predict = lambda rgb: infer.predict(model, rgb)
    cal = sorted(glob.glob(f"{C}/train/*/*/rgb.png")); random.Random(0).shuffle(cal); cal = cal[:a.n_cal]
    dev = sorted(glob.glob(f"{C}/dev/*/*/rgb.png"))
    pc, gc = grids(predict, cal); pd, gd = grids(predict, dev)
    report("raw", pd, gd)
    report("delta=0.1", pd - 0.1, gd)
    out = {"bins": BINS.tolist()}
    for alpha in a.alphas:
        q = fit(pc, gc, alpha)
        out[str(alpha)] = q.tolist()
        report(f"conformal a={alpha}", apply(pd, q), gd)
        print("   q per bin:", np.round(q, 3).tolist())
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
