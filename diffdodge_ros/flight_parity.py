"""In-flight DA2 error parity (D6): compare DA2-vs-GT residuals logged by `node --pair-depth 1` against the static
capture labels (err/labels_dev.npz) and bridge v2 samples (err_v2/err.json parity_dev).

python -m diffdodge_ros.flight_parity RUN_DIR... [--err-dir $DATA/err_v2] [--max-dt 0.04] [--out X.json]

Per distance bin: mean / sd of log(DA2/GT), miss (> 1.5x), phantom (< 0.67x). Also the lag-1 (one inference,
~1/15 s) autocorrelation of the per-cell residual, which the bridge model assumed (rho = 0.7) because static
captures carry no temporal pairs.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BINS = ((0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 19.9))
D_MIN, D_MAX = 0.3, 20.0


def load_pairs(run_dir, max_dt):
    rows = []
    for line in open(Path(run_dir) / "policy_io.jsonl"):
        r = json.loads(line)
        if "da2_m" in r and abs(r.get("pair_dt", 1.0)) <= max_dt:
            rows.append((r["t"], np.asarray(r["da2_m"], np.float32), np.asarray(r["gt_m"], np.float32)))
    return rows


def residuals(da2, gt):
    return np.log(np.clip(da2, D_MIN, D_MAX)) - np.log(np.clip(gt, D_MIN, D_MAX))


def bin_stats(r, gt):
    out = []
    for lo, hi in BINS:
        b = (gt >= lo) & (gt < hi)
        if b.sum() < 20:
            continue
        rr = r[b]
        out.append(dict(bin=[lo, hi], n=int(b.sum()), mean=float(rr.mean()), sd=float(rr.std()),
                        miss=float((rr > math.log(1.5)).mean()), phantom=float((rr < math.log(0.67)).mean())))
    return out


def lag1_rho(runs, near=5.0):
    """Correlation of per-cell residual between consecutive inferences (cells with GT < near both times)."""
    a, b = [], []
    for rows in runs:
        for (t0, d0, g0), (t1, d1, g1) in zip(rows, rows[1:]):
            if t1 - t0 > 0.1:
                continue
            m = (g0 < near) & (g1 < near) & (np.abs(g1 - g0) < 0.3)
            a.append(residuals(d0, g0)[m]); b.append(residuals(d1, g1)[m])
    if not a:
        return None, 0
    a, b = np.concatenate(a), np.concatenate(b)
    return (float(np.corrcoef(a, b)[0, 1]) if a.size > 2 else None), int(a.size)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--err-dir", default="/home/sup/data/diffdodge/err_v2")
    ap.add_argument("--labels", default="/home/sup/data/diffdodge/err/labels_dev.npz")
    ap.add_argument("--max-dt", type=float, default=0.04, help="max |DA2 stamp - GT depth stamp| (s)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    runs = [load_pairs(r, a.max_dt) for r in a.runs]
    runs = [r for r in runs if r]
    if not runs:
        raise SystemExit("no paired frames (run the node with --pair-depth 1)")
    da2 = np.concatenate([np.stack([x[1] for x in r]) for r in runs])
    gt = np.concatenate([np.stack([x[2] for x in r]) for r in runs])
    flight = bin_stats(residuals(da2, gt), gt)
    L = np.load(a.labels)
    static = bin_stats(residuals(L["da2_m"].reshape(len(L["da2_m"]), -1), L["gt_m"].reshape(len(L["gt_m"]), -1)),
                       L["gt_m"].reshape(len(L["gt_m"]), -1))
    meta = json.load(open(Path(a.err_dir) / "err.json"))
    bridge = [dict(bin=p["bin"], n=p["n"], **p["bridge"]) for p in meta.get("parity_dev", [])]
    rho, n_rho = lag1_rho(runs)
    res = dict(n_runs=len(runs), n_frames=int(len(gt)), flight=flight, static_dev=static, bridge_v2=bridge,
               lag1_rho_flight=rho, lag1_pairs=n_rho, bridge_rho_assumed=0.7)
    print(f"frames {len(gt)} from {len(runs)} runs; lag-1 rho (GT<5 m) flight = {rho} (bridge assumes 0.7), n={n_rho}")
    print("| bin | n flight | mean F/S/B | sd F/S/B | miss F/S/B | phantom F/S/B |")
    print("|---|---|---|---|---|---|")
    key = lambda L: {tuple(x["bin"]): x for x in L}
    S, B = key(static), key(bridge)
    for f in flight:
        k = tuple(f["bin"]); s, b = S.get(k, {}), B.get(k, {})
        fmt = lambda name: "/".join("—" if d.get(name) is None else f"{d[name]:.3f}" for d in (f, s, b))
        print(f"| {k[0]}–{k[1]} | {f['n']} | {fmt('mean')} | {fmt('sd')} | {fmt('miss')} | {fmt('phantom')} |")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
