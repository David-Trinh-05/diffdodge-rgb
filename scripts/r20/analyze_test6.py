"""test6 analysis (docs/PROTOCOL_test6.md §3-§6), written before any test6 world or run exists.

H-A1 (primary, non-inferiority): the 95 % Newcombe (method 10) CI of the paired success difference
      rgb_anchor - rgb_ppo has its lower bound above -0.10.
H-A2 (secondary, fixed sequence: only if H-A1 holds): exact one-sided McNemar, rgb_anchor > rgb_ppo, p <= 0.05.
Labels, overload and rerun rules are test5's (scripts/r19/analyze_devI.py): success needs max z <= 4 m on the scored
attempt; a run is overloaded when lat_p95 > 100 ms (RGB arms); infra_error pairs are dropped; an overloaded pair is
rerun once and dropped if still overloaded. Sensitivity: first pass only, overload rule ignored.
Descriptive: success with Wilson 95 % CIs, outcome labels, latency, anchoring statistics (vio_anchor.json) and the
in-flight depth error of each arm (policy_io.jsonl frames whose Gazebo depth has the same stamp).

python -m scripts.r20.analyze_test6 [--main DIR] [--rerun DIR] [--json FILE]
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from diffdodge.evaluate import wilson
from scripts.r19.analyze_devI import D, label, load, overloaded, pair_table
from scripts.v7.analyze_test4 import Z95, mcnemar_one_sided, newcombe_paired

NEW, BASE = "rgb_anchor", "rgb_ppo"
NI_MARGIN, SUP_ALPHA = 0.10, 0.05
MAIN, RERUN, RERUN_WORLDS = D / "runs/r20/test6", D / "runs/r20/test6_rerun", D / "worlds_test6_rerun"
SAME_FRAME = 0.004
ONE_FRAME = 0.04   # extra (PROTOCOL_test6_sai_lech.md, D1): the node logs the newest depth frame after inference


def decide(tab):
    x = [(n == "success", b == "success") for n, b, _ in tab.values()]
    cnt = dict(a=sum(p and q for p, q in x), b=sum(p and not q for p, q in x),
               c=sum(q and not p for p, q in x), d=sum(not p and not q for p, q in x))
    n = len(x)
    diff, lo, hi = newcombe_paired(cnt["a"], cnt["b"], cnt["c"], cnt["d"]) if n else (0.0, 0.0, 0.0)
    h1 = n > 0 and lo > -NI_MARGIN
    p = mcnemar_one_sided(cnt["b"], cnt["c"])
    out = dict(n=n, **cnt, diff=diff, ci95=[lo, hi], H_A1=dict(margin=-NI_MARGIN, passed=bool(h1)),
               H_A2=dict(p_one_sided=p, alpha=SUP_ALPHA, tested=bool(h1), passed=bool(h1 and p <= SUP_ALPHA)))
    for arm, k in ((NEW, cnt["a"] + cnt["b"]), (BASE, cnt["a"] + cnt["c"])):
        lo_w, hi_w = wilson(k, n, Z95) if n else (0.0, 0.0)
        out[arm] = dict(success=k, rate=k / n if n else 0.0, wilson95=[lo_w, hi_w])
    out["labels"] = {NEW: dict(Counter(v[0] for v in tab.values())), BASE: dict(Counter(v[1] for v in tab.values()))}
    return out


def first_pass(main, mrows):
    tab = {}
    for w in sorted(set(mrows.get(NEW, {})) & set(mrows.get(BASE, {}))):
        rows = {a: mrows[a][w] for a in (NEW, BASE)}
        if any(r["outcome"] == "infra_error" for r in rows.values()):
            continue
        tab[w] = (label(main, rows[NEW]), label(main, rows[BASE]), "main")
    return tab


def latency(mrows):
    out = {}
    for arm in (NEW, BASE):
        lat = [r["lat_p95"] for r in mrows.get(arm, {}).values() if r.get("lat_p95") is not None]
        out[arm] = dict(runs=len(lat), median=float(np.median(lat)) if lat else None,
                        p90=float(np.percentile(lat, 90)) if lat else None, max=max(lat) if lat else None,
                        overloaded=sum(overloaded(arm, r) for r in mrows.get(arm, {}).values()))
    return out


def vio(main, mrows):
    tot = Counter()
    pts, ms = [], []
    for r in mrows.get(NEW, {}).values():
        f = Path(main) / r["run_dir"] / "vio_anchor.json"
        if not f.is_file():
            tot["runs_without_file"] += 1
            continue
        s = json.loads(f.read_text())
        tot["runs"] += 1
        for k in ("frames", "anchored", "few_points", "no_depth", "shape_mismatch"):
            tot[k] += s[k]
        if s["pts_median"] is not None:
            pts.append(s["pts_median"])
        if s["anchor_ms_p95"] is not None:
            ms.append(s["anchor_ms_p95"])
    frames = max(tot["frames"], 1)
    return dict(**tot, anchored_frac=tot["anchored"] / frames, no_depth_frac=tot["no_depth"] / frames,
                pts_median_of_runs=float(np.median(pts)) if pts else None,
                anchor_ms_p95_median=float(np.median(ms)) if ms else None, anchor_ms_p95_max=max(ms) if ms else None)


def inflight(main, mrows, arm, seed=0, n_boot=2000, max_dt=SAME_FRAME):
    """Per run: share of near cells (Gazebo grid < 4 m) where the policy's depth (after anchoring and margin) is
    <= the Gazebo depth (coverage), and < half of it (over-shrink); equal weight per run, bootstrap over runs."""
    cov, shr, frames_total = [], [], [0]
    for r in mrows.get(arm, {}).values():
        f = Path(main) / r["run_dir"] / "policy_io.jsonl"
        if not f.is_file():
            continue
        k_cov = k_shr = k_n = 0
        n_frames = 0
        for line in f.read_text().splitlines():
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "gt_m" not in s or abs(s.get("pair_dt", 1.0)) >= max_dt:
                continue
            a, g = np.asarray(s["da2_m"], float), np.asarray(s["gt_m"], float)
            near = np.isfinite(g) & (g > 0) & (g < 4.0) & np.isfinite(a)
            n_frames += 1
            k_n += int(near.sum())
            k_cov += int((a[near] <= g[near]).sum())
            k_shr += int((a[near] < g[near] / 2).sum())
        frames_total[0] += n_frames
        if k_n:
            cov.append(k_cov / k_n)
            shr.append(k_shr / k_n)
    if not cov:
        return dict(runs=0, frames=0)
    rng = np.random.default_rng(seed)
    cov, shr = np.asarray(cov), np.asarray(shr)
    idx = rng.integers(0, len(cov), (n_boot, len(cov)))
    ci = lambda v: [float(np.percentile(v[idx].mean(1), 2.5)), float(np.percentile(v[idx].mean(1), 97.5))]
    return dict(runs=len(cov), frames=frames_total[0], coverage=float(cov.mean()), coverage_ci95=ci(cov),
                shrink=float(shr.mean()), shrink_ci95=ci(shr))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(MAIN))
    ap.add_argument("--rerun", default=str(RERUN))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    mrows = load(a.main)
    rerun = a.rerun if Path(a.rerun).is_dir() else None
    rrows = load(rerun) if rerun else {}
    tab, dropped, _ = pair_table(a.main, mrows, rerun, rrows, NEW, BASE)
    res = decide(tab)
    res["dropped"] = dropped
    res["table"] = {w: list(v) for w, v in tab.items()}
    sens = decide(first_pass(a.main, mrows))
    desc = dict(latency=latency(mrows), vio=vio(a.main, mrows),
                inflight={arm: inflight(a.main, mrows, arm) for arm in (NEW, BASE)},
                inflight_one_frame={arm: inflight(a.main, mrows, arm, max_dt=ONE_FRAME) for arm in (NEW, BASE)})
    pct = lambda v: f"{100 * v:.1f} %"
    print(f"test6: {NEW} vs {BASE}, n = {res['n']} pairs (dropped {len(dropped)})")
    for arm in (NEW, BASE):
        s = res[arm]
        print(f"   {arm:10s} success {s['success']}/{res['n']} = {pct(s['rate'])} "
              f"[{pct(s['wilson95'][0])}; {pct(s['wilson95'][1])}]  {dict(sorted(res['labels'][arm].items()))}")
    print(f"   only {NEW} {res['b']}, only {BASE} {res['c']}; paired difference {100 * res['diff']:+.1f} pt, "
          f"95 % CI [{100 * res['ci95'][0]:+.1f}; {100 * res['ci95'][1]:+.1f}]")
    print(f"   H-A1 non-inferiority (lower bound > {-100 * NI_MARGIN:.0f} pt): "
          f"{'PASS' if res['H_A1']['passed'] else 'not met'}")
    print(f"   H-A2 superiority (one-sided McNemar p = {res['H_A2']['p_one_sided']:.4f}, alpha {SUP_ALPHA}): "
          + ("PASS" if res["H_A2"]["passed"] else ("not met" if res["H_A2"]["tested"] else "not tested (H-A1 not met)")))
    print(f"   sensitivity (first pass, overload ignored): n = {sens['n']}, difference {100 * sens['diff']:+.1f} pt "
          f"[{100 * sens['ci95'][0]:+.1f}; {100 * sens['ci95'][1]:+.1f}], H-A1 {'PASS' if sens['H_A1']['passed'] else 'not met'}")
    for w, why in dropped:
        print(f"   dropped {w}: {why}")
    print("   latency:", json.dumps(desc["latency"]))
    print("   anchoring:", json.dumps(desc["vio"]))
    print("   in-flight depth (same stamp):", json.dumps(desc["inflight"]))
    print("   in-flight depth (within one frame, extra):", json.dumps(desc["inflight_one_frame"]))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(schema="dd-r20-test6-v1", main=a.main, rerun=rerun, result=res,
                                                sensitivity=sens, descriptive=desc), indent=1) + "\n")


if __name__ == "__main__":
    main()
