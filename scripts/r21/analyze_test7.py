"""test7 analysis (docs/PROTOCOL_test7.md §3-§6), written before any test7 world or run exists.

Arms (one batch): rgb_ppo = current RGB system, rgb_gauss = rung A (speed policy at 5 m/s, same DA2 and margin),
rgb_e2e = rung B (picture -> acceleration trained end to end, small network, no DA2).
H-T1: rung A > current; H-T2: rung B > current. Exact one-sided McNemar on paired worlds, Holm over the two at family 0.05.
Labels, overload and rerun rules are test5's (scripts/r19/analyze_devI.py): success needs max z <= 4 m on the scored attempt;
a run is overloaded when lat_p95 > 100 ms, or when the policy never got to act (no latency sample: the machine stalled before the
first step); infra_error pairs are dropped; an overloaded pair is rerun once and dropped if still overloaded. Sensitivity: first pass only, overload rule ignored.
Descriptive: success with Wilson 95 % CIs, outcome labels, rung B against rung A, speed, time and crashes above 3 m, latency.

python -m scripts.r21.analyze_test7 [--main DIR] [--rerun DIR] [--arms rgb_ppo,rgb_gauss,rgb_e2e] [--json FILE]
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from diffdodge.evaluate import wilson
from scripts.r19.analyze_devI import D, label, load as load_rows, overloaded, pair_table
from scripts.v7.analyze_test4 import Z95, mcnemar_one_sided, newcombe_paired

BASE, A, B = "rgb_ppo", "rgb_gauss", "rgb_e2e"
HYP = {"H-T1": (A, BASE), "H-T2": (B, BASE)}
FAMILY = 0.05
MAIN, RERUN, RERUN_WORLDS = D / "runs/r21/test7", D / "runs/r21/test7_rerun", D / "worlds_test7_rerun"
NAME = {BASE: "current RGB system", A: "rung A: speed policy", B: "rung B: end to end"}


def load(root):
    """Rows of a batch. A run without a single policy step (hz.policy = 0) gets no latency, which overloaded() counts as overloaded."""
    rows = load_rows(root)
    for r in (r for arm in rows.values() for r in arm.values()):
        if r["outcome"] != "infra_error" and not (r.get("hz") or {}).get("policy"):
            r["lat_p95"] = None
    return rows


def compare(tab, new, base):
    x = [(n == "success", b == "success") for n, b, _ in tab.values()]
    cnt = dict(a=sum(p and q for p, q in x), b=sum(p and not q for p, q in x),
               c=sum(q and not p for p, q in x), d=sum(not p and not q for p, q in x))
    n = len(x)
    diff, lo, hi = newcombe_paired(cnt["a"], cnt["b"], cnt["c"], cnt["d"]) if n else (0.0, 0.0, 0.0)
    return dict(new=new, base=base, n=n, **cnt, p=mcnemar_one_sided(cnt["b"], cnt["c"]), diff=diff, ci95=[lo, hi],
                success={new: cnt["a"] + cnt["b"], base: cnt["a"] + cnt["c"]},
                labels={new: dict(Counter(v[0] for v in tab.values())), base: dict(Counter(v[1] for v in tab.values()))})


def holm(res, family=FAMILY):
    order, stop = sorted(res, key=lambda h: res[h]["p"]), False
    for i, h in enumerate(order):
        res[h]["holm_threshold"] = family / (len(order) - i)
        res[h]["passed"] = (not stop) and res[h]["p"] <= res[h]["holm_threshold"]
        stop |= not res[h]["passed"]
    return res


def first_pass(main, mrows, new, base):
    tab = {}
    for w in sorted(set(mrows.get(new, {})) & set(mrows.get(base, {}))):
        rows = {a: mrows[a][w] for a in (new, base)}
        if all(r["outcome"] != "infra_error" for r in rows.values()):
            tab[w] = (label(main, rows[new]), label(main, rows[base]), "main")
    return tab


def arm_rates(main, mrows, arms):
    out = {}
    for a in arms:
        lab = [label(main, r) for r in mrows.get(a, {}).values() if r["outcome"] != "infra_error"]
        k, n = lab.count("success"), len(lab)
        lo, hi = wilson(k, n, Z95) if n else (0.0, 0.0)
        out[a] = dict(success=k, n=n, rate=k / n if n else 0.0, wilson95=[lo, hi], labels=dict(Counter(lab)),
                      infra=sum(r["outcome"] == "infra_error" for r in mrows.get(a, {}).values()))
    return out


def flight(main, r):
    """(time below 3 m, time above 3 m, was above 3 m in the last 0.6 s, median and p95 speed) of the policy phase of one run."""
    f = Path(main) / r["run_dir"] / "trace.jsonl"
    if not f.is_file():
        return None
    T = [t for t in map(json.loads, f.read_text().splitlines()) if t["mode"] == "policy" and t.get("p_gt") is not None]
    if len(T) < 10:
        return None
    z, ts = np.array([t["p_gt"][2] for t in T]), np.array([t["t_sim"] for t in T])
    dt = np.diff(ts, append=ts[-1]).clip(0, 0.2)
    v = np.array([np.linalg.norm(t["v"]) for t in T if t.get("v") is not None])
    return float(dt[z <= 3].sum()), float(dt[z > 3].sum()), bool(z[-30:].max() > 3), float(np.median(v)), float(np.percentile(v, 95))


def describe(main, mrows, arms):
    out = {}
    for a in arms:
        lo = hi = 0.0
        crash = dict(below=0, above=0)
        med, p95, straight, lat = [], [], [], []
        for w, r in mrows.get(a, {}).items():
            if r.get("lat_p95") is not None:
                lat.append(r["lat_p95"])
            f = None if r["outcome"] == "infra_error" else flight(main, r)
            if f is None:
                continue
            lo, hi = lo + f[0], hi + f[1]
            if r["outcome"] == "collision":
                crash["above" if f[2] else "below"] += 1
            if label(main, r) == "success":
                med.append(f[3]); p95.append(f[4]); straight.append(25.0 / r["t_sim"])
        q = lambda v, p=50: round(float(np.percentile(v, p)), 3) if v else None
        out[a] = dict(share_above_3m=round(hi / max(lo + hi, 1e-9), 3), crashes=crash,
                      crashes_per_100s=dict(below=round(100 * crash["below"] / max(lo, 1e-9), 2), above=round(100 * crash["above"] / max(hi, 1e-9), 2)),
                      speed_median=q(med), speed_p95=q(p95), straight_line_speed=q(straight), lat_p95_median=q(lat), lat_p95_max=q(lat, 100),
                      overloaded=sum(overloaded(a, r) for r in mrows.get(a, {}).values()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(MAIN))
    ap.add_argument("--rerun", default=str(RERUN))
    ap.add_argument("--arms", default=",".join((BASE, A, B)))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    arms = a.arms.split(",")
    mrows = load(a.main)
    rerun = a.rerun if Path(a.rerun).is_dir() else None
    rrows = load(rerun) if rerun else {}
    pairs = {h: p for h, p in HYP.items() if p[0] in arms and p[1] in arms}
    res, sens, tables = {}, {}, {}
    for h, (new, base) in list(pairs.items()) + ([("B-A", (B, A))] if A in arms and B in arms else []):
        tab, dropped, _ = pair_table(a.main, mrows, rerun, rrows, new, base)
        res[h] = compare(tab, new, base) | dict(dropped=dropped)
        sens[h] = compare(first_pass(a.main, mrows, new, base), new, base)
        tables[h] = {w: list(v) for w, v in tab.items()}
    extra = {h: res.pop(h) for h in ("B-A",) if h in res}
    extra_s = {h: sens.pop(h) for h in ("B-A",) if h in sens}
    res, sens = holm(res), holm(sens)
    rates, desc = arm_rates(a.main, mrows, arms), describe(a.main, mrows, arms)
    pct = lambda v: f"{100 * v:.1f} %"
    print("test7, first pass, every run without infra_error:")
    for arm in arms:
        s = rates[arm]
        print(f"   {arm:9s} {NAME.get(arm, ''):22s} {s['success']}/{s['n']} = {pct(s['rate'])} [{pct(s['wilson95'][0])}; {pct(s['wilson95'][1])}]  {dict(sorted(s['labels'].items()))}  infra {s['infra']}")
    for title, R in (("confirmatory (reruns applied)", res), ("sensitivity (first pass, overload ignored)", sens), ("descriptive", extra), ("descriptive, first pass", extra_s)):
        print(title)
        for h, r in R.items():
            print(f"   {h}: {r['new']} {r['success'][r['new']]} vs {r['base']} {r['success'][r['base']]} of {r['n']}; only new {r['b']}, only base {r['c']}; "
                  f"{100 * r['diff']:+.1f} pt [{100 * r['ci95'][0]:+.1f}; {100 * r['ci95'][1]:+.1f}]; one-sided p = {r['p']:.4g}"
                  + (f" (Holm threshold {r['holm_threshold']:.3f}): {'PASS' if r['passed'] else 'not met'}" if "passed" in r else ""))
            for w, why in r.get("dropped", []):
                print(f"      dropped {w}: {why}")
    for arm in arms:
        print("  ", arm, json.dumps(desc[arm]))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(schema="dd-r21-test7-v1", main=a.main, rerun=rerun, arms=arms, rates=rates, result=res, sensitivity=sens,
                                                descriptive=dict(pairs=extra, pairs_first_pass=extra_s, flight=desc), table=tables), indent=1) + "\n")


if __name__ == "__main__":
    main()
