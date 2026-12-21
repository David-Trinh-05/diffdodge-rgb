"""R19 devI analysis, fixed before any devI world or run exists (scripts/r19/GATE.md, Addendum F).

H1: oracle > oracle_x (CAND vs v4c32, Gazebo depth); H2: rgb_ppo > rgb_gauss (CAND + a 0.1 vs v4c32 + a 0.05).
Exact one-sided McNemar per hypothesis, Holm over the two at family 0.05. Labels and overload rules as test4
(PROTOCOL_test4 §5/§6): success only with max z <= 4 m on the scored attempt ("ceiling" otherwise); a run is
overloaded when lat_p95 > 30 ms (oracle arms) or > 100 ms (RGB arms); infra_error pairs are dropped. A pair with an
overloaded run is rerun when idle (--rerun DIR); if it is still overloaded, or no rerun exists, it is dropped and
reported.

  python -m scripts.r19.analyze_devI [--main DIR] [--rerun DIR] [--rerun-list] [--json FILE]
  (--h1/--h2 NEW:BASE only to check this script on an older batch)
"""
import argparse
from collections import Counter
import glob
import json
from pathlib import Path

from scripts.v7.analyze_test4 import mcnemar_one_sided, newcombe_paired, z_max

D = Path("/home/sup/data/diffdodge")


def load(root):
    rows = {}
    for f in glob.glob(str(Path(root) / "results" / "*.json")):
        r = json.load(open(f))
        rows.setdefault(r["system"], {})[r["world_id"]] = r
    return rows


def overloaded(arm, row):
    limit = 30.0 if arm.startswith("oracle") else 100.0
    lat = row.get("lat_p95")
    return row["outcome"] != "infra_error" and (lat is None or lat > limit)


def label(root, row):
    if row["outcome"] != "success":
        return row["outcome"]
    z = z_max(root, row)
    return "success" if z is not None and z <= 4.0 else "ceiling"


def pair_table(main, mrows, rerun, rrows, new, base):
    """{world: (new_label, base_label, "main" | "rerun")} plus dropped [(world, reason)] and the worlds needing a rerun."""
    out, dropped, need = {}, [], []
    for w in sorted(set(mrows.get(new, {})) & set(mrows.get(base, {}))):
        root, src, rows = main, "main", {a: mrows[a][w] for a in (new, base)}
        if any(r["outcome"] == "infra_error" for r in rows.values()):
            dropped.append((w, "infra_error")); continue
        if any(overloaded(a, rows[a]) for a in rows):
            if rerun is None or any(w not in rrows.get(a, {}) for a in rows):
                need.append(w); dropped.append((w, "overloaded, no rerun")); continue
            root, src, rows = rerun, "rerun", {a: rrows[a][w] for a in (new, base)}
            if any(r["outcome"] == "infra_error" or overloaded(a, r) for a, r in rows.items()):
                dropped.append((w, "overloaded or infra_error on rerun")); continue
        out[w] = (label(root, rows[new]), label(root, rows[base]), src)
    return out, dropped, need


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(D / "runs/r19/devI"))
    ap.add_argument("--rerun", default=None)
    ap.add_argument("--h1", default="oracle:oracle_x")
    ap.add_argument("--h2", default="rgb_ppo:rgb_gauss")
    ap.add_argument("--rerun-list", action="store_true", help="print worlds whose pair needs a rerun, then stop")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    mrows = load(a.main)
    rrows = load(a.rerun) if a.rerun else {}
    hyp = {"H1": a.h1.split(":"), "H2": a.h2.split(":")}
    if a.rerun_list:
        for h, (new, base) in hyp.items():
            _, _, need = pair_table(a.main, mrows, None, {}, new, base)
            print(f"{h} {new}/{base}: {len(need)} worlds to rerun: {' '.join(need)}")
        return
    res = {}
    for h, (new, base) in hyp.items():
        tab, dropped, _ = pair_table(a.main, mrows, a.rerun, rrows, new, base)
        x = [(n == "success", b == "success") for n, b, _ in tab.values()]
        cnt = dict(a=sum(p and q for p, q in x), b=sum(p and not q for p, q in x),
                   c=sum(q and not p for p, q in x), d=sum(not p and not q for p, q in x))
        diff, lo, hi = newcombe_paired(cnt["a"], cnt["b"], cnt["c"], cnt["d"]) if x else (0.0, 0.0, 0.0)
        res[h] = dict(new=new, base=base, n=len(x), **cnt, p=mcnemar_one_sided(cnt["b"], cnt["c"]),
                      diff=diff, ci95=[lo, hi], dropped=dropped,
                      labels={new: dict(Counter(v[0] for v in tab.values())), base: dict(Counter(v[1] for v in tab.values()))},
                      table={w: list(v) for w, v in tab.items()})
    order = sorted(res, key=lambda h: res[h]["p"])
    stop = False
    for i, h in enumerate(order):       # Holm, two hypotheses, family alpha 0.05
        thr = 0.05 / (len(order) - i)
        res[h]["holm_threshold"] = thr
        res[h]["rejected"] = (not stop) and res[h]["p"] <= thr
        stop = stop or not res[h]["rejected"]
    for h in ("H1", "H2"):
        r = res[h]
        print(f"{h}: {r['new']} > {r['base']}  n = {r['n']} pairs (dropped {len(r['dropped'])})")
        print(f"   success {r['a'] + r['b']} vs {r['a'] + r['c']}; only new {r['b']}, only base {r['c']}; "
              f"one-sided p = {r['p']:.4f}, Holm threshold {r['holm_threshold']:.3f} -> "
              f"{'REJECT H0 (pass)' if r['rejected'] else 'not rejected'}")
        print(f"   paired difference {100 * r['diff']:+.1f} pt, 95 % CI [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]")
        for arm, c in r["labels"].items():
            print(f"   {arm:10s} {dict(sorted(c.items()))}")
        for w, why in r["dropped"]:
            print(f"   dropped {w}: {why}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(schema="dd-r19-devI-v1", main=a.main, rerun=a.rerun, result=res), indent=1))


if __name__ == "__main__":
    main()
