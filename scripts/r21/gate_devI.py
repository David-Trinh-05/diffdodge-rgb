"""R21: decide one rung on PX4 SITL devI with the gate written on 2026-12-22, before any R21 flight on PX4.

All three on the 100 devI worlds: >= 68 successes by outcome, >= 64 successes with the 4 m ceiling rule, <= 27 collisions.
Rule for bad runs, fixed 2026-12-22 23:05 (no R21 flight existed): the first pass counts as it is, like the stored numbers of
the current system (58 / 54 / 27); a run with infra_error, or an RGB run with lat_p95 > 100 ms, is listed. If more than 10 runs
are listed, those worlds are flown once more on an idle machine (--rerun DIR) and the second result replaces the first.
The paired comparison with the stored flights of the current system is printed for information only: another batch, another night.

python -m scripts.r21.gate_devI ROOT SYSTEM [--rerun DIR]       e.g. $D/runs/r21/sitl_devI_A rgb_ppo ; $D/runs/r21/sitl_devI_B rgb_e2e
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.r19.analyze_devI import D, label, load
from scripts.r21.analyze_test7 import describe
from scripts.v7.analyze_test4 import mcnemar_one_sided, newcombe_paired

GATE = dict(raw=68, ceiling=64, collisions=27)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("system"); ap.add_argument("--rerun")
    ap.add_argument("--base", default=str(D / "runs/r19/devI")); ap.add_argument("--base-system", default="rgb_ppo"); a = ap.parse_args()
    R = load(a.root).get(a.system, {}); src = {w: a.root for w in R}
    bad = sorted(w for w, r in R.items() if r["outcome"] == "infra_error" or (r.get("lat_p95") or 0) > 100)
    if a.rerun and len(bad) > 10:
        Q = load(a.rerun).get(a.system, {})
        for w in bad:
            if w in Q: R[w], src[w] = Q[w], a.rerun
    raw, lab = Counter(r["outcome"] for r in R.values()), {w: label(src[w], r) for w, r in R.items()}
    c = Counter(lab.values()); n = len(R)
    print(f"{a.root} {a.system}: {n} worlds; outcomes {dict(raw)}; with the 4 m rule {dict(c)}")
    print(f"infra_error or lat_p95 > 100 ms on the first pass: {len(bad)} {bad if len(bad) <= 12 else bad[:12] + ['...']}" + ("  -> more than 10: rerun needed" if len(bad) > 10 and not a.rerun else ""))
    ok = dict(raw=raw["success"] >= GATE["raw"], ceiling=c["success"] >= GATE["ceiling"], collisions=raw["collision"] <= GATE["collisions"])
    print(f"gate: outcome {raw['success']} (>= {GATE['raw']}) {ok['raw']}; 4 m rule {c['success']} (>= {GATE['ceiling']}) {ok['ceiling']}; collisions {raw['collision']} (<= {GATE['collisions']}) {ok['collisions']}")
    if n < 100:
        print(f"INCOMPLETE: {n}/100 worlds, no decision")
    else:
        print("DECISION:", "PASS" if all(ok.values()) else "NOT MET")
    B = load(a.base).get(a.base_system, {}); W = sorted(set(R) & set(B)); b0 = {w: label(a.base, B[w]) == "success" for w in W}; x = {w: lab[w] == "success" for w in W}
    q = (sum(x[w] and b0[w] for w in W), sum(x[w] and not b0[w] for w in W), sum(b0[w] and not x[w] for w in W), sum(not x[w] and not b0[w] for w in W))
    d, lo, hi = newcombe_paired(*q)
    print(f"information only, stored flights of the current system on the same {len(W)} worlds: {sum(b0.values())}; only new {q[1]}, only current {q[2]}; "
          f"{100 * d:+.1f} pt [{100 * lo:+.1f}; {100 * hi:+.1f}], one-sided p = {mcnemar_one_sided(q[1], q[2]):.3g}")
    print(json.dumps(describe(a.root, {a.system: R} if not a.rerun else load(a.root), (a.system,))[a.system]))


if __name__ == "__main__":
    main()
