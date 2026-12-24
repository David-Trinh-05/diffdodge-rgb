"""R21: paired comparison of two arms of rgb_loop.jsonl on the worlds both flew (latest record of each set wins).

python -m scripts.r21.paired SPEC_A SPEC_B [SET,SET,...]       SPEC as printed, e.g. 'r21_speed_s0*5:da2:0.1' 'r19_camz26c38_s0:da2:0.1'
Only records of one motion model are used: R21_DYN=1 (default, the first simulator), 2 or 3 (dyn2.py).
"""
import json, os, sys
from math import comb, sqrt

A, B = sys.argv[1:3]; sets = sys.argv[3].split(",") if len(sys.argv) > 3 else None
R = {}
for l in open("/home/sup/data/diffdodge/runs/r21/rgb_loop.jsonl"):
    r = json.loads(l)
    if r["n"] >= 80 and r.get("dyn", 1) == int(os.environ.get("R21_DYN", "1")) and (sets is None or r["set"] in sets):
        R[r["set"], r["spec"].replace("gt~0", "gt")] = r["per_world"]


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return c - h, c + h


tot = [0, 0, 0, 0]; oc = {A: {}, B: {}}
for s in sorted({k[0] for k in R}):
    if (s, A) in R and (s, B) in R:
        a, b = R[s, A], R[s, B]; w = sorted(set(a) & set(b)); x = [a[i] == "success" for i in w]; y = [b[i] == "success" for i in w]
        c = (sum(p and q for p, q in zip(x, y)), sum(p and not q for p, q in zip(x, y)), sum(q and not p for p, q in zip(x, y)), len(w))
        print(f"{s}: A {sum(x)}/{len(w)}  B {sum(y)}/{len(w)}  only A {c[1]}  only B {c[2]}"); tot = [i + j for i, j in zip(tot, c)]
        for k, d in ((A, a), (B, b)):
            for i in w: oc[k][d[i]] = oc[k].get(d[i], 0) + 1
both, b, c, n = tot
if n:
    pa, pb = (both + b) / n, (both + c) / n; m = b + c
    p = min(1.0, 2 * sum(comb(m, i) for i in range(max(b, c), m + 1)) / 2 ** m) if m else 1.0
    la, ua = wilson(both + b, n); lb, ub = wilson(both + c, n); d = pa - pb
    e = n - both - b - c; den = (both + b) * (c + e) * (both + c) * (b + e); phi = ((both * e - b * c) / sqrt(den)) if den else 0.0
    lo = d - sqrt((pa - la) ** 2 - 2 * phi * (pa - la) * (ub - pb) + (ub - pb) ** 2); hi = d + sqrt((ua - pa) ** 2 - 2 * phi * (ua - pa) * (pb - lb) + (pb - lb) ** 2)
    print(f"ALL n={n}: A {both + b} ({100 * pa:.1f} %, Wilson {100 * la:.1f}-{100 * ua:.1f})  B {both + c} ({100 * pb:.1f} %, {100 * lb:.1f}-{100 * ub:.1f})")
    print(f"  only A {b}, only B {c}; difference {100 * d:+.1f} points, Newcombe [{100 * lo:+.1f}, {100 * hi:+.1f}], exact McNemar two-sided p = {p:.2g}"); print("  A", oc[A]); print("  B", oc[B])
