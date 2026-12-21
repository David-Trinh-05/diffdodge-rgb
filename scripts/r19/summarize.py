"""R19: table of sim results with the Gazebo camera (0.33, 0, 0.26) on all dev sets, plus paired McNemar vs a baseline.
usage: python -m scripts.r19.summarize BASE CKPT..."""
import json, sys
from scipy.stats import binomtest
ROWS = [json.loads(l) for l in open("/home/sup/data/diffdodge/runs/r19/eval_pilot.jsonl")]
SETS = ["devB", "devCD", "devE", "devF", "devG", "devH"]
CAM = [0.33, 0.0, 0.26]
def get(ck, s, cam=CAM):
    r = [x for x in ROWS if x["ckpt"] == ck and x["set"] == s and x.get("cam", [0.33, 0.0, 0.02]) == cam]
    return r[-1] if r else None
base, cks = sys.argv[1], sys.argv[2:]
print(f"{'ckpt':18s} " + " ".join(f"{s:>6s}" for s in SETS) + "   total(480)    collision overhead timeout | dev_pool")
for ck in [base] + cks:
    rs = [get(ck, s) for s in SETS]
    if any(r is None for r in rs): print(ck, "missing", [s for s, r in zip(SETS, rs) if r is None]); continue
    ok = sum(r["success"] for r in rs); ov = sum(r["overhead"] for r in rs); to = sum(r["timeout"] for r in rs)
    co = sum(r["collision"] for r in rs)
    dp = get(ck, "dev_pool")
    print(f"{ck:18s} " + " ".join(f"{r['success']:>6d}" for r in rs) + f"   {ok:>3d} ({100 * ok / 480:.1f} %)  {co:>9d} {ov:>8d} {to:>7d} | {dp['success'] if dp else '-'}")
for ck in cks:
    b = c = 0
    for s in SETS:
        pb, pc = get(base, s)["per_world"], get(ck, s)["per_world"]
        for w in pb:
            b += pc[w] == "success" and pb[w] != "success"; c += pb[w] == "success" and pc[w] != "success"
    p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
    print(f"paired vs {base}: {ck} wins {b}, loses {c}, McNemar one-sided p = {p:.2g}")
