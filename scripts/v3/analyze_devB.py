"""devB paired comparison with the load rule of BOARD 2026-12-08 00:25 (dev only, not a test).

python scripts/v3/analyze_devB.py NEW_DIR [BASE_DIR]
Success counts the z <= 4 m rule. A run is load-flagged when lat_p95 > 30 ms (oracle) or > 100 ms (RGB).
"""
import glob
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_test2 import sitl_trace_z  # noqa: E402

LIMIT = {"oracle": 30.0}


def load(root):
    out = {}
    for f in glob.glob(f"{root}/results/*.json"):
        d = json.load(open(f))
        z, _ = sitl_trace_z(Path(root) / "runs" / d["run_id"])
        ok = d["outcome"] == "success" and z is not None and z <= 4
        summ = glob.glob(f"{root}/runs/{d['run_id']}/attempt_*/node_summary.json")
        lat = json.load(open(sorted(summ)[-1]))["lat_p95"] if summ else float("nan")
        flagged = lat > LIMIT.get(d["system"], 100.0)
        out[(d["world_id"], d["system"])] = dict(ok=ok, outcome=d["outcome"], lat=lat, flagged=flagged)
    return out


def mcnemar_one_sided(b, c):
    """P(X >= b) for X ~ Bin(b + c, 0.5): new better than base."""
    n = b + c
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0


def main():
    new = load(sys.argv[1])
    base = load(sys.argv[2]) if len(sys.argv) > 2 else {}
    for system in sorted({s for _, s in new}):
        rows = {w: r for (w, s), r in new.items() if s == system}
        n, k = len(rows), sum(r["ok"] for r in rows.values())
        clean = {w: r for w, r in rows.items() if not r["flagged"]}
        kc = sum(r["ok"] for r in clean.values())
        print(f"{system}: {k}/{n} ({100 * k / n:.1f} %) | sau lọc tải {kc}/{len(clean)}"
              f" ({100 * kc / max(len(clean), 1):.1f} %), lọc {n - len(clean)}")
        b_rows = {w: r for (w, s), r in base.items() if s == system}
        if b_rows:
            pairs = [w for w in rows if w in b_rows]
            only_new = sum(rows[w]["ok"] and not b_rows[w]["ok"] for w in pairs)
            only_base = sum(b_rows[w]["ok"] and not rows[w]["ok"] for w in pairs)
            kb = sum(b_rows[w]["ok"] for w in pairs)
            print(f"   vs base {kb}/{len(pairs)}: chỉ mới {only_new}, chỉ base {only_base},"
                  f" McNemar một phía p = {mcnemar_one_sided(only_new, only_base):.3f}")


if __name__ == "__main__":
    main()
