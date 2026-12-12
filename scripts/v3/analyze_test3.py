#!/usr/bin/env python3
"""Pre-registered test3 analysis (docs/PROTOCOL_test3.md): H1-v3 (time to 80 % dev), SITL Q1-Q3 (one-sided exact
McNemar, Holm), altitude rule z <= 4 m, Wilson CIs, sim test3 mean +- SD over seeds."""
import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_test2 import score, sitl_trace_z  # noqa: E402
from diffdodge.evaluate import holm_adjust, wilson  # noqa: E402

BUDGET_S = 3600.0
SEEDS = (0, 1, 2)


def one_sided(a_only, b_only):
    """Exact McNemar, H_a: A better. P(X >= a_only), X ~ Bin(a_only + b_only, 1/2)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    return sum(comb(n, i) for i in range(a_only, n + 1)) / 2 ** n


def time_to_80(log):
    rows = [json.loads(line) for line in open(log, encoding="utf-8")]
    hit = [r["t"] for r in rows if r.get("dev_rate", 0) >= 0.8]
    best = max((r["dev_rate"] for r in rows if "dev_rate" in r), default=0.0)
    return (hit[0] if hit else None), best


def mann_whitney_one_sided(x, y):
    """Exact permutation p for H_a: x stochastically smaller than y (censored values = budget, ties count half)."""
    from itertools import combinations
    pooled = list(x) + list(y)
    def u(a, b):
        return sum((ai < bi) + 0.5 * (ai == bi) for ai in a for bi in b)
    obs = u(x, y)
    idx = range(len(pooled))
    hits = total = 0
    for comb_x in combinations(idx, len(x)):
        a = [pooled[i] for i in comb_x]
        b = [pooled[i] for i in idx if i not in comb_x]
        total += 1
        hits += u(a, b) >= obs
    return hits / total


def load_sitl(root):
    rows = defaultdict(dict)
    for path in sorted(root.glob("results/*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        z_max, above = sitl_trace_z(root / "runs" / row["run_id"])
        rows[row["system"]][row["world_id"]] = dict(ok=score(row, z_max), outcome=row["outcome"], z_max=z_max)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/home/sup/data/diffdodge"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "TABLES_test3.md")
    a = ap.parse_args()
    D = a.data
    out = ["# Kết quả test3 (protocol `docs/PROTOCOL_test3.md`)", ""]

    # H1-v3
    out += ["## H1-v3: thời gian tới 80 % dev (ngân sách 3.600 s/seed)", "",
            "| Phương pháp | seed | tới 80 % (s) | dev tốt nhất |", "|---|---|---|---|"]
    times = {}
    reached = {}
    for name, pat in (("BPTT v3", "bptt3_s{}"), ("PPO v3", "ppo3off_s{}")):
        ts, n_hit = [], 0
        for s in SEEDS:
            t, best = time_to_80(D / "ckpt" / pat.format(s) / "log.jsonl")
            n_hit += t is not None
            ts.append(t if t is not None else BUDGET_S)
            out.append(f"| {name} | {s} | {'—' if t is None else f'{t:.0f}'} | {best:.2f} |")
        times[name], reached[name] = ts, n_hit
    mb, mp = statistics.mean(times["BPTT v3"]), statistics.mean(times["PPO v3"])
    p_mw = mann_whitney_one_sided(times["BPTT v3"], times["PPO v3"])
    h1 = mb < mp and reached["BPTT v3"] >= reached["PPO v3"]
    out += ["", f"Trung bình (seed không đạt tính = 3.600 s): BPTT {mb:.0f} s, PPO {mp:.0f} s. "
            f"Số seed đạt 80 %: BPTT {reached['BPTT v3']}/3, PPO {reached['PPO v3']}/3. "
            f"Mann-Whitney một phía (chính xác, n = 3 + 3): p = {p_mw:.3f}. **H1-v3 {'ĐẠT' if h1 else 'KHÔNG ĐẠT'}** "
            "(tiêu chí đăng ký: trung bình BPTT < PPO và số seed đạt của BPTT ≥ PPO).", ""]

    # sim test3
    out += ["## Sim test3 (60 world, luật z ≤ 4 m)", "", "| Hệ | seed | % thành công (mean ± SD) |", "|---|---|---|"]
    for sysname in ("bptt_v3", "ppo_v3", "bptt_v2", "b2"):
        rates = []
        for sd in sorted((D / "runs/test3/sim/clean" / sysname).glob("s*")):  # eval_sim writes JSON directly in --out
            oks = [score(r, r.get("z_max")) for r in (json.loads(p.read_text()) for p in sd.glob("*.json"))]
            oks = [o for o in oks if o is not None]
            if oks:
                rates.append(100 * sum(oks) / len(oks))
        if rates:
            sdv = statistics.stdev(rates) if len(rates) > 1 else 0.0
            out.append(f"| {sysname} | {len(rates)} | {statistics.mean(rates):.1f} ± {sdv:.1f} |")
    out.append("")

    # SITL test3
    v3 = load_sitl(D / "runs/test3/sitl/v3")
    v2 = load_sitl(D / "runs/test3/sitl/v2")
    systems = {"oracle_v3": v3.get("oracle", {}), "rgb_v3": v3.get("rgb_clean", {}), "rgb_ppo_v3": v3.get("rgb_ppo", {}),
               "b2": v3.get("b2", {}), "rgb_v2": v2.get("rgb_clean", {})}
    out += ["## SITL test3 (60 world)", "", "| Hệ | n | Thành công | % | Wilson 95 % | z_max trung vị (m) |",
            "|---|---|---|---|---|---|"]
    for name, rows in systems.items():
        oks = [r["ok"] for r in rows.values() if r["ok"] is not None]
        k, n = sum(oks), len(oks)
        lo, hi = wilson(k, n) if n else (None, None)
        zs = [r["z_max"] for r in rows.values() if r["z_max"] is not None]
        out.append(f"| {name} | {n} | {k} | {100 * k / max(n, 1):.1f} | "
                   f"{'—' if lo is None else f'{100 * lo:.1f}–{100 * hi:.1f}'} | "
                   f"{statistics.median(zs) if zs else float('nan'):.2f} |")
    comps = [("Q1 (H2-v3)", "rgb_v3", "rgb_v2"), ("Q2", "rgb_v3", "b2"), ("Q3 (H1b-v3)", "rgb_v3", "rgb_ppo_v3")]
    res = []
    for label, A, B in comps:
        w = sorted(set(systems[A]) & set(systems[B]))
        pairs = [(systems[A][k]["ok"], systems[B][k]["ok"]) for k in w]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        a_only = sum(x and not y for x, y in pairs)
        b_only = sum(y and not x for x, y in pairs)
        res.append((label, A, B, a_only, b_only, len(pairs), one_sided(a_only, b_only)))
    holm = holm_adjust([r[-1] for r in res])
    out += ["", "| So sánh | A | B | chỉ A thắng | chỉ B thắng | cặp | p một phía | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for (label, A, B, ao, bo, n, p), ph in zip(res, holm):
        out.append(f"| {label} | {A} | {B} | {ao} | {bo} | {n} | {p:.4f} | {ph:.4f} |")
    # secondary
    w = sorted(set(systems["oracle_v3"]) & set(systems["rgb_v3"]))
    pairs = [(systems["oracle_v3"][k]["ok"], systems["rgb_v3"][k]["ok"]) for k in w]
    ao = sum(bool(x) and not y for x, y in pairs if x is not None and y is not None)
    bo = sum(bool(y) and not x for x, y in pairs if x is not None and y is not None)
    out += ["", f"Phụ (không hiệu chỉnh): oracle_v3 vs rgb_v3: chỉ oracle {ao}, chỉ rgb {bo}.", ""]
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
