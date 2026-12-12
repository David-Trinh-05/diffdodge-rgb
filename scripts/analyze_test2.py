#!/usr/bin/env python3
"""Pre-registered test2 analysis (docs/PROTOCOL_test2.md): altitude rule, Wilson CIs, McNemar P1-P3 with Holm."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffdodge.evaluate import holm_adjust, mcnemar_exact, wilson  # noqa: E402

Z_CEIL = 4.0   # world BOUNDS ceiling: any z above it scores out_of_bounds
Z_BAND = 2.5   # top of the loss_box altitude band, reported as time fraction above it
PRIMARY = (("rgb_ppo", "rgb_clean"), ("rgb_clean", "b2"), ("rgb_ppo", "b2"))
SECONDARY = (("oracle", "rgb_clean"), ("oracle", "b2"))


def score(row, z_max):
    """True/False success under the altitude rule, None for infra errors (excluded like test 1)."""
    if row["outcome"] == "infra_error":
        return None
    return row["outcome"] == "success" and z_max is not None and z_max <= Z_CEIL


def sitl_trace_z(run_dir):
    traces = sorted(run_dir.glob("attempt_*/trace.jsonl"))
    if not traces:
        return None, None
    z = [json.loads(line)["p_gt"][2] for line in traces[-1].open(encoding="utf-8")
         if '"mode": "policy"' in line]
    return (max(z), sum(v > Z_BAND for v in z) / len(z)) if z else (None, None)


def load_sitl(root):
    rows = defaultdict(dict)
    for path in sorted(root.glob("*/results/*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        z_max, above = sitl_trace_z(path.parents[1] / "runs" / row["run_id"])
        rows[row["system"]][row["world_id"]] = dict(ok=score(row, z_max), outcome=row["outcome"], z_max=z_max,
                                                     above=above)
    return rows


def load_sim(root):
    rates = defaultdict(list)   # (noise, system) -> per-seed success rate
    zmax = defaultdict(list)
    for seed_dir in sorted(root.glob("*/*/s*/results")):
        noise, system = seed_dir.parts[-4], seed_dir.parts[-3]
        oks = []
        for path in seed_dir.glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            ok = score(row, row.get("z_max"))
            zmax[noise, system].append(row.get("z_max"))
            if ok is not None:
                oks.append(ok)
        if oks:
            rates[noise, system].append(100 * sum(oks) / len(oks))
    return rates, zmax


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def sitl_tables(rows):
    out = ["## SITL test2", "", "| Hệ | n | Thành công | % | Wilson 95 % | out_of_bounds | z_max trung vị (m) | thời gian z > 2,5 m |",
           "|---|---|---|---|---|---|---|---|"]
    for system in sorted(rows):
        runs = rows[system].values()
        scored = [r for r in runs if r["ok"] is not None]
        k, n = sum(r["ok"] for r in scored), len(scored)
        lo, hi = wilson(k, n)
        oob = sum(r["outcome"] == "success" and not r["ok"] for r in scored)
        zs = [r["z_max"] for r in runs if r["z_max"] is not None]
        ab = [r["above"] for r in runs if r["above"] is not None]
        out.append(f"| {system} | {n} | {k} | {pct(k / n if n else None)} | {pct(lo)}–{pct(hi)} | {oob} | "
                   f"{statistics.median(zs):.2f} | {pct(statistics.mean(ab)) if ab else '—'} % |" if zs else
                   f"| {system} | {n} | {k} | {pct(k / n if n else None)} | {pct(lo)}–{pct(hi)} | {oob} | — | — |")
    tests = []
    for label, pairs in (("chính, Holm", PRIMARY), ("phụ, không hiệu chỉnh", SECONDARY)):
        present = [(a, b) for a, b in pairs if a in rows and b in rows]
        results = [mcnemar_exact([(rows[a][w]["ok"], rows[b][w]["ok"]) for w in rows[a] if w in rows[b]])
                   for a, b in present]
        adjusted = holm_adjust([r[2] for r in results]) if label.startswith("chính") else [r[2] for r in results]
        tests += [(label, a, b, r, p) for (a, b), r, p in zip(present, results, adjusted)]
    out += ["", "| So sánh | A | B | chỉ A thắng | chỉ B thắng | cặp đủ | p | p dùng |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {label} | {a} | {b} | {r[0]} | {r[1]} | {r[3]} | {r[2]:.4f} | {p:.4f} |" for label, a, b, r, p in tests]
    return out


def sim_tables(rates, zmax):
    out = ["## Sim test2 (mean ± SD trên seed, luật z ≤ 4 m)", "", "| Đầu vào | Hệ | seed | % thành công | z_max trung vị (m) |",
           "|---|---|---|---|---|"]
    for (noise, system), values in sorted(rates.items()):
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        zs = [z for z in zmax[noise, system] if z is not None]
        out.append(f"| {noise} | {system} | {len(values)} | {statistics.mean(values):.1f} ± {sd:.1f} | "
                   f"{statistics.median(zs):.2f} |" if zs else f"| {noise} | {system} | {len(values)} | "
                   f"{statistics.mean(values):.1f} ± {sd:.1f} | — |")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sitl", type=Path, help="Directory holding <system>/results and <system>/runs")
    parser.add_argument("--sim", type=Path, help="Directory holding <noise>/<system>/s<seed>/results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lines = ["# Kết quả test2 (protocol `docs/PROTOCOL_test2.md`)", ""]
    if args.sitl:
        lines += sitl_tables(load_sitl(args.sitl)) + [""]
    if args.sim:
        lines += sim_tables(*load_sim(args.sim)) + [""]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    assert score({"outcome": "success"}, 4.2) is False and score({"outcome": "success"}, 3.9) is True
    assert score({"outcome": "infra_error"}, None) is None and score({"outcome": "collision"}, 1.0) is False
    main()
