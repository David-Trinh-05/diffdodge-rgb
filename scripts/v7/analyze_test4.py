#!/usr/bin/env python3
"""Score sealed test4 (R15 §3; docs/PROTOCOL_test4.md §2, §5, §6).

Rerun lists (need a complete first pass; read only lat_p95 / infra status, never outcomes):
  python scripts/v7/analyze_test4.py --main $D/runs/test4/main --rerun-list $D/runs/test4/rerun_lists
Final tables (refuse unless the first pass and every required rerun are complete):
  python scripts/v7/analyze_test4.py --main $D/runs/test4/main [--rerun-rgb DIR] [--rerun-oracle DIR] --out FILE \
      [--json FILE]   # machine-readable result, schema dd-test4-result-v1 (cross-checked by a second implementation)
"""
import argparse
from collections import Counter
import json
from math import comb, sqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from diffdodge.evaluate import wilson  # noqa: E402
from diffdodge.lock_test4 import (ARMS, BATCHES, RGB, RULES, WORLD_IDS, check_complete,  # noqa: E402
                                  load_rows, overloaded, rerun_lists)


Z95 = 1.959963984540054   # two-sided 95 % normal quantile, used by every interval in this report


def z_max(root, row):
    """Max p_gt z over policy-mode samples of the scored attempt (row["run_dir"]); None if absent."""
    trace = Path(root) / row["run_dir"] / "trace.jsonl"
    if not trace.is_file():
        return None
    zs = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            continue
        if sample.get("mode") == "policy":
            zs.append(float(sample["p_gt"][2]))
    return max(zs) if zs else None


def outcome(root, row):
    """§5 label: infra_error | success | ceiling (success above z_ceil or without a z trace) | raw outcome."""
    if row["outcome"] == "infra_error":
        return "infra_error"
    if row["outcome"] != "success":
        return row["outcome"]
    z = z_max(root, row)
    return "success" if z is not None and z <= RULES["z_ceil"] else "ceiling"


def mcnemar_one_sided(b, c):
    """P(X >= b), X ~ Binom(b + c, 1/2): exact one-sided McNemar for 'b > c'."""
    n = b + c
    return 1.0 if n == 0 else sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n


def newcombe_paired(a, b, c, d, z=Z95):
    """Newcombe (1998) method 10 CI for p1 - p2 with p1 = (a+b)/n (conf), p2 = (a+c)/n (raw).
    phi uses the continuity-corrected numerator max(0, ad - bc - n/2) when ad > bc (as statsmodels)."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    u = a * d - b * c
    if u > 0:
        u = max(0.0, u - n / 2)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = u / sqrt(den) if den else 0.0
    dl = sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return p1 - p2, max(-1.0, p1 - p2 - dl), min(1.0, p1 - p2 + du)


def load_all(main_dir, rgb_dir=None, oracle_dir=None, lock=None):
    """Load and check completeness / LOCK identity of every batch the protocol requires."""
    main = load_rows(main_dir, BATCHES["main"], lock)
    check_complete(main, WORLD_IDS, BATCHES["main"])
    rgb_list, oracle_list = rerun_lists(main)
    reruns = {}
    for name, path, worlds in (("rerun_rgb", rgb_dir, rgb_list), ("rerun_oracle", oracle_dir, oracle_list)):
        if not worlds:
            continue
        if path is None:
            raise ValueError(f"{len(worlds)} worlds need {name}; pass --{name.replace('_', '-')}")
        rows = load_rows(path, BATCHES[name], lock)
        check_complete(rows, worlds, BATCHES[name])
        extra = {w for arm in rows.values() for w in arm} - set(worlds)
        if extra:
            raise ValueError(f"{name} holds worlds outside the §6 list: {sorted(extra)[:3]}")
        reruns[name] = (Path(path), rows)
    return main, rgb_list, oracle_list, reruns


def final_rows(main_dir, rgb_dir=None, oracle_dir=None, lock=None):
    """Apply §5/§6. Returns {world: {arm: label}}, exclusions {"rgb": [...], "oracle": [...]}, main rows."""
    main, rgb_list, oracle_list, reruns = load_all(main_dir, rgb_dir, oracle_dir, lock)
    table = {w: {} for w in WORLD_IDS}
    excluded = {"rgb": [], "oracle": []}
    for w in WORLD_IDS:
        src_dir, src = Path(main_dir), main
        if w in rgb_list:
            src_dir, src = reruns["rerun_rgb"]
        rows = {a: src[a][w] for a in RGB}
        if any(r["outcome"] == "infra_error" for r in rows.values()):
            excluded["rgb"].append((w, "infra_error trong cặp RGB" + (" (lượt chạy lại)" if w in rgb_list else "")))
        elif w in rgb_list and any(overloaded(a, rows[a]) for a in RGB):
            excluded["rgb"].append((w, "cặp RGB quá tải cả hai lần"))
        else:
            table[w].update({a: outcome(src_dir, rows[a]) for a in RGB})
        if w in oracle_list:
            odir, orows = reruns["rerun_oracle"]
            row = orows["oracle"][w]
            if row["outcome"] != "infra_error" and overloaded("oracle", row):
                excluded["oracle"].append((w, "oracle quá tải cả hai lần"))
                continue
        else:
            odir, row = Path(main_dir), main["oracle"][w]
        if row["outcome"] == "infra_error":
            excluded["oracle"].append((w, "infra_error oracle"))
        else:
            table[w]["oracle"] = outcome(odir, row)
    return table, excluded, main


def summarize(table):
    pairs = [(e["rgb_conf"] == "success", e["rgb_raw"] == "success") for e in table.values() if "rgb_conf" in e]
    a = sum(x and y for x, y in pairs)
    b = sum(x and not y for x, y in pairs)
    c = sum(y and not x for x, y in pairs)
    d = sum(not x and not y for x, y in pairs)
    n = len(pairs)
    p = mcnemar_one_sided(b, c)
    res = dict(n=n, a=a, b=b, c=c, d=d, p=p, passed=bool(b > c and p < RULES["alpha_test"]), conf=a + b, raw=a + c)
    if n:
        res.update(diff=newcombe_paired(a, b, c, d), wilson_conf=wilson(a + b, n, Z95), wilson_raw=wilson(a + c, n, Z95))
    oracle = [e["oracle"] == "success" for e in table.values() if "oracle" in e]
    k, m = sum(oracle), len(oracle)
    res["oracle"] = (k, m, wilson(k, m, Z95) if m else None)
    res["counts"] = {arm: Counter(e[arm] for e in table.values() if arm in e) for arm in ARMS}
    return res


def first_pass(main_dir, main):
    """Sensitivity (§2): first pass only, overload flags ignored, infra_error pairs dropped."""
    table = {}
    for w in WORLD_IDS:
        labels = {a: outcome(main_dir, main[a][w]) for a in RGB}
        if "infra_error" not in labels.values():
            table[w] = labels
    return summarize(table)


def pct(k, n):
    return f"{k}/{n} = {100 * k / n:.1f} %" if n else "N/A"


def ci(lohi):
    return f"[{100 * lohi[0]:.1f}; {100 * lohi[1]:.1f}] %" if lohi and lohi[0] is not None else "N/A"


def markdown(res, sens, excluded):
    ok, m, w_or = res["oracle"]
    lines = ["# test4 (docs/PROTOCOL_test4.md)", "",
             f"Mẫu số: **{res['n']} cặp RGB** (loại {len(excluded['rgb'])}), **{m} lượt oracle** "
             f"(loại {len(excluded['oracle'])}). Tổng {len(WORLD_IDS)} world.", "",
             "| Nhánh | Thành công | Wilson 95 % |", "|---|---|---|",
             f"| rgb_raw | {pct(res['raw'], res['n'])} | {ci(res.get('wilson_raw'))} |",
             f"| rgb_conf | {pct(res['conf'], res['n'])} | {ci(res.get('wilson_conf'))} |",
             f"| oracle (phụ) | {pct(ok, m)} | {ci(w_or)} |", "",
             f"**H-T4** (rgb_conf > rgb_raw, McNemar exact một phía): b = {res['b']} (conf thắng), "
             f"c = {res['c']} (raw thắng), p = {res['p']:.4g} → **{'ĐẠT' if res['passed'] else 'KHÔNG ĐẠT'}**."]
    if res["n"]:
        dlt, lo, hi = res["diff"]
        lines.append(f"Chênh ghép cặp {100 * dlt:+.1f} điểm, CI 95 % Newcombe [{100 * lo:+.1f}; {100 * hi:+.1f}].")
        if m:
            lines.append(f"Mô tả: oracle − rgb_conf = {100 * (ok / m - res['conf'] / res['n']):+.1f} điểm "
                         "(mẫu số khác nhau, không phải phép kiểm).")
    lines += ["", f"Nhạy (chỉ lượt đầu, bỏ qua cờ quá tải): n = {sens['n']}, b = {sens['b']}, c = {sens['c']}, "
              f"p = {sens['p']:.4g}, conf {pct(sens['conf'], sens['n'])}, raw {pct(sens['raw'], sens['n'])}.", "",
              "| Nhánh | N | Kết cục sau luật §5 (ceiling = thành công nhưng z > 4 m hoặc thiếu trace z) |",
              "|---|---|---|"]
    for arm in ARMS:
        cnt = res["counts"][arm]
        n = sum(cnt.values())
        lines.append(f"| {arm} | {n} | " + ", ".join(f"{k} {v}/{n} ({100 * v / n:.1f} %)"
                                                      for k, v in sorted(cnt.items())) + " |")
    for kind, title in (("rgb", "Cặp RGB bị loại"), ("oracle", "Lượt oracle bị loại")):
        if excluded[kind]:
            lines += ["", f"| World | {title} |", "|---|---|"] + [f"| {w} | {why} |" for w, why in excluded[kind]]
    lines += ["", "Phân loại lỗi theo hình học: `fm_test4.md` (`diffdodge.failure_modes`, mô tả)."]
    return "\n".join(lines) + "\n"


def to_json(res, sens, excluded, table, rgb_list, oracle_list):
    """Schema dd-test4-result-v1 (docs/research_prompts/PROMPT_r17_kiem_cheo.md §2): field names are the contract."""
    ok, m, w_or = res["oracle"]
    first = {k: sens[k] for k in ("n", "a", "b", "c", "d")}
    first.update(p_one_sided=sens["p"], conf_k=sens["conf"], raw_k=sens["raw"])
    return {
        "schema": "dd-test4-result-v1",
        "n_pairs": res["n"], "a": res["a"], "b": res["b"], "c": res["c"], "d": res["d"],
        "p_one_sided": res["p"], "passed": res["passed"], "conf_k": res["conf"], "raw_k": res["raw"],
        "wilson_conf": list(res["wilson_conf"]) if res["n"] else None,
        "wilson_raw": list(res["wilson_raw"]) if res["n"] else None,
        "diff_newcombe": list(res["diff"]) if res["n"] else None,
        "oracle_k": ok, "oracle_n": m, "wilson_oracle": list(w_or) if m else None,
        "rerun_rgb": list(rgb_list), "rerun_oracle": list(oracle_list),
        "excluded_rgb": sorted(w for w, _ in excluded["rgb"]),
        "excluded_oracle": sorted(w for w, _ in excluded["oracle"]),
        "first_pass": first,
        "labels": {w: {arm: e[arm] for arm in ARMS if arm in e} for w, e in sorted(table.items())},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", type=Path, required=True)
    ap.add_argument("--rerun-list", type=Path, help="write rgb_pairs.txt / oracle.txt and stop")
    ap.add_argument("--rerun-rgb", type=Path)
    ap.add_argument("--rerun-oracle", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", type=Path, help="also write the dd-test4-result-v1 JSON")
    ap.add_argument("--lock", type=Path, default=ROOT / "results" / "LOCK_test4.json")
    a = ap.parse_args(argv)
    try:
        lock = json.loads(a.lock.read_text(encoding="utf-8"))
        if a.rerun_list:
            main_rows = load_rows(a.main, BATCHES["main"], lock)
            check_complete(main_rows, WORLD_IDS, BATCHES["main"])
            rgb, oracle = rerun_lists(main_rows)
            a.rerun_list.mkdir(parents=True, exist_ok=True)
            (a.rerun_list / "rgb_pairs.txt").write_text("".join(f"{w}\n" for w in rgb), encoding="utf-8")
            (a.rerun_list / "oracle.txt").write_text("".join(f"{w}\n" for w in oracle), encoding="utf-8")
            print(f"rerun: {len(rgb)} RGB pairs, {len(oracle)} oracle runs")
            return
        table, excluded, main_rows = final_rows(a.main, a.rerun_rgb, a.rerun_oracle, lock)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"analyze_test4: {error} (no table written: data incomplete or not a protocol batch)")
    res, sens = summarize(table), first_pass(a.main, main_rows)
    text = markdown(res, sens, excluded)
    if a.json:
        rgb_list, oracle_list = rerun_lists(main_rows)
        a.json.write_text(json.dumps(to_json(res, sens, excluded, table, rgb_list, oracle_list), indent=1,
                                     sort_keys=True) + "\n", encoding="utf-8")
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
