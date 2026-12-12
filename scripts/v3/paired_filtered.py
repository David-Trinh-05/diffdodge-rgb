"""Paired comparison of two RGB labels in one batch, keeping only worlds where BOTH runs pass the load rule
(lat_p95 <= 100 ms, BOARD 2026-12-08 00:25). python scripts/v3/paired_filtered.py RUN_DIR LABEL_A LABEL_B"""
import glob, json, sys
from math import comb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_test2 import sitl_trace_z  # noqa: E402
root, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
r = {}
for f in glob.glob(f"{root}/results/*.json"):
    d = json.load(open(f))
    if d["outcome"] == "infra_error":
        continue
    s = sorted(glob.glob(f"{root}/runs/{d['run_id']}/attempt_*/node_summary.json"))
    lat = json.load(open(s[-1]))["lat_p95"] if s else float("inf")
    z, _ = sitl_trace_z(Path(root) / "runs" / d["run_id"])
    r[(d["world_id"], d["system"])] = (d["outcome"] == "success" and z is not None and z <= 4, lat)
for name, keep in (("tất cả", lambda a, b: True), ("cả hai lat_p95 <= 100 ms", lambda a, b: a[1] <= 100 and b[1] <= 100)):
    ws = sorted(w for w, s in r if s == A and (w, B) in r and keep(r[(w, A)], r[(w, B)]))
    ka, kb = sum(r[(w, A)][0] for w in ws), sum(r[(w, B)][0] for w in ws)
    ob = sum(r[(w, B)][0] and not r[(w, A)][0] for w in ws)
    oa = sum(r[(w, A)][0] and not r[(w, B)][0] for w in ws)
    n = oa + ob
    p = sum(comb(n, k) for k in range(ob, n + 1)) / 2 ** n if n else 1.0
    print(f"{name}: {len(ws)} cặp | {A} {ka}/{len(ws)} | {B} {kb}/{len(ws)} | chỉ {B} {ob}, chỉ {A} {oa}, p một phía ({B} > {A}) = {p:.3f}")
