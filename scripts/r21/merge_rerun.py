"""R21: one view of a dev set after its second pass, so that every later script reads the same 100 flights as gate_devI.py --rerun.

python -m scripts.r21.merge_rerun FIRST SECOND OUT
OUT gets links only (results/<run>.json and runs/<run>): the first pass, except the runs with infra_error or an RGB lat_p95 > 100 ms, which come from
SECOND (the rule of 2026-12-22 23:05: only if more than 10 runs are listed). Nothing is copied and FIRST and SECOND stay as they are."""
import json
from pathlib import Path
import sys

first, second, out = (Path(p).resolve() for p in sys.argv[1:4])
rows = {f.stem: json.loads(f.read_text()) for f in sorted((first / "results").glob("*.json"))}
bad = [k for k, r in rows.items() if r["outcome"] == "infra_error" or (r.get("lat_p95") or 0) > 100]
if len(bad) <= 10: raise SystemExit(f"{len(bad)} runs listed: the rule needs no second pass")
if out.exists(): raise SystemExit(f"{out} exists already")
missing = [k for k in bad if not (second / "results" / f"{k}.json").is_file()]
if missing: raise SystemExit(f"second pass incomplete, missing {missing}")
(out / "results").mkdir(parents=True); (out / "runs").mkdir()
for k, r in rows.items():
    src = second if k in bad else first
    new = json.loads((src / "results" / f"{k}.json").read_text())
    assert new["world_id"] == r["world_id"] and new["system"] == r["system"] and new["policy_sha"] == r["policy_sha"] and new["da2_sha"] == r["da2_sha"], k
    (out / "results" / f"{k}.json").symlink_to(src / "results" / f"{k}.json"); (out / "runs" / k).symlink_to(src / "runs" / k)
    assert (out / new["run_dir"] / "trace.jsonl").is_file(), k
print(f"{out.name}: {len(rows)} runs, {len(bad)} of them from the second pass: {' '.join(k.split('__')[0][-3:] for k in bad)}")
