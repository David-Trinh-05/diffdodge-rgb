"""R21: read a small SITL batch for bugs only (errors, missing poses, latency, stale pictures); outcomes are printed but change nothing.
python -m scripts.r21.check_smoke ROOT"""
import glob, json, re, sys
from pathlib import Path

root = Path(sys.argv[1]); bad = 0
for f in sorted(glob.glob(str(root / "results/*.json"))):
    r = json.load(open(f)); run = root / r["run_dir"]; log = (run / "node.log").read_text(errors="replace") if (run / "node.log").exists() else ""
    err = re.findall(r"Traceback|Error[: ].*|Exception.*", log); h = run / "height_net.json"; hn = json.load(open(h)) if h.exists() else {}
    io = [json.loads(l) for l in open(run / "policy_io.jsonl")] if (run / "policy_io.jsonl").exists() else []
    T = [t for t in map(json.loads, open(run / "trace.jsonl"))] if (run / "trace.jsonl").exists() else []
    dt = [b["stamp"] - a["stamp"] for a, b in zip(io, io[1:])]; z = [t["p_gt"][2] for t in T if t.get("p_gt") and t.get("mode") == "policy"]
    flag = r["outcome"] == "infra_error" or bool(err) or not io or (r.get("lat_p95") or 0) > 100; bad += flag
    print(f"{'!!' if flag else 'ok'} {r['world_id']} {r['system']:9s} {r['outcome']:12s} t={r.get('t_sim')} lat_p95={r.get('lat_p95')} ticks={len(io)} step={sum(dt) / len(dt) if dt else 0:.3f}s max={max(dt) if dt else 0:.2f} max_z={max(z) if z else None} {json.dumps(hn)[:200]} {err[:2]}")
print("runs to look at:", bad)
