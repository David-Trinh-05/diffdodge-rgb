"""R21: how many of the last three finished flights of a batch were overloaded (lat_p95 > 100 ms, or no policy step)? Latency only, never outcomes.
python3 scripts/r21/last_lat.py OUT SINCE_EPOCH     flights written before SINCE_EPOCH are ignored; prints one number"""
import json, os, sys
d, since = os.path.join(sys.argv[1], "results"), float(sys.argv[2]); n = 0
try: files = sorted((e.stat().st_mtime, e.path) for e in os.scandir(d) if e.name.endswith(".json"))[-3:]
except OSError: files = []
for t, f in files:
    if t <= since: continue
    r = json.load(open(f)); n += (r.get("lat_p95") or 0) > 100 or not (r.get("hz") or {}).get("policy")
print(n)
