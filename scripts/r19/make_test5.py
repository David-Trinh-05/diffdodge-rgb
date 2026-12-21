"""test5 worlds (docs/PROTOCOL_test5.md §0, §2): 100 worlds, seeds 810000-810099, the same generator call as devI.
Refuses unless the protocol is frozen (G1) and the devI result rejected H1 or H2 (the opening rule fixed in §0).
Writes $D/worlds_test5/dev/*.json|sdf and manifest.lock; prints only the manifest hash (nobody inspects the worlds)."""
import hashlib
import json
from pathlib import Path
import sys

from diffdodge.worlds import _world_files, _write_world, canonical_json, generate, sha256_world
from scripts.r19.lock_test5 import MANIFEST, ROOT, check_protocol

check_protocol()
res = ROOT / "results/devI_result.json"
if not res.is_file():
    sys.exit("results/devI_result.json missing: analyze devI first (analyze_devI --json results/devI_result.json)")
r = json.loads(res.read_text())["result"]
if not (r["H1"]["rejected"] or r["H2"]["rejected"]):
    sys.exit("devI rejected neither H1 nor H2: test5 does not open (PROTOCOL_test5 §0)")
out = MANIFEST.parent
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty")
out.mkdir(parents=True, exist_ok=True)
for seed in range(810000, 810100):
    _write_world(out, generate(seed, "dev", "normal", "medium"))
manifest = {w["world_id"]: sha256_world(w) for w in _world_files(out)}
MANIFEST.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
print(len(manifest), "worlds; manifest sha256", hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
