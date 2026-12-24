"""test7 worlds (docs/PROTOCOL_test7.md §2): 200 worlds, seeds 830000-830199, the same generator call as devI, test5
and test6. Refuses unless the protocol is frozen (G1). Writes $D/worlds_test7/dev/*.json|sdf and manifest.lock; prints
only the manifest hash (nobody inspects the worlds before scoring)."""
import hashlib

from diffdodge.worlds import _world_files, _write_world, canonical_json, generate, sha256_world
from scripts.r21.lock_test7 import MANIFEST, RULES, check_protocol

check_protocol()
out = MANIFEST.parent
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"{out} is not empty")
out.mkdir(parents=True, exist_ok=True)
for seed in range(*RULES["seeds"]):
    _write_world(out, generate(seed, "dev", "normal", "medium"))
manifest = {w["world_id"]: sha256_world(w) for w in _world_files(out)}
if len(manifest) != RULES["n_worlds"]:
    raise SystemExit(f"expected {RULES['n_worlds']} worlds, got {len(manifest)}")
MANIFEST.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
print(len(manifest), "worlds; manifest sha256", hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
