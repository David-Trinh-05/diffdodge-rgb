"""R19 devI SITL test: 100 fresh dev worlds, seeds 800600-800699, generated the
same way as devF/G/H (family normal, density medium). Writes worlds_devI/dev/*.json|sdf and worlds_devI/manifest.lock."""
import sys
from pathlib import Path
from diffdodge.worlds import generate, _write_world, _world_files, sha256_world, canonical_json
out = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/sup/data/diffdodge/worlds_devI")   # files go to out/dev/
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty")
out.mkdir(parents=True, exist_ok=True)
for seed in range(800600, 800700):
    _write_world(out, generate(seed, "dev", "normal", "medium"))
manifest = {w["world_id"]: sha256_world(w) for w in _world_files(out)}
(out / "manifest.lock").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
print(len(manifest), "worlds ->", out / "manifest.lock")
