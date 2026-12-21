"""test6 rerun list after a finished first pass (docs/PROTOCOL_test6.md §5 = test5 §5; latency / infra status only,
never outcomes): a (rgb_anchor, rgb_ppo) pair with an overloaded run and no infra_error is rerun once.
usage: python -m scripts.r20.rerun_lists6"""
import json
import shutil

from diffdodge.worlds import canonical_json
from scripts.r19.analyze_devI import D, load, pair_table
from scripts.r20.analyze_test6 import BASE, MAIN, NEW, RERUN_WORLDS

rows = load(MAIN)
man = json.loads((D / "worlds_test6/manifest.lock").read_text())
_, _, need = pair_table(MAIN, rows, None, {}, NEW, BASE)
if RERUN_WORLDS.exists():
    raise SystemExit(f"{RERUN_WORLDS} exists already")
if not need:
    print("nothing to rerun")
else:
    (RERUN_WORLDS / "dev").mkdir(parents=True)
    for w in need:
        for ext in ("json", "sdf"):
            shutil.copy2(D / f"worlds_test6/dev/{w}.{ext}", RERUN_WORLDS / "dev" / f"{w}.{ext}")
    (RERUN_WORLDS / "manifest.lock").write_text(canonical_json({w: man[w] for w in need}) + "\n", encoding="utf-8")
    print(len(need), "worlds ->", RERUN_WORLDS)
