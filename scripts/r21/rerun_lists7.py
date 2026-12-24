"""test7 rerun list after a finished first pass (docs/PROTOCOL_test7.md §5 = test5 §5; latency / infra status only, never
outcomes): a world with an overloaded run in one of the two tested pairs, and no infra_error in that pair, is rerun once with every arm.
usage: python -m scripts.r21.rerun_lists7"""
import json
import shutil

from diffdodge.worlds import canonical_json
from scripts.r19.analyze_devI import D, pair_table
from scripts.r21.analyze_test7 import HYP, MAIN, RERUN_WORLDS, load

rows = load(MAIN)
man = json.loads((D / "worlds_test7/manifest.lock").read_text())
need = sorted({w for new, base in HYP.values() for w in pair_table(MAIN, rows, None, {}, new, base)[2]})
if RERUN_WORLDS.exists():
    raise SystemExit(f"{RERUN_WORLDS} exists already")
if not need:
    print("nothing to rerun")
else:
    (RERUN_WORLDS / "dev").mkdir(parents=True)
    for w in need:
        for ext in ("json", "sdf"):
            shutil.copy2(D / f"worlds_test7/dev/{w}.{ext}", RERUN_WORLDS / "dev" / f"{w}.{ext}")
    (RERUN_WORLDS / "manifest.lock").write_text(canonical_json({w: man[w] for w in need}) + "\n", encoding="utf-8")
    print(len(need), "worlds ->", RERUN_WORLDS)
