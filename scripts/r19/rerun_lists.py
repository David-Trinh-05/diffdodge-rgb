"""Rerun world sets after a finished first pass (same rule as PROTOCOL_test4 §6; latency / infra status only):
a pair of H1 (oracle, oracle_x) or H2 (rgb_ppo, rgb_gauss) with an overloaded run and no infra_error is rerun once.
usage: python -m scripts.r19.rerun_lists devI|test5"""
import json
import shutil
import sys

from diffdodge.worlds import canonical_json
from scripts.r19.analyze_devI import D, load, pair_table

SET = sys.argv[1]
main = D / f"runs/r19/{SET}"
rows = load(main)
man = json.loads((D / f"worlds_{SET}/manifest.lock").read_text())
for tag, (new, base) in (("h1", ("oracle", "oracle_x")), ("h2", ("rgb_ppo", "rgb_gauss"))):
    _, _, need = pair_table(main, rows, None, {}, new, base)
    out = D / f"worlds_{SET}_rerun_{tag}"
    if out.exists():
        sys.exit(f"{out} exists already")
    if not need:
        print(tag, "nothing to rerun")
        continue
    (out / "dev").mkdir(parents=True)
    for w in need:
        for ext in ("json", "sdf"):
            shutil.copy2(D / f"worlds_{SET}/dev/{w}.{ext}", out / "dev" / f"{w}.{ext}")
    (out / "manifest.lock").write_text(canonical_json({w: man[w] for w in need}) + "\n", encoding="utf-8")
    print(tag, len(need), "worlds ->", out)
