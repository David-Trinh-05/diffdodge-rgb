#!/usr/bin/env bash
# Failure modes of a finished R19 SITL set (descriptive, as test4's analyze step): pool from the set's worlds, then
# diffdodge.failure_modes over the first pass and the reruns. usage: fm_set.sh devI|test5
set -eu
SET=${1:?usage: fm_set.sh devI|test5}
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
POOL=$D/runs/r19/${SET}_pool.pt
[ -f "$POOL" ] || "$PY" - "$D/worlds_$SET/dev" "$POOL" <<'PYEOF'
import json, sys
from pathlib import Path
import torch
from diffdodge.worlds import to_tensor
worlds = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
torch.save(dict(ids=[w["world_id"] for w in worlds], obstacles=to_tensor(worlds),
                start=torch.tensor([w["start"] for w in worlds], dtype=torch.float32),
                goal=torch.tensor([w["goal"] for w in worlds], dtype=torch.float32)), sys.argv[2])
PYEOF
dirs=("$D/runs/r19/$SET"); [ -d "$D/runs/r19/${SET}_rerun" ] && dirs+=("$D/runs/r19/${SET}_rerun")
"$PY" -m diffdodge.failure_modes "${dirs[@]}" --pool "$POOL" --out results/fm_$SET.json --md results/fm_$SET.md
echo "results/fm_$SET.json"
