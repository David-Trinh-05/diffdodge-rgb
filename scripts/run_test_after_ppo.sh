#!/usr/bin/env bash
# D7 queue job: real-SITL check of diffdodge_ros.eval on 2 dev worlds -> LOCK (bridge v3) -> sim test/OOD on CPU
# -> stage the 5 SITL test jobs into the GPU queue. Stops before touching the test split if the dev check fails.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${DATA:-/home/sup/data/diffdodge}
PY=/home/sup/data/venvs/occwm/bin/python
export DATA=$D
echo "[$(date '+%F %T')] 1/4 eval.py real-SITL dev check"
CHK=$D/runs/d7/eval_devcheck
"$PY" -m diffdodge_ros.eval --manifest "$D/worlds/manifest.lock" --split dev --systems oracle rgb_bridge \
    --policy "oracle=$D/ckpt/clean_s0f" --policy "rgb_bridge=$D/ckpt/bridge3_s0" --da2 "$D/da2/da2_locked.pt" \
    --limit 2 --t-max 20 --timeout 200 --out "$CHK" --resume
grep -ho '"outcome": "[a-z_]*"' "$CHK"/results/*.json | sort | uniq -c
n=$(grep -lE '"outcome": "(success|collision|timeout)"' "$CHK"/results/*.json | wc -l)
echo "dev check scored runs (no infra_error / safety_abort): $n / 4"
[ "$n" -ge 3 ] || { echo "eval.py dev check FAILED -> not locking, not unsealing"; exit 1; }

echo "[$(date '+%F %T')] 2/4 LOCK"
[ -f results/LOCK.json ] || "$PY" scripts/make_lock.py --data "$D" --bridge-pattern 'bridge3_s{seed}' --err-dir "$D/err_v3w"
cat results/LOCK.json

echo "[$(date '+%F %T')] 3/4 pack test/OOD pools, sim test/OOD on CPU + stage SITL jobs"
# same packing as REPRO.md pack_pools
"$PY" - "$D/worlds/test" "$D/worlds/test_pool.pt" "$D/worlds/ood" "$D/worlds/ood_pool.pt" <<'PY'
import json, sys
from pathlib import Path
import torch
from diffdodge.worlds import to_tensor
for source, target in zip(sys.argv[1::2], sys.argv[2::2], strict=True):
    if Path(target).exists():
        continue
    worlds = [json.loads(p.read_text()) for p in sorted(Path(source).glob("*.json"))]
    if not worlds:
        raise ValueError(f"No worlds in {source}")
    torch.save(dict(ids=[w["world_id"] for w in worlds], obstacles=to_tensor(worlds),
                    start=torch.tensor([w["start"] for w in worlds], dtype=torch.float32),
                    goal=torch.tensor([w["goal"] for w in worlds], dtype=torch.float32)), target)
    print("packed", target, len(worlds))
PY
OMP_NUM_THREADS=1 bash scripts/test_phase.sh -j 6 --data "$D"

echo "[$(date '+%F %T')] 4/4 enqueue SITL test jobs"
i=0
for s in oracle rgb_clean rgb_bridge rgb_gauss b1; do
  i=$((i + 1))
  cp "$D/queue_staged/test/$s.job" "$D/queue/9${i}_sitl_test_$s.job"
done
ls "$D/queue"/*.job
