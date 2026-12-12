#!/usr/bin/env bash
# docs/PROTOCOL_test3.md: worlds -> pool -> LOCK_test3 (+ code hash) -> sim test3 -> SITL test3 -> analysis.
# Restartable: worlds/lock are created once, sim skips finished dirs, SITL --resume.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=${DATA:-/home/sup/data/diffdodge}
PY=/home/sup/data/venvs/occwm/bin/python
T3=$D/worlds_t3
OUT=$D/runs/test3
LOCK=results/LOCK_test3.json
wait_ram() { until [ "$(free -m | awk '/Mem:/{print $7}')" -ge "${1:-6000}" ]; do sleep 20; done; }

for p in bptt3_s0 bptt3_s1 bptt3_s2 ppo3off_s0 ppo3off_s1 ppo3off_s2; do
  [ -f "$D/ckpt/$p/policy.json" ] || { echo "$p not trained"; exit 1; }
done

echo "[$(date '+%F %T')] 1/5 worlds + pool"
if [ ! -f "$T3/manifest.lock" ]; then
  "$PY" -m diffdodge.worlds --split test3 --n 60 --out "$T3"
  "$PY" - "$T3/test3" "$T3/test3_pool.pt" <<'PY'
import json, sys
from pathlib import Path
import torch
from diffdodge.worlds import to_tensor
worlds = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
torch.save(dict(ids=[w["world_id"] for w in worlds], obstacles=to_tensor(worlds),
                start=torch.tensor([w["start"] for w in worlds], dtype=torch.float32),
                goal=torch.tensor([w["goal"] for w in worlds], dtype=torch.float32)), sys.argv[2])
print(len(worlds), "worlds")
PY
fi

echo "[$(date '+%F %T')] 2/5 LOCK_test3"
if [ ! -f "$LOCK" ]; then
  "$PY" scripts/v3/make_lock_test3.py --data "$D" --manifest "$T3/manifest.lock" --out "$LOCK"
  find diffdodge diffdodge_ros scripts -name '*.py' -not -path '*/tests/*' | sort | xargs sha256sum > results/LOCK_test3.code.sha256
  sha256sum scripts/v3/*.sh docs/PROTOCOL_test3.md >> results/LOCK_test3.code.sha256
fi
cat "$LOCK"
sha256sum -c --quiet results/LOCK_test3.code.sha256 || { echo "code changed since LOCK_test3"; exit 1; }
BPTT=$("$PY" -c "import json;print(json.load(open('$LOCK'))['policy_dirs']['deployed_bptt'])")
PPO=$("$PY" -c "import json;print(json.load(open('$LOCK'))['policy_dirs']['deployed_ppo'])")

echo "[$(date '+%F %T')] 3/5 sim test3"
sim() {  # system seed policy_dir outname
  local out=$OUT/sim/clean/$4/s$2
  [ "$(ls "$out/results" 2>/dev/null | wc -l)" -ge 60 ] && return
  wait_ram 4000
  "$PY" -m diffdodge.eval_sim --split test3 --unseal --pool "$T3/test3_pool.pt" --manifest "$T3/manifest.lock" \
      --system "$1" --train-seed "$2" --policy "$3" --device cuda --noise clean --out "$out"
}
for s in 0 1 2; do
  sim bptt_clean "$s" "$D/ckpt/bptt3_s$s" bptt_v3
  sim ppo "$s" "$D/ckpt/ppo3off_s$s" ppo_v3
done
sim bptt_clean 0 "$D/ckpt/clean_s0f" bptt_v2
sim b2 0 "$D/ckpt/clean_s0f" b2

echo "[$(date '+%F %T')] 4/5 SITL test3"
# A: v3 systems + b2 (DA2 ft_v3b, block-randomised); B: v2 reference (clean_s0f + da2_locked)
wait_ram 6500
"$PY" -m diffdodge_ros.eval --split test3 --unseal-test --resume --manifest "$T3/manifest.lock" \
    --systems oracle rgb_clean rgb_ppo b2 \
    --policy "oracle=$BPTT" --policy "rgb_clean=$BPTT" --policy "rgb_ppo=$PPO" \
    --da2 "$D/da2/ft_v3b/best.pt" --limit 60 --t-max 20 --timeout 200 --out "$OUT/sitl/v3"
wait_ram 6500
"$PY" -m diffdodge_ros.eval --split test3 --unseal-test --resume --manifest "$T3/manifest.lock" \
    --systems rgb_clean --policy "rgb_clean=$D/ckpt/clean_s0f" \
    --da2 "$D/da2/da2_locked.pt" --limit 60 --t-max 20 --timeout 200 --out "$OUT/sitl/v2"

echo "[$(date '+%F %T')] 5/5 analysis"
"$PY" scripts/v3/analyze_test3.py --data "$D" --out results/TABLES_test3.md
