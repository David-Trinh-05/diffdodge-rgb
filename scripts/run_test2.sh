#!/usr/bin/env bash
# Queue job for docs/PROTOCOL_test2.md: LOCK_test2 -> code hash -> sim test2 (GPU) -> SITL test2, 5 systems x 60 worlds
# in one block-randomised call -> analysis. Restartable: the lock is created once, sim skips finished dirs, SITL --resume.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${DATA:-/home/sup/data/diffdodge}
PY=/home/sup/data/venvs/occwm/bin/python
T2=$D/worlds_t2
OUT=$D/runs/test2
ERR=$D/err_v3w
LOCK=results/LOCK_test2.json

echo "[$(date '+%F %T')] 1/4 LOCK_test2"
for s in 0 1 2; do [ -f "$D/ckpt/ppo2_s$s/policy.json" ] || { echo "ppo2_s$s not trained"; exit 1; }; done
if [ ! -f "$LOCK" ]; then
  "$PY" scripts/make_lock.py --data "$D" --split test2 --manifest "$T2/manifest.lock" --ppo-pattern 'ppo2_s{seed}' \
      --bridge-pattern 'bridge3_s{seed}' --err-dir "$ERR" --out "$LOCK"
  # git HEAD does not cover uncommitted code: also seal a hash of every source file used by the evaluation
  find diffdodge diffdodge_ros scripts -name '*.py' -not -path '*/tests/*' | sort | xargs sha256sum > results/LOCK_test2.code.sha256
fi
cat "$LOCK"
sha256sum -c --quiet results/LOCK_test2.code.sha256 || { echo "code changed since LOCK_test2"; exit 1; }

echo "[$(date '+%F %T')] 2/4 sim test2"
sim() {  # system seed noise policy_dir
  local out=$OUT/sim/$3/$1/s$2/results
  [ "$(ls "$out" 2>/dev/null | wc -l)" -ge 60 ] && return
  local extra=()
  [ "$3" != clean ] && extra=(--err-dir "$ERR")
  "$PY" -m diffdodge.eval_sim --split test2 --unseal --pool "$T2/test2_pool.pt" --manifest "$T2/manifest.lock" \
      --system "$1" --train-seed "$2" --policy "$4" --device cuda --noise "$3" "${extra[@]}" --out "$out"
}
for s in 0 1 2; do
  for n in clean bridge; do
    sim bptt_clean "$s" "$n" "$D/ckpt/clean_s${s}f"
    sim ppo "$s" "$n" "$D/ckpt/ppo2_s$s"
  done
done
for b in b1 b2; do sim "$b" 0 clean "$D/ckpt/clean_s0f"; done

echo "[$(date '+%F %T')] 3/4 SITL test2"
"$PY" -m diffdodge_ros.eval --split test2 --unseal-test --resume --manifest "$T2/manifest.lock" \
    --systems oracle rgb_clean rgb_ppo b1 b2 \
    --policy "oracle=$D/ckpt/clean_s0f" --policy "rgb_clean=$D/ckpt/clean_s0f" --policy "rgb_ppo=$D/ckpt/ppo2_s0" \
    --da2 "$D/da2/da2_locked.pt" --err-dir "$ERR" --limit 60 --t-max 20 --timeout 200 --out "$OUT/sitl/all"

echo "[$(date '+%F %T')] 4/4 analysis"
"$PY" scripts/analyze_test2.py --sitl "$OUT/sitl" --sim "$OUT/sim" --out results/TABLES_test2.md
