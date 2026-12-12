#!/usr/bin/env bash
# v7 DAgger rounds FROM..TO: train students on rounds 0..k-1, fly round k with the single-frame student.
# Students per round k-1: ckpt/v7d_r{k-1} (1 frame) and ckpt/v7m_r{k-1} (stack 3, stride 3).
# bash scripts/v7/dagger_loop.sh FROM TO   (round 0 data must exist in runs/v7/r0)
set -euo pipefail
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python
FROM=$1; TO=$2
cd /home/sup/DA2
train() {   # train K: students on rounds 0..K
  local k=$1 data=()
  for ((j=0; j<=k; j++)); do data+=("$D/runs/v7/r$j"); done
  [[ -f $D/ckpt/v7d_r$k/best.pt ]] || $PY -m diffdodge.dagger --data "${data[@]}" --teacher $D/ckpt/v4c32_s0 \
      --init $D/ckpt/v4c32_s0 --out $D/ckpt/v7d_r$k --epochs 30 > $D/runs/v7/train_v7d_r$k.log 2>&1
  [[ -f $D/ckpt/v7m_r$k/best.pt ]] || $PY -m diffdodge.dagger --data "${data[@]}" --teacher $D/ckpt/v4c32_s0 \
      --init $D/ckpt/v4c32_s0 --out $D/ckpt/v7m_r$k --epochs 30 --stack 3 --stride 3 > $D/runs/v7/train_v7m_r$k.log 2>&1
  echo "[$(date +%T)] trained r$k: $(tail -1 $D/runs/v7/train_v7d_r$k.log) | $(tail -1 $D/runs/v7/train_v7m_r$k.log)"
}
for ((k=FROM; k<=TO; k++)); do
  train $((k - 1))
  echo "[$(date +%T)] collect r$k with v7d_r$((k - 1))"
  bash scripts/v7/dagger_collect.sh "$k" 48 12 "$D/ckpt/v7d_r$((k - 1))" "$D/runs/v7/r$k" > "$D/runs/v7/r$k.log" 2>&1
  echo "[$(date +%T)] r$k done: $(cat $D/runs/v7/r$k/*/results/*.json | grep -o '"outcome": "[a-z_]*"' | sort | uniq -c | tr '\n' ' ')"
done
train "$TO"
