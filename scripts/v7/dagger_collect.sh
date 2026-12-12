#!/usr/bin/env bash
# v7 DAgger data collection on TRAIN worlds (never dev/test): fly POLICY with DA2 (rgb_clean) and log the GT
# depth grid next to the DA2 grid (policy_io.jsonl). Round K uses disjoint world indices.
# bash scripts/v7/dagger_collect.sh K N_MEDIUM N_THIN POLICY_DIR OUT
set -euo pipefail
D=/home/sup/data/diffdodge
PY=${PY:-/home/sup/data/venvs/occwm/bin/python}
K=$1; NM=$2; NT=$3; POL=$4; OUT=$5
mk() {   # mk SRC START N DST: manifest dir with N worlds of SRC starting at index START
  local src=$1 start=$2 n=$3 dst=$4
  mkdir -p "$dst/train"
  "$PY" - "$D/worlds/$src/manifest.lock" "$start" "$n" "$dst" <<'PY'
import json, os, sys
lock, start, n, dst = json.load(open(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
keys = [f"train_{i:04d}" for i in range(start, start + n)]
json.dump({k: lock[k] for k in keys}, open(f"{dst}/manifest.lock", "w"))
src = os.path.dirname(sys.argv[1]) + "/train"
for k in keys:
    for ext in (".json", ".sdf"):
        t = f"{dst}/train/{k}{ext}"
        if not os.path.lexists(t):
            os.symlink(f"{src}/{k}{ext}", t)
PY
}
cd /home/sup/DA2
for part in medium:$NM:$((K * 400)) thin:$NT:$((K * 200)); do
  IFS=: read -r name n start <<< "$part"
  [[ $n -gt 0 ]] || continue
  M=$OUT/worlds_$name; mk "train_$name" "$start" "$n" "$M"
  "$PY" -m diffdodge_ros.eval --split train --resume --manifest "$M/manifest.lock" --systems rgb_clean \
    --policy "rgb_clean=$POL" --da2 "${DA2:-$D/da2/ft_v3b/best.pt}" --pair-depth 1 \
    --limit "$n" --t-max 20 --timeout 200 --out "$OUT/$name"
done
