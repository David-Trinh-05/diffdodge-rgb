#!/usr/bin/env bash
# R19 SITL set end to end (GATE.md Addendum F / PROTOCOL_test5): first pass, rerun lists, reruns, each pass gated on
# an idle machine by gated_batch.sh. Same eval command as sitl_devI.sh (same arm order, so the same config_sha).
# usage: run_set.sh devI|test5      (never commit while a set runs: eval.py records git HEAD in the batch config)
set -u
SET=${1:?usage: run_set.sh devI|test5}
D=/home/sup/data/diffdodge; C=$D/da2/conformal_ft_v3b_a02.json; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
V4=$D/ckpt/v4c32_s0; NEW=$D/ckpt/r19_camz26c38_s0
EX="--depth-conformal-for rgb_gauss=$C:0.05 --depth-conformal-for rgb_ppo=$C:0.1"
case $SET in
  devI) ;;
  test5) $PY -m scripts.r19.lock_test5 --check || exit 1 ;;
  *) echo "unknown set $SET"; exit 1 ;;
esac
MAN=$D/worlds_$SET/manifest.lock; [ -f "$MAN" ] || { echo "no worlds for $SET"; exit 1; }
if [ ! -f $D/runs/r19/$SET.done ]; then
  bash scripts/r19/gated_batch.sh "$SET" $D/runs/r19/$SET 100 "$MAN" "$EX" rgb_gauss=$V4 rgb_ppo=$NEW oracle_x=$V4 oracle=$NEW || exit 1
  touch $D/runs/r19/$SET.done
  $PY -m scripts.r19.rerun_lists "$SET" || exit 1
fi
for tag in h1 h2; do
  M=$D/worlds_${SET}_rerun_$tag/manifest.lock; [ -f "$M" ] || continue
  n=$(python3 -c "import json;print(len(json.load(open('$M'))))")
  if [ $tag = h1 ]; then
    bash scripts/r19/gated_batch.sh "${SET}_rerun_h1" $D/runs/r19/${SET}_rerun "$n" "$M" "" oracle_x=$V4 oracle=$NEW || exit 1
  else
    bash scripts/r19/gated_batch.sh "${SET}_rerun_h2" $D/runs/r19/${SET}_rerun "$n" "$M" "$EX" rgb_gauss=$V4 rgb_ppo=$NEW || exit 1
  fi
done
touch $D/runs/r19/${SET}_rerun.done
if [ "$SET" = test5 ]; then $PY -m scripts.r19.lock_test5 --check || exit 1; fi
echo "analysis: $PY -m scripts.r19.analyze_devI --main $D/runs/r19/$SET --rerun $D/runs/r19/${SET}_rerun --json results/${SET}_result.json"
