#!/usr/bin/env bash
# R20 SITL sets end to end (docs/PROTOCOL_test6.md), each pass gated on an idle machine by scripts/r20/gated_batch.sh.
#   run_test6.sh smoke   # 10 devI worlds (used in R19), both arms: bug check only, before G2 (protocol §7)
#   run_test6.sh test6   # sealed: lock check, first pass, rerun list (latency / infra only), reruns, lock check
# Never commit while a set runs: eval.py records git HEAD in the batch config.
set -u
SET=${1:?usage: run_test6.sh smoke|test6}
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
NEW=$D/ckpt/r19_camz26c38_s0
C=$D/da2/conformal_ft_v3b_a02.json; CA=$D/da2/conformal_ft_v3b_anchor150.json
EX="--pair-depth 1 --depth-conformal-for rgb_ppo=$C:0.1 --depth-conformal-for rgb_anchor=$CA:0.1"
case $SET in
  smoke) MAN=$D/worlds_devI/manifest.lock; N=10 ;;
  test6) $PY -m scripts.r20.lock_test6 --check || exit 1; MAN=$D/worlds_test6/manifest.lock; N=200 ;;
  *) echo "unknown set $SET"; exit 1 ;;
esac
[ -f "$MAN" ] || { echo "no worlds for $SET"; exit 1; }
if [ ! -f $D/runs/r20/$SET.done ]; then
  bash scripts/r20/gated_batch.sh "$SET" $D/runs/r20/$SET $N "$MAN" "$EX" rgb_ppo=$NEW rgb_anchor=$NEW || exit 1
  touch $D/runs/r20/$SET.done
  if [ "$SET" = test6 ]; then $PY -m scripts.r20.rerun_lists6 || exit 1; fi
fi
[ "$SET" = test6 ] || exit 0
M=$D/worlds_test6_rerun/manifest.lock
if [ -f "$M" ]; then
  n=$(python3 -c "import json;print(len(json.load(open('$M'))))")
  bash scripts/r20/gated_batch.sh test6_rerun $D/runs/r20/test6_rerun "$n" "$M" "$EX" rgb_ppo=$NEW rgb_anchor=$NEW || exit 1
fi
touch $D/runs/r20/test6_rerun.done
$PY -m scripts.r20.lock_test6 --check || exit 1
echo "analysis: $PY -m scripts.r20.analyze_test6 --json results/test6_result.json"
