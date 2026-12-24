#!/usr/bin/env bash
# R21 sealed set end to end (docs/PROTOCOL_test7.md), each pass gated on an idle machine by scripts/r21/gated_batch.sh:
# lock check, first pass (3 arms x 200 worlds), rerun list (latency / infra only), reruns, lock check.
# The same command resumes an interrupted set. Never commit while it runs: eval.py records git HEAD in the batch config.
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
C=$D/da2/conformal_ft_v3b_a02.json
EX="--depth-conformal-for rgb_ppo=$C:0.1 --depth-conformal-for rgb_gauss=$C:0.1 --da2-for rgb_e2e=$D/da2/r21_B/best.pt"
ARMS=(rgb_ppo=$D/ckpt/r19_camz26c38_s0 rgb_gauss=$D/ckpt/r21_A_v5 rgb_e2e=$D/ckpt/r21_B_v5)
$PY -m scripts.r21.lock_test7 --check || exit 1
# the flights need the performance power profile (protocol, section 5): held while this script lives, released with it
powerprofilesctl launch --profile performance --reason "R21 test7 flights" --appid r21-test7 sleep infinity & HOLD=$!; trap 'kill $HOLD 2>/dev/null' EXIT
MAN=$D/worlds_test7/manifest.lock; [ -f "$MAN" ] || { echo "no worlds"; exit 1; }
if [ ! -f $D/runs/r21/test7.done ]; then
  bash scripts/r21/gated_batch.sh test7 $D/runs/r21/test7 200 "$MAN" "$EX" "${ARMS[@]}" || exit 1
  touch $D/runs/r21/test7.done
  $PY -m scripts.r21.rerun_lists7 || exit 1
fi
M=$D/worlds_test7_rerun/manifest.lock
if [ -f "$M" ]; then
  n=$(python3 -c "import json;print(len(json.load(open('$M'))))")
  bash scripts/r21/gated_batch.sh test7_rerun $D/runs/r21/test7_rerun "$n" "$M" "$EX" "${ARMS[@]}" || exit 1
fi
touch $D/runs/r21/test7_rerun.done
$PY -m scripts.r21.lock_test7 --check || exit 1
echo "analysis: $PY -m scripts.r21.analyze_test7 --json results/test7_result.json"
