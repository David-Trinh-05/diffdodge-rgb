#!/usr/bin/env bash
# v8: wait for the running SITL eval to finish (GPU shared with Gazebo rendering), then train the v4c32 recipe
# with larger training margins. usage: bash scripts/v7/train_margin_after.sh MARGIN...
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python
cd /home/sup/DA2
while pgrep -f "diffdodge_ros.eva[l]" >/dev/null; do sleep 60; done
for m in "$@"; do
  tag=v8m$(printf '%02d' "$(python3 -c "print(round($m*100))")")_s0
  [ -f "$D/ckpt/$tag/policy.json" ] && continue
  "$PY" -m diffdodge.train_bptt --seed 0 --budget-min 60 --device cuda --eval-every 40 \
    --main-pools $D/worlds/train_medium_pool.pt:0.8,$D/worlds/train_thin_pool.pt:0.2 --lr2 3e-4 \
    --dev-pool $D/worlds/dev_pool.pt --warm-pool $D/worlds/train_sparse_pool.pt --calib $D/runs/d1/calib.json \
    --coef-v 4 --barrier-range 0.6 --vpt-cap 10 --guide 0 --coef-speed-floor 4 --speed-floor 0.5 --extra-delay 0.12 \
    --curriculum-frac 0.15 --r-margin "$m" --floor-after 900 --z-ceil-train 3.2 --out "$D/ckpt/$tag" > "$D/runs/v8/train_$tag.log" 2>&1
  echo "$tag rc=$? $(date)"
done
