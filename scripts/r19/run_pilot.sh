#!/usr/bin/env bash
# R19 sim-only pilot: two fine-tunes of v4c32 with the v9ft recipe, equal update count (v9ft: 1723), run in parallel.
#   r19_ceil38_s0 : training ceiling 3.2 -> 3.8 m
#   r19_vcap15_s0 : training-only vertical capsule 0.15 m (ceiling 3.2 as v9ft)
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
COMMON=(--seed 0 --updates 1723 --budget-min 120 --device cuda --eval-every 40
  --main-pools $D/worlds/train_medium_pool.pt:0.8,$D/worlds/train_thin_pool.pt:0.2 --lr2 3e-4
  --dev-pool $D/worlds/dev_pool.pt --warm-pool $D/worlds/train_sparse_pool.pt --calib $D/runs/d1/calib.json
  --coef-v 4 --barrier-range 0.6 --vpt-cap 10 --guide 0 --coef-speed-floor 4 --speed-floor 0.5 --extra-delay 0.12
  --curriculum-frac 0 --r-margin 0.15 --floor-after -1 --lr 1e-4 --init $D/ckpt/v4c32_s0/best.pt --cam-offset 0.33,0,0.02)
mkdir -p $D/runs/r19
"$PY" -m scripts.r19.train_variant "${COMMON[@]}" --z-ceil-train 3.8 --out $D/ckpt/r19_ceil38_s0 > $D/runs/r19/train_ceil38.log 2>&1 &
"$PY" -m scripts.r19.train_variant "${COMMON[@]}" --z-ceil-train 3.2 --vcap 0.15 --out $D/ckpt/r19_vcap15_s0 > $D/runs/r19/train_vcap15.log 2>&1 &
wait
echo "done $(date)"
