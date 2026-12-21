#!/usr/bin/env bash
# R19 gate B candidate: the v9ft recipe unchanged except the Gazebo-faithful camera offset (0.33, 0, 0.26).
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
"$PY" -m scripts.r19.train_variant --seed 1 --updates 1723 --budget-min 120 --device cuda --eval-every 40 \
  --main-pools $D/worlds/train_medium_pool.pt:0.8,$D/worlds/train_thin_pool.pt:0.2 --lr2 3e-4 \
  --dev-pool $D/worlds/dev_pool.pt --warm-pool $D/worlds/train_sparse_pool.pt --calib $D/runs/d1/calib.json \
  --coef-v 4 --barrier-range 0.6 --vpt-cap 10 --guide 0 --coef-speed-floor 4 --speed-floor 0.5 --extra-delay 0.12 \
  --curriculum-frac 0 --r-margin 0.15 --floor-after -1 --lr 1e-4 --init $D/ckpt/v4c32_s0/best.pt \
  --cam-offset 0.33,0,0.26 --z-ceil-train 3.8 --out $D/ckpt/r19_camz26c38_s1 > $D/runs/r19/train_camz26c38_s1.log 2>&1
echo "done $(date)"
