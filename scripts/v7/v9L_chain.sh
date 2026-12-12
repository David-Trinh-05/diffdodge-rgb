#!/usr/bin/env bash
# v9L (BOARD 01:35): v4c32 recipe, Gazebo camera offset, 120 min, seeds 0 and 1. Gate: best sim (scripts/v7/sim_cam.py) >= 0.85.
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
best=""; bestr=0
for s in 0 1; do
  t=v9L_s$s
  if [ ! -f $D/ckpt/$t/policy.json ]; then
    "$PY" -m diffdodge.train_bptt --seed $s --budget-min 120 --device cuda --eval-every 40 \
      --main-pools $D/worlds/train_medium_pool.pt:0.8,$D/worlds/train_thin_pool.pt:0.2 --lr2 3e-4 \
      --dev-pool $D/worlds/dev_pool.pt --warm-pool $D/worlds/train_sparse_pool.pt --calib $D/runs/d1/calib.json \
      --coef-v 4 --barrier-range 0.6 --vpt-cap 10 --guide 0 --coef-speed-floor 4 --speed-floor 0.5 --extra-delay 0.12 \
      --curriculum-frac 0.15 --r-margin 0.15 --floor-after 900 --z-ceil-train 3.2 --cam-offset 0.33,0,0.02 \
      --out $D/ckpt/$t > $D/runs/v8/train_$t.log 2>&1 || { echo "$t train failed"; continue; }
  fi
  r=$("$PY" scripts/v7/sim_cam.py $D/ckpt/$t 2>>$D/runs/v8/v9L_chain.log)
  echo "$t sim_cam=$r $(date)"
  if python3 -c "import sys;sys.exit(0 if $r>$bestr else 1)"; then best=$t; bestr=$r; fi
done
echo "best=$best $bestr"
python3 -c "import sys;sys.exit(0 if $bestr>=0.85 else 1)" || { echo "gate failed: no SITL"; exit 0; }
ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "SITL start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp; mkdir -p $D/runs/v9
( while pgrep -f "v9L_chai[n]" >/dev/null; do find $D/runs/v9 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v9devF env MANIFEST=$D/worlds_devF/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-xform-for rgb_clean=1,0.1 --depth-xform-for rgb_ppo=1,0.1" \
  bash scripts/v3/sitl_dev.sh $D/runs/v9/devF 80 oracle=$D/ckpt/$best oracle_x=$D/ckpt/v4c32_s0 \
  rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/$best
echo "rc=$? $(date)"
