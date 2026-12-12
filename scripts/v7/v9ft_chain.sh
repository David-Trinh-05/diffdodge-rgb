#!/usr/bin/env bash
# v9 (BOARD 00:00): train v9co (v4c32 recipe + Gazebo camera offset), gate on sim dev >= 0.80, then SITL devF 4 arms when idle.
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
if [ ! -f $D/ckpt/v9ft_s0/policy.json ]; then
  "$PY" -m diffdodge.train_bptt --seed 0 --budget-min 30 --device cuda --eval-every 40 \
    --main-pools $D/worlds/train_medium_pool.pt:0.8,$D/worlds/train_thin_pool.pt:0.2 --lr2 3e-4 \
    --dev-pool $D/worlds/dev_pool.pt --warm-pool $D/worlds/train_sparse_pool.pt --calib $D/runs/d1/calib.json \
    --coef-v 4 --barrier-range 0.6 --vpt-cap 10 --guide 0 --coef-speed-floor 4 --speed-floor 0.5 --extra-delay 0.12 \
    --curriculum-frac 0 --r-margin 0.15 --floor-after -1 --lr 1e-4 --init $D/ckpt/v4c32_s0/best.pt --z-ceil-train 3.2 --cam-offset 0.33,0,0.02 \
    --out $D/ckpt/v9ft_s0 > $D/runs/v8/train_v9ft_s0.log 2>&1 || { echo "train failed"; exit 1; }
fi
rate=$(python3 -c "import json;print(json.load(open('$D/ckpt/v9ft_s0/policy.json'))['best_dev_rate'])")
echo "v9ft best_dev_rate=$rate $(date)"
python3 -c "import sys;sys.exit(0 if $rate>=0.81 else 1)" || { echo "gate failed: no SITL"; exit 0; }
ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "SITL start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp
( while pgrep -f "v9ft_chai[n]" >/dev/null; do find $D/runs/v9 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
mkdir -p $D/runs/v9
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v9devF env MANIFEST=$D/worlds_devF/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-xform-for rgb_clean=1,0.1 --depth-xform-for rgb_ppo=1,0.1" \
  bash scripts/v3/sitl_dev.sh $D/runs/v9/devF 80 oracle=$D/ckpt/v9ft_s0 oracle_x=$D/ckpt/v4c32_s0 \
  rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/v9ft_s0
echo "rc=$? $(date)"
