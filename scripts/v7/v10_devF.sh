#!/usr/bin/env bash
# v10 conformal SITL on devF (BOARD 13/12), started when the machine is idle.
set -u
D=/home/sup/data/diffdodge; cd /home/sup/DA2; ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp; mkdir -p $D/runs/v10
( while pgrep -f "v10_devF.s[h]" >/dev/null; do find $D/runs/v10 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
C=$D/da2/conformal_ft_v3b.json
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v10devF env MANIFEST=$D/worlds_devF/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-xform-for rgb_bridge=1,0.1 --depth-conformal-for rgb_ppo=$C:0.1 --depth-conformal-for rgb_gauss=$C:0.05" \
  bash scripts/v3/sitl_dev.sh $D/runs/v10/devF 80 rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/v4c32_s0 \
  rgb_gauss=$D/ckpt/v4c32_s0 rgb_bridge=$D/ckpt/v4c32_s0
echo "rc=$? $(date)"
