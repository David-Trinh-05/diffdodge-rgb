#!/usr/bin/env bash
# v8 devE confirmation (BOARD 17:05), started only when the machine is idle.
set -u
D=/home/sup/data/diffdodge; cd /home/sup/DA2; ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp
( while pgrep -f "devE_rerun_when_idl[e]" >/dev/null; do find $D/runs/v8 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v8devErerun env MANIFEST=$D/worlds_devE_rerun/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-xform-for rgb_gauss=1,0.1 --depth-xform-for rgb_bridge=1,0.1" \
  bash scripts/v3/sitl_dev.sh $D/runs/v8/devE_rerun 60 rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/v8m20_s0 \
  rgb_gauss=$D/ckpt/v8m20_s0 rgb_bridge=$D/ckpt/v4c32_s0
echo "rc=$? $(date)"
