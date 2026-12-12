#!/usr/bin/env bash
# v8: rerun load-flagged v8m pairs only when the machine is idle (1-min load < 3 for 5 consecutive minutes).
set -u
D=/home/sup/data/diffdodge; cd /home/sup/DA2; ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp
( while pgrep -f "rerun_when_idl[e]" >/dev/null; do find $D/runs/v8 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
n=$(python3 -c "import json;print(len(json.load(open('$D/worlds_v8m_rerun/manifest.lock'))))")
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v8mrerun env MANIFEST=$D/worlds_v8m_rerun/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  bash scripts/v3/sitl_dev.sh $D/runs/v8/margin_rerun "$n" rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/v8m20_s0
echo "rc=$? $(date)"
