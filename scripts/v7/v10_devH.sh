#!/usr/bin/env bash
# v10 TinyGrid SITL (BOARD 13/12 14:00): devH 80 new dev worlds, after the devG batch; idle-gated.
set -u
D=/home/sup/data/diffdodge; cd /home/sup/DA2
while [ ! -f $D/runs/v10/devG.done ]; do sleep 60; done
ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp; rm -f $D/runs/v10/devH.done
( while [ ! -f $D/runs/v10/devH.done ]; do find $D/runs/v10 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
CD=$D/da2/conformal_ft_v3b_a02.json; T3=$D/da2/tinygrid_w3; T1=$D/da2/tinygrid_w1
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v10devH env MANIFEST=$D/worlds_devH/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-conformal-for rgb_clean=$CD:0.05 --da2-for rgb_ppo=$T3/best.pt --depth-conformal-for rgb_ppo=$T3/conformal.json:0.05 --da2-for rgb_gauss=$T3/best.pt --da2-for rgb_bridge=$T1/best.pt --depth-conformal-for rgb_bridge=$T1/conformal.json:0.05" \
  bash scripts/v3/sitl_dev.sh $D/runs/v10/devH 80 rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/v4c32_s0 \
  rgb_gauss=$D/ckpt/v4c32_s0 rgb_bridge=$D/ckpt/v4c32_s0
echo "rc=$? $(date)"; touch $D/runs/v10/devH.done
