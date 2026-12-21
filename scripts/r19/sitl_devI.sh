#!/usr/bin/env bash
# R19 paired SITL dev test (~9 h). 100 fresh worlds devI, one batch, four arms
# (GATE.md Addendum F, which supersedes Addendum E):
#   oracle_x  = v4c32 + Gazebo depth                         oracle  = CAND + Gazebo depth
#   rgb_gauss = v4c32 + DA2 + conformal a=0.05 (test4 rgb_conf)  rgb_ppo = CAND + DA2 + conformal a=0.1
# Confirmatory, Holm at family 0.05, exact McNemar one-sided: H1 oracle > oracle_x; H2 rgb_ppo > rgb_gauss.
# Same scoring as every batch (swept sphere 0.30 m, z <= 4 m, t_max 20 s) and the 100 ms load filter.
set -u
CAND=${1:?usage: sitl_devI.sh CANDIDATE_CKPT_NAME}
D=/home/sup/data/diffdodge; C=$D/da2/conformal_ft_v3b_a02.json; cd /home/sup/DA2
[ -f $D/worlds_devI/manifest.lock ] || { echo "make worlds first: python -m scripts.r19.make_devI"; exit 1; }
until [ "$(cat /sys/class/power_supply/ACAD/online 2>/dev/null || echo 1)" = 1 ]; do echo "waiting for AC power $(date)"; sleep 60; done
ok=0
# idle gate: 1-min load < 3 and MemAvailable > 5 GB for 5 consecutive minutes
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); m=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if python3 -c "import sys;sys.exit(0 if $l<3 and $m>5000000 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp; mkdir -p $D/runs/r19; rm -f $D/runs/r19/devI.done
( while [ ! -f $D/runs/r19/devI.done ]; do find $D/runs/r19/devI -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=r19devI env MANIFEST=$D/worlds_devI/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-conformal-for rgb_gauss=$C:0.05 --depth-conformal-for rgb_ppo=$C:0.1" \
  bash scripts/v3/sitl_dev.sh $D/runs/r19/devI 100 rgb_gauss=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/$CAND \
  oracle_x=$D/ckpt/v4c32_s0 oracle=$D/ckpt/$CAND
echo "rc=$? $(date)"; touch $D/runs/r19/devI.done
echo "next: bash scripts/r19/rerun_devI.sh $CAND, then python -m scripts.r19.analyze_devI --rerun $D/runs/r19/devI_rerun"
