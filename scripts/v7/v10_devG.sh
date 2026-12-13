#!/usr/bin/env bash
# v10 confirmation (BOARD 13/12 13:30): devG 80 new dev worlds, after TinyGrid training; idle-gated.
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
while pgrep -f "tinygrid_after.s[h]" >/dev/null; do sleep 60; done
C=$D/da2/conformal_ft_v3b_a02.json
[ -f $C ] || "$PY" scripts/v7/conformal_depth.py --da2 $D/da2/ft_v3b/best.pt --alphas 0.1 0.05 0.02 --out $C 2>/dev/null | grep -v Loading
ok=0
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); if python3 -c "import sys;sys.exit(0 if $l<3 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp; mkdir -p $D/runs/v10; rm -f $D/runs/v10/devG.done
# cleanup loop stops on a flag file (a pgrep on this script's name would match the subshell itself)
( while [ ! -f $D/runs/v10/devG.done ]; do find $D/runs/v10 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v10devG env MANIFEST=$D/worlds_devG/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  EVAL_EXTRA="--depth-xform-for rgb_bridge=1,0.1 --depth-conformal-for rgb_gauss=$C:0.05 --depth-conformal-for rgb_ppo=$C:0.02" \
  bash scripts/v3/sitl_dev.sh $D/runs/v10/devG 80 rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/v4c32_s0 \
  rgb_gauss=$D/ckpt/v4c32_s0 rgb_bridge=$D/ckpt/v4c32_s0
echo "rc=$? $(date)"; touch $D/runs/v10/devG.done
