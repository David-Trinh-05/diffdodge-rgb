#!/usr/bin/env bash
# R21: fly a version trained further in the corrected simulator on PX4 devI, only after scripts/r21/select3.py picked it (rule of 2026-12-23 00:26).
#   run_set3.sh A3    speed policy r21_speed3_s0, baked at 5 m/s, unchanged DA2 and margin 0.1   -> runs/r21/sitl_devI_A3
#   run_set3.sh B3    end-to-end pair r21_e2e3_s0, baked at 5 m/s, no margin                     -> runs/r21/sitl_devI_B_r21_e2e3_s0
# Same launcher, limits and gate as the first two sets. Never commit while a set runs.
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; C=$D/da2/conformal_ft_v3b_a02.json; cd /home/sup/DA2
bake() { [ -f $D/ckpt/$1_v5/policy.json ] || CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY -m scripts.r21.bake_speed $D/ckpt/$1 5 $D/ckpt/$1_v5; }
case ${1:?usage: run_set3.sh A3|B3} in
  A3) bake r21_speed3_s0 || exit 1
      [ -f $D/runs/r21/devI_A3.done ] && { echo "devI_A3 already done"; exit 0; }
      bash scripts/r21/gated_batch.sh devI_A3 $D/runs/r21/sitl_devI_A3 100 $D/worlds_devI/manifest.lock "--depth-conformal-for rgb_ppo=$C:0.1" rgb_ppo=$D/ckpt/r21_speed3_s0_v5 || exit 1
      touch $D/runs/r21/devI_A3.done ;;
  B3) bake r21_e2e3_s0 || exit 1
      N=$D/da2/r21_e2e3_s0; [ -f $N/best.pt ] || { mkdir -p $N && cp $D/ckpt/r21_e2e3_s0/net.pt $N/best.pt && cp $D/da2/r21_e2e_s0/meta.json $N/meta.json; } || exit 1
      cmp -s $D/ckpt/r21_e2e3_s0/net.pt $N/best.pt || { echo "network copy differs"; exit 1; }
      bash scripts/r21/run_set.sh devI_B r21_e2e3_s0 r21_e2e3_s0_v5 ;;
  *) echo "unknown set $1"; exit 1 ;;
esac
