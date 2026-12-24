#!/usr/bin/env bash
# R21 SITL dev check (approved 2026-12-22). The speed policy, baked at 5 m/s, flies the 100 devI worlds that the
# current RGB system already flew in R19: same evaluator, depth network, margin, scoring and load filter.
#   bash scripts/r21/sitl_dev.sh smoke    # first 6 worlds, bug check only
#   bash scripts/r21/sitl_dev.sh devI     # 100 worlds, about 2.6 h
# Gate, written before any flight (2026-12-22 22:28, no R21 flight existed): the current RGB system has 58/100 by outcome and 54/100 with
# the report's rule (max z <= 4 m), 27 collisions. PASS needs all three: outcome success >= 68, success with the 4 m rule >= 64,
# collisions <= 27 -> go on to a sealed set; otherwise stop and keep the current system.
set -u
SET=${1:?usage: sitl_dev.sh smoke|devI}
D=/home/sup/data/diffdodge; C=$D/da2/conformal_ft_v3b_a02.json; cd /home/sup/DA2
case $SET in smoke) N=6 ;; devI) N=100 ;; *) echo "unknown set $SET"; exit 1 ;; esac
[ -f $D/ckpt/r21_speed_s0_v5/policy.json ] || { echo "bake the policy first: python -m scripts.r21.bake_speed r21_speed_s0 5 r21_speed_s0_v5"; exit 1; }
bash scripts/r19/gated_batch.sh "r21_$SET" $D/runs/r21/sitl_$SET $N $D/worlds_devI/manifest.lock \
  "--depth-conformal-for rgb_ppo=$C:0.1" rgb_ppo=$D/ckpt/r21_speed_s0_v5
