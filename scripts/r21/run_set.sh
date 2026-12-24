#!/usr/bin/env bash
# R21 SITL dev sets, each gated on an idle machine by scripts/r21/gated_batch.sh (docs/HUONG_NANG_CAP_R21.md, section 5).
#   run_set.sh smoke            # 6 devI worlds x both rungs: bug check only
#   run_set.sh devI_A           # rung A, 100 devI worlds (speed policy at 5 m/s, unchanged DA2 and margin)
#   run_set.sh devI_B NET POL   # rung B, 100 devI worlds: NET = $D/da2/<name>, POL = $D/ckpt/<name> (baked at 5 m/s)
# Gate for each rung, written 2026-12-22 22:28 before any R21 flight: see scripts/r21/sitl_dev.sh.
# Never commit while a set runs: eval.py records git HEAD in the batch config.
set -u
SET=${1:?usage: run_set.sh smoke|devI_A|devI_B NET POLICY}
D=/home/sup/data/diffdodge; C=$D/da2/conformal_ft_v3b_a02.json; MAN=$D/worlds_devI/manifest.lock; cd /home/sup/DA2
A=$D/ckpt/r21_speed_s0_v5; EA="--depth-conformal-for rgb_ppo=$C:0.1"
case $SET in
  smoke) N=6; NET=$D/da2/r21_e2e_s0/best.pt; ARMS=(rgb_ppo=$A rgb_e2e=$D/ckpt/r21_e2e_s0_v5); EX="$EA --da2-for rgb_e2e=$NET" ;;
  devI_A) N=100; ARMS=(rgb_ppo=$A); EX="$EA" ;;
  devI_B) N=100; NET=$D/da2/${2:?NET}/best.pt; ARMS=(rgb_e2e=$D/ckpt/${3:?POLICY}); EX="--da2-for rgb_e2e=$NET"; [ -f "$NET" ] || { echo "no $NET"; exit 1; }; SET=devI_B_$2 ;;
  *) echo "unknown set $SET"; exit 1 ;;
esac
for a in "${ARMS[@]}"; do [ -f "${a#*=}/policy.json" ] || { echo "no policy ${a#*=}"; exit 1; }; done
[ -f $D/runs/r21/$SET.done ] && { echo "$SET already done"; exit 0; }
bash scripts/r21/gated_batch.sh "$SET" $D/runs/r21/sitl_$SET $N "$MAN" "$EX" "${ARMS[@]}" || exit 1
touch $D/runs/r21/$SET.done
