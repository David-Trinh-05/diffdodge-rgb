#!/usr/bin/env bash
# v10: train TinyGrid (asymmetric w_far=3, symmetric w_far=1 ablation) after the v10 SITL batch (GPU shared with Gazebo).
set -u
D=/home/sup/data/diffdodge; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
while pgrep -f "v10_devF.s[h]" >/dev/null; do sleep 60; done
for w in 3 1; do
  out=$D/da2/tinygrid_w$w
  [ -f $out/meta.json ] || "$PY" -m diffdodge.tinygrid train --out $out --w-far $w > $D/runs/v10_tinygrid_w$w.log 2>&1
  echo "w$w train rc=$? $(date)"
  "$PY" -m diffdodge.tinygrid eval --ckpt $out/best.pt 2>/dev/null > $out/eval.json; cat $out/eval.json
  "$PY" scripts/v7/conformal_depth.py --tinygrid $out/best.pt --out $out/conformal.json 2>/dev/null | grep -v Loading
done
echo "done $(date)"
