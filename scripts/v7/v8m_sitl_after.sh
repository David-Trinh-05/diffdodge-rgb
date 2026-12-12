#!/usr/bin/env bash
# v8: after train_margin_after.sh, pick the v8m* checkpoint with the higher sim dev rate (tie -> smaller margin)
# and fly it paired with v4c32 (RGB + ft_v3b) on devC+devD. Pre-registered in BOARD (23:10).
set -u
D=/home/sup/data/diffdodge; cd /home/sup/DA2
while pgrep -f "train_margin_afte[r]" >/dev/null; do sleep 60; done
best=$(python3 - <<'PY'
import json, os
D = "/home/sup/data/diffdodge/ckpt"
c = [(json.load(open(f"{D}/{t}/policy.json"))["best_dev_rate"], -i, t) for i, t in enumerate(["v8m20_s0", "v8m25_s0"])
     if os.path.isfile(f"{D}/{t}/policy.json")]
print(max(c)[2] if c else "")
PY
)
echo "chosen=$best $(date)"
[ -n "$best" ] || exit 1
export TMPDIR=/home/sup/data/tmp
( while pgrep -f "v8m_sitl_afte[r]" >/dev/null; do find $D/runs/v8 -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=v8m env MANIFEST=$D/worlds_devCD/manifest.lock DA2=$D/da2/ft_v3b/best.pt \
  bash scripts/v3/sitl_dev.sh $D/runs/v8/margin_devCD 120 rgb_clean=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/$best
echo "rc=$? $(date)"
