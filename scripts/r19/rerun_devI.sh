#!/usr/bin/env bash
# R19 devI: rerun the overloaded pairs once, when idle (GATE.md Addendum F; same rule as PROTOCOL_test4 §6).
# Lists come from latency / infra status only, never outcomes. Run after sitl_devI.sh.
# Then: python -m scripts.r19.analyze_devI --rerun /home/sup/data/diffdodge/runs/r19/devI_rerun
set -u
CAND=${1:?usage: rerun_devI.sh CANDIDATE_CKPT_NAME}
D=/home/sup/data/diffdodge; C=$D/da2/conformal_ft_v3b_a02.json; PY=/home/sup/data/venvs/occwm/bin/python; cd /home/sup/DA2
[ -f $D/runs/r19/devI.done ] || { echo "devI first pass not finished"; exit 1; }
$PY - <<'PYEOF' || exit 1
import json, shutil
from scripts.r19.analyze_devI import load, pair_table, D
from diffdodge.worlds import canonical_json
main = D / "runs/r19/devI"; rows = load(main)
man = json.loads((D / "worlds_devI/manifest.lock").read_text())
for tag, (new, base) in (("h1", ("oracle", "oracle_x")), ("h2", ("rgb_ppo", "rgb_gauss"))):
    _, _, need = pair_table(main, rows, None, {}, new, base)
    out = D / f"worlds_devI_rerun_{tag}"
    if out.exists():
        raise SystemExit(f"{out} exists already")
    if not need:
        print(tag, "nothing to rerun"); continue
    (out / "dev").mkdir(parents=True)
    for w in need:
        for ext in ("json", "sdf"):
            shutil.copy2(D / "worlds_devI/dev" / f"{w}.{ext}", out / "dev" / f"{w}.{ext}")
    (out / "manifest.lock").write_text(canonical_json({w: man[w] for w in need}) + "\n", encoding="utf-8")
    print(tag, len(need), "worlds ->", out)
PYEOF
until [ "$(cat /sys/class/power_supply/ACAD/online 2>/dev/null || echo 1)" = 1 ]; do echo "waiting for AC power $(date)"; sleep 60; done
ok=0
# idle gate: 1-min load < 3 and MemAvailable > 5 GB for 5 consecutive minutes
while [ $ok -lt 5 ]; do l=$(cut -d' ' -f1 /proc/loadavg); m=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if python3 -c "import sys;sys.exit(0 if $l<3 and $m>5000000 else 1)"; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
echo "start $(date) load=$(cat /proc/loadavg)"
export TMPDIR=/home/sup/data/tmp; rm -f $D/runs/r19/devI_rerun.done
( while [ ! -f $D/runs/r19/devI_rerun.done ]; do find $D/runs/r19/devI_rerun -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &
for tag in h1 h2; do
  M=$D/worlds_devI_rerun_$tag/manifest.lock; [ -f $M ] || continue
  n=$(python3 -c "import json;print(len(json.load(open('$M'))))")
  if [ $tag = h1 ]; then
    SYS="oracle_x=$D/ckpt/v4c32_s0 oracle=$D/ckpt/$CAND"; EX=""
  else
    SYS="rgb_gauss=$D/ckpt/v4c32_s0 rgb_ppo=$D/ckpt/$CAND"; EX="--depth-conformal-for rgb_gauss=$C:0.05 --depth-conformal-for rgb_ppo=$C:0.1"
  fi
  systemd-inhibit --what=sleep:idle:handle-lid-switch --why=r19devIrerun env MANIFEST=$M DA2=$D/da2/ft_v3b/best.pt \
    EVAL_EXTRA="$EX" bash scripts/v3/sitl_dev.sh $D/runs/r19/devI_rerun "$n" $SYS
  echo "$tag rc=$? $(date)"
done
touch $D/runs/r19/devI_rerun.done
