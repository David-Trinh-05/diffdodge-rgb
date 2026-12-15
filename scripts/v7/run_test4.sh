#!/usr/bin/env bash
# R15 §3 / docs/PROTOCOL_test4.md: G1 freeze -> worlds -> G2 LOCK_test4 -> SITL first pass -> overload reruns
# (once) -> tables. Restartable: worlds / lock are created once, SITL uses --resume (test4 caps 3 attempts).
# STAGE=worlds|lock|run|rerun|analyze runs one stage (worlds and lock stop at their gate); default: run..analyze.
# Launch: systemd-inhibit --what=sleep:idle:handle-lid-switch --why=test4 bash scripts/v7/run_test4.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=${DATA:-/home/sup/data/diffdodge}
PY=/home/sup/data/venvs/occwm/bin/python
T4=$D/worlds_t4
OUT=$D/runs/test4
LOCK=results/LOCK_test4.json
POL=$D/ckpt/v4c32_s0
DA2=$D/da2/ft_v3b/best.pt
Q=$D/da2/conformal_ft_v3b_a02.json
STAGE=${STAGE:-all}
export TMPDIR=$D/tmp
mkdir -p "$TMPDIR"

idle_gate() {   # 1-min load < 3 for 5 consecutive minutes
  local ok=0
  while [ $ok -lt 5 ]; do
    if awk '{exit !($1 < 3)}' /proc/loadavg; then ok=$((ok + 1)); else ok=0; fi
    sleep 60
  done
  echo "[$(date '+%F %T')] idle: $(cat /proc/loadavg)"
}
evalrun() {   # OUTDIR SYSTEMS... [-- EXTRA...]
  local out=$1; shift
  local systems=() extra=() pol=() q=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do systems+=("$1"); shift; done
  if [ $# -gt 0 ]; then shift; extra=("$@"); fi
  for s in "${systems[@]}"; do
    pol+=(--policy "$s=$POL")
    if [ "$s" = rgb_gauss ]; then q=(--depth-conformal-for "rgb_gauss=$Q:0.05"); fi
  done
  "$PY" -m diffdodge_ros.eval --split test4 --unseal-test --resume --manifest "$T4/manifest.lock" \
    --systems "${systems[@]}" "${pol[@]}" "${q[@]}" --da2 "$DA2" \
    --limit 100 --block-size 10 --seed 0 --t-max 20 --timeout 200 --out "$out" "${extra[@]}"
}
check() { "$PY" scripts/v7/make_lock_test4.py --check; }

case $STAGE in
  worlds)
    "$PY" -c "from diffdodge import lock_test4 as L; L.check_protocol_frozen()"   # G1 signed and frozen
    [ -f "$T4/manifest.lock" ] && { echo "test4 worlds exist"; exit 1; }
    "$PY" -m diffdodge.worlds --split test4 --n 100 --out "$T4"
    echo "[$(date '+%F %T')] worlds written; next gate: G2 (STAGE=lock)"; exit 0 ;;
  lock)
    "$PY" scripts/v7/make_lock_test4.py --manifest "$T4/manifest.lock"; exit 0 ;;
esac

check
( while pgrep -f "run_test4.s[h]" >/dev/null; do find "$OUT" -name '*.ulg' -mmin +5 -delete 2>/dev/null; sleep 120; done ) &

if [ "$STAGE" = all ] || [ "$STAGE" = run ]; then
  idle_gate; check
  echo "[$(date '+%F %T')] SITL first pass"
  evalrun "$OUT/main" rgb_clean rgb_gauss oracle
fi
if [ "$STAGE" = all ] || [ "$STAGE" = rerun ]; then
  check
  "$PY" scripts/v7/analyze_test4.py --main "$OUT/main" --rerun-list "$OUT/rerun_lists"
  if [ -s "$OUT/rerun_lists/rgb_pairs.txt" ]; then
    idle_gate; check
    echo "[$(date '+%F %T')] rerun RGB pairs"
    evalrun "$OUT/rerun_rgb" rgb_clean rgb_gauss -- --only-worlds "$OUT/rerun_lists/rgb_pairs.txt"
  fi
  if [ -s "$OUT/rerun_lists/oracle.txt" ]; then
    idle_gate; check
    echo "[$(date '+%F %T')] rerun oracle"
    evalrun "$OUT/rerun_oracle" oracle -- --only-worlds "$OUT/rerun_lists/oracle.txt"
  fi
fi
if [ "$STAGE" = all ] || [ "$STAGE" = analyze ]; then
  check
  args=(--main "$OUT/main")
  [ -d "$OUT/rerun_rgb" ] && args+=(--rerun-rgb "$OUT/rerun_rgb")
  [ -d "$OUT/rerun_oracle" ] && args+=(--rerun-oracle "$OUT/rerun_oracle")
  "$PY" scripts/v7/analyze_test4.py "${args[@]}" --out results/TABLES_test4.md --json results/test4_result.json
  # descriptive failure classes (PROTOCOL_test4 §2), on every scored run incl. replaced ones
  [ -f "$T4/test4_pool.pt" ] || "$PY" - "$T4/test4" "$T4/test4_pool.pt" <<'PY'
import json, sys
from pathlib import Path
import torch
from diffdodge.worlds import to_tensor
worlds = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
torch.save(dict(ids=[w["world_id"] for w in worlds], obstacles=to_tensor(worlds),
                start=torch.tensor([w["start"] for w in worlds], dtype=torch.float32),
                goal=torch.tensor([w["goal"] for w in worlds], dtype=torch.float32)), sys.argv[2])
PY
  dirs=("$OUT/main"); for x in rerun_rgb rerun_oracle; do [ -d "$OUT/$x" ] && dirs+=("$OUT/$x"); done
  "$PY" -m diffdodge.failure_modes "${dirs[@]}" --pool "$T4/test4_pool.pt" \
    --out results/fm_test4.json --md results/fm_test4.md
fi
echo "[$(date '+%F %T')] done"
