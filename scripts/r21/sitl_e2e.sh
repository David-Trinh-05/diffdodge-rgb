#!/usr/bin/env bash
# R21 SITL batch: scripts/v3/sitl_dev.sh with scripts.r21.eval_e2e in place of
# diffdodge_ros.eval (adds the rgb_e2e arm; every other arm and flag unchanged).
# bash scripts/r21/sitl_e2e.sh OUT LIMIT SYSTEM=POLICY_DIR [SYSTEM=POLICY_DIR ...]
# MANIFEST and DA2 are required (set by scripts/r21/gated_batch.sh). Success counts the z <= 4 m rule.
# dev split only (sealed worlds are generated as split dev, like test5 and test6).
set -euo pipefail
D=/home/sup/data/diffdodge
PY=${PY:-/home/sup/data/venvs/occwm/bin/python}
OUT=$1; LIMIT=$2; shift 2
systems=(); pol=()
for sp in "$@"; do systems+=("${sp%%=*}"); pol+=(--policy "$sp"); done
cd /home/sup/DA2
"$PY" -m scripts.r21.eval_e2e --split dev --resume --manifest "${MANIFEST:?}" \
  --systems "${systems[@]}" "${pol[@]}" --da2 "${DA2:?}" \
  --limit "$LIMIT" --t-max 20 --timeout 200 --out "$OUT" ${EVAL_EXTRA:-}
"$PY" - "$OUT" <<'PY'
import json,glob,sys,collections
c=collections.defaultdict(collections.Counter)
sys.path.insert(0,'scripts'); from analyze_test2 import sitl_trace_z
from pathlib import Path
for f in glob.glob(sys.argv[1]+'/results/*.json'):
    d=json.load(open(f)); o=d['outcome']
    z,_=sitl_trace_z(Path(sys.argv[1])/'runs'/d['run_id'])
    if o=='success' and (z is None or z>4): o='success_z>4'
    c[d['system']][o]+=1
for s,v in sorted(c.items()):
    n=sum(v.values())-v['infra_error']; print(s, dict(v), 'success %.1f%%'%(100*v['success']/max(n,1)))
PY
