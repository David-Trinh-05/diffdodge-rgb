#!/usr/bin/env bash
# v3 dev-only SITL check: bash scripts/v3/sitl_dev.sh OUT LIMIT SYSTEM=POLICY_DIR [SYSTEM=POLICY_DIR ...]
# MANIFEST=... selects another dev subset (worlds_devB = dev_0030-0089). Success counts the z <= 4 m rule.
# SYSTEM in {oracle, rgb_clean, rgb_ppo}; dev split only (never test/test2/test3).
set -euo pipefail
D=/home/sup/data/diffdodge
PY=${PY:-/home/sup/data/venvs/occwm/bin/python}
OUT=$1; LIMIT=$2; shift 2
systems=(); pol=()
for sp in "$@"; do systems+=("${sp%%=*}"); pol+=(--policy "$sp"); done
cd /home/sup/DA2
"$PY" -m diffdodge_ros.eval --split dev --resume --manifest "${MANIFEST:-$D/worlds/manifest.lock}" \
  --systems "${systems[@]}" "${pol[@]}" --da2 "${DA2:-$D/da2/da2_locked.pt}" \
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
