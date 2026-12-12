#!/usr/bin/env bash
# Exclusive-GPU SITL smoke (D4 / G2.5): run SYSTEMS on N dev worlds, one fresh SITL per run.
# usage: smoke_sitl.sh OUT POLICY_DIR DA2(.pt|base) "oracle rgb_clean" N
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$1 POL=$2 DA2=$3 SYSTEMS=$4 N=${5:-3}
D=/home/sup/data/diffdodge
set +u; source /opt/ros/jazzy/setup.bash; source ~/ws_px4/install/setup.bash; set -u
export ROS_DOMAIN_ID=78
mkdir -p "$OUT"
for w in $(ls $D/worlds/dev/*.json | head -n "$N"); do
  for sys in $SYSTEMS; do
    R=$OUT/$(basename "${w%.json}")_$sys; rm -rf "$R"; mkdir -p "$R"
    read -r x y < <(python3 -c "import json;s=json.load(open('$w'))['start'];print(s[0],s[1])")
    extra=""; nextra=""; [[ $sys == rgb_* ]] && extra="--no-depth-bridge"
    if [[ ${PAIR:-0} == 1 && $sys == rgb_* ]]; then extra=""; nextra="--pair-depth 1"; fi   # in-flight DA2/GT parity
    bash "$HERE/diffdodge_ros/scripts/sitl_up.sh" --world "${w%.json}.sdf" --pose "$x,$y,0.25,0,0,0" --run-dir "$R/sitl" $extra > "$R/sitl_up.log" 2>&1
    timeout 200 /home/sup/data/venvs/occwm/bin/python -m diffdodge_ros.node --system "$sys" --world "$w" \
        --policy "$POL" --da2 "$DA2" --run-dir "$R" --t-max 20 $nextra > "$R/node.log" 2>&1
    rc=$?
    bash "$HERE/diffdodge_ros/scripts/sitl_down.sh" --run-dir "$R/sitl" > /dev/null 2>&1
    python3 - "$R" "$w" "$rc" <<'PY'
import json, sys
sys.path.insert(0, "/home/sup/DA2")
R, w, rc = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    s = json.load(open(R + "/node_summary.json"))
    from diffdodge.evaluate import outcome_from_trace
    import numpy as np
    L = [json.loads(l) for l in open(R + "/trace.jsonl")]
    t = np.array([r["t_sim"] for r in L]); p = np.array([r["p_gt"] for r in L])
    t0 = s.get("t0_sim")
    m = t >= (t0 if t0 is not None else 1e18)
    out = "safety_abort" if s["safety_abort"] else (outcome_from_trace(t[m] - t0, p[m], json.load(open(w)), t_max=20) if m.sum() > 1 else "no_start")
    print(R.split("/")[-1], "rc", rc, "end", s.get("end_reason"), "outcome", out, "lat p50/p95 %.0f/%.0f" % (s["lat_p50"], s["lat_p95"]),
          "hz", {k: round(v, 1) for k, v in s["hz"].items()}, "skips", s.get("skips"))
except Exception as e:
    print(R.split("/")[-1], "rc", rc, "ERROR", repr(e)[:200])
PY
  done
done
