#!/usr/bin/env bash
# Static-pose RGB-D capture (PIPELINE C1): for each world JSON, start headless gz (partition diffdodge_cap,
# no PX4), spawn dd_cam_rig, run diffdodge.capture, stop only our gz. usage:
#   capture_worlds.sh --out DIR --n N [--at-start] W1.json W2.json ...
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PX4_DIR=${PX4_DIR:-/home/sup/PX4-Autopilot}
OUT= N=1 EXTRA=()
WORLDS=()
while [ $# -gt 0 ]; do
  case $1 in --out) OUT=$2; shift 2;; --n) N=$2; shift 2;; --at-start) EXTRA+=(--at-start); shift;; --mode) EXTRA+=(--mode "$2"); shift 2;;
    *) WORLDS+=("$1"); shift;; esac
done
export GZ_PARTITION=diffdodge_cap
export GZ_SIM_RESOURCE_PATH="$HERE/diffdodge/gz/models:$PX4_DIR/Tools/simulation/gz/models"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/_logs"
for wj in "${WORLDS[@]}"; do
  sdf="${wj%.json}.sdf"; wid=$(basename "${wj%.json}")
  t0=$(date +%s.%N)
  gz sim -r -s --headless-rendering "$sdf" > "$OUT/_logs/$wid.gz.log" 2>&1 &
  gpid=$!
  for _ in $(seq 1 60); do gz service -l 2>/dev/null | grep -q "^/world/dd/create$" && break; sleep 0.5; done
  gz service -s /world/dd/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean --timeout 5000 \
     --req 'sdf_filename: "model://dd_cam_rig" name: "dd_cam_rig" pose: {position: {x: 1, y: 0, z: 1.5}}' > /dev/null
  python3 -m diffdodge.capture --world "$wj" --out "$OUT" --n "$N" --seed "$(echo -n "$wid" | cksum | cut -d' ' -f1)" "${EXTRA[@]}" \
     > "$OUT/_logs/$wid.cap.log" 2>&1
  rc=$?
  for c in $(pgrep -P $gpid) $gpid; do
    tr '\0' '\n' < /proc/$c/environ 2>/dev/null | grep -qx "GZ_PARTITION=diffdodge_cap" && kill "$c" 2>/dev/null
  done
  wait $gpid 2>/dev/null
  echo "$wid rc=$rc n=$N secs=$(echo "$(date +%s.%N) - $t0" | bc)"
done
