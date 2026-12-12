#!/usr/bin/env bash
# v6 vs v4 under the same machine load: interleave blocks of STEP worlds (dev split only).
# bash scripts/v3/paired_dev.sh OUT N STEP NAME_A=POLICY_A NAME_B=POLICY_B   (RGB + DA2 ft_v3b)
set -euo pipefail
D=/home/sup/data/diffdodge
OUT=$1; N=$2; STEP=$3; A=$4; B=$5
export DA2=${DA2:-$D/da2/ft_v3b/best.pt}
for ((k=STEP; k<=N; k+=STEP)); do
  for spec in "$A" "$B"; do
    name=${spec%%=*}; pol=${spec#*=}
    echo "[$(date '+%T')] $name worlds<$k load $(cut -d' ' -f1 /proc/loadavg) mem_avail_gb $(free -g | awk '/Mem:/{print $7}')"
    bash scripts/v3/sitl_dev.sh "$OUT/$name" "$k" "rgb_clean=$pol" | tail -1
  done
done
