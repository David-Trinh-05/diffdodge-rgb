#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data="${DATA:-/home/sup/data/diffdodge}"
python="${PY:-/home/sup/data/venvs/occwm/bin/python}"
if [[ -z "${PY:-}" && ! -x "$python" ]]; then
    python=python3
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
out="${RESULTS_DIR:-$root/results}"
mkdir -p -- "$out"
"$python" -m diffdodge.evaluate --tables --runs "$data/runs" --out "$out/TABLES.md"
exec "$python" "$root/scripts/make_figs.py" --data "$data" --out "$out/fig"
