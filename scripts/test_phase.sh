#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PY:-/home/sup/data/venvs/occwm/bin/python}"
if [[ -z "${PY:-}" && ! -x "$python" ]]; then
    python=python3
fi
exec "$python" "$root/scripts/test_phase.py" "$@"
