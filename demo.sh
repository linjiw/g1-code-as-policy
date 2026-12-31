#!/usr/bin/env bash
# Self-contained checkout. Install into a local environment and run its wheel.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv="$root/.venv"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$venv/bin/python" ]]; then
        uv venv --python 3.11 "$venv"
    fi
    uv pip install --python "$venv/bin/python" "$root"
else
    if [[ ! -x "$venv/bin/python" ]]; then
        py="${PYTHON:-python3}"
        "$py" -m venv "$venv"
    fi
    "$venv/bin/python" -I -m pip install --disable-pip-version-check "$root" >&2
fi
exec "$venv/bin/python" -I -m g1nav "$@"
