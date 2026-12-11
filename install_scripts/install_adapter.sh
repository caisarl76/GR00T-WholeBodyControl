#!/usr/bin/env bash
# install_adapter.sh
# Minimal venv for the bimanual VLA -> SONIC adapter (IK stack + ZMQ publisher).
# Packages are NOT installed editable; use the repo root as PYTHONPATH.
#
# Usage:  bash install_scripts/install_adapter.sh   (run from repo root)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if ! command -v uv &>/dev/null; then
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv &>/dev/null || { echo "[ERROR] uv not found on PATH."; exit 1; }
echo "[OK] uv $(uv --version)"

uv python install 3.10
MANAGED_PY="$(uv python find --no-project 3.10)"
echo "[OK] Using Python: $MANAGED_PY"

cd "$REPO_ROOT"
rm -rf .venv_adapter
uv venv .venv_adapter --python "$MANAGED_PY" --prompt gear_sonic_adapter
uv pip install --python .venv_adapter/bin/python \
    numpy==1.26.4 scipy pin pin-pink "qpsolvers[quadprog]" \
    pyzmq msgpack msgpack-numpy mujoco pyyaml pytest

echo ""
echo "Setup complete. Run tests with:"
echo "  PYTHONPATH=. .venv_adapter/bin/python -m pytest gear_sonic/tests/test_vla_adapter_env.py -v"
