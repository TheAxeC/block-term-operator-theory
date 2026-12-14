#!/bin/bash
# Builds the packed Python environment for the SLURM jobs of this folder on the login node's /tmp, never on the NFS
# home, and writes ~/envs/bt-operator-theory_env.tgz. Installing packages is the only thing this does on the login
# node; nothing is computed there. The env carries its own Python (python.sh, CPython 3.12.3) and installs the exact
# packages of requirements-lock.txt; with ENV_PYTHON set it builds on that Python instead and fetches none.
# Run once on the login node, from the project folder:
#
#     bash code/slurm/build_env.sh
set -euo pipefail
export PYTHONNOUSERSITE=1   # pip ignores ~/.local, so every locked package is installed into the env itself
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/python.sh"
ENV_NAME=btot_env
LOCK="$HERE/requirements-lock.txt"
[ -f "$LOCK" ] || { echo "ERROR: $LOCK is missing" >&2; exit 1; }
BUILD="/tmp/$USER/btot_build"
rm -rf "$BUILD"
mkdir -p "$BUILD/tmp" ~/envs
export TMPDIR="$BUILD/tmp"
if [ -n "${ENV_PYTHON:-}" ]; then PYBIN="$ENV_PYTHON"; else fetch_python 3.12.3 "$BUILD/$ENV_NAME"; PYBIN="$BUILD/$ENV_NAME/python/bin/python3"; fi
"$PYBIN" --version
"$PYBIN" -m venv "$BUILD/$ENV_NAME"
# torch pinned with a local version (+cpu, +cuXXX) comes from the PyTorch index of that build.
TV=$(sed -n 's/^torch==[^+]*+\([a-z0-9]*\).*/\1/p' "$LOCK")
EXTRA=(); [ -n "$TV" ] && EXTRA=(--extra-index-url "https://download.pytorch.org/whl/$TV")
"$BUILD/$ENV_NAME/bin/python" -m pip install --no-cache-dir --no-deps --quiet ${EXTRA[@]+"${EXTRA[@]}"} -r "$LOCK"
tar czf "$BUILD/$ENV_NAME.tgz" -C "$BUILD" "$ENV_NAME"
mv "$BUILD/$ENV_NAME.tgz" ~/envs/bt-operator-theory_env.tgz
rm -rf "$BUILD"
echo "wrote ~/envs/bt-operator-theory_env.tgz"
