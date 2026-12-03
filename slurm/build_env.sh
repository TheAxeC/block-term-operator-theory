#!/bin/bash
# Builds the packed Python environment for the SLURM jobs of this folder, on the login node, which has
# the route to the package index. Installing packages is no computation. Run once from the login node:
#
#     bash ~/projects/bt-operator-theory/code/slurm/build_env.sh
#
# Writes ~/envs/bt-operator-theory_env.tgz (the pinned versions of requirements-cluster.txt, torch from
# the CPU wheel index) for the
# nodes' /usr/bin/python3. The build happens on the login node's /tmp, never on the NFS home.
set -e
BUILD="/tmp/$USER/btot_build"
rm -rf "$BUILD"
mkdir -p "$BUILD/tmp" ~/envs
export TMPDIR="$BUILD/tmp"
/usr/bin/python3 -m venv "$BUILD/btot_env"
REQ="$(cd "$(dirname "$0")" && pwd)/requirements-cluster.txt"
"$BUILD/btot_env/bin/pip" install --no-cache-dir --quiet -r "$REQ" --extra-index-url https://download.pytorch.org/whl/cpu
tar czf "$BUILD/btot_env.tgz" -C "$BUILD" btot_env
mv "$BUILD/btot_env.tgz" ~/envs/bt-operator-theory_env.tgz
rm -rf "$BUILD"
echo "wrote ~/envs/bt-operator-theory_env.tgz"
