# Sourced by both SLURM jobs of this folder after they set PROJ (the project folder): extracts the packed env
# ~/envs/bt-operator-theory_env.tgz to $SCRATCH_ROOT/$USER/bt-operator-theory once per node and sets PY to the Python
# the env carries (its python/ folder), or to $ENV_PYTHON when set, with PYTHONPATH at the env's site-packages, then
# runs env_guard.sh. A flock lets several jobs on one node share one extract.
export PYTHONNOUSERSITE=1   # the job imports only from its packed env, never from ~/.local
ENV_NAME=btot_env
ENV_TGZ="$HOME/envs/bt-operator-theory_env.tgz"
STAGE="${SCRATCH_ROOT:-/local}/$USER/bt-operator-theory"
[ -f "$ENV_TGZ" ] || { echo "missing $ENV_TGZ: run bash code/slurm/build_env.sh on the login node, from the project folder" >&2; exit 1; }
mkdir -p "$STAGE"
exec 9>"$STAGE/$ENV_NAME.lock"
flock 9
if [ ! -f "$STAGE/$ENV_NAME.ready" ] || [ "$ENV_TGZ" -nt "$STAGE/$ENV_NAME.ready" ]; then
  echo "[env_stage $(date +%T)] extracting $ENV_NAME to $STAGE"
  rm -rf "$STAGE/$ENV_NAME"; tar xzf "$ENV_TGZ" -C "$STAGE"
fi
touch "$STAGE/$ENV_NAME.ready"
flock -u 9
export PY="${ENV_PYTHON:-$STAGE/$ENV_NAME/python/bin/python3}"
export PYTHONPATH=$(ls -d "$STAGE/$ENV_NAME"/lib/python3.*/site-packages)
source "$PROJ/code/slurm/env_guard.sh"
