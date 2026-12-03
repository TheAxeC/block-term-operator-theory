# Interpreter guard. Source after setting PYTHONPATH to the packed env's site-packages.
# The jobs run the node's /usr/bin/python3 against a venv built for one CPython minor version; nodes
# differ (Ubuntu 22.04 with python3.10, Ubuntu 24.04 with python3.12), and a mismatch makes every
# compiled extension fail to load. The guard stops the job at once with the reason.
ENV_PY=$(basename "$(dirname "${PYTHONPATH%%:*}")")   # .../lib/python3.10/site-packages -> python3.10
SYS_PY="python$(/usr/bin/python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$ENV_PY" != "$SYS_PY" ]; then
  echo "[env_guard] ABORT on $(hostname): system interpreter is $SYS_PY but the packed env is built for $ENV_PY." >&2
  echo "  fix: resubmit excluding this node (#SBATCH --exclude=$(hostname)), or repack the env against $SYS_PY." >&2
  exit 1
fi
echo "[env_guard] $(hostname): $SYS_PY matches the packed env ($ENV_PY)"
