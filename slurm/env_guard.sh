# Interpreter guard, sourced by env_stage.sh after it set PY and PYTHONPATH to the packed env's site-packages.
# The env's site-packages folder is named after the CPython minor version the env was built with, and a Python of
# another minor version cannot load its compiled extensions. The Python the env carries always matches; an
# ENV_PYTHON set by hand may not. The guard stops the job at once with the reason.
ENV_PY=$(basename "$(dirname "${PYTHONPATH%%:*}")")   # .../lib/python3.12/site-packages -> python3.12
SYS_PY="python$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$ENV_PY" != "$SYS_PY" ]; then
  echo "[env_guard] ABORT on $(hostname): $PY is $SYS_PY but the packed env is built for $ENV_PY." >&2
  echo "  fix: leave ENV_PYTHON empty, so the job runs the Python the env carries, or set it to a $ENV_PY." >&2
  exit 1
fi
echo "[env_guard] $(hostname): $PY ($SYS_PY) matches the packed env ($ENV_PY)"
