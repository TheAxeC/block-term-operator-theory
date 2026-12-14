#!/bin/bash
#SBATCH --job-name=btot-scripts
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# The last job of code/run_all.sh: runs the seven scripts of code/ in a node-local copy of code/, after the global
# CP fit and the paired orbit bound have been merged into code/results/four_format_global/. Each script prints its
# numbers into logs/btot-scripts-<script>_<jobid>.log; the four figures are copied back into code/figures/.
# The scripts take about 19 minutes on one laptop core together (code/README.md); the limit leaves room for slower
# cluster cores.
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
for f in merged.json paired.json; do
  [ -f "$PROJ/code/results/four_format_global/$f" ] || { echo "missing code/results/four_format_global/$f" >&2; exit 1; }
done

# The job runs the Python of the packed env (env_stage.sh); no module is used.
if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh; module purge; fi

source "$PROJ/code/slurm/env_stage.sh"     # sets PY and PYTHONPATH (the packed env)

SCRATCH="${SCRATCH_ROOT:-/local}/$USER/btot_${SLURM_JOB_ID}"
cleanup_node() { cd "$PROJ"; [ -n "$SCRATCH" ] && [ -d "$SCRATCH" ] && rm -rf "$SCRATCH"; }
trap cleanup_node EXIT SIGINT SIGTERM
mkdir -p "$SCRATCH/code/figures" "$SCRATCH/code/results"
export TMPDIR="$SCRATCH" MPLCONFIGDIR="$SCRATCH/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp "$PROJ"/code/*.py "$SCRATCH/code/"
cp -r "$PROJ/code/results/four_format_global" "$SCRATCH/code/results/"
cd "$SCRATCH/code"
echo "[$(date +%T)] node $(hostname)"
for s in synthetic_separation four_format_ordering proportional_regime depth_amplification finite_k_ratio \
         structure_diagnostic per_axis_ordering; do
  echo "[$(date +%T)] $s.py"
  "$PY" -u "$s.py" > "$SCRATCH/$s.log" 2>&1 || { cp "$SCRATCH/$s.log" "$PROJ/logs/btot-scripts-${s}_${SLURM_JOB_ID}.log"; echo "$s.py failed" >&2; exit 1; }
  cp "$SCRATCH/$s.log" "$PROJ/logs/btot-scripts-${s}_${SLURM_JOB_ID}.log"
done
mkdir -p "$PROJ/code/figures"
cp "$SCRATCH"/code/figures/*.pdf "$PROJ/code/figures/"
echo "[$(date +%T)] DONE: logs/btot-scripts-*_${SLURM_JOB_ID}.log and code/figures/"
