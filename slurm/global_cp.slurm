#!/bin/bash
#SBATCH --job-name=btot-global-cp
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --array=0-29
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%A_%a.out
# The global CP least-squares fit and the orbit bound of four_format_ordering.py, as a job array.
# Task i fits every seed s with s % 30 == i at n = 200, 800, 3200 (5 seeds per n) and computes the
# cone draws j with j % 30 == i, then writes code/results/four_format_global/task_<i>.json.
#
# Submit from ~/projects/bt-operator-theory (the env tarball must exist, see build_env.sh):
#     cd ~/projects/bt-operator-theory && mkdir -p logs
#     jid=$(sbatch --parsable code/slurm/global_cp.slurm)
#     sbatch --dependency=afterok:$jid --array=0 code/slurm/global_cp.slurm merge
# The second job merges the 30 task files into code/results/four_format_global/merged.json and prints
# the summary into its log. The number of tasks below must match --array.
#
# The orbit bound at each fit's own noise draw (the paired comparison) runs as a second, 3-task array
# and its merge (about 3 minutes per task):
#     jid=$(sbatch --parsable --array=0-2 --time=00:30:00 code/slurm/global_cp.slurm paired)
#     sbatch --dependency=afterok:$jid --array=0 code/slurm/global_cp.slurm merge-paired
set -e
MODE="${1:-task}"
case "$MODE" in
  task|merge) NUM_TASKS=30 ;;
  paired|merge-paired) NUM_TASKS=3 ;;
  *) echo "unknown mode $MODE (task, merge, paired or merge-paired)" >&2; exit 1 ;;
esac
PROJ="$HOME/projects/bt-operator-theory"
ENV_TGZ="$HOME/envs/bt-operator-theory_env.tgz"
[ -f "$ENV_TGZ" ] || { echo "missing $ENV_TGZ: run bash $PROJ/code/slurm/build_env.sh on the login node" >&2; exit 1; }

source /etc/profile.d/modules.sh
module purge                      # the job runs /usr/bin/python3 with the packed env; no module is used

STAGE="/local/$USER/bt-operator-theory"; mkdir -p "$STAGE"
( flock 9
  if [ ! -f "$STAGE/.ready" ] || [ "$ENV_TGZ" -nt "$STAGE/.ready" ]; then
    rm -rf "$STAGE/btot_env"; tar xzf "$ENV_TGZ" -C "$STAGE"; touch "$STAGE/.ready"
  fi
) 9>/tmp/btot_env_$USER.lock
export PYTHONPATH=$(ls -d "$STAGE"/btot_env/lib/python*/site-packages)
source "$PROJ/code/slurm/env_guard.sh"

SCRATCH="/local/${SLURM_JOB_ID}"
cleanup_node() { cd "$PROJ"; [ -n "$SCRATCH" ] && [ -d "$SCRATCH" ] && rm -rf "$SCRATCH"; }
trap cleanup_node EXIT SIGINT SIGTERM
mkdir -p "$SCRATCH/code" "$SCRATCH/out"
export TMPDIR="$SCRATCH" MPLCONFIGDIR="$SCRATCH/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp "$PROJ/code/four_format_ordering.py" "$SCRATCH/code/"
RES="$PROJ/code/results/four_format_global"
mkdir -p "$RES"
cd "$SCRATCH/code"
echo "[$(date +%T)] node $(hostname), mode $MODE, task ${SLURM_ARRAY_TASK_ID}"
if [ "$MODE" = merge ]; then
  cp "$RES"/task_*.json "$SCRATCH/out/"
  /usr/bin/python3 -u four_format_ordering.py --merge --num-tasks "$NUM_TASKS" --out "$SCRATCH/out"
  cp "$SCRATCH/out/merged.json" "$RES/"
elif [ "$MODE" = merge-paired ]; then
  cp "$RES"/paired_*.json "$SCRATCH/out/"
  /usr/bin/python3 -u four_format_ordering.py --merge-paired --num-tasks "$NUM_TASKS" --out "$SCRATCH/out"
  cp "$SCRATCH/out/paired.json" "$RES/"
elif [ "$MODE" = paired ]; then
  /usr/bin/python3 -u four_format_ordering.py --paired-task "$SLURM_ARRAY_TASK_ID" --num-tasks "$NUM_TASKS" \
      --out "$SCRATCH/out"
  cp "$SCRATCH/out"/paired_*.json "$RES/"
else
  /usr/bin/python3 -u four_format_ordering.py --global-task "$SLURM_ARRAY_TASK_ID" --num-tasks "$NUM_TASKS" \
      --out "$SCRATCH/out"
  cp "$SCRATCH/out"/task_*.json "$RES/"
fi
echo "[$(date +%T)] DONE"
