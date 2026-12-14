#!/bin/bash
# The one reproduction command. Run on the login node of a SLURM cluster, from a copy of the project folder:
#   bash code/run_all.sh
# On another cluster than the University of Twente one, set the variables of code/slurm/cluster.sh first, e.g.
#   CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash code/run_all.sh
# It checks the prerequisites and submits the pipeline as five SLURM jobs in dependency order, all on CPU nodes:
# the global CP fit (an array of 30 tasks) and its merge, the paired orbit bound (an array of 3 tasks) and its merge,
# then the seven scripts of code/, which print every number of the paper and draw the four figures
# (code/slurm/scripts.slurm). About 4 CPU hours in all.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source code/slurm/cluster.sh
ENV_TGZ="$HOME/envs/bt-operator-theory_env.tgz"
[ -f "$ENV_TGZ" ] || { echo "ERROR: $ENV_TGZ missing; build it on the login node: bash code/slurm/build_env.sh" >&2; exit 1; }
cluster_check cpu python
mkdir -p logs
# Every result of the cluster part is made again: the old task, paired and merged files are removed first, so a
# task that fails leaves a missing file instead of an old one.
rm -f code/results/four_format_global/*.json
G=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} code/slurm/global_cp.slurm)
GM=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$G --array=0 code/slurm/global_cp.slurm merge)
P=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --array=0-2 --time=00:30:00 code/slurm/global_cp.slurm paired)
PM=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$P --array=0 code/slurm/global_cp.slurm merge-paired)
S=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$GM:$PM code/slurm/scripts.slurm)
echo "submitted global fit $G (merge $GM), paired bound $P (merge $PM), scripts $S"
echo "the numbers are in logs/btot-scripts-*_$S.log, the figures in code/figures/"
