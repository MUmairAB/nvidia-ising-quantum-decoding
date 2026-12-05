#!/bin/bash
#SBATCH --job-name=rounds_sweep
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%A_%a.out

# Decode one sample copy of the rounds sweep with one arm, as one task of a job array.
# Each line of the task list holds: setting name, arm, sample folder, run folder, shots per basis.
# cluster/submit_rounds_sweep.sh submits it from the project folder, with the account, the array range,
# the memory and the wall limit of the job-array table on the command line.
# The wall limit of every task bounds the cost of the run; a task that reaches it is stopped.

set -euo pipefail

TASK_LIST="$1"

cd "${SLURM_SUBMIT_DIR}"
module load python/3.11
source .venv/bin/activate

read -r SETTING ARM SAMPLE_DIRECTORY RUN_DIRECTORY SHOTS_PER_BASIS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "${TASK_LIST}")
echo "node $(hostname), cores ${SLURM_CPUS_PER_TASK}, setting ${SETTING}, arm ${ARM}, shots ${SHOTS_PER_BASIS}"

python cluster/decode_setting.py \
    --sample-directory "${SAMPLE_DIRECTORY}" \
    --run-directory "${RUN_DIRECTORY}" \
    --setting "${SETTING}" \
    --arm "${ARM}" \
    --shots "${SHOTS_PER_BASIS}" \
    --threads "${SLURM_CPUS_PER_TASK}" \
    --third-extension \
    --correlated-second-stage
