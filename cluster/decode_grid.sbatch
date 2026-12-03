#!/bin/bash
#SBATCH --job-name=decoder_comparison
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

# Decode one sample copy with one arm, as one task of a job array.
# Each line of the task list holds: setting name, arm, sample folder, run folder.
# Submit from the project folder, with the account given on the command line:
#   sbatch --account=<account> --array=1-<number of lines> cluster/decode_grid.sbatch <task list> <shots per basis>
# Options after the shot count go to the worker unchanged, for example --correlated-second-stage.

set -euo pipefail

TASK_LIST="$1"
SHOTS_PER_BASIS="$2"

cd "${SLURM_SUBMIT_DIR}"
module load python/3.11
source .venv/bin/activate

read -r SETTING ARM SAMPLE_DIRECTORY RUN_DIRECTORY < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "${TASK_LIST}")
echo "node $(hostname), cores ${SLURM_CPUS_PER_TASK}, setting ${SETTING}, arm ${ARM}"

python cluster/decode_setting.py \
    --sample-directory "${SAMPLE_DIRECTORY}" \
    --run-directory "${RUN_DIRECTORY}" \
    --setting "${SETTING}" \
    --arm "${ARM}" \
    --shots "${SHOTS_PER_BASIS}" \
    --threads "${SLURM_CPUS_PER_TASK}" \
    "${@:3}"
