#!/bin/bash
# Submit the job arrays of one tranche of the fourth extension protocol, with the limits of the job-array table.
# Usage, from the project folder:
#   ACCOUNT=<account> EXCLUDED_NODES=<node,node> bash cluster/submit_fourth_extension.sh <tranche>
# Each line of the table holds: tranche, job array name, number of tasks, memory in GB,
# wall limit in minutes, task list. The script prints one line per submitted job array.

set -euo pipefail

TRANCHE="$1"
TABLE="cluster/task_lists/fourth_extension_job_arrays.txt"
mkdir -p logs

# Before the first submission, every task list of the tranche must hold the number of tasks that the table states.
while read -r LINE_TRANCHE NAME TASK_COUNT MEMORY_GIGABYTES WALL_MINUTES TASK_LIST; do
    if [ "${LINE_TRANCHE}" = "${TRANCHE}" ] && [ "$(wc -l < "${TASK_LIST}")" -ne "${TASK_COUNT}" ]; then
        echo "${TASK_LIST} does not hold ${TASK_COUNT} tasks; nothing was submitted" >&2
        exit 1
    fi
done < "${TABLE}"

while read -r LINE_TRANCHE NAME TASK_COUNT MEMORY_GIGABYTES WALL_MINUTES TASK_LIST; do
    if [ "${LINE_TRANCHE}" != "${TRANCHE}" ]; then
        continue
    fi
    JOB_ID=$(sbatch --parsable --account="${ACCOUNT}" ${EXCLUDED_NODES:+--exclude="${EXCLUDED_NODES}"} \
        --job-name="${NAME}" --array="1-${TASK_COUNT}" --mem="${MEMORY_GIGABYTES}G" --time="${WALL_MINUTES}" \
        cluster/decode_fourth_extension.sbatch "${TASK_LIST}" < /dev/null)
    echo "${NAME} ${JOB_ID} ${TASK_COUNT} ${MEMORY_GIGABYTES} ${WALL_MINUTES}"
done < "${TABLE}"
