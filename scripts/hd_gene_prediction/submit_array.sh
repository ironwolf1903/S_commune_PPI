#!/usr/bin/env bash
# Submit only one selected stage and its collector. No whole-pipeline chain.
set -euo pipefail
STAGE="${1:?Usage: bash submit_array.sh 01_miniprot|04_prediction}"
case "${STAGE}" in
    01_miniprot) ENTRY=run_miniprot.sh; CONFIG_NAME=miniprot.yaml ;;
    04_prediction) ENTRY=run_prediction.sh; CONFIG_NAME=prediction.yaml ;;
    *) echo "Only Miniprot and AUGUSTUS use arrays" >&2; exit 2 ;;
esac
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
conda activate "${HD_GENE_PREDICTION_ENV}"
cd "${PROJECT_ROOT}"
mkdir -p SLURM/gene_prediction "data/hd_gene_prediction/arrays/${STAGE}"
RUN_DIR="$(mktemp -d "${PROJECT_ROOT}/data/hd_gene_prediction/arrays/${STAGE}/run_XXXXXXXX")"
PLAN="${RUN_DIR}/plan.json"
WRAPPER="${PROJECT_ROOT}/scripts/hd_gene_prediction/${STAGE}/${ENTRY}"
CONFIG="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/${CONFIG_NAME}"
[[ -f "${CONFIG}" ]] || { echo "Missing stage config: ${CONFIG}" >&2; exit 2; }
read -r WORK_UNITS_PER_TASK CONCURRENCY WORKERS_PER_TASK < <(
    python -c 'import sys, yaml; a = yaml.safe_load(open(sys.argv[1]))["array"]; print(a["work_units_per_task"], a["max_concurrent_tasks"], a["workers_per_task"])' "${CONFIG}"
)
[[ "${WORK_UNITS_PER_TASK}" =~ ^[1-9][0-9]*$ && "${CONCURRENCY}" =~ ^[1-9][0-9]*$ && "${WORKERS_PER_TASK}" =~ ^[1-9][0-9]*$ ]] || {
    echo "array.work_units_per_task, array.max_concurrent_tasks, and array.workers_per_task must be positive integers" >&2; exit 2;
}
command -v sbatch >/dev/null
printf 'Array settings from %s: work_units_per_task=%s max_concurrent_tasks=%s workers_per_task=%s\n' \
    "${CONFIG}" "${WORK_UNITS_PER_TASK}" "${CONCURRENCY}" "${WORKERS_PER_TASK}"
printf 'Preparing: bash %q --phase prepare --array-plan %q\n' "${WRAPPER}" "${PLAN}"
bash "${WRAPPER}" --phase prepare --array-plan "${PLAN}"
COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["partitions"]))' "${PLAN}")"
ARRAY=(sbatch --parsable --clusters=biohpc_gen --partition=biohpc_gen_normal
       "--array=0-$((COUNT - 1))%${CONCURRENCY}" "${WRAPPER}" --phase worker --array-plan "${PLAN}")
printf 'Submitting:'; printf ' %q' "${ARRAY[@]}"; printf '\n'
JOB="$("${ARRAY[@]}")"
JOB_ID="${JOB%%;*}"
[[ "${JOB_ID}" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: ${JOB}" >&2; exit 1; }
COLLECT=(sbatch --parsable --clusters=biohpc_gen --partition=biohpc_gen_normal
         "--dependency=afterok:${JOB_ID}" --kill-on-invalid-dep=yes
         "--job-name=hd_${STAGE}_collect" "${WRAPPER}" --phase collect --array-plan "${PLAN}")
printf 'Submitting:'; printf ' %q' "${COLLECT[@]}"; printf '\n'
COLLECTOR="$("${COLLECT[@]}")"
printf 'Array: %s\nCollector: %s\nPlan: %s\n' "${JOB}" "${COLLECTOR}" "${PLAN}"
printf 'Only this stage was submitted. Other pipeline stages are started explicitly.\n'
