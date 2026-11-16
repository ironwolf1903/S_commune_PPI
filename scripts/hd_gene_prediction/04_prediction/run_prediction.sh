#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J hd_predict
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=20
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=4096M
#SBATCH --time=10:00:00
#SBATCH --output=SLURM/gene_prediction/%x_%A_%a.out
#SBATCH --error=SLURM/gene_prediction/%x_%A_%a.err

set -euo pipefail

ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
[[ -f "${ENV_FILE}" ]] || { echo "Required environment file not found: ${ENV_FILE}" >&2; exit 1; }
# shellcheck source=/dev/null
source "${ENV_FILE}"
: "${PROJECT_ROOT:?PROJECT_ROOT is not set}"
: "${CONDA_ROOT:?CONDA_ROOT is not set}"
: "${HD_GENE_PREDICTION_ENV:?HD_GENE_PREDICTION_ENV is not set}"
: "${AUGUSTUS_ENV:?AUGUSTUS_ENV is not set}"
: "${HMMER_ENV:?HMMER_ENV is not set}"
: "${AUGUSTUS_CONFIG_PATH:?AUGUSTUS_CONFIG_PATH is not set}"
conda activate "${HD_GENE_PREDICTION_ENV}"

# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/hd_gene_prediction/slurm_common.sh"
CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/prediction.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/04_prediction/run_prediction.py"
AUGUSTUS_EXECUTABLE="${CONDA_ROOT}/envs/${AUGUSTUS_ENV}/bin/augustus"
HMMSEARCH_EXECUTABLE="${CONDA_ROOT}/envs/${HMMER_ENV}/bin/hmmsearch"
OUTPUT_ROOT="${PROJECT_ROOT}/data/hd_gene_prediction"
export HD_STAGE="04_prediction"
export HD_OUTPUT_DIRECTORY="${OUTPUT_ROOT}"
export HD_STAGE_MANIFEST="${OUTPUT_ROOT}/manifests/04_prediction.json"
export HD_PIPELINE_LOG="${OUTPUT_ROOT}/logs/04_prediction/run_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-interactive}}_${SLURM_ARRAY_TASK_ID:-main}.log"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${PROJECT_ROOT}"
hd_job_start "${HD_STAGE}" "${CONFIG_PATH}" \
    "${OUTPUT_ROOT}/run_config.resolved.yaml" \
    "${OUTPUT_ROOT}/manifests/03_hints.json" "${OUTPUT_ROOT}"
hd_install_exit_trap
hd_require_file "${CONFIG_PATH}" "Configuration"
hd_require_file "${PYTHON_SCRIPT}" "Stage script"
hd_require_executable "${AUGUSTUS_EXECUTABLE}" "AUGUSTUS"
hd_require_executable "${HMMSEARCH_EXECUTABLE}" "hmmsearch"
hd_log_executable "AUGUSTUS" "${AUGUSTUS_EXECUTABLE}"
echo "AUGUSTUS_CONFIG_PATH: ${AUGUSTUS_CONFIG_PATH}"
hd_log_executable "hmmsearch" "${HMMSEARCH_EXECUTABLE}"
ARRAY_ARGS=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    ARRAY_ARGS=(--array-index "${SLURM_ARRAY_TASK_ID}")
    hd_use_array_receipt "$@"
fi
hd_run python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}" "${ARRAY_ARGS[@]}" "$@"
