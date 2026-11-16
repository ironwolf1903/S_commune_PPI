#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J miniprot
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=4096M
#SBATCH --time=02:00:00
#SBATCH --output=SLURM/gene_prediction/%x_%A_%a.out
#SBATCH --error=SLURM/gene_prediction/%x_%A_%a.err

set -euo pipefail

ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
[[ -f "${ENV_FILE}" ]] || { echo "Required environment file not found: ${ENV_FILE}" >&2; exit 1; }
# shellcheck source=/dev/null
source "${ENV_FILE}"
: "${PROJECT_ROOT:?PROJECT_ROOT is not set}"
: "${MINIPROT_ENV:?MINIPROT_ENV is not set}"
conda activate "${MINIPROT_ENV}"

# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/hd_gene_prediction/slurm_common.sh"
CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/miniprot.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/01_miniprot/run_miniprot.py"
OUTPUT_ROOT="${PROJECT_ROOT}/data/hd_gene_prediction"
export HD_STAGE="01_miniprot"
export HD_OUTPUT_DIRECTORY="${OUTPUT_ROOT}"
export HD_STAGE_MANIFEST="${OUTPUT_ROOT}/manifests/01_miniprot.json"
export HD_PIPELINE_LOG="${OUTPUT_ROOT}/logs/01_miniprot/run_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-interactive}}_${SLURM_ARRAY_TASK_ID:-main}.log"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${PROJECT_ROOT}"
hd_job_start "${HD_STAGE}" "${CONFIG_PATH}" \
    "${OUTPUT_ROOT}/run_config.resolved.yaml" \
    "FASTA/query paths declared in ${CONFIG_PATH}" "${OUTPUT_ROOT}"
hd_install_exit_trap
hd_require_file "${CONFIG_PATH}" "Configuration"
hd_require_file "${PYTHON_SCRIPT}" "Stage script"
hd_require_executable miniprot "Miniprot"
hd_log_executable "miniprot" miniprot
ARRAY_ARGS=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    ARRAY_ARGS=(--array-index "${SLURM_ARRAY_TASK_ID}")
    hd_use_array_receipt "$@"
fi
hd_run python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}" "${ARRAY_ARGS[@]}" "$@"
