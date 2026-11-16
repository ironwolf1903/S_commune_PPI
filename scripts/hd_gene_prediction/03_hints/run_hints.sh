#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J hd_hints
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=12
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=2048M
#SBATCH --time=00:30:00
#SBATCH --output=SLURM/gene_prediction/%x_%j.out
#SBATCH --error=SLURM/gene_prediction/%x_%j.err

set -euo pipefail

if [[ $# -ne 0 ]]; then
    echo "run_hints.sh accepts no arguments." >&2
    exit 2
fi

ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
[[ -f "${ENV_FILE}" ]] || { echo "Required environment file not found: ${ENV_FILE}" >&2; exit 1; }
# shellcheck source=/dev/null
source "${ENV_FILE}"
: "${PROJECT_ROOT:?PROJECT_ROOT is not set}"
: "${HD_GENE_PREDICTION_ENV:?HD_GENE_PREDICTION_ENV is not set}"
conda activate "${HD_GENE_PREDICTION_ENV}"

# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/hd_gene_prediction/slurm_common.sh"
CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/hints.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/03_hints/build_hints.py"
OUTPUT_ROOT="${PROJECT_ROOT}/data/hd_gene_prediction"
export HD_STAGE="03_hints"
export HD_OUTPUT_DIRECTORY="${OUTPUT_ROOT}"
export HD_STAGE_MANIFEST="${OUTPUT_ROOT}/manifests/03_hints.json"
export HD_PIPELINE_LOG="${OUTPUT_ROOT}/logs/03_hints/run_${SLURM_JOB_ID:-interactive}.log"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${PROJECT_ROOT}"
hd_job_start "${HD_STAGE}" "${CONFIG_PATH}" \
    "${OUTPUT_ROOT}/run_config.resolved.yaml" \
    "${OUTPUT_ROOT}/manifests/02_candidates.json" "${OUTPUT_ROOT}"
hd_install_exit_trap
hd_require_file "${CONFIG_PATH}" "Configuration"
hd_require_file "${PYTHON_SCRIPT}" "Stage script"
hd_run python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}"
