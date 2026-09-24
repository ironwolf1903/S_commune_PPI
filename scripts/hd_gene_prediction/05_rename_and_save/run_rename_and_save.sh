#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2048M
#SBATCH --time=00:15:00
#SBATCH --job-name=hd_rename_save
#SBATCH --output=SLURM/gene_prediction/rename_save_%j.out
#SBATCH --mail-type=NONE

set -euo pipefail

# Stage 05 resolves genomic instances, then renames and exports Stage-04 proteins.
# Submit with:
#   sbatch scripts/hd_gene_prediction/05_rename_and_save/run_rename_and_save.sh

if [[ $# -ne 0 ]]; then
    echo "run_rename_and_save.sh accepts no arguments." >&2
    exit 2
fi

ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Required environment file not found: ${ENV_FILE}" >&2
    exit 1
fi

# shellcheck source=/dev/null
source "${ENV_FILE}"

: "${PROJECT_ROOT:?PROJECT_ROOT is not set by ${ENV_FILE}}"
: "${CONDA_ROOT:?CONDA_ROOT is not set by ${ENV_FILE}}"

if [[ -n "${HD_GENE_PREDICTION_ENV:-}" ]]; then
    PIPELINE_ENV="${HD_GENE_PREDICTION_ENV}"
elif [[ -n "${MINIPROT_ENV:-}" ]]; then
    PIPELINE_ENV="${MINIPROT_ENV}"
else
    echo "Neither HD_GENE_PREDICTION_ENV nor MINIPROT_ENV is configured." >&2
    exit 1
fi

CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/rename_and_save.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/05_rename_and_save/run_rename_and_save.py"

for required_file in "${CONFIG_PATH}" "${PYTHON_SCRIPT}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Required file not found: ${required_file}" >&2
        exit 1
    fi
done

conda activate "${PIPELINE_ENV}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${PROJECT_ROOT}"

echo "Stage: 05_rename_and_save"
echo "Configuration: ${CONFIG_PATH}"
echo "Conda environment: ${PIPELINE_ENV}"
echo "Python executable: $(command -v python)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}"

echo "Completed: $(date --iso-8601=seconds)"
