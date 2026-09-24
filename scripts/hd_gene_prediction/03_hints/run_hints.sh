#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J hd_hints
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=12
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=2048M
#SBATCH --time=00:30:00
#SBATCH --output=SLURM/gene_prediction/hints_%j.out
set -euo pipefail

# Stage 03: generate AUGUSTUS-compatible protein hints.
#
# Submit directly with:
#   sbatch scripts/hd_gene_prediction/03_hints/run_hints.sh
#
# This wrapper accepts no arguments and reads the fixed configuration
# configs/hd_gene_prediction/stage_yamls/hints.yaml. Stage 02 must have completed and
# produced a valid authoritative manifest. This stage runs no external gene
# prediction tool and creates no windows or FASTA subsequences.

if [[ $# -ne 0 ]]; then
    echo "run_hints.sh accepts no arguments." >&2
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
    echo "Neither HD_GENE_PREDICTION_ENV nor MINIPROT_ENV is set by ${ENV_FILE}." >&2
    exit 1
fi

CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/hints.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/03_hints/build_hints.py"

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Configuration file not found: ${CONFIG_PATH}" >&2
    echo "Create it from:" >&2
    echo "  ${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/hints.example.yaml" >&2
    exit 1
fi

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "Python stage script not found: ${PYTHON_SCRIPT}" >&2
    exit 1
fi

conda activate "${PIPELINE_ENV}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${PROJECT_ROOT}"

echo "Stage: 03_hints"
echo "Repository root: ${PROJECT_ROOT}"
echo "Environment file: ${ENV_FILE}"
echo "Configuration: ${CONFIG_PATH}"
echo "Conda environment: ${PIPELINE_ENV}"
echo "Python executable: $(command -v python)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}"

echo "Completed: $(date --iso-8601=seconds)"
