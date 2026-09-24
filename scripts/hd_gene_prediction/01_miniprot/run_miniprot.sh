#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J miniprot
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=4096M
#SBATCH --time=02:00:00
#SBATCH --output=SLURM/gene_prediction/miniprot_%j.out

set -euo pipefail

# Stage 01: run protein-to-genome miniprot alignments for every FASTA record.
#
# Submit directly with:
#   sbatch scripts/hd_gene_prediction/01_miniprot/run_miniprot.sh
#
# This script accepts no arguments.
# Shared project and Conda settings are loaded from:
#   src/configuration/env.sh
#
# The fixed stage configuration is:
#   configs/hd_gene_prediction/stage_yamls/miniprot.yaml

if [[ $# -ne 0 ]]; then
    echo "run_miniprot.sh accepts no arguments." >&2
    exit 2
fi

ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Required environment file not found: ${ENV_FILE}" >&2
    exit 1
fi

# env.sh defines PROJECT_ROOT, CONDA_ROOT and the stage-specific
# Conda environment names, and initializes Conda.
# shellcheck source=/dev/null
source "${ENV_FILE}"

: "${PROJECT_ROOT:?PROJECT_ROOT is not set by ${ENV_FILE}}"
: "${CONDA_ROOT:?CONDA_ROOT is not set by ${ENV_FILE}}"
: "${MINIPROT_ENV:?MINIPROT_ENV is not set by ${ENV_FILE}}"

CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/miniprot.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/01_miniprot/run_miniprot.py"

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Configuration file not found: ${CONFIG_PATH}" >&2
    exit 1
fi

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "Python stage script not found: ${PYTHON_SCRIPT}" >&2
    exit 1
fi

conda activate "${MINIPROT_ENV}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${PROJECT_ROOT}"

echo "Stage: 01_miniprot"
echo "Repository root: ${PROJECT_ROOT}"
echo "Environment file: ${ENV_FILE}"
echo "Configuration: ${CONFIG_PATH}"
echo "Conda environment: ${MINIPROT_ENV}"
echo "Python executable: $(command -v python)"
echo "Miniprot executable: $(command -v miniprot)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python "${PYTHON_SCRIPT}" \
    --config "${CONFIG_PATH}"

echo "Completed: $(date --iso-8601=seconds)"
