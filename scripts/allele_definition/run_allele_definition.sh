#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=allele_definition
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/allele_definition_%j.out

set -euo pipefail

# CPU-only allele definition. All biological inputs, outputs, and policies are
# fixed in configs/allele_definition.yaml; this wrapper accepts no arguments.
if [[ $# -ne 0 ]]; then
    echo "run_allele_definition.sh accepts no arguments." >&2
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
: "${ScPPIenv:?ScPPIenv is not set by ${ENV_FILE}}"

CONFIG_PATH="${PROJECT_ROOT}/configs/allele_definition.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/allele_definition/define_alleles.py"
for required_file in "${CONFIG_PATH}" "${PYTHON_SCRIPT}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Required file not found: ${required_file}" >&2
        exit 1
    fi
done

conda activate "${ScPPIenv}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${PROJECT_ROOT}"

echo "Stage: allele_definition"
echo "Configuration: ${CONFIG_PATH}"
echo "Conda environment: ${ScPPIenv}"
echo "Python executable: $(command -v python)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python scripts/allele_definition/define_alleles.py \
    --config "${CONFIG_PATH}"

echo "Completed: $(date --iso-8601=seconds)"
