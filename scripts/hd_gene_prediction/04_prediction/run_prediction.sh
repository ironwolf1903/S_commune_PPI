#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J hd_predict
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=20
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=4096M
#SBATCH --time=10:00:00
#SBATCH --output=SLURM/gene_prediction/prediction_%j.out

set -euo pipefail

# Final HD prediction and collection stage.
#
# This fixed wrapper runs AUGUSTUS, HMMER, and final result collection. It
# accepts no arguments and requires a completed stage-03 manifest. AUGUSTUS is
# run once on every complete FASTA record. Candidate or neighborhood windows
# are neither generated nor used.
#
# Submit with:
#   sbatch scripts/hd_gene_prediction/04_prediction/run_prediction.sh

if [[ $# -ne 0 ]]; then
    echo "run_prediction.sh accepts no arguments." >&2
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
: "${AUGUSTUS_ENV:?AUGUSTUS_ENV is not set by ${ENV_FILE}}"
: "${HMMER_ENV:?HMMER_ENV is not set by ${ENV_FILE}}"
: "${AUGUSTUS_CONFIG_PATH:?AUGUSTUS_CONFIG_PATH is not set by ${ENV_FILE}}"

if [[ -n "${HD_GENE_PREDICTION_ENV:-}" ]]; then
    PIPELINE_ENV="${HD_GENE_PREDICTION_ENV}"
elif [[ -n "${MINIPROT_ENV:-}" ]]; then
    PIPELINE_ENV="${MINIPROT_ENV}"
else
    echo "Neither HD_GENE_PREDICTION_ENV nor MINIPROT_ENV is defined." >&2
    exit 1
fi

CONFIG_PATH="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/prediction.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_gene_prediction/04_prediction/run_prediction.py"
AUGUSTUS_EXECUTABLE="${CONDA_ROOT}/envs/${AUGUSTUS_ENV}/bin/augustus"
HMMSEARCH_EXECUTABLE="${CONDA_ROOT}/envs/${HMMER_ENV}/bin/hmmsearch"

for required_file in "${CONFIG_PATH}" "${PYTHON_SCRIPT}" \
    "${AUGUSTUS_EXECUTABLE}" "${HMMSEARCH_EXECUTABLE}"; do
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

echo "Stage: 04_prediction"
echo "Repository root: ${PROJECT_ROOT}"
echo "Environment file: ${ENV_FILE}"
echo "Configuration: ${CONFIG_PATH}"
echo "Python orchestration environment: ${PIPELINE_ENV}"
echo "Python executable: $(command -v python)"
echo "AUGUSTUS environment: ${AUGUSTUS_ENV}"
echo "AUGUSTUS executable: ${AUGUSTUS_EXECUTABLE}"
echo "AUGUSTUS_CONFIG_PATH: ${AUGUSTUS_CONFIG_PATH}"
echo "HMMER environment: ${HMMER_ENV}"
echo "hmmsearch executable: ${HMMSEARCH_EXECUTABLE}"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python "${PYTHON_SCRIPT}" \
    --config "${CONFIG_PATH}"

echo "Completed: $(date --iso-8601=seconds)"
