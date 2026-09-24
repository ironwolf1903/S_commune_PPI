#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=embedding_cluster
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM_outs/embedding_clustering_%j.out

set -euo pipefail

# CPU-only pooled-embedding clustering. This fixed wrapper accepts no
# arguments; biological inputs and output paths live in clustering.yaml.
if [[ $# -ne 0 ]]; then
    echo "run_clustering.sh accepts no arguments." >&2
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
: "${EMBEDDINGS_ANALYSIS_ENV:?EMBEDDINGS_ANALYSIS_ENV is not set by ${ENV_FILE}}"

CONFIG_PATH="${PROJECT_ROOT}/configs/embeddings/clustering.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/embeddings/analysis/clustering/clustering.py"
for required_file in "${CONFIG_PATH}" "${PYTHON_SCRIPT}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Required file not found: ${required_file}" >&2
        exit 1
    fi
done

conda activate "${EMBEDDINGS_ANALYSIS_ENV}"

# Neighbor estimators receive SLURM_CPUS_PER_TASK through clustering.yaml's
# execution.total_cpus: null resolution. Keep independent native thread pools
# at one thread so they do not each consume the full allocation.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}-clustering"
mkdir -p "${MPLCONFIGDIR}"

finish() {
    status=$?
    if [[ ${status} -eq 0 ]]; then
        echo "Status: completed"
    else
        echo "Status: failed (exit ${status})" >&2
    fi
    echo "Finished: $(date --iso-8601=seconds)"
}
trap finish EXIT

cd "${PROJECT_ROOT}"

echo "Stage: embedding_clustering"
echo "Repository root: ${PROJECT_ROOT}"
echo "Environment file: ${ENV_FILE}"
echo "Configuration: ${CONFIG_PATH}"
echo "Conda environment: ${CONDA_DEFAULT_ENV:-${EMBEDDINGS_ANALYSIS_ENV}}"
echo "Python executable: $(command -v python)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python -m scripts.embeddings.analysis.clustering.clustering \
    --config "${CONFIG_PATH}"

