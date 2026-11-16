#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# -eq 1 ]] || { echo "Usage: run.sh MANIFEST" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/configuration/env.sh"
export LD_LIBRARY_PATH="${CONDA_ROOT}/envs/${ESMFOLD2_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export HF_HOME="${PROJECT_ROOT}/data/esmfold2/model/hf_cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
exec "${CONDA_ROOT}/bin/conda" run --no-capture-output -n "${ESMFOLD2_ENV}" \
    python "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" predict --manifest "$1"
