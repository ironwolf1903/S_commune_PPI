#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# -eq 1 ]] || { echo "Usage: run.sh MANIFEST" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/configuration/env.sh"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec "${CONDA_ROOT}/bin/conda" run --no-capture-output -n "${ESMFOLD2_ENV}" \
    python "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" qc --manifest "$1"
