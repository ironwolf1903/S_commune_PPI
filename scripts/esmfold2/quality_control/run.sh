#!/usr/bin/env bash
set -Eeuo pipefail
stage=qc
if [[ ${1:-} == --contacts-only ]]; then
    stage=contacts
    shift
fi
[[ $# -eq 1 ]] || { echo "Usage: run.sh [--contacts-only] MANIFEST" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/esmfold2/setup/runtime.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec "${ESMFOLD2_PYTHON}" \
    "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" "${stage}" --manifest "$1"
