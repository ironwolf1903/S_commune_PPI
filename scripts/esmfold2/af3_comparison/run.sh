#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
source "${PROJECT_ROOT}/scripts/esmfold2/setup/runtime.sh"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export PYTHONPATH="${PROJECT_ROOT}/scripts"
exec "${ESMFOLD2_PYTHON}" -m esmfold2.af3_comparison.report "$@"
