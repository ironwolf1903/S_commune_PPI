#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# -ge 1 ]] || { echo "Usage: run.sh MANIFEST [--config CONFIG]" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
source "${PROJECT_ROOT}/scripts/esmfold2/setup/runtime.sh"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
MANIFEST="$1"
shift
exec "${ESMFOLD2_PYTHON}" \
  "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" sae --manifest "${MANIFEST}" "$@"
