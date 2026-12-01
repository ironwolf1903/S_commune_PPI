#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# -ge 1 && $# -le 2 ]] || { echo "Usage: run.sh MANIFEST [CONFIG]" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
source "${PROJECT_ROOT}/scripts/esmfold2/setup/runtime.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
args=(--manifest "$1")
if [[ $# -eq 2 ]]; then args+=(--config "$2"); fi
exec "${ESMFOLD2_PYTHON}" \
    "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" visualize "${args[@]}"
