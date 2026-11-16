#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# -ge 1 ]] || { echo "Usage: run.sh MANIFEST [--config CONFIG]" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
source "${PROJECT_ROOT}/scripts/configuration/env.sh"
export LD_LIBRARY_PATH="${CONDA_ROOT}/envs/${ESMFOLD2_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
MANIFEST="$1"
shift
exec "${CONDA_ROOT}/bin/conda" run --no-capture-output -n "${ESMFOLD2_ENV}" \
  python "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" sae --manifest "${MANIFEST}" "$@"
