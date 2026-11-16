#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/configuration/env.sh"
export PYTHONNOUSERSITE=1
exec "${CONDA_ROOT}/bin/conda" run --no-capture-output -n "${ESMFOLD2_ENV}" \
    python "${PROJECT_ROOT}/scripts/esmfold2/pipeline.py" prepare "$@"
