#!/usr/bin/env bash
# Lightweight Slurm submission only; computational stages run on compute nodes.
set -Eeuo pipefail
TREE_SUBMIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${TREE_SUBMIT_DIR}/../../configuration/env.sh"
conda activate hd-tree
export PYTHONNOUSERSITE=1
cd "${PROJECT_ROOT:?}"
exec python scripts/tree/00_pipeline/submit_pipeline.py "$@"
