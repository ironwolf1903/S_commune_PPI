#!/usr/bin/env bash
# Resources and dependencies are assigned by submit_pipeline.py, not hidden here.
set -Eeuo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: run_stage.sh {prepare|alignment|inference|visualization} CONFIG" >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run stages through submit_pipeline.py; production work must run inside Slurm." >&2
    exit 2
fi
TREE_STAGE="$1"
TREE_CONFIG="$2"
# Slurm executes a spool copy: BASH_SOURCE is not the repository script path.
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
conda activate "${TREE_ENV:?}"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-hd-tree-${SLURM_JOB_ID}"
mkdir -p "${MPLCONFIGDIR}"
cd "${PROJECT_ROOT:?}"
echo "Tree stage: ${TREE_STAGE}; job=${SLURM_JOB_ID}; node=$(hostname); cpus=${SLURM_CPUS_PER_TASK:-unknown}"
echo "Environment: ${CONDA_PREFIX}; config=${TREE_CONFIG}"
case "${TREE_STAGE}" in
    prepare)
        python scripts/tree/00_pipeline/initialize_run.py --config "${TREE_CONFIG}"
        python scripts/tree/01_prepare/prepare_inputs.py --config "${TREE_CONFIG}"
        ;;
    alignment|inference)
        TREE_HD_CLASS="$(python - "${TREE_CONFIG}" <<'PY'
import os, sys
from scripts.tree.shared.common import load_config, selected_classes
classes = selected_classes(load_config(sys.argv[1]))
index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
if not 0 <= index < len(classes):
    raise SystemExit(f"Invalid Slurm array index {index} for {classes}")
print(classes[index])
PY
)"
        if [[ "${TREE_STAGE}" == alignment ]]; then
            python scripts/tree/02_alignment/align_proteins.py --config "${TREE_CONFIG}" --hd-class "${TREE_HD_CLASS}"
        else
            python scripts/tree/03_inference/infer_trees.py --config "${TREE_CONFIG}" --hd-class "${TREE_HD_CLASS}"
        fi
        ;;
    visualization)
        python scripts/tree/04_visualization/plot_trees.py --config "${TREE_CONFIG}"
        ;;
    *) echo "Unknown tree stage: ${TREE_STAGE}" >&2; exit 2 ;;
esac
