#!/usr/bin/env bash
# Shared setup for independently submitted structure-annotation stages.
run_structure_stage() {
    local stage="$1" script="$2" environment="$3" config="$4"
    trap 'status=$?; echo "end_timestamp=$(date --iso-8601=seconds) exit_status=${status}"' EXIT
    echo "stage=${stage} start_timestamp=$(date --iso-8601=seconds)"
    source "${REPO_ROOT}/scripts/configuration/env.sh"
    conda activate "${environment}"
    cd "${REPO_ROOT}"
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    export MPLBACKEND=Agg
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/structure_annotation_mpl_${USER}_${SLURM_JOB_ID:-local}"
    mkdir -p "${MPLCONFIGDIR}"
    [[ -f "${config}" ]] || { echo "ERROR: configuration not found: ${config}" >&2; return 2; }
    echo "hostname=$(hostname) slurm_job_id=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-1}"
    echo "environment=${CONDA_DEFAULT_ENV} python=$(command -v python)"
    echo "config=${config}"
    python -u "${REPO_ROOT}/${script}" --config "${config}"
}
