#!/usr/bin/env bash
# Sourced by every numbered stage; pair concurrency runs inside each allocation.
hdockking_check_environment() {
    python - <<'PY'
import keyword
import shutil

import matplotlib
import numpy
import pandas
import scipy
import sklearn
import yaml
from haddock.modules.scoring.prodigyprotein import HaddockModule

if not keyword.iskeyword("for"):
    raise RuntimeError("Python standard library is corrupted: keyword.iskeyword is unavailable")
if shutil.which("haddock3") is None:
    raise RuntimeError("haddock3 executable is unavailable in the active environment")
HaddockModule.confirm_installation()
PY
}

hdockking_requeue() {
    local restarts="${SLURM_RESTART_COUNT:-0}"
    if (( restarts >= docking_requeue_limit )); then
        echo "Docking restart limit ${docking_requeue_limit} reached; retaining completed pairs and allowing this allocation to finish."
        return 0
    fi
    echo "wall_time_signal=$(date --iso-8601=seconds) requeue_job=${SLURM_JOB_ID} restart=$((restarts + 1))/${docking_requeue_limit}"
    # Slurm terminates this allocation and starts the same job ID again. Pair
    # receipts and native HADDOCK restart files survive in their attempt folders.
    if scontrol requeue "${SLURM_JOB_ID}"; then
        exit 0
    fi
    echo "Slurm rejected requeue; continuing until completion or the time limit." >&2
}

run_hdockking_stage() {
    local stage="$1" config="$2" batch_file="${3:-}" mode="${4:-run}"
    trap 'status=$?; echo "end_timestamp=$(date --iso-8601=seconds) exit_status=${status}"' EXIT
    echo "stage=${stage} start_timestamp=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname) slurm_job_id=${SLURM_JOB_ID:-local} array_index=${SLURM_ARRAY_TASK_ID:-none}"
    echo "cpus=${SLURM_CPUS_PER_TASK:-local} memory_mb=${SLURM_MEM_PER_NODE:-local} config=${config}"
    source "${REPO_ROOT}/scripts/configuration/env.sh"
    local environment="${HDOCKKING_ENV:-hdockking}"
    conda activate "${environment}"
    cd "${REPO_ROOT}"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/hdockking_mpl_${USER}_${SLURM_JOB_ID:-local}"
    mkdir -p "${MPLCONFIGDIR}"
    echo "python=$(command -v python) environment=${CONDA_DEFAULT_ENV} prefix=${CONDA_PREFIX}"
    if ! hdockking_check_environment; then
        echo "The hdockking environment failed its integrity preflight; repair it with environment/setup_environment.sh before resubmitting." >&2
        return 2
    fi
    echo "environment_preflight=ok"
    local args=()
    if [[ "${stage}" == "02_docking" ]]; then
        if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
            if [[ -n "${batch_file}" ]]; then
                args+=(--batch-file "${batch_file}" --batch-index "${SLURM_ARRAY_TASK_ID}")
            else
                args+=(--pair-index "${SLURM_ARRAY_TASK_ID}")
            fi
        fi
    fi
    if [[ "${mode}" == "collect" ]]; then
        args+=(--collect-only)
    fi
    if [[ "${stage}" == "02_docking" && "${mode}" == "run" && -n "${SLURM_JOB_ID:-}" ]]; then
        local docking_requeue_limit
        docking_requeue_limit=$(python - "${config}" <<'PY'
import sys
from scripts.docking.hdockking.core.common import Config
value = Config(sys.argv[1])["02_docking"]["array"]["requeue_limit"]
if type(value) is not int or value < 0:
    raise ValueError("02_docking.array.requeue_limit must be a nonnegative integer")
print(value)
PY
        ) || return 2
        echo "restart_count=${SLURM_RESTART_COUNT:-0} docking_requeue_limit=${docking_requeue_limit}"
        trap hdockking_requeue USR1
        # Bash handles traps promptly while waiting for a background child. The
        # B: Slurm signal targets this shell, leaving HADDOCK processes alone.
        python -m scripts.docking.hdockking "${stage}" --config "${config}" "${args[@]}" &
        local worker_pid=$! worker_status
        while :; do
            if wait "${worker_pid}"; then
                trap - USR1
                return 0
            else
                worker_status=$?
            fi
            # A handled signal interrupts wait even if the child is still alive.
            if ! kill -0 "${worker_pid}" 2>/dev/null; then
                trap - USR1
                return "${worker_status}"
            fi
        done
    else
        python -m scripts.docking.hdockking "${stage}" --config "${config}" "${args[@]}"
    fi
}
