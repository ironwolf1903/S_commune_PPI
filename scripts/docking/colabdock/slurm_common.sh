#!/usr/bin/env bash

COLABDOCK_JOB_TMPDIR=""
COLABDOCK_JOB_TMPDIR_PARENT=""

colabdock_cleanup() {
    local status="$1"
    if [[ -n "${COLABDOCK_JOB_TMPDIR}" && -n "${COLABDOCK_JOB_TMPDIR_PARENT}" &&
          "${COLABDOCK_JOB_TMPDIR}" == "${COLABDOCK_JOB_TMPDIR_PARENT}"/job_* &&
          -d "${COLABDOCK_JOB_TMPDIR}" ]]; then
        rm -rf -- "${COLABDOCK_JOB_TMPDIR}"
    fi
    echo "end_timestamp=$(date --iso-8601=seconds) exit_status=${status}"
    return "${status}"
}

colabdock_requeue() {
    local restarts="${SLURM_RESTART_COUNT:-0}"
    if (( restarts >= colabdock_requeue_limit )); then
        echo "Prediction requeue limit ${colabdock_requeue_limit} reached."
        return 0
    fi
    echo "wall_time_signal=$(date --iso-8601=seconds) requeue_job=${SLURM_JOB_ID} restart=$((restarts + 1))/${colabdock_requeue_limit}"
    if scontrol requeue "${SLURM_JOB_ID}"; then
        exit 0
    fi
    echo "Slurm rejected requeue; continuing until the time limit." >&2
}

run_colabdock_stage() {
    local stage="$1" config="$2" batch_file="${3:-}" mode="${4:-run}" force="${5:-resume}"
    trap 'colabdock_cleanup "$?"' EXIT
    echo "stage=${stage} start_timestamp=$(date --iso-8601=seconds)"
    echo "host=$(hostname) job=${SLURM_JOB_ID:-local} array_index=${SLURM_ARRAY_TASK_ID:-none}"
    echo "cpus=${SLURM_CPUS_PER_TASK:-local} memory_mb=${SLURM_MEM_PER_NODE:-local} config=${config}"
    source "${REPO_ROOT}/scripts/configuration/env.sh"
    cd "${REPO_ROOT}"
    local environment
    environment=$(python - "${config}" "${stage}" "${mode}" <<'PY'
import sys
from scripts.docking.colabdock.core import Config
config = Config(sys.argv[1])
resource = config.stage_slurm[sys.argv[2]]
if sys.argv[3] == "collect":
    resource = resource["collector"]
print(resource["environment"])
PY
    ) || return 2
    conda activate "${environment}"
    if [[ "${environment}" == "${COLABDOCK_ENV:-scommune-colabdock}" ]]; then
        export COLABDOCK_ROOT="${CONDA_PREFIX}/opt/ColabDock"
        export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export MPLBACKEND=Agg PYTHONUNBUFFERED=1
    if [[ "${stage}" == "02_prediction" && "${mode}" == "run" && -n "${SLURM_JOB_ID:-}" ]]; then
        local configured_scratch
        configured_scratch=$(python - "${config}" <<'PY'
import sys
from scripts.docking.colabdock.core import Config
print(Config(sys.argv[1]).stage("02_prediction") / "scratch")
PY
        ) || return 2
        COLABDOCK_JOB_TMPDIR_PARENT="${COLABDOCK_SCRATCH_ROOT:-${configured_scratch}}"
        mkdir -p "${COLABDOCK_JOB_TMPDIR_PARENT}"
        COLABDOCK_JOB_TMPDIR=$(mktemp -d \
            "${COLABDOCK_JOB_TMPDIR_PARENT}/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_XXXXXX")
        export TMPDIR="${COLABDOCK_JOB_TMPDIR}"
        echo "scratch_dir=${TMPDIR}"
        df -h "${TMPDIR}"
    fi
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib"
    mkdir -p "${MPLCONFIGDIR}"
    local args=()
    if [[ "${stage}" == "02_prediction" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        args+=(--batch-file "${batch_file}" --batch-index "${SLURM_ARRAY_TASK_ID}")
    fi
    [[ "${mode}" == "collect" ]] && args+=(--collect-only)
    [[ "${force}" == "force" ]] && args+=(--force)
    if [[ "${stage}" == "02_prediction" && "${mode}" == "collect" ]]; then
        python - "${config}" <<'PY' || return 2
import sys
from pathlib import Path

from scripts.docking.common import completed
from scripts.docking.colabdock.core import Config, prediction_pair_directory, prediction_signature
from scripts.docking.colabdock.prediction import prepared_tables

config = Config(sys.argv[1])
pairs, _, proteins = prepared_tables(config)
incomplete = []
for pair in pairs:
    if pair["dockable"].lower() != "true":
        continue
    prepared = [
        config.stage("01_input_preparation") / "manifests" / "pairs.tsv",
        config.stage("01_input_preparation") / "restraints" / "pair_restraints.tsv",
        Path(proteins[pair["protein_a"]]["pdb_path"]),
        Path(proteins[pair["protein_b"]]["pdb_path"]),
    ]
    signature = prediction_signature(config, pair, prepared)
    if not completed(prediction_pair_directory(config, pair["pair_id"]), signature):
        incomplete.append(pair["pair_id"])
if incomplete:
    sample = ", ".join(incomplete[:10])
    raise RuntimeError(
        f"Refusing to collect an incomplete prediction stage: {len(incomplete)} pair(s) "
        f"are not verified ({sample})"
    )
print(f"verified_prediction_pairs={sum(p['dockable'].lower() == 'true' for p in pairs)}")
PY
    fi
    if [[ "${stage}" == "02_prediction" && "${mode}" == "run" && -n "${SLURM_JOB_ID:-}" ]]; then
        export JAX_PLATFORM_NAME=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false
        echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || return 2
        python - <<'PY' || return 2
import jax
import jax.numpy as jnp

devices = jax.devices()
gpu_devices = [device for device in devices if device.platform == "gpu"]
print(f"jax_version={jax.__version__} devices={devices}", flush=True)
if len(gpu_devices) != 1:
    raise RuntimeError(f"Expected exactly one visible JAX GPU, found {gpu_devices}")
print(f"jax_gpu_smoke={float((jnp.ones((32, 32)) @ jnp.ones((32, 32))).block_until_ready()[0, 0])}",
      flush=True)
PY
        local colabdock_requeue_limit
        colabdock_requeue_limit=$(python - "${config}" <<'PY'
import sys
from scripts.docking.colabdock.core import Config
print(Config(sys.argv[1])["02_prediction"]["array"]["requeue_limit"])
PY
        ) || return 2
        trap colabdock_requeue USR1
        python -m scripts.docking.colabdock "${stage}" --config "${config}" "${args[@]}" &
        local worker=$! status
        while :; do
            if wait "${worker}"; then
                trap - USR1
                return 0
            else
                status=$?
            fi
            if ! kill -0 "${worker}" 2>/dev/null; then
                trap - USR1
                return "${status}"
            fi
        done
    else
        python -m scripts.docking.colabdock "${stage}" --config "${config}" "${args[@]}"
    fi
}
