#!/usr/bin/env bash
# Shared shell logging helpers for HD gene-prediction sbatch jobs.

# This file is sourced after the stage environment has been activated.  It
# deliberately does not set shell options or submit jobs itself.

HD_JOB_STARTED_ISO=""
HD_JOB_STARTED_EPOCH=""
HD_LAST_COMMAND=""

hd_require_file() {
    local path="$1"
    local label="${2:-Required file}"
    HD_LAST_COMMAND="require ${label}: ${path}"
    if [[ ! -f "${path}" ]]; then
        echo "${label} not found: ${path}" >&2
        return 1
    fi
}

hd_require_executable() {
    local executable="$1"
    local label="${2:-Executable}"
    HD_LAST_COMMAND="require ${label}: ${executable}"
    if [[ "${executable}" == */* ]]; then
        if [[ ! -x "${executable}" ]]; then
            echo "${label} is not executable: ${executable}" >&2
            return 1
        fi
    elif ! command -v "${executable}" >/dev/null 2>&1; then
        echo "${label} is not on PATH: ${executable}" >&2
        return 1
    fi
}

hd_log_executable() {
    local label="$1"
    local configured="$2"
    local resolved="${configured}"
    local version=""
    if [[ "${configured}" != */* ]]; then
        resolved="$(command -v "${configured}" 2>/dev/null || true)"
    fi
    echo "${label} path: ${resolved:-NA}"
    if [[ -n "${resolved}" && -x "${resolved}" ]]; then
        case "${resolved##*/}" in
            hmmsearch)
                version="$("${resolved}" -h 2>&1 | awk '/^# HMMER / {print; exit}' || true)"
                ;;
            blastp)
                version="$("${resolved}" -version 2>&1 | head -n 1 || true)"
                ;;
            mmseqs)
                version="$("${resolved}" version 2>&1 | head -n 1 || true)"
                ;;
            *)
                version="$("${resolved}" --version 2>&1 | head -n 1 || true)"
                ;;
        esac
        if [[ -z "${version}" ]]; then
            version="$("${resolved}" -h 2>&1 | head -n 1 || true)"
        fi
    fi
    echo "${label} version: ${version:-NA}"
}

hd_use_array_receipt() {
    # Workers summarize their own receipt, never another task's global manifest.
    [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || return 0
    local plan=""
    while (( $# )); do
        case "$1" in
            --array-plan) plan="${2:-}"; shift ;;
            --array-plan=*) plan="${1#*=}" ;;
        esac
        shift
    done
    export HD_STAGE_MANIFEST=""
    if [[ -n "${plan}" ]]; then
        HD_STAGE_MANIFEST="$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).with_suffix(".task_" + sys.argv[2] + ".json"))' "${plan}" "${SLURM_ARRAY_TASK_ID}")"
    fi
}

hd_job_start() {
    local stage="$1"
    local config_path="$2"
    local resolved_config_path="$3"
    local main_input="$4"
    local output_directory="$5"
    HD_JOB_STARTED_ISO="$(date --iso-8601=seconds)"
    HD_JOB_STARTED_EPOCH="$(date +%s)"
    export HD_JOB_STARTED_ISO HD_JOB_STARTED_EPOCH

    echo "============================================================"
    echo "HD gene prediction"
    echo "Stage: ${stage}"
    echo "Started: ${HD_JOB_STARTED_ISO}"
    echo "Job name: ${SLURM_JOB_NAME:-NA}"
    echo "Job ID: ${SLURM_JOB_ID:-NA}"
    echo "Host: $(hostname)"
    echo "Partition: ${SLURM_JOB_PARTITION:-NA}"
    echo "CPUs: ${SLURM_CPUS_PER_TASK:-NA}"
    echo "Memory/node: ${SLURM_MEM_PER_NODE:-NA}"
    echo "Memory/CPU: ${SLURM_MEM_PER_CPU:-NA}"
    echo "GPU allocation: ${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-NA}}"
    echo "Working directory: $(pwd)"
    echo "Git commit: $(git rev-parse HEAD 2>/dev/null || echo NA)"
    echo "Python: $(python --version 2>&1)"
    echo "Python path: $(command -v python 2>/dev/null || echo NA)"
    echo "Environment: ${CONDA_DEFAULT_ENV:-${VIRTUAL_ENV:-NA}}"
    echo "Config path: ${config_path}"
    echo "Resolved config path: ${resolved_config_path}"
    echo "Main input: ${main_input}"
    echo "Output directory: ${output_directory}"
    echo "============================================================"
}

hd_print_manifest_summary() {
    local manifest="${HD_STAGE_MANIFEST:-}"
    if [[ -z "${manifest}" || ! -f "${manifest}" ]]; then
        return 0
    fi
    python -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
summary = payload.get("summary", {})
samples = {
    str(item.get("sample", ""))
    for item in payload.get("work_units", [])
    if item.get("sample")
}
def first(*keys, default=0):
    for key in keys:
        if key in summary:
            return summary[key]
    return default
print("Samples processed: {}".format(first("samples_processed", default=len(samples))))
print("Candidates processed: {}".format(first("selected_candidates", "gene_candidates", "genomic_instances_processed")))
print("Predictions produced: {}".format(first("augustus_predictions", "final_HD", "fasta_records_read")))
print("Candidates unresolved: {}".format(first("HD_unk", default="NA (QC not run)")))
print("Failed work units: {}".format(first("work_units_failed")))
if "raw_alignments" in summary:
    print("Miniprot alignments raw/passing: {}/{}".format(first("raw_alignments"), first("passing_alignments")))
' "${manifest}" || true
}

hd_job_finish() {
    local exit_code="$1"
    local failing_command="${2:-${HD_LAST_COMMAND:-unknown}}"
    local finished epoch elapsed status
    finished="$(date --iso-8601=seconds)"
    epoch="$(date +%s)"
    elapsed=$((epoch - ${HD_JOB_STARTED_EPOCH:-epoch}))
    status="SUCCESS"
    if (( exit_code != 0 )); then
        status="FAILED"
    fi
    echo "============================================================"
    echo "Stage: ${HD_STAGE:-unknown}"
    echo "Status: ${status}"
    echo "Started: ${HD_JOB_STARTED_ISO:-NA}"
    echo "Finished: ${finished}"
    echo "Elapsed: ${elapsed}s"
    if (( exit_code != 0 )); then
        echo "Failing command/stage: ${failing_command}"
        echo "Exit code: ${exit_code}"
        echo "Pipeline log: ${HD_PIPELINE_LOG:-NA}"
    else
        hd_print_manifest_summary
    fi
    echo "Output directory: ${HD_OUTPUT_DIRECTORY:-NA}"
    if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v sacct >/dev/null 2>&1; then
        sacct -j "${SLURM_JOB_ID}" \
            --format=JobID,JobName,State,Elapsed,AllocCPUS,MaxRSS,ExitCode \
            2>/dev/null || true
    fi
    echo "============================================================"
}

hd_install_exit_trap() {
    trap 'exit_code=$?; trap - EXIT; hd_job_finish "${exit_code}" "${HD_LAST_COMMAND:-${BASH_COMMAND:-unknown}}"; exit "${exit_code}"' EXIT
}

hd_run() {
    local quoted
    printf -v quoted '%q ' "$@"
    HD_LAST_COMMAND="${quoted% }"
    echo "Command: ${HD_LAST_COMMAND}"
    "$@"
}
