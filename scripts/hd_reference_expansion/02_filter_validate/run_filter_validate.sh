#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=hdref_02_validate
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hd_reference_expansion/%x_%j.out
#SBATCH --error=SLURM/hd_reference_expansion/%x_%j.err

set -Eeuo pipefail

source "/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
source "${PROJECT_ROOT}/scripts/hd_gene_prediction/slurm_common.sh"
source "${PROJECT_ROOT}/scripts/hd_reference_expansion/common/slurm.sh"
readonly CONFIG_PATH="${PROJECT_ROOT}/configs/hd_reference_expansion/02_filter_validate.yaml"
readonly PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_reference_expansion/02_filter_validate/run_filter_validate.py"
export HD_STAGE="Reference expansion 02_filter_validate"
hd_install_exit_trap
refexp_activate_environment
cd "${PROJECT_ROOT}"
STAGE_ROOT="$(refexp_stage_root filter_validate "${CONFIG_PATH}")"
readonly STAGE_ROOT
UPSTREAM_MANIFEST="$(refexp_upstream_manifest filter_validate "${CONFIG_PATH}")"
readonly UPSTREAM_MANIFEST
export HD_OUTPUT_DIRECTORY="${STAGE_ROOT}"
export HD_STAGE_MANIFEST="${STAGE_ROOT}/manifest.json"
export HD_PIPELINE_LOG="${STAGE_ROOT}/logs/"
hd_require_file "${CONFIG_PATH}" "Stage-02 config"
hd_require_file "${PYTHON_SCRIPT}" "Stage-02 runner"
hd_require_file "${UPSTREAM_MANIFEST}" "Stage-01 manifest"
hd_require_executable hmmsearch "HMMER hmmsearch"
hd_job_start "${HD_STAGE}" "${CONFIG_PATH}" "${STAGE_ROOT}/config.resolved.yaml" \
    "${UPSTREAM_MANIFEST}" "${STAGE_ROOT}"
echo "Cluster: ${SLURM_CLUSTER_NAME:-NA}"
hd_log_executable "hmmsearch" "hmmsearch"
command=(python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}")
hd_run "${command[@]}"
