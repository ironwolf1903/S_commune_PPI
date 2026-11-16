#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=hdref_01_blast
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hd_reference_expansion/%x_%j.out
#SBATCH --error=SLURM/hd_reference_expansion/%x_%j.err

set -Eeuo pipefail

source "/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
source "${PROJECT_ROOT}/scripts/hd_gene_prediction/slurm_common.sh"
source "${PROJECT_ROOT}/scripts/hd_reference_expansion/common/slurm.sh"
readonly CONFIG_PATH="${PROJECT_ROOT}/configs/hd_reference_expansion/01_blast.yaml"
readonly PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/hd_reference_expansion/01_blast/run_blast.py"
export HD_STAGE="Reference expansion 01_blast"
hd_install_exit_trap
refexp_activate_environment
cd "${PROJECT_ROOT}"
STAGE_ROOT="$(refexp_stage_root blast "${CONFIG_PATH}")"
readonly STAGE_ROOT
export HD_OUTPUT_DIRECTORY="${STAGE_ROOT}"
export HD_STAGE_MANIFEST="${STAGE_ROOT}/manifest.json"
export HD_PIPELINE_LOG="${STAGE_ROOT}/logs/"
hd_require_file "${CONFIG_PATH}" "Stage-01 config"
hd_require_file "${PYTHON_SCRIPT}" "Stage-01 runner"
hd_require_executable blastp "BLASTP"
hd_job_start "${HD_STAGE}" "${CONFIG_PATH}" "${STAGE_ROOT}/config.resolved.yaml" \
    "curated Aa and Ab reference FASTAs" "${STAGE_ROOT}"
echo "Cluster: ${SLURM_CLUSTER_NAME:-NA}"
hd_log_executable "blastp" "blastp"
command=(python "${PYTHON_SCRIPT}" --config "${CONFIG_PATH}")
hd_run "${command[@]}"
