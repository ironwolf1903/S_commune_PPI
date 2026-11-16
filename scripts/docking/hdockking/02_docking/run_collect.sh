#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --job-name=hdockking_docking_collect
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hdockking_docking_collect_%j.out
set -Eeuo pipefail
readonly REPO_ROOT="${HDOCKKING_REPO_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/docking/hdockking/pipeline.yaml}"
source "${REPO_ROOT}/scripts/docking/hdockking/orchestration/slurm_common.sh"
run_hdockking_stage "02_docking" "${CONFIG_PATH}" "" "collect"
