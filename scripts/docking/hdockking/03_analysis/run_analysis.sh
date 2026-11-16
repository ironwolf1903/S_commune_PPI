#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --job-name=hdockking_analysis
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hdockking_analysis_%j.out
set -Eeuo pipefail
readonly REPO_ROOT="${HDOCKKING_REPO_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/docking/hdockking/pipeline.yaml}"
source "${REPO_ROOT}/scripts/docking/hdockking/orchestration/slurm_common.sh"
run_hdockking_stage "03_analysis" "${CONFIG_PATH}"
