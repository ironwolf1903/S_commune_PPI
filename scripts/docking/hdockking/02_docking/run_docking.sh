#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --job-name=hdockking_docking
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hdockking_docking_%A_%a.out
set -Eeuo pipefail
[[ $# -le 2 ]] || { echo "Usage: sbatch $0 [pipeline.yaml] [docking_batches.tsv]" >&2; exit 2; }
readonly REPO_ROOT="${HDOCKKING_REPO_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/docking/hdockking/pipeline.yaml}"
source "${REPO_ROOT}/scripts/docking/hdockking/orchestration/slurm_common.sh"
run_hdockking_stage "02_docking" "${CONFIG_PATH}" "${2:-}"
