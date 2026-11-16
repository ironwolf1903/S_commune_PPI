#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=colabdock_collect
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --mail-type=NONE
set -Eeuo pipefail
readonly REPO_ROOT="${SCOMMUNE_PPI_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/docking/colabdock/pipeline.yaml}"
source "${REPO_ROOT}/scripts/docking/colabdock/slurm_common.sh"
run_colabdock_stage 02_prediction "${CONFIG_PATH}" "" collect
