#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-hgx-a100-80x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=colabdock_prediction
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --mail-type=NONE
set -Eeuo pipefail
[[ $# -le 3 ]] || { echo "Usage: sbatch $0 [pipeline.yaml] [prediction_batches.tsv] [resume|force]" >&2; exit 2; }
readonly REPO_ROOT="${SCOMMUNE_PPI_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/docking/colabdock/pipeline.yaml}"
source "${REPO_ROOT}/scripts/docking/colabdock/slurm_common.sh"
run_colabdock_stage 02_prediction "${CONFIG_PATH}" "${2:-}" run "${3:-resume}"
