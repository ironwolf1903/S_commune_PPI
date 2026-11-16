#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-dgx-1-p100x8
#SBATCH --job-name=structure_pesto
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/structure_pesto_%j.out

set -Eeuo pipefail
if [[ $# -gt 1 ]]; then
    echo "Usage: sbatch $0 [stage-config.yaml]" >&2
    exit 2
fi
readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/structure_annotation/pesto.yaml}"
source "${REPO_ROOT}/scripts/structure_annotation/slurm_common.sh"
run_structure_stage "pesto" "scripts/structure_annotation/pesto/run_pesto.py" "${PESTO_ENV:-pesto}" "${CONFIG_PATH}"
