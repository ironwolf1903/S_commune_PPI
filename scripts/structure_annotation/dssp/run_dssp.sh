#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=structure_dssp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/structure_dssp_%j.out

set -Eeuo pipefail
if [[ $# -gt 1 ]]; then
    echo "Usage: sbatch $0 [stage-config.yaml]" >&2
    exit 2
fi
readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/structure_annotation/dssp.yaml}"
source "${REPO_ROOT}/scripts/structure_annotation/slurm_common.sh"
run_structure_stage "dssp" "scripts/structure_annotation/dssp/run_dssp.py" "${DSSP_ENV:-dssp}" "${CONFIG_PATH}"
