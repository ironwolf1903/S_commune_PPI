#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=af3_qc
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/af3/af3_qc_%j.out

set -Eeuo pipefail
if [[ $# -gt 1 ]]; then
    echo "Usage: sbatch $0 [stage-config.yaml]" >&2
    exit 2
fi
readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${1:-${REPO_ROOT}/configs/af3/stage_yamls/03_qc.yaml}"
source "${REPO_ROOT}/scripts/af3/slurm_common.sh"
run_af3_conda_stage "af3_qc" "scripts/af3/03_qc/run_qc.py" "${AF3_QC_ENV:-ScPPIenv}" "${CONFIG_PATH}"
