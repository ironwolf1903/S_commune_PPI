#!/usr/bin/env bash
#SBATCH --partition=lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-hgx-h100-94x4
#SBATCH --job-name=esmfold2_gpu_check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=SLURM/esmfold2_gpu_check_%j.out
set -Eeuo pipefail
[[ $# -eq 1 ]] || { echo "Usage: sbatch validate_and_resubmit.sh Aa_monomer|Ab_monomer|multimer" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
source "${PROJECT_ROOT}/scripts/esmfold2/setup/runtime.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "${PROJECT_ROOT}"
"${ESMFOLD2_PYTHON}" scripts/esmfold2/setup/check_optimizations.py
# Submit fresh prediction/QC/SAE jobs only after all GPU checks pass.
ESMFOLD2_MANIFEST="$("${ESMFOLD2_PYTHON}" scripts/esmfold2/pipeline.py prepare --config configs/esmfold2/config.yaml --run "$1")"
"${ESMFOLD2_PYTHON}" scripts/esmfold2/pipeline.py submit --manifest "${ESMFOLD2_MANIFEST}" --execute
