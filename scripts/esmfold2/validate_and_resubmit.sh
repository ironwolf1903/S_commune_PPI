#!/usr/bin/env bash
#SBATCH --partition=lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-hgx-h100-94x4
#SBATCH --job-name=esmfold2_gpu_check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=SLURM/esmfold2_gpu_check_%j.out
set -Eeuo pipefail
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
set +u
conda activate "${ESMFOLD2_ENV}"
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "${PROJECT_ROOT}"
python scripts/esmfold2/check_optimizations.py
# Submit fresh prediction/QC/SAE jobs only after all GPU checks pass.
ESMFOLD2_MANIFEST="$(python scripts/esmfold2/pipeline.py prepare --config configs/esmfold2/config.yaml)"
python scripts/esmfold2/pipeline.py submit --manifest "${ESMFOLD2_MANIFEST}" --execute
