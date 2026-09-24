#!/bin/bash
#SBATCH --get-user-env
#SBATCH -p lrz-dgx-1-v100x8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=0
#SBATCH --cpus-per-task=4
#SBATCH --time=18:00:00
#SBATCH --job-name=ProtT5
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/embeddings/embeddings_generation_%j.out


set -euo pipefail
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
# Change this environment name if a different name was used during creation.
conda activate "${EMBEDDINGS_ENV}"

CONFIG="${PROJECT_ROOT}/configs/embeddings/embeddings.yaml"
EMBEDDINGS_DIR="${PROJECT_ROOT}/scripts/embeddings"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<not set>}"
nvidia-smi

python "${EMBEDDINGS_DIR}/generation/embed.py" --config "${CONFIG}"
