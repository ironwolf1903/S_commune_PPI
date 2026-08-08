#!/bin/bash
#SBATCH --get-user-env
#SBATCH -p lrz-dgx-1-v100x8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=0
#SBATCH --cpus-per-task=4
#SBATCH --time=18:00:00
#SBATCH --job-name=ProtT5
#SBATCH --mail-type=NONE

set -euo pipefail
source src/configuration/env.sh
# Change this environment name if a different name was used during creation.
conda activate embeddings_env

INPUT_FASTA="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/data/reference/hd_genes_reference/mat_Aa_reference.faa"
OUTPUT_DIR="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/data/embeddings/hd_genes"
MODEL_CACHE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/cache""
EMBEDDINGS_DIR="dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/src/embeddings"

mkdir -p logs "${MODEL_CACHE}" "${OUTPUT_DIR}"


export HF_HOME="${MODEL_CACHE}"
export HUGGINGFACE_HUB_CACHE="${MODEL_CACHE}/hub"
export TRANSFORMERS_CACHE="${MODEL_CACHE}/transformers"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<not set>}"
nvidia-smi

python "${EMBEDDINGS_DIR}/scripts/embed_prott5.py" \
    --input-fasta "${INPUT_FASTA}" \
    --output-dir "${OUTPUT_DIR}" \
    --model-cache "${MODEL_CACHE}"
