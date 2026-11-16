#!/bin/bash
#SBATCH --get-user-env
#SBATCH --clusters=lrz
#SBATCH -p lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-hgx-h100-94x4
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --job-name=protein_embeddings
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/embeddings/embeddings_generation_%j.out


set -euo pipefail
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh

CONFIG="${PROJECT_ROOT}/configs/embeddings/embeddings.yaml"
RUNTIME_ENV="${EMBEDDINGS_RUNTIME_ENV:-}"
FORWARD=()
while (($#)); do
    case "$1" in
        --config)
            [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
            CONFIG="$2"
            shift 2
            ;;
        --conda-env)
            [[ $# -ge 2 ]] || { echo "--conda-env requires a name" >&2; exit 2; }
            RUNTIME_ENV="$2"
            shift 2
            ;;
        *)
            FORWARD+=("$1")
            shift
            ;;
    esac
done

if [[ "${CONFIG}" != /* ]]; then
    CONFIG="${PROJECT_ROOT}/${CONFIG}"
fi
cd "${PROJECT_ROOT}"
BACKEND=$("${CONDA_ROOT}/bin/python" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["embedding"]["model"].get("backend", "prott5"))' "${CONFIG}")
if [[ -z "${RUNTIME_ENV}" ]]; then
    case "${BACKEND}" in
        prott5) RUNTIME_ENV="${EMBEDDINGS_ENV}" ;;
        esmc) RUNTIME_ENV="${ESMFOLD2_ENV}" ;;
        *) echo "Unsupported embedding backend: ${BACKEND}" >&2; exit 2 ;;
    esac
fi
conda activate "${RUNTIME_ENV}"
# Prevent incompatible ~/.local packages from shadowing this pinned environment.
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EMBEDDINGS_DIR="${PROJECT_ROOT}/scripts/embeddings"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<not set>}"
echo "Config: ${CONFIG}"
echo "Conda environment: ${RUNTIME_ENV}"
nvidia-smi

python "${EMBEDDINGS_DIR}/generation/embed.py" --config "${CONFIG}" "${FORWARD[@]}"
