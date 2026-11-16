#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=embedding_analysis
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/embeddings/analysis_%j.out
set -euo pipefail
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
conda activate "${EMBEDDINGS_ANALYSIS_ENV:?}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-analysis-${SLURM_JOB_ID:-local}"
mkdir -p "${MPLCONFIGDIR}"
cd "${PROJECT_ROOT:?}"
echo "Pooled embedding analysis: job ${SLURM_JOB_ID:-local}; CPUs ${SLURM_CPUS_PER_TASK:-1}"
CONFIG="configs/embeddings/analysis.yaml"
FORWARD=()
while (($#)); do
    case "$1" in
        --config)
            [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
            CONFIG="$2"
            shift 2
            ;;
        *)
            FORWARD+=("$1")
            shift
            ;;
    esac
done
echo "Analysis config: ${CONFIG}"
# Optional --run NAME (repeatable) / --stage cluster|plot|all.
python -m scripts.embeddings.analysis.orchestration.pipeline \
    --config "${CONFIG}" "${FORWARD[@]}"
