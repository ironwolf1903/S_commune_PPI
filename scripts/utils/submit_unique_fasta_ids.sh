#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=fasta_unique_ids
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/utils/fasta_unique_ids_%j.out
#SBATCH --error=SLURM/utils/fasta_unique_ids_%j.err

set -Eeuo pipefail

if [[ $# -ne 0 ]]; then
    echo "submit_unique_fasta_ids.sh accepts no arguments." >&2
    exit 2
fi

readonly ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
[[ -f "${ENV_FILE}" ]] || { echo "Missing environment file: ${ENV_FILE}" >&2; exit 1; }
# shellcheck source=/dev/null
source "${ENV_FILE}"

: "${PROJECT_ROOT:?PROJECT_ROOT is not set by ${ENV_FILE}}"
: "${HD_GENE_PREDICTION_ENV:?HD_GENE_PREDICTION_ENV is not set by ${ENV_FILE}}"

readonly SCRIPT="${PROJECT_ROOT}/scripts/utils/assign_unique_fasta_ids.py"
readonly SEQUENCE_ROOT="${PROJECT_ROOT}/data/sequences/predicted/Schizophyllum_commune"
readonly AA_INPUT="matAa/mat_Aa.curated.faa"
readonly AB_INPUT="matAb/mat_Ab.curated.faa"

for required_file in \
    "${SCRIPT}" \
    "${SEQUENCE_ROOT}/${AA_INPUT}" \
    "${SEQUENCE_ROOT}/${AB_INPUT}"; do
    [[ -f "${required_file}" ]] || { echo "Required file not found: ${required_file}" >&2; exit 1; }
done

conda activate "${HD_GENE_PREDICTION_ENV}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1

cd "${PROJECT_ROOT}"

echo "Stage: assign unique FASTA IDs"
echo "Scope: curated predicted Schizophyllum commune proteins only"
echo "Conda environment: ${HD_GENE_PREDICTION_ENV}"
echo "Python executable: $(command -v python)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"

python "${SCRIPT}" \
    --root "${SEQUENCE_ROOT}" \
    --pair "${AA_INPUT}" "${AA_INPUT}" \
    --pair "${AB_INPUT}" "${AB_INPUT}" \
    --manifest "fasta_header_hash_manifest.tsv" \
    --summary "fasta_header_hash_summary.json" \
    --archive-dir "header_hash_archive" \
    --digest-bytes 16 \
    --line-width 80 \
    --in-place \
    --overwrite

echo "Completed: $(date --iso-8601=seconds)"
