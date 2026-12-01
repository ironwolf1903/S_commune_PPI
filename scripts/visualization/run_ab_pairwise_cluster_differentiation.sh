#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=lrz
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=ab_pairwise_blind
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/embeddings/ab_pairwise_qc_%j.out

set -euo pipefail

REPO="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
PYTHON="/dss/dsshome1/04/ra28fib/miniconda3/envs/ScPPIenv/bin/python"
SCOPE="${1:-pre_homeodomain}"
case "${SCOPE}" in
  full_length|pre_homeodomain) ;;
  *) echo "Usage: sbatch $0 [full_length|pre_homeodomain] [global|local]" >&2; exit 2 ;;
esac
if [[ -n "${2:-}" ]]; then
  ALIGNMENT_MODE="$2"
elif [[ "${SCOPE}" == "pre_homeodomain" ]]; then
  ALIGNMENT_MODE="local"
else
  ALIGNMENT_MODE="global"
fi
case "${ALIGNMENT_MODE}" in
  global|local) ;;
  *) echo "Usage: sbatch $0 [full_length|pre_homeodomain] [global|local]" >&2; exit 2 ;;
esac

if [[ "${SCOPE}" == "full_length" && "${ALIGNMENT_MODE}" == "global" ]]; then
  OUTPUT_NAME="pairwise_full_length"
else
  OUTPUT_NAME="pairwise_${SCOPE}_${ALIGNMENT_MODE}"
fi
mkdir -p "${REPO}/SLURM/embeddings"

exec "${PYTHON}" "${REPO}/scripts/visualization/pairwise_cluster_differentiation.py" \
  --predicted-fasta "${REPO}/data/sequences/predicted/Schizophyllum_commune/matAb/mat_Ab.curated.faa" \
  --reference-fasta "${REPO}/data/sequences/reference/Schizophyllum_commune/matAb/mat_Ab_reference.faa" \
  --sequence-scope "${SCOPE}" \
  --alignment-mode "${ALIGNMENT_MODE}" \
  --predicted-pre-hd-fasta "${REPO}/data/embeddings/prott5/Schizophyllum_commune/predicted/full_context_matAb/slices/pre_homeodomain/sequences.faa" \
  --reference-pre-hd-fasta "${REPO}/data/embeddings/prott5/Schizophyllum_commune/reference/full_context_matAb/slices/pre_homeodomain/sequences.faa" \
  --output-dir "${REPO}/data/visualizations/sequences/matAb/${OUTPUT_NAME}" \
  --hd-types AbHD1 AbHD2 \
  --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --overwrite
