#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=ab_mmseqs_audit
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/embeddings/ab_mmseqs_merge_audit_%j.out

set -euo pipefail

REPO="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
PYTHON="/dss/dsshome1/04/ra28fib/miniconda3/envs/embeddings-analysis/bin/python"
MMSEQS="/dss/dsshome1/04/ra28fib/miniconda3/envs/hd-reference-expansion-v2/bin/mmseqs"

mkdir -p "${REPO}/SLURM/embeddings"
exec "${PYTHON}" "${REPO}/scripts/clustering/mmseqs_hdbscan_merge_audit.py" \
  --mmseqs "${MMSEQS}" \
  --hd-types AbHD1 AbHD2 \
  --min-identity 0.95 \
  --min-shorter-coverage 0.95 \
  --min-linked-members-per-side 2 \
  --min-linked-fraction-per-side 0.20 \
  --prefilter-mode 2 \
  --threads "${SLURM_CPUS_PER_TASK:-8}" \
  --overwrite \
  "$@"
