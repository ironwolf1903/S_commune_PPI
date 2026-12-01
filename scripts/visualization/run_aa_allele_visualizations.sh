#!/usr/bin/env bash
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=aa_allele_visuals
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=SLURM/embeddings/aa_allele_visuals_%j.out
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--msa-only" && "$1" != "--residues-only" ) ]]; then
    echo "Usage: sbatch $0 [--msa-only|--residues-only]" >&2
    exit 2
fi
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
conda activate "${EMBEDDINGS_ANALYSIS_ENV}"
cd "${PROJECT_ROOT}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [[ "${1:-}" != "--residues-only" ]]; then
python scripts/visualization/render_aa_pre_hd_all_grouped.py \
    --pre-hd-fasta data/embeddings/prott5/Schizophyllum_commune/predicted/full_context_matAa/slices/pre_homeodomain/sequences.faa \
    --output-dir data/visualizations/alleles/matAa/msa \
    --threads "${SLURM_CPUS_PER_TASK:-4}"
fi
if [[ "${1:-}" != "--msa-only" ]]; then
    python scripts/visualization/plot_aa_residue_embeddings.py
fi
