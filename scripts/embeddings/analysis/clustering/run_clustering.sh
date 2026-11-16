#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=embedding_cluster
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/embeddings/embedding_clustering_%j.out

set -euo pipefail
# Compatibility shortcut: pooled clustering stage only; extra CLI options pass through.
# Slurm runs a spooled copy: BASH_SOURCE does not identify the repository.
ANALYSIS_DIR="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/embeddings/analysis"
exec bash "${ANALYSIS_DIR}/orchestration/run_analysis.sh" --stage cluster "$@"
