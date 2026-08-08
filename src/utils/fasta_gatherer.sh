#!/bin/bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --mem-per-cpu=4763mb
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=your@email.address
#SBATCH -J fasta_gatherer

conda init 
conda activate base

set -euo pipefail

# Edit these paths before submitting if needed.
cd /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI
FOLDERS_FILE="configs/fasta_gatherer/fastas_to_gather.txt"
OUTPUT_DIR="data/raw/hd_genes_predicted"


python src/utils/fasta_gatherer.py \
  --folders-file "$FOLDERS_FILE" \
  --output-dir "$OUTPUT_DIR" \
  --write-report \
  --write-log \
  --overwrite
