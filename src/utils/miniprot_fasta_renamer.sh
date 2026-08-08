#!/bin/bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=4763mb
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=your@email.address
#SBATCH -J miniprot_fasta_renamer

set -euo pipefail

cd /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI

conda activate name.of.environment

INPUT_FASTA="path/to/input.faa"
OUTPUT_FASTA="path/to/output.renamed.faa"

python src/miniprot/miniprot_fasta_renamer.py \
  --input-fasta "$INPUT_FASTA" \
  --output-fasta "$OUTPUT_FASTA" \
  --overwrite \
  --write-report
