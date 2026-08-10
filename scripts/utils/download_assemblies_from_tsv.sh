#!/bin/bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=3
#SBATCH --time=02:00:00
#SBATCH --mem-per-cpu=4096mb
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=your@email.address
#SBATCH -J download_assemblies

# Stop on errors, undefined variables, and failed commands in pipelines.
set -euo pipefail

source "src/configuration/env.sh"
conda activate base


# User-editable input and output paths.
# Change these two variables to reuse this script with another TSV or output directory.
INPUT_TSV="configs/download_assemblies/chu_assemblies.tsv"
OUTDIR="data/assemblies/chu_assemblies"


# Optional module-loading section.
# Add module commands here if your cluster requires them, for example:
# module load miniconda3
# module load ncbi-datasets-cli

# Activate the conda environment that contains Python and the NCBI Datasets CLI.
# Change "mat_extract" here if you use a different environment name.

# Run the assembly downloader.
python3 src/utils/download_assemblies_from_tsv.py \
  --input-tsv "$INPUT_TSV" \
  --outdir "$OUTDIR" \
  --cleanup 
