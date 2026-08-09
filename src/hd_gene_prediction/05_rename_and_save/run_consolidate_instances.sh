#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=hd_consolidate
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM_outs/hd_consolidate_%j.out

set -euo pipefail

source "/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/src/configuration/env.sh"
conda activate
python "${PROJECT_ROOT}/src/hd_gene_prediction/05_rename_and_save/consolidate_instances.py" \
  --config "${PROJECT_ROOT}/configs/hd_gene_prediction/consolidate_instances.yaml"
