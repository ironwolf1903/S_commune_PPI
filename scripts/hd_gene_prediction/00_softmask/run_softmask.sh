#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH -J hd_softmask
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/gene_prediction/%x_%j.out
#SBATCH --error=SLURM/gene_prediction/%x_%j.err
set -euo pipefail
source /dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh
conda activate "${HD_GENE_PREDICTION_ENV}"
source "${PROJECT_ROOT}/scripts/hd_gene_prediction/slurm_common.sh"
cd "${PROJECT_ROOT}"
CONFIG="${PROJECT_ROOT}/configs/hd_gene_prediction/stage_yamls/softmask.yaml"
export HD_STAGE=00_softmask
export HD_OUTPUT_DIRECTORY="${PROJECT_ROOT}/data/hd_gene_prediction/00_softmask"
export HD_STAGE_MANIFEST="${HD_OUTPUT_DIRECTORY}/manifest.json"
export HD_PIPELINE_LOG="${HD_OUTPUT_DIRECTORY}/logs/run_${SLURM_JOB_ID:-interactive}.log"
hd_job_start "${HD_STAGE}" "${CONFIG}" "${HD_STAGE_MANIFEST}" "Original regions and PI RepeatMasker annotations" "${HD_OUTPUT_DIRECTORY}"
hd_install_exit_trap
hd_require_file "${CONFIG}" Configuration
hd_run python "${PROJECT_ROOT}/scripts/hd_gene_prediction/00_softmask/prepare_softmask.py" --config "${CONFIG}" "$@"
