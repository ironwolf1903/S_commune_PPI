#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --job-name=hdockking_smoke
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hdockking_smoke_%j.out
set -Eeuo pipefail
readonly REPO_ROOT="${HDOCKKING_REPO_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
trap 'status=$?; echo "end_timestamp=$(date --iso-8601=seconds) exit_status=${status}"' EXIT
source "${REPO_ROOT}/scripts/configuration/env.sh"
conda activate "${HDOCKKING_ENV:-hdockking}"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/hdockking_smoke_${SLURM_JOB_ID:-local}"
mkdir -p "${MPLCONFIGDIR}"
echo "stage=real_smoke_test timestamp=$(date --iso-8601=seconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
python -m scripts.docking.hdockking.tools.smoke --config "${1:-configs/docking/hdockking/pipeline.yaml}" "${@:2}"
