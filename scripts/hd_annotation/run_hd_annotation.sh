#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-hpe-p100x4,lrz-dgx-1-v100x8,lrz-dgx-1-p100x8
#SBATCH --job-name=hd_annotation
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hd_annotation/hd_annotation_%j.out

set -euo pipefail

# -----------------------------------------------------------------------------
# Editable run configuration. Change these paths once, then submit this script
# with: sbatch run_hd_annotation.sh
# -----------------------------------------------------------------------------
PROJECT_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
CONFIG="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/configs/hd_annotation/hd_annotation_hpc.yaml"
# -----------------------------------------------------------------------------

if [[ "$#" -ne 0 ]]; then
    echo "ERROR: This launcher accepts no arguments. Run: sbatch run_hd_annotation.sh" >&2
    exit 2
fi
if [[ ! -d "$PROJECT_ROOT" ]]; then
    echo "ERROR: Project directory does not exist: $PROJECT_ROOT" >&2
    exit 1
fi
if [[ ! -f "$ENV_FILE" ]]; then
    echo "ERROR: Environment setup file does not exist: $ENV_FILE" >&2
    exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: HD annotation YAML does not exist: $CONFIG" >&2
    exit 1
fi

# shellcheck source=/dev/null
source "$ENV_FILE"

if [[ -z "${ScPPIenv:-}" ]]; then
    echo "ERROR: ScPPIenv was not exported by $ENV_FILE" >&2
    exit 1
fi


# env.sh currently initializes the repository's Conda installation. Retain a
# fallback for deployments where it exports paths without defining `conda`.
if ! declare -F conda >/dev/null 2>&1; then
    if ! command -v conda >/dev/null 2>&1; then
        echo "ERROR: conda is unavailable after sourcing $ENV_FILE" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "$ScPPIenv"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

cd "$PROJECT_ROOT"

echo "Date: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Slurm job ID: ${SLURM_JOB_ID:-local}"
echo "Slurm CPUs: ${SLURM_CPUS_PER_TASK:-unset}"
echo "Project root: $PROJECT_ROOT"
echo "Config: $CONFIG"
echo "Environment: $ScPPIenv"
echo "Python executable: $(command -v python)"
echo "Python version: $(python --version 2>&1)"
echo "hmmsearch on PATH: $(command -v hmmsearch || echo 'not on PATH; YAML uses an absolute path')"
echo "MobiDB-lite executable: $(command -v mobidb_lite || echo 'not on PATH')"
echo "DeepLoc2 executable: $(command -v deeploc2 || echo 'not on PATH')"

if ! python -c "import scripts.hd_annotation"; then
    echo "ERROR: Python cannot import scripts.hd_annotation from $PROJECT_ROOT" >&2
    exit 1
fi

python -m scripts.hd_annotation run \
    --config "$CONFIG" 
    

echo "HD annotation pipeline completed successfully."
