#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-dgx-1-p100x8
#SBATCH --gres=gpu:1
#SBATCH --job-name=af3_data_pipeline
#SBATCH --cpus-per-task=50
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/af3/af3_data_pipeline_%j.out

set -Eeuo pipefail

# This LRZ DGX allocation is used for its working Pyxis/Enroot integration.
# AF3 inference remains disabled; the 32 CPUs serve four concurrent --cpu 8
# database searches. The allocated legacy P100 is not used for prediction.
if [[ $# -ne 0 ]]; then
    echo "ERROR: run_data_pipeline.sh accepts no arguments." >&2
    exit 2
fi

readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${REPO_ROOT}/configs/af3/stage_yamls/01_data_pipeline.yaml"
readonly RUNNER="${REPO_ROOT}/scripts/af3/01_data_pipeline/run_data_pipeline.py"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

[[ -f "${CONFIG_PATH}" ]] || die "configuration file not found: ${CONFIG_PATH}"
[[ -f "${RUNNER}" ]] || die "data-pipeline runner not found: ${RUNNER}"
command -v python3 >/dev/null 2>&1 || die "python3 is unavailable"
python3 -c 'import yaml' >/dev/null 2>&1 || die "PyYAML is unavailable to python3"

cd "${REPO_ROOT}"
python3 "${RUNNER}" --config "${CONFIG_PATH}"
