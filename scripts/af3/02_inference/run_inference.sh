#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-dgx-a100-80x8
#SBATCH --job-name=af3_inference
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/af3/af3_inference_%j.out

set -Eeuo pipefail

if [[ $# -ne 0 ]]; then
    echo "ERROR: run_inference.sh accepts no arguments." >&2
    exit 2
fi

readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${REPO_ROOT}/configs/af3/stage_yamls/02_inference.yaml"
readonly RUNNER="${REPO_ROOT}/scripts/af3/02_inference/run_inference.py"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

[[ -f "${CONFIG_PATH}" ]] || die "configuration file not found: ${CONFIG_PATH}"
[[ -f "${RUNNER}" ]] || die "inference runner not found: ${RUNNER}"
command -v python3 >/dev/null 2>&1 || die "python3 is unavailable"
python3 -c 'import yaml' >/dev/null 2>&1 || die "PyYAML is unavailable to python3"

cd "${REPO_ROOT}"
python3 "${RUNNER}" --config "${CONFIG_PATH}"
