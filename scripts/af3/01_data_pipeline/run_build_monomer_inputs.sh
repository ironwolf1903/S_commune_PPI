#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=af3_build_inputs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/af3_build_inputs_%j.out

set -Eeuo pipefail

if [[ $# -ne 0 ]]; then
    echo "ERROR: run_build_monomer_inputs.sh accepts no arguments." >&2
    exit 2
fi

readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${REPO_ROOT}/configs/af3/stage_yamls/01_build_inputs.yaml"
readonly RUNNER="${REPO_ROOT}/scripts/af3/01_data_pipeline/build_monomer_inputs.py"
readonly ENV_FILE="${REPO_ROOT}/scripts/configuration/env.sh"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

for required_file in "${CONFIG_PATH}" "${RUNNER}" "${ENV_FILE}"; do
    [[ -f "${required_file}" ]] || die "required file not found: ${required_file}"
done

# shellcheck source=/dev/null
source "${ENV_FILE}"
: "${ScPPIenv:?ScPPIenv is not configured by ${ENV_FILE}}"
declare -F conda >/dev/null 2>&1 || die "Conda was not initialized by ${ENV_FILE}"
conda activate "${ScPPIenv}"
command -v python >/dev/null 2>&1 || die "Python is unavailable in ${ScPPIenv}"
python -c 'import yaml' >/dev/null 2>&1 || die "PyYAML is unavailable in ${ScPPIenv}"

cd "${REPO_ROOT}"
echo "stage=build_inputs"
echo "start_timestamp=$(date --iso-8601=seconds)"
echo "host=$(hostname)"
echo "slurm_job_id=${SLURM_JOB_ID:-not_running_under_slurm}"
echo "cpus=${SLURM_CPUS_PER_TASK:-unknown}"
echo "config_path=${CONFIG_PATH}"
echo "runner=${RUNNER}"

python "${RUNNER}" --config "${CONFIG_PATH}"
