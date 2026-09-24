#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=af3_to_pdb
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/pdb_conversion_%j.out

set -Eeuo pipefail

# CPU-only format conversion. Configuration and paths are fixed for auditable
# no-argument submission from the repository root.
if [[ $# -ne 0 ]]; then
    echo "ERROR: run_pdb_conversion.sh accepts no arguments." >&2
    exit 2
fi

readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${REPO_ROOT}/configs/structure_annotation.yaml"
readonly CONVERTER="${REPO_ROOT}/scripts/structure_annotation/pdb_conversion/convert_af3_to_pdb.py"
readonly ENV_FILE="${REPO_ROOT}/scripts/configuration/env.sh"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

for required_file in "${CONFIG_PATH}" "${CONVERTER}" "${ENV_FILE}"; do
    [[ -f "${required_file}" ]] || die "required file not found: ${required_file}"
done

# shellcheck source=/dev/null
source "${ENV_FILE}"
: "${ScPPIenv:?ScPPIenv is not configured by ${ENV_FILE}}"
declare -F conda >/dev/null 2>&1 || die "Conda was not initialized by ${ENV_FILE}"
conda activate "${ScPPIenv}"

command -v python >/dev/null 2>&1 || die "Python is unavailable in ${ScPPIenv}"
python -c 'import Bio.PDB, yaml' >/dev/null 2>&1 || die \
    "Biopython and PyYAML are required in ${ScPPIenv}"

cd "${REPO_ROOT}"

echo "stage=pdb_conversion"
echo "start_timestamp=$(date --iso-8601=seconds)"
echo "hostname=$(hostname)"
echo "slurm_job_id=${SLURM_JOB_ID:-not_running_under_slurm}"
echo "allocated_cpus=${SLURM_CPUS_PER_TASK:-unknown}"
echo "config_path=${CONFIG_PATH}"
echo "conda_environment=${CONDA_DEFAULT_ENV:-unknown}"
echo "python_executable=$(command -v python)"
echo "python_version=$(python --version 2>&1)"

set +e
python scripts/structure_annotation/pdb_conversion/convert_af3_to_pdb.py \
    --config "${CONFIG_PATH}"
status=$?
set -e

echo "end_timestamp=$(date --iso-8601=seconds)"
echo "exit_status=${status}"
exit "${status}"
