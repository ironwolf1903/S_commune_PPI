#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=dssp_annotation
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/dssp_%j.out

set -Eeuo pipefail

# CPU-only secondary-structure annotation. It deliberately does not invoke the
# preceding conversion stage.
if [[ $# -ne 0 ]]; then
    echo "ERROR: run_dssp.sh accepts no arguments." >&2
    exit 2
fi

readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONFIG_PATH="${REPO_ROOT}/configs/structure_annotation.yaml"
readonly DSSP_RUNNER="${REPO_ROOT}/scripts/structure_annotation/dssp/run_dssp.py"
readonly ENV_FILE="${REPO_ROOT}/scripts/configuration/env.sh"
readonly DSSP_ENV="dssp"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

for required_file in "${CONFIG_PATH}" "${DSSP_RUNNER}" "${ENV_FILE}"; do
    [[ -f "${required_file}" ]] || die "required file not found: ${required_file}"
done

# shellcheck source=/dev/null
source "${ENV_FILE}"
declare -F conda >/dev/null 2>&1 || die "Conda was not initialized by ${ENV_FILE}"
conda activate "${DSSP_ENV}"

command -v python >/dev/null 2>&1 || die "Python is unavailable in ${DSSP_ENV}"
python -c 'import Bio.PDB, yaml' >/dev/null 2>&1 || die \
    "Biopython and PyYAML are required in ${DSSP_ENV}"
command -v mkdssp >/dev/null 2>&1 || die "mkdssp is unavailable in ${DSSP_ENV}"
mkdssp --help >/dev/null 2>&1 || die "mkdssp --help failed in ${DSSP_ENV}"

cd "${REPO_ROOT}"
readonly PDB_OUTPUT_DIR="$(
    python "${DSSP_RUNNER}" --config "${CONFIG_PATH}" \
        --get-config paths.pdb_output_dir
)"
[[ -d "${PDB_OUTPUT_DIR}" ]] || die \
    "PDB conversion output directory is absent: ${PDB_OUTPUT_DIR}"
find "${PDB_OUTPUT_DIR}" -maxdepth 1 -type f -name '*.pdb' -size +0c -print -quit \
    | grep -q . || die \
    "no standardized PDB files found; complete PDB conversion first: ${PDB_OUTPUT_DIR}"

echo "stage=dssp"
echo "start_timestamp=$(date --iso-8601=seconds)"
echo "hostname=$(hostname)"
echo "slurm_job_id=${SLURM_JOB_ID:-not_running_under_slurm}"
echo "allocated_cpus=${SLURM_CPUS_PER_TASK:-unknown}"
echo "config_path=${CONFIG_PATH}"
echo "conda_environment=${CONDA_DEFAULT_ENV:-unknown}"
echo "python_executable=$(command -v python)"
echo "python_version=$(python --version 2>&1)"
echo "mkdssp_executable=$(command -v mkdssp)"
echo "mkdssp_version=$(mkdssp --version 2>&1)"
echo "pdb_input_directory=${PDB_OUTPUT_DIR}"

set +e
python scripts/structure_annotation/dssp/run_dssp.py \
    --config "${CONFIG_PATH}"
status=$?
set -e

echo "end_timestamp=$(date --iso-8601=seconds)"
echo "exit_status=${status}"
exit "${status}"
