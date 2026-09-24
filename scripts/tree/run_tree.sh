#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --job-name=hd_tree
#SBATCH --cpus-per-task=20
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/tree/tree_%j.out

set -euo pipefail

# CPU-only MAFFT + IQ-TREE stage. All runtime settings live in tree.yaml.
if [[ $# -ne 0 ]]; then
    echo "run_tree.sh accepts no arguments." >&2
    exit 2
fi

ENV_FILE="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI/scripts/configuration/env.sh"
if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Required environment file not found: ${ENV_FILE}" >&2
    exit 1
fi

# shellcheck source=/dev/null
source "${ENV_FILE}"

: "${PROJECT_ROOT:?PROJECT_ROOT is not set by ${ENV_FILE}}"
: "${CONDA_ROOT:?CONDA_ROOT is not set by ${ENV_FILE}}"

CONFIG_PATH="${PROJECT_ROOT}/configs/tree/tree.yaml"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/tree/build_tree.py"
for required_file in "${CONFIG_PATH}" "${PYTHON_SCRIPT}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Required file not found: ${required_file}" >&2
        exit 1
    fi
done

conda activate iqtree

if ! command -v python >/dev/null 2>&1; then
    echo "ERROR: Python not found after activating iqtree" >&2
    exit 1
fi
if ! python -c 'import yaml' >/dev/null 2>&1; then
    echo "ERROR: PyYAML not available; install pyyaml in iqtree environment" >&2
    exit 1
fi
if ! command -v mafft >/dev/null 2>&1; then
    echo "ERROR: MAFFT not found in iqtree environment" >&2
    exit 1
fi
if command -v iqtree2 >/dev/null 2>&1; then
    IQTREE_BIN="$(command -v iqtree2)"
elif command -v iqtree >/dev/null 2>&1; then
    IQTREE_BIN="$(command -v iqtree)"
else
    echo "ERROR: IQ-TREE not found in iqtree environment" >&2
    exit 1
fi

cd "${PROJECT_ROOT}"

echo "Stage: tree"
echo "Started: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Slurm job ID: ${SLURM_JOB_ID:-not_running_under_slurm}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Conda environment: ${CONDA_DEFAULT_ENV:-unknown}"
echo "Python: $(command -v python)"
python --version
echo "MAFFT: $(command -v mafft)"
mafft --version
echo "IQ-TREE: ${IQTREE_BIN}"
"${IQTREE_BIN}" --version
echo "Configuration: ${CONFIG_PATH}"

python scripts/tree/build_tree.py --config "${CONFIG_PATH}"

echo "Completed: $(date --iso-8601=seconds)"
