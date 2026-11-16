#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --job-name=hdockking_setup
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/hdockking_setup_%j.out

set -Eeuo pipefail
readonly REPO_ROOT="${HDOCKKING_REPO_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly ENV_NAME="${HDOCKKING_ENV:-hdockking}"
trap 'status=$?; echo "end_timestamp=$(date --iso-8601=seconds) exit_status=${status}"' EXIT
echo "stage=setup_environment timestamp=$(date --iso-8601=seconds) host=$(hostname) job=${SLURM_JOB_ID:-local}"
source "${REPO_ROOT}/scripts/configuration/env.sh"
cd "${REPO_ROOT}"

environment_healthy() {
    conda run --no-capture-output --name "${ENV_NAME}" python - <<'PY'
import keyword
import shutil

from haddock.modules.scoring.prodigyprotein import HaddockModule

if not keyword.iskeyword("for"):
    raise RuntimeError("Python standard library is corrupted: keyword.iskeyword is unavailable")
if shutil.which("haddock3") is None:
    raise RuntimeError("haddock3 executable is unavailable")
HaddockModule.confirm_installation()
PY
}

# Create the dedicated named environment when absent. If an existing runtime
# cannot even pass the lightweight import/install check, rebuild it instead of
# allowing every element of a large array to fail independently. A fresh
# package cache prevents a damaged shared Conda cache from contaminating the
# replacement environment.
if conda activate "${ENV_NAME}" 2>/dev/null && environment_healthy; then
    echo "environment_preflight=ok action=update"
else
    conda deactivate 2>/dev/null || true
    if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
        echo "environment_preflight=failed action=rebuild"
        conda env remove --name "${ENV_NAME}" --yes
    else
        echo "environment_preflight=missing action=create"
    fi
    readonly REBUILD_PKGS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hdockking_conda_pkgs.XXXXXX")"
    export CONDA_PKGS_DIRS="${REBUILD_PKGS_DIR}"
    conda env create --solver libmamba --name "${ENV_NAME}" --file scripts/docking/hdockking/environment/environment.yml
    conda activate "${ENV_NAME}"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install --disable-pip-version-check --no-cache-dir -r scripts/docking/hdockking/environment/requirements.txt
python -m pip check
python -m pip freeze > "${CONDA_PREFIX}/installed_packages.txt"
conda list --explicit > "${CONDA_PREFIX}/conda_explicit.txt"
environment_healthy
haddock3 --version
python - <<'PY'
import importlib.metadata
from haddock.modules.scoring.prodigyprotein import HaddockModule
HaddockModule.confirm_installation()
for name in ['haddock3', 'prodigy-prot', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib']:
    print(f'{name}={importlib.metadata.version(name)}')
PY
python -m pytest -q tests/test_hdockking_pipeline.py tests/test_hdockking_launcher.py
