#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=colabdock_setup
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
set -Eeuo pipefail
readonly REPO_ROOT="${SCOMMUNE_PPI_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly ENV_NAME="${COLABDOCK_ENV:-scommune-colabdock}"
readonly COLABDOCK_COMMIT="b5f86c3c2d3425fcacb6d1cbf16fffd9eee79dff"
source "${REPO_ROOT}/scripts/configuration/env.sh"
if ! conda activate "${ENV_NAME}" 2>/dev/null; then
    conda env create --solver libmamba --name "${ENV_NAME}" \
        --file "${REPO_ROOT}/scripts/docking/colabdock/environment/environment.yml"
    conda activate "${ENV_NAME}"
fi
conda env update --solver libmamba --name "${ENV_NAME}" \
    --file "${REPO_ROOT}/scripts/docking/colabdock/environment/environment.yml"
python -m pip install --disable-pip-version-check --no-cache-dir \
    'jax==0.3.8' \
    'https://storage.googleapis.com/jax-releases/cuda11/jaxlib-0.3.8+cuda11.cudnn805-cp39-none-manylinux2014_x86_64.whl'
python -m pip install --disable-pip-version-check --no-cache-dir \
    -r "${REPO_ROOT}/scripts/docking/colabdock/environment/requirements.txt"
mkdir -p "${CONDA_PREFIX}/opt"
if [[ ! -d "${CONDA_PREFIX}/opt/ColabDock/.git" ]]; then
    git clone https://github.com/JeffSHF/ColabDock.git "${CONDA_PREFIX}/opt/ColabDock"
fi
git -C "${CONDA_PREFIX}/opt/ColabDock" fetch --tags origin
git -C "${CONDA_PREFIX}/opt/ColabDock" checkout --detach "${COLABDOCK_COMMIT}"
python "${REPO_ROOT}/scripts/docking/colabdock/environment/patch_colabdock.py" \
    "${CONDA_PREFIX}/opt/ColabDock"
python -m pip check
command -v ptxas
ptxas --version
cd "${REPO_ROOT}"
python -m scripts.docking.colabdock validate \
    --config "${REPO_ROOT}/configs/docking/colabdock/pipeline.yaml"
python -m pip freeze > "${CONDA_PREFIX}/installed_packages.txt"
conda list --explicit > "${CONDA_PREFIX}/conda_explicit.txt"
echo "environment=${ENV_NAME} prefix=${CONDA_PREFIX} colabdock_commit=${COLABDOCK_COMMIT}"
