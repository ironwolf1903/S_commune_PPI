#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu
#SBATCH --job-name=setup_pesto_env
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --output=SLURM/setup_pesto_env_%j.out

set -Eeuo pipefail

# PeSTo environment setup. Conda installs the scientific stack, then pip
# installs a matched CUDA stack without asking Conda to link the large GPU
# packages in the same transaction.
readonly REPO_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
readonly CONDA_ROOT="/dss/dsshome1/04/ra28fib/miniconda3"
readonly ENV_DIR="${CONDA_ROOT}/envs/pesto"
readonly ENV_FILE="${REPO_ROOT}/scripts/structure_annotation/pesto/environment.yml"

trap 'status=$?; echo "end_timestamp=$(date --iso-8601=seconds) exit_status=${status}"' EXIT
echo "stage=setup_pesto_environment start_timestamp=$(date --iso-8601=seconds)"
echo "hostname=$(hostname) slurm_job_id=${SLURM_JOB_ID:-local}"
echo "environment_file=${ENV_FILE}"

# shellcheck source=/dev/null
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -Fxq pesto; then
    conda env remove --name pesto --yes
elif [[ -d "${ENV_DIR}" ]]; then
    # A killed Conda transaction can leave a directory without conda-meta/history.
    [[ ! -f "${ENV_DIR}/conda-meta/history" ]] || {
        echo "ERROR: refusing to remove an unregistered but valid-looking environment: ${ENV_DIR}" >&2
        exit 2
    }
    rm -rf -- "${ENV_DIR}"
fi

conda env create --solver libmamba --file "${ENV_FILE}"
conda activate pesto

python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu118 \
    torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

python - <<'PY'
import Bio
import gemmi
import h5py
import matplotlib
import numpy
import pandas
import scipy
import sklearn
import tensorboard
import torch
import torchaudio
import torchvision
import yaml

assert torch.version.cuda == "11.8", torch.version.cuda
assert int(numpy.__version__.split(".", 1)[0]) < 2, numpy.__version__
print(f"python_environment_ok torch={torch.__version__} cuda_runtime={torch.version.cuda}")
print(f"cuda_available_on_setup_node={torch.cuda.is_available()}")
print(f"numpy={numpy.__version__} biopython={Bio.__version__} gemmi={gemmi.__version__}")
PY

mafft --version
