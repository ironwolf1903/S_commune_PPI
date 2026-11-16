#!/usr/bin/env bash
# ABI-matched optional kernels; never silently upgrade the folding PyTorch pin.
set -Eeuo pipefail
PIPELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${PIPELINE_DIR}/../configuration/env.sh"
OPT_PYTHON="${CONDA_ROOT}/envs/${ESMFOLD2_ENV}/bin/python"
"${OPT_PYTHON}" -c 'import sys,torch; assert sys.version_info[:2] == (3,12); assert torch.__version__.split("+")[0] == "2.11.0"; assert torch.version.cuda == "13.0"'
WHEELS=https://github.com/evolutionaryscale/wheels/releases/download/py312-pt211-cu13-sm80-90
"${OPT_PYTHON}" -m pip install --no-deps \
    "${WHEELS}/flash_attn-2.7.4.post1-cp312-cp312-linux_x86_64.whl"
"${OPT_PYTHON}" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 'xformers==0.0.35'
"${OPT_PYTHON}" -c 'import torch; assert torch.__version__.split("+")[0] == "2.11.0"; assert torch.version.cuda == "13.0"'
export LD_LIBRARY_PATH="${CONDA_ROOT}/envs/${ESMFOLD2_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
"${OPT_PYTHON}" -m pip check
"${OPT_PYTHON}" "${PIPELINE_DIR}/installation.py" --record
echo 'Submit validate_and_resubmit.sh to test GPU kernels and launch predictions.'
