#!/usr/bin/env bash
# ABI-matched optional kernels; never silently upgrade the folding PyTorch pin.
set -Eeuo pipefail
PIPELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${PIPELINE_DIR}/../../configuration/env.sh"
OPT_PYTHON="${CONDA_ROOT}/envs/${ESMFOLD2_ENV}/bin/python"
"${OPT_PYTHON}" -c 'import sys,torch; assert sys.version_info[:2] == (3,12); assert torch.__version__.split("+")[0] == "2.11.0"; assert torch.version.cuda == "13.0"'
WHEELS=https://github.com/evolutionaryscale/wheels/releases/download/py312-pt211-cu13-sm80-90
export LD_LIBRARY_PATH="${CONDA_ROOT}/envs/${ESMFOLD2_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if [[ "${1:-}" == "--transformer-engine" && $# -eq 1 ]]; then
    version=2.15.0
    project="$(cd -- "${PIPELINE_DIR}/../../.." && pwd)"
    runtime="${project}/data/esmfold2/model/transformer_engine_runtime"
    destination="${runtime}/${version}"
    mkdir -p "${runtime}"
    exec 9>"${runtime}/.install.lock"
    flock 9
    # Build the add-on in a sibling staging directory. Existing predictions
    # may still be importing from the active runtime.
    staging="$(mktemp -d "${runtime}/.staging.XXXXXXXX")"
    trap 'rm -rf -- "${staging}"' EXIT
    if [[ -e "${destination}/runtime.json" ]]; then
        staging_runtime="${destination}"
    else
        staging_runtime="${staging}"
        "${OPT_PYTHON}" -m pip install --disable-pip-version-check --no-cache-dir --no-deps \
            --target "${staging_runtime}" \
            "transformer-engine==${version}" "transformer-engine-cu13==${version}" \
            "${WHEELS}/transformer_engine_torch-2.15.0-cp312-cp312-linux_x86_64.whl#sha256=b8ad3d9a8b53040b2ba6310d782f1780e2cccbd98f00d228e8e04375d5c99f73" \
            'nvidia-cublas==13.2.2.2' \
            'pydantic==2.14.4' 'pydantic-core==2.50.5' 'typing-inspection==0.4.5' 'annotated-types==0.8.0' \
            'importlib-metadata==10.2.0' 'zipp==4.1.2' 'lazy-importer==0.1.0' \
            'onnx==1.23.2' 'onnxscript==0.7.2' 'onnx-ir==1.1.0' \
            'protobuf==7.36.2' 'ml-dtypes==0.7.0' 'nvdlfw-inspect==0.2.2'
    fi
    PYTHONNOUSERSITE=1 PYTHONPATH="${staging_runtime}" \
        LD_LIBRARY_PATH="${staging_runtime}/nvidia/cu13/lib:${LD_LIBRARY_PATH}" \
        "${OPT_PYTHON}" - "${staging_runtime}" "${version}" <<'CHECK'
from importlib.metadata import distributions
import json
from pathlib import Path
import sys

import torch
import transformer_engine.pytorch as te
from esm.models.esmc import kernels

root, expected = Path(sys.argv[1]), sys.argv[2]
packages = {dist.metadata["Name"].lower().replace("_", "-"): dist.version
            for dist in distributions(path=[str(root)])}
assert all(packages[name] == expected for name in
           ("transformer-engine", "transformer-engine-cu13", "transformer-engine-torch"))
assert torch.__version__ == "2.11.0+cu130" and torch.version.cuda == "13.0"
assert kernels.TE_INSTALLED and kernels.te is te
assert packages["nvidia-cublas"] == "13.2.2.2"
record = root / "runtime.json"
payload = json.dumps(packages, indent=2, sort_keys=True) + "\n"
if not record.exists() or record.read_text() != payload:
    record.write_text(payload)
print(f"Transformer Engine {expected} import passed with cuBLAS {packages['nvidia-cublas']}.")
CHECK
    if [[ "${staging_runtime}" == "${staging}" ]]; then
        if [[ -e "${destination}" ]]; then
            mv -- "${destination}" "${destination}.previous.$(date -u +%Y%m%dT%H%M%S%N)"
        fi
        mv -- "${staging}" "${destination}"
    fi
    exit
fi
[[ $# -eq 0 ]] || { echo "Usage: $0 [--transformer-engine]" >&2; exit 2; }
"${OPT_PYTHON}" -m pip install --no-deps \
    "${WHEELS}/flash_attn-2.7.4.post1-cp312-cp312-linux_x86_64.whl"
"${OPT_PYTHON}" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 'xformers==0.0.35'
"${OPT_PYTHON}" -c 'import torch; assert torch.__version__.split("+")[0] == "2.11.0"; assert torch.version.cuda == "13.0"'
"${OPT_PYTHON}" -m pip check
"${OPT_PYTHON}" "${PIPELINE_DIR}/installation.py" --record
echo 'Submit scripts/esmfold2/preparation/validate_and_resubmit.sh to test GPU kernels and launch predictions.'
