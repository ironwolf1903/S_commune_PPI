#!/usr/bin/env bash
# Install ESMFold2 into the project's named Conda environment. Model assets stay
# under data/esmfold2/model; no Python environment is created there.
set -Eeuo pipefail
PIPELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${PIPELINE_DIR}/../../.." && pwd)"
# shellcheck source=/dev/null
source "${PROJECT_ROOT}/scripts/configuration/env.sh"
RUNTIME="${PROJECT_ROOT}/data/esmfold2/model"
ESM_COMMIT=43b4548b86762edfa747b07d5f440aad3c33acee
MODEL_REVISION=69869f737beffec5294845ede23db5fc0b4f509e
mkdir -p "${RUNTIME}"
export HF_HOME="${RUNTIME}/hf_cache"
export PYTHONNOUSERSITE=1
CONDA_EXE="${CONDA_ROOT}/bin/conda"
ENV_NAME="${ESMFOLD2_ENV:-esmfold2}"

if ! "${CONDA_EXE}" env list --json | "${CONDA_ROOT}/bin/python" -c \
    'import json,sys; name=sys.argv[1]; envs=json.load(sys.stdin)["envs"]; raise SystemExit(0 if any(p.rstrip("/").endswith("/envs/"+name) for p in envs) else 1)' \
    "${ENV_NAME}"; then
    "${CONDA_EXE}" create -y -n "${ENV_NAME}" python=3.12 pip
fi
# Parquet dictionary reader plus the HDF5 writer used when the frozen ESM-C
# backbone is reused by the embedding pipeline. Both are restored even when an
# older ESMFold2 lock file is replayed.
"${CONDA_EXE}" run --no-capture-output -n "${ENV_NAME}" \
    python -m pip install 'pyarrow==22.0.0' 'h5py==3.16.0'

if [[ -f "${RUNTIME}/requirements.lock.txt" ]]; then
    "${CONDA_EXE}" run --no-capture-output -n "${ENV_NAME}" \
        python -m pip install -r "${RUNTIME}/requirements.lock.txt"
else
    "${CONDA_EXE}" run --no-capture-output -n "${ENV_NAME}" \
        python -m pip install \
        "esm @ git+https://github.com/Biohub/esm.git@${ESM_COMMIT}" \
        matplotlib pyyaml pytest 'pip==26.2.2'
fi
"${CONDA_EXE}" run --no-capture-output -n "${ENV_NAME}" hf download biohub/ESMFold2 \
    --revision "${MODEL_REVISION}" --local-dir "${RUNTIME}/weights" \
    --include '*.json' '*.safetensors' 'ccd.pkl' 'README.md' --max-workers 4
"${CONDA_EXE}" run --no-capture-output -n "${ENV_NAME}" \
    python "${PIPELINE_DIR}/installation.py" --record
"${CONDA_EXE}" run --no-capture-output -n "${ENV_NAME}" \
    python "${PIPELINE_DIR}/../pipeline.py" install-sae
