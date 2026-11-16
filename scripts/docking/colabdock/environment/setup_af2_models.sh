#!/usr/bin/env bash
set -Eeuo pipefail
readonly REPO_ROOT="${SCOMMUNE_PPI_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
readonly MODEL_DIR="${AF2_MODEL_DIR:-${REPO_ROOT}/data/af2/model}"
readonly SOURCE_URL="https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar"
readonly DOWNLOAD_DIR="${REPO_ROOT}/data/af2/.downloads"
readonly ARCHIVE="${DOWNLOAD_DIR}/alphafold_params_2022-12-06.tar"
mkdir -p "${MODEL_DIR}" "${DOWNLOAD_DIR}"
if [[ -f "${MODEL_DIR}/.complete" ]]; then
    echo "AF2 model parameters already complete: ${MODEL_DIR}"
    exit 0
fi
curl --fail --location --retry 5 --continue-at - --output "${ARCHIVE}" "${SOURCE_URL}"
tar -xf "${ARCHIVE}" -C "${MODEL_DIR}"
[[ -f "${MODEL_DIR}/params_model_1_multimer_v3.npz" ]] || {
    echo "Expected AF2 multimer parameters were not extracted" >&2
    exit 1
}
checksum=$(sha256sum "${ARCHIVE}" | cut -d' ' -f1)
cat > "${REPO_ROOT}/data/af2/source.yaml" <<EOF
source_url: ${SOURCE_URL}
archive_sha256: ${checksum}
installed_at: $(date --iso-8601=seconds)
model_directory: ${MODEL_DIR}
EOF
touch "${MODEL_DIR}/.complete"
rm "${ARCHIVE}"
rmdir "${DOWNLOAD_DIR}" 2>/dev/null || true
echo "AF2 model parameters installed under ${MODEL_DIR}"
