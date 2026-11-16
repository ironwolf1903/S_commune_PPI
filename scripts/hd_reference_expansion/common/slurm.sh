#!/usr/bin/env bash
# Small helpers shared by the three independently submitted stages.

refexp_activate_environment() {
    HD_LAST_COMMAND="conda activate ${HD_REFERENCE_EXPANSION_ENV}"
    conda activate "${HD_REFERENCE_EXPANSION_ENV}"
    export PYTHONPATH="${PROJECT_ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
}

refexp_stage_root() {
    local stage="$1"
    local config="$2"
    python -m hd_reference_expansion.common.stage_config \
        --stage "${stage}" --config "${config}" --print-stage-root
}

refexp_upstream_manifest() {
    local stage="$1"
    local config="$2"
    python -m hd_reference_expansion.common.stage_config \
        --stage "${stage}" --config "${config}" --print-upstream-manifest
}
