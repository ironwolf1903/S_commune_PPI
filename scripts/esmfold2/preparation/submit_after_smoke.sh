#!/usr/bin/env bash
# A lightweight CPU gate: submit production only after a validated longest-target
# GPU smoke run. Pass SMOKE_MANIFEST PRODUCTION_MANIFEST pairs as arguments.
set -Eeuo pipefail
[[ $# -gt 0 && $(( $# % 2 )) -eq 0 ]] || { echo "Usage: submit_after_smoke.sh SMOKE_MANIFEST PRODUCTION_MANIFEST [...]" >&2; exit 2; }
PROJECT_ROOT="${SCPPI_PROJECT_ROOT:-/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI}"
source "${PROJECT_ROOT}/scripts/esmfold2/setup/runtime.sh"
cd "${PROJECT_ROOT}"
"${ESMFOLD2_PYTHON}" - "$@" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "scripts"))
from esmfold2.common import load_manifest, save_json, target_directory
from esmfold2.prediction.predict import run_root, sample_fingerprint, valid_sample
from esmfold2.prediction.capture import valid_capture
from esmfold2.pipeline import submit
from esmfold2.preparation.resources import check_smoke_code

verified = []
for smoke_path, full_path in zip(sys.argv[1::2], sys.argv[2::2]):
    smoke, full = load_manifest(smoke_path, verify_code=False), load_manifest(full_path)
    check_smoke_code(smoke)
    if not smoke.get("smoke") or full.get("smoke"):
        raise ValueError("Gate requires smoke then production manifests")
    if smoke["config"]["model"] != full["config"]["model"] or smoke["config"]["sae"] != full["config"]["sae"]:
        raise ValueError("Production folding/SAE settings differ from the tested smoke")
    root = run_root(smoke)
    qc = json.loads((root / "qc/summary.json").read_text())
    if qc["complete_proteins"] != len(smoke["targets"]):
        raise ValueError("Smoke QC is incomplete")
    if full["config"]["sae"]["enabled"]:
        annotation = json.loads((root / "sae/annotation_complete.json").read_text())
        if not annotation["complete"]:
            raise ValueError("Smoke SAE annotation is incomplete")
    if max(t["length"] for t in smoke["targets"]) < max(t["length"] for t in full["targets"]):
        raise ValueError("Smoke did not cover the longest production target")
    durations = []
    for target in smoke["targets"]:
        if full["config"]["sae"]["enabled"] and not valid_capture(root, target, smoke["config"]):
            raise ValueError("Smoke residue capture is invalid")
        for seed in smoke["config"]["model"]["seeds"]:
            sample = target_directory(root, target) / f"seed_{seed}"
            if not valid_sample(sample, sample_fingerprint(smoke, target, seed)):
                raise ValueError("Smoke sample checksums failed")
            metrics = json.loads((sample / "metrics.json").read_text())
            if metrics.get("reused_from"):
                raise ValueError("Smoke must exercise real folding, not reuse")
            durations.append(metrics["seconds"])
    load_seconds = max(json.loads(p.read_text())["model_load_seconds"]
                       for p in (root / "tasks").glob("task_*_environment.json"))
    time_limit = full["config"]["slurm"]["time"]
    days, clock = time_limit.split("-", 1) if "-" in time_limit else ("0", time_limit)
    hours, minutes, seconds = map(int, clock.split(":"))
    allowed = int(days) * 86400 + hours * 3600 + minutes * 60 + seconds
    # Conservative headroom for runtime variation, import/compilation and IO.
    estimate = load_seconds + max(durations) * full["config"]["execution"]["targets_per_task"] * len(full["config"]["model"]["seeds"])
    required = 4 * estimate + 600
    if allowed < required:
        raise ValueError(f"Production time limit {allowed}s below smoke-derived safety budget {required:.0f}s")
    record = {"smoke_manifest": str(Path(smoke_path).resolve()), "production_manifest": str(Path(full_path).resolve()),
              "max_fold_seconds": max(durations), "model_load_seconds": load_seconds,
              "conservative_required_seconds": required, "allocated_seconds": allowed, "passed": True}
    verified.append((full_path, full, record))

# Verify all requested runs before submitting any production array.
for path, manifest, record in verified:
    save_json(run_root(manifest) / "smoke_gate.json", record)
    print(json.dumps(record), flush=True)
    submit(path, execute=True)
paths = {m["config"]["run"]["name"]: path for path,m,_ in verified if "run" in m["config"]}
if {"Aa_monomer","Ab_monomer"} <= paths.keys():
    from esmfold2.af3_comparison.submission import schedule
    schedule(paths["Aa_monomer"],paths["Ab_monomer"])
PY
