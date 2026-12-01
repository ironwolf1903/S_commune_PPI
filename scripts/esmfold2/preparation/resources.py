"""Conservative array batching from validated, measured GPU smoke tests."""
import json
import math
from pathlib import Path

from ..common import PIPELINE, file_sha, load_manifest, target_directory


def time_seconds(value):
    days, clock = value.split("-", 1) if "-" in value else ("0", value)
    hours, minutes, seconds = map(int, clock.split(":"))
    if int(days) < 0 or hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError("Invalid Slurm time; expected [days-]HH:MM:SS")
    return int(days) * 86400 + hours * 3600 + minutes * 60 + seconds


def check_smoke_code(smoke):
    # Scheduling/plotting may change without invalidating measured inference.
    # Never reuse timing evidence after changing the actual folding path.
    for name, checksum in smoke["code"].items():
        if name.startswith("prediction/") or name == "structures.py":
            if file_sha(PIPELINE / name) != checksum:
                raise ValueError(f"Smoke inference code changed: {name}; run a new smoke test")


def measured_smoke(path, config, targets):
    from ..prediction.predict import run_root, sample_fingerprint, valid_sample
    from ..prediction.capture import valid_capture
    smoke = load_manifest(path, verify_code=False)  # Still verifies immutable manifest digest.
    check_smoke_code(smoke)
    if not smoke.get("smoke") or smoke["config"]["model"] != config["model"]:
        raise ValueError("Timing requires a real smoke with identical folding settings")
    if smoke["config"]["sae"] != config["sae"]:
        raise ValueError("Smoke SAE settings differ")
    if max(t["length"] for t in smoke["targets"]) < max(t["length"] for t in targets):
        raise ValueError("Smoke must cover the longest target")
    root = run_root(smoke)
    qc = json.loads((root / "qc/summary.json").read_text())
    if qc["complete_proteins"] != len(smoke["targets"]):
        raise ValueError("Incomplete smoke QC")
    if config["sae"]["enabled"]:
        if not json.loads((root / "sae/annotation_complete.json").read_text())["complete"]:
            raise ValueError("Incomplete smoke SAE")
    durations = []
    for target in smoke["targets"]:
        if config["sae"]["enabled"] and not valid_capture(root, target, config):
            raise ValueError("Invalid smoke residue capture")
        for seed in config["model"]["seeds"]:
            sample = target_directory(root, target) / f"seed_{seed}"
            if not valid_sample(sample, sample_fingerprint(smoke, target, seed)):
                raise ValueError("Smoke sample failed integrity checks")
            metrics = json.loads((sample / "metrics.json").read_text())
            if metrics.get("reused_from"):
                raise ValueError("Smoke timing must come from actual inference")
            durations.append(metrics["seconds"])
    environments = [json.loads(p.read_text()) for p in (root / "tasks").glob("task_*_environment.json")]
    load = max(e["model_load_seconds"] for e in environments)
    if any(not math.isfinite(t) or t <= 0 for t in [load, *durations]):
        raise ValueError("Invalid smoke timing")
    return {"manifest": str(Path(path).resolve()), "fingerprint": smoke["fingerprint"],
            "load_seconds": load, "fold_seconds": max(durations),
            "gpu_models": sorted({e["gpu"] for e in environments})}


def calculate_resources(count, seeds, load, fold, settings, minimum_time):
    batch = math.ceil(count / settings["max_array_tasks"])
    required = settings["safety_factor"] * (load + batch * seeds * fold) + 60 * settings["overhead_minutes"]
    # Round up to 15 minutes, retaining slurm.time as the configured minimum.
    seconds = math.ceil(max(required, time_seconds(minimum_time)) / 900) * 900
    return {"targets_per_task": batch, "array_tasks": math.ceil(count / batch),
            "required_seconds": required, "allocated_seconds": seconds,
            "time": f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:00"}


def auto_resources(config, targets):
    settings = config["execution"].get("auto_resources")
    if not settings:
        return None
    candidates = []
    for path in settings["smoke_manifests"]:
        # The shared YAML lists the latest smoke for each named monomer.
        # Preparing one monomer only requires its own timing measurement.
        name = config.get("run", {}).get("name")
        if name in {"Aa_monomer", "Ab_monomer"}:
            sibling = "Ab_monomer" if name == "Aa_monomer" else "Aa_monomer"
            sibling_latest = Path(config["output"]["directory"]).parent / sibling / "smoke/manifests/latest.json"
            if Path(path) == sibling_latest:
                continue
        smoke = load_manifest(path, verify_code=False)
        if set(smoke["config"]["inputs"]["subloci"]) == set(config["inputs"]["subloci"]):
            candidates.append(measured_smoke(path, config, targets))
    if not candidates:
        raise ValueError("No validated smoke for the selected sublocus; disable auto_resources for a new smoke")
    plan = calculate_resources(len(targets), len(config["model"]["seeds"]),
                               max(c["load_seconds"] for c in candidates),
                               max(c["fold_seconds"] for c in candidates), settings, config["slurm"]["time"])
    config["execution"]["targets_per_task"] = plan["targets_per_task"]
    config["slurm"]["time"] = plan["time"]
    return {**plan, "smokes": candidates, "settings": settings}
