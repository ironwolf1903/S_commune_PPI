"""Shared execution, provenance, and resume helpers for the three stages."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable

import yaml

from hd_gene_prediction.common.provenance import (
    atomic_write_text,
    git_commit,
    sha256_file,
)

PIPELINE_VERSION = "2.1"


def public_config(config: dict) -> dict:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def resolve_executable(value: str, label: str) -> Path:
    path = Path(value)
    resolved = path if path.parent != Path(".") else Path(shutil.which(value) or "")
    if not str(resolved) or not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise FileNotFoundError(f"{label} executable not found: {value}")
    return resolved.resolve()


def executable_version(path: Path, *arguments: str) -> str:
    result = subprocess.run(
        [str(path), *(arguments or ("--version",))], text=True,
        capture_output=True, check=False, timeout=30,
    )
    lines = (result.stdout + "\n" + result.stderr).strip().splitlines()
    return lines[0] if lines else "unknown"


def cpu_count(config: dict) -> int:
    configured = config["execution"]["total_cpus"]
    if configured is not None:
        return configured
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))


def create_stage_directories(stage_root: Path, names: Iterable[str]) -> None:
    stage_root.mkdir(parents=True, exist_ok=True)
    for name in names:
        (stage_root / name).mkdir(parents=True, exist_ok=True)


def setup_logging(config: dict, stage_root: Path, logger_name: str) -> Path:
    log_dir = stage_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    job = os.environ.get("SLURM_JOB_ID", "interactive")
    path = log_dir / f"run_{stamp}_{job}.log"
    logging.basicConfig(
        level=getattr(logging, config["logging"]["level"]),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(path)],
        force=True,
    )
    return path


def write_resolved(config: dict, stage_root: Path) -> Path:
    path = stage_root / "config.resolved.yaml"
    atomic_write_text(path, yaml.safe_dump(public_config(config), sort_keys=True))
    return path


def file_entry(path: Path, root: Path) -> dict[str, object]:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def outputs_valid(root: Path, entries: Iterable[dict]) -> bool:
    try:
        return all(
            (root / entry["path"]).is_file()
            and sha256_file(root / entry["path"]) == entry["sha256"]
            for entry in entries
        )
    except (OSError, KeyError, TypeError):
        return False


def stage_has_artifacts(stage_root: Path, names: Iterable[str]) -> bool:
    """Detect prior material outputs while deliberately ignoring run logs."""
    for name in names:
        path = stage_root / name
        if path.is_file():
            return True
        if path.is_dir() and any(item.is_file() for item in path.rglob("*")):
            return True
    return False


def load_completed_manifest(path: Path, expected_stage: str | None = None) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required upstream manifest is missing: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read upstream manifest {path}: {exc}") from exc
    if manifest.get("status") != "completed":
        raise ValueError(f"Upstream manifest is not completed: {path}")
    if expected_stage and manifest.get("stage") != expected_stage:
        raise ValueError(
            f"Expected upstream stage {expected_stage}, found {manifest.get('stage')!r}"
        )
    if not outputs_valid(path.parent, manifest.get("outputs", [])):
        raise ValueError(f"Upstream files no longer match manifest hashes: {path}")
    return manifest


def reusable_manifest(path: Path, fingerprint: str, config: dict) -> dict | None:
    if not path.is_file() or not config["execution"]["resume"] or config["execution"]["overwrite"]:
        return None
    manifest = load_completed_manifest(path)
    if manifest.get("fingerprint") != fingerprint:
        raise ValueError(
            f"Existing stage outputs do not match this config/upstream state: {path}; "
            "set execution.overwrite: true to replace them"
        )
    return manifest


def software_record(repository: Path, **executables: tuple[Path, tuple[str, ...]]) -> dict:
    result: dict[str, object] = {
        "python": platform.python_version(),
        "git_commit": git_commit(repository),
    }
    for name, (path, arguments) in executables.items():
        result[f"{name}_path"] = str(path)
        result[f"{name}_version"] = executable_version(path, *arguments)
    return result
