"""Strict YAML configuration loading and path resolution for HD stages."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .paths import LAYOUT_VERSION, SCHEMA_VERSION, STAGE_NAMES
from .provenance import atomic_write_text


class ConfigurationError(ValueError):
    """Indicate a malformed or semantically invalid stage configuration."""


DEFAULT_CONFIG: dict[str, Any] = {
    "inputs": {
        "fasta_globs": [],
        "query_fastas": [],
        "default_sample": None,
        "default_locus": None,
    },
    "pipeline": {"output_root": None},
    "miniprot": {
        "executable": "miniprot",
        "threads": 1,
        "splice_model": 1,
        "maximum_intron_bp": 1000,
        "maximum_secondary_alignments": 50,
        "maximum_output_alignments": 50,
        "minimum_relative_score": 0.8,
        "minimum_query_coverage_for_output": 0.2,
        "frameshift_stop_penalty": 23,
        "extra_args": [],
    },
    "alignment_filter": {
        "minimum_identity": 0.25,
        "minimum_query_coverage": 0.2,
        "minimum_aligned_query_aa": 50,
        "maximum_frameshifts": 2,
        "maximum_stop_codons": 0,
        "maximum_intron_bp": 1000,
    },
    "alignment_evidence_score": {
        "aligned_aa_saturation": 150,
        "weights": {
            "identity": 0.30,
            "query_coverage": 0.35,
            "aligned_query_aa": 0.15,
            "relative_alignment_score": 0.20,
        },
        "penalties": {"per_frameshift": 0.10, "per_stop": 0.30},
    },
    # Storage-only cleanup. False keeps complete rejected/no-hit contig trees
    # for debugging; it never makes those records eligible for Stage 02.
    "cleanup_no_hit_contigs": {"enabled": False},
    "execution": {
        "total_cpus": None,
        "maximum_parallel_work_units": None,
        "fail_fast": False,
        "overwrite": False,
        "resume": True,
    },
    "logging": {"level": "INFO"},
    "provenance": {
        "hash_inputs": True,
        "hash_outputs": True,
        "verify_existing_outputs_on_resume": True,
    },
}


def _merge_strict(template: Any, user: Any, key_path: str = "") -> Any:
    """Recursively merge user configuration while rejecting unknown keys.

    Args:
        template: Expected configuration shape and defaults.
        user: User-provided value.
        key_path: Dot-delimited path used in errors.

    Returns:
        Merged configuration value.

    Raises:
        ConfigurationError: If mappings have an unexpected type or key.
    """
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise ConfigurationError(f"{key_path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            location = key_path or "config"
            raise ConfigurationError(
                f"{location}: unknown configuration key(s): {', '.join(unknown)}"
            )
        return {
            key: _merge_strict(
                value,
                user[key],
                f"{key_path}.{key}".strip("."),
            )
            if key in user
            else deepcopy(value)
            for key, value in template.items()
        }
    return user


def _expand_value(value: Any) -> Any:
    """Expand environment variables and user-home markers recursively.

    Args:
        value: Arbitrary YAML-derived value.

    Returns:
        Expanded value with container types preserved.
    """
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_value(item) for key, item in value.items()}
    return value


def resolve_path(value: str | Path, config_path: Path) -> Path:
    """Resolve a configured path relative to its YAML file.

    Args:
        value: Expanded path value.
        config_path: Source YAML path.

    Returns:
        Absolute normalized path.
    """
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.resolve().parent / path
    return path.resolve()


def validate_config(config: dict[str, Any], config_path: Path) -> None:
    """Validate miniprot-stage configuration semantics and referenced inputs.

    Args:
        config: Fully merged configuration.
        config_path: YAML source used for relative paths.

    Raises:
        ConfigurationError: If a value or referenced path is invalid.
    """
    if not config["inputs"]["fasta_globs"]:
        raise ConfigurationError("inputs.fasta_globs must contain at least one glob")
    if not config["inputs"]["query_fastas"]:
        raise ConfigurationError("inputs.query_fastas must contain at least one path")
    if not config["pipeline"]["output_root"]:
        raise ConfigurationError("pipeline.output_root is required")
    for index, value in enumerate(config["inputs"]["query_fastas"]):
        path = resolve_path(value, config_path)
        if not path.is_file():
            raise ConfigurationError(
                f"inputs.query_fastas[{index}] does not exist: {path}"
            )
    for key in ("threads", "maximum_intron_bp", "maximum_secondary_alignments",
                "maximum_output_alignments", "frameshift_stop_penalty"):
        value = config["miniprot"][key]
        if isinstance(value, bool) or int(value) < 1:
            raise ConfigurationError(f"miniprot.{key} must be >= 1")
    for key in ("minimum_relative_score", "minimum_query_coverage_for_output"):
        value = float(config["miniprot"][key])
        if not 0 <= value <= 1:
            raise ConfigurationError(f"miniprot.{key} must be between 0 and 1")
    for key in ("minimum_identity", "minimum_query_coverage"):
        value = float(config["alignment_filter"][key])
        if not 0 <= value <= 1:
            raise ConfigurationError(f"alignment_filter.{key} must be in [0, 1]")
    weights = config["alignment_evidence_score"]["weights"]
    if abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-9:
        raise ConfigurationError(
            "alignment_evidence_score.weights must sum to 1"
        )
    for key in ("total_cpus", "maximum_parallel_work_units"):
        value = config["execution"][key]
        if value is not None and (isinstance(value, bool) or int(value) < 1):
            raise ConfigurationError(f"execution.{key} must be null or >= 1")
    if not isinstance(config["cleanup_no_hit_contigs"]["enabled"], bool):
        raise ConfigurationError(
            "cleanup_no_hit_contigs.enabled must be true or false"
        )


def load_config(path: Path) -> dict[str, Any]:
    """Load, expand, strictly merge, resolve, and validate a YAML config.

    Args:
        path: Configuration YAML path.

    Returns:
        Fully resolved configuration dictionary. Path-bearing fields are
        absolute strings for safe YAML serialization.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ConfigurationError: If YAML or configuration semantics are invalid.
    """
    resolved_path = path.expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {resolved_path}")
    try:
        with resolved_path.open(encoding="utf-8") as handle:
            user = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {resolved_path}: {exc}") from exc
    expanded = _expand_value(user)
    config = _merge_strict(DEFAULT_CONFIG, expanded)
    validate_config(config, resolved_path)
    config["inputs"]["query_fastas"] = [
        str(resolve_path(value, resolved_path))
        for value in config["inputs"]["query_fastas"]
    ]
    config["pipeline"]["output_root"] = str(
        resolve_path(config["pipeline"]["output_root"], resolved_path)
    )
    return config


def write_resolved_config(
    config: dict[str, Any], destination: Path, stage: str
) -> None:
    """Atomically preserve one stage in the shared resolved configuration.

    Args:
        config: Fully resolved configuration.
        destination: Output YAML path.
        stage: Canonical stage name being recorded.

    Raises:
        ValueError: If ``stage`` is unknown or existing state is incompatible.
        OSError: If the destination cannot be read or replaced.
    """
    if stage not in STAGE_NAMES:
        raise ValueError(f"Unknown HD pipeline stage: {stage}")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "stages": {},
    }
    if destination.is_file():
        existing = yaml.safe_load(destination.read_text(encoding="utf-8")) or {}
        compatible = (
            existing.get("schema_version") == SCHEMA_VERSION
            and existing.get("layout_version") == LAYOUT_VERSION
            and isinstance(existing.get("stages"), dict)
        )
        if compatible:
            payload = existing
        elif stage != "01_miniprot":
            raise ValueError(
                f"Incompatible resolved configuration at {destination}; "
                "a fresh stage-01 run is required"
            )
    payload["stages"][stage] = config
    atomic_write_text(
        destination,
        yaml.safe_dump(payload, sort_keys=True, allow_unicode=True),
    )
