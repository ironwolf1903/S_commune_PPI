"""Generic strict YAML utilities shared by HD pipeline stages.

Biological defaults and stage-specific semantic validation deliberately live
beside their owning stages.  This module only handles syntax, shape, recursive
expansion, path resolution, and atomic resolved-configuration recording.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from .paths import LAYOUT_VERSION, PIPELINE_STAGE_NAMES, SCHEMA_VERSION
from .provenance import atomic_write_text


class ConfigurationError(ValueError):
    """Indicate invalid YAML or an incompatible configuration shape."""


def strict_merge(template: Any, user: Any, key_path: str = "") -> Any:
    """Recursively merge values while rejecting every unknown mapping key."""

    if isinstance(template, Mapping):
        if not isinstance(user, Mapping):
            raise ConfigurationError(f"{key_path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            location = key_path or "config"
            raise ConfigurationError(
                f"{location}: unknown configuration key(s): "
                + ", ".join(str(item) for item in unknown)
            )
        return {
            key: strict_merge(
                value,
                user[key],
                f"{key_path}.{key}".strip("."),
            )
            if key in user
            else deepcopy(value)
            for key, value in template.items()
        }
    return deepcopy(user)


def expand_value(value: Any) -> Any:
    """Expand environment variables and ``~`` recursively in YAML values."""

    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [expand_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_value(item) for item in value)
    if isinstance(value, Mapping):
        return {key: expand_value(item) for key, item in value.items()}
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    """Load one YAML mapping strictly and recursively expand string values."""

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {resolved}")
    try:
        with resolved.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {resolved}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Configuration root must be a mapping: {resolved}")
    expanded = expand_value(raw)
    assert isinstance(expanded, dict)
    return expanded


def load_merged_config(
    path: Path,
    defaults: Mapping[str, Any],
    validator: Callable[[dict[str, Any], Path], None] | None = None,
) -> dict[str, Any]:
    """Load YAML, merge it with a stage schema, and call local validation."""

    resolved = path.expanduser().resolve()
    config = strict_merge(dict(defaults), load_yaml(resolved))
    if validator is not None:
        validator(config, resolved)
    return config


def resolve_path(value: str | Path, config_path: Path) -> Path:
    """Resolve an expanded configured path relative to its YAML file."""

    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.is_absolute():
        path = config_path.expanduser().resolve().parent / path
    return path.resolve()


def write_resolved_config(
    config: dict[str, Any], destination: Path, stage: str
) -> None:
    """Atomically preserve one stage in the shared resolved configuration."""

    if stage not in PIPELINE_STAGE_NAMES:
        raise ValueError(f"Unknown HD pipeline stage: {stage}")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "stages": {},
    }
    if destination.is_file():
        try:
            existing = yaml.safe_load(destination.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Invalid resolved configuration at {destination}: {exc}"
            ) from exc
        compatible = (
            existing.get("schema_version") == SCHEMA_VERSION
            and existing.get("layout_version") == LAYOUT_VERSION
            and isinstance(existing.get("stages"), dict)
        )
        if compatible:
            payload = existing
        elif stage != PIPELINE_STAGE_NAMES[0]:
            raise ValueError(
                f"Incompatible resolved configuration at {destination}; "
                "a fresh stage-01 run is required"
            )
    payload["stages"][stage] = deepcopy(config)
    atomic_write_text(
        destination,
        yaml.safe_dump(payload, sort_keys=True, allow_unicode=True),
    )


__all__ = [
    "ConfigurationError",
    "expand_value",
    "load_merged_config",
    "load_yaml",
    "resolve_path",
    "strict_merge",
    "write_resolved_config",
]
