#!/usr/bin/env python3
"""Shared configuration and atomic-output helpers for structure annotation."""

from __future__ import annotations

import csv
import os
import tempfile
from io import StringIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


TOP_LEVEL_KEYS = frozenset(
    {"inputs", "paths", "conversion", "dssp", "validation", "logging"}
)
SECTION_KEYS = {
    "inputs": frozenset({"af3_output_dirs"}),
    "paths": frozenset(
        {
            "pdb_output_dir",
            "pdb_manifest_dir",
            "dssp_raw_dir",
            "dssp_table_dir",
            "dssp_manifest_dir",
        }
    ),
    "conversion": frozenset({"process_top_ranked_only", "overwrite"}),
    "dssp": frozenset({"executable", "overwrite"}),
    "validation": frozenset(
        {
            "fail_on_duplicate_structure_ids",
            "fail_on_missing_model_cif",
            "fail_on_conversion_error",
            "fail_on_dssp_error",
        }
    ),
    "logging": frozenset({"level"}),
}


class StructureAnnotationError(RuntimeError):
    """Raised for configuration, structure, or annotation failures."""


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise StructureAnnotationError(f"{context} must be a YAML mapping")
    return value


def _validate_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], context: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise StructureAnnotationError(
            f"{context} contains unknown keys: {', '.join(unknown)}"
        )
    missing = sorted(allowed - set(mapping))
    if missing:
        raise StructureAnnotationError(
            f"{context} is missing required keys: {', '.join(missing)}"
        )


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise StructureAnnotationError(f"{context} must be true or false")
    return value


def _require_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StructureAnnotationError(f"{context} must be a non-empty string")
    if any(character in value for character in ("\n", "\r", "\t")):
        raise StructureAnnotationError(f"{context} must not contain tabs or newlines")
    return value


def _resolve_path(value: Any, context: str, config_dir: Path) -> str:
    path_text = _require_string(value, context)
    path = Path(os.path.expandvars(path_text)).expanduser()
    if not path.is_absolute():
        path = config_dir / path
    return str(path.resolve(strict=False))


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load the complete shared YAML using an exact, strict schema."""

    path = Path(config_path).expanduser().resolve(strict=False)
    if not path.is_file():
        raise StructureAnnotationError(f"configuration file not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise StructureAnnotationError(f"invalid YAML in {path}: {exc}") from exc

    root = _require_mapping(payload, "configuration")
    _validate_keys(root, TOP_LEVEL_KEYS, "configuration")
    config: dict[str, Any] = {}
    for section_name, expected_keys in SECTION_KEYS.items():
        section = _require_mapping(root[section_name], section_name)
        _validate_keys(section, expected_keys, section_name)
        config[section_name] = dict(section)

    roots = config["inputs"]["af3_output_dirs"]
    if not isinstance(roots, list) or not roots:
        raise StructureAnnotationError(
            "inputs.af3_output_dirs must contain one or more directory paths"
        )
    config["inputs"]["af3_output_dirs"] = [
        _resolve_path(item, f"inputs.af3_output_dirs[{index}]", path.parent)
        for index, item in enumerate(roots)
    ]
    if len(set(config["inputs"]["af3_output_dirs"])) != len(roots):
        raise StructureAnnotationError(
            "inputs.af3_output_dirs must not contain duplicate paths"
        )

    for key in SECTION_KEYS["paths"]:
        config["paths"][key] = _resolve_path(
            config["paths"][key], f"paths.{key}", path.parent
        )

    for section, key in (
        ("conversion", "process_top_ranked_only"),
        ("conversion", "overwrite"),
        ("dssp", "overwrite"),
        ("validation", "fail_on_duplicate_structure_ids"),
        ("validation", "fail_on_missing_model_cif"),
        ("validation", "fail_on_conversion_error"),
        ("validation", "fail_on_dssp_error"),
    ):
        config[section][key] = _require_bool(
            config[section][key], f"{section}.{key}"
        )

    config["dssp"]["executable"] = _require_string(
        config["dssp"]["executable"], "dssp.executable"
    )
    level = _require_string(config["logging"]["level"], "logging.level").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise StructureAnnotationError(f"unsupported logging.level: {level}")
    config["logging"]["level"] = level
    config["_config_path"] = str(path)
    return config


def get_config_value(config: Mapping[str, Any], dotted_key: str) -> Any:
    """Return one scalar configuration value for fixed batch wrappers."""

    value: Any = config
    for key in dotted_key.split("."):
        if not isinstance(value, Mapping) or key not in value:
            raise StructureAnnotationError(f"unknown configuration key: {dotted_key}")
        value = value[key]
    if isinstance(value, (Mapping, list)):
        raise StructureAnnotationError(
            f"configuration key is not scalar: {dotted_key}"
        )
    if isinstance(value, bool):
        return str(value).lower()
    return value


def render_tsv(
    columns: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> str:
    """Render deterministic tab-separated rows with a single header."""

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=columns,
        delimiter="\t",
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def atomic_write_text(path: str | Path, content: str) -> None:
    """Durably replace one text file without exposing a partial result."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
