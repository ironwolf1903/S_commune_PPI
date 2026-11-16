"""Strict stage configuration, logging, tables and provenance utilities."""

from __future__ import annotations
import csv
import hashlib
import json
import logging
import os
import tempfile
from io import StringIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import yaml


class StructureAnnotationError(RuntimeError):
    """Invalid configuration, input or stage result."""


# Each stage has an independent schema; unrelated stage settings are rejected.
SCHEMAS = {
    "dssp": {
        "inputs": {"af3_output_dirs": list},
        "paths": {
            "structure_dir": str,
            "temporary_dir": str,
            "dssp_raw_dir": str,
            "dssp_table_dir": str,
            "dssp_manifest_dir": str,
        },
        "conversion": {"process_top_ranked_only": bool, "overwrite": bool},
        "dssp": {"executable": str, "overwrite": bool},
        "validation": {
            "fail_on_duplicate_structure_ids": bool,
            "fail_on_missing_model_cif": bool,
            "fail_on_conversion_error": bool,
            "fail_on_dssp_error": bool,
        },
    },
    "pesto": {
        "inputs": {
            "pdb_dir": str,
            "dssp_table": str,
            "homeodomain_predictions_tsv": str,
        },
        "paths": {
            "native_dir": str,
            "table_dir": str,
            "manifest_dir": str,
            "plot_dir": str,
            "alignment_dir": str,
        },
        "pesto": {
            "repository": str,
            "model_dir": str,
            "checkpoint": str,
            "device": str,
            "threads": int,
            "overwrite": bool,
        },
        "plots": {
            "enabled": bool,
            "formats": list,
            "dpi": int,
            "mafft_executable": str,
            "min_plddt": float,
            "min_coverage": float,
            "deduplicate_sequences": bool,
            "generate_full_prediction_plots": bool,
        },
        "validation": {"fail_on_prediction_error": bool},
    },
}


def load_config(config_path: str | Path, stage: str | None = None) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise StructureAnnotationError(f"cannot read YAML {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise StructureAnnotationError("configuration must be a mapping")
    actual = config.get("stage")
    if actual not in SCHEMAS or (stage is not None and stage != actual):
        raise StructureAnnotationError(f"expected stage {stage!r}, got {actual!r}")
    schema = {**SCHEMAS[actual], "logging": {"level": str, "log_file": str}}
    if set(config) != set(schema) | {"stage"}:
        raise StructureAnnotationError("configuration has missing or unknown keys")
    for section, fields in schema.items():
        values = config[section]
        if not isinstance(values, dict) or set(values) != set(fields):
            raise StructureAnnotationError(f"{section} has missing or unknown keys")
        for key, kind in fields.items():
            value = values[key]
            valid = type(value) is kind or (kind is float and type(value) is int)
            if not valid or (
                kind is str and (not value.strip() or any(c in value for c in "\n\r\t"))
            ):
                raise StructureAnnotationError(
                    f"invalid {section}.{key}: expected {kind.__name__}"
                )
            if kind is list and (
                not value or any(not isinstance(v, str) or not v.strip() for v in value)
            ):
                raise StructureAnnotationError(
                    f"{section}.{key} must be a nonempty string list"
                )
            is_path = section in {"inputs", "paths"} or key in {
                "repository",
                "model_dir",
                "checkpoint",
                "log_file",
            }
            if is_path:

                def resolve(v):
                    q = Path(os.path.expandvars(v)).expanduser()
                    return str((q if q.is_absolute() else path.parent / q).resolve())

                values[key] = (
                    [resolve(v) for v in value] if kind is list else resolve(value)
                )
    if "af3_output_dirs" in config["inputs"] and len(
        set(config["inputs"]["af3_output_dirs"])
    ) != len(config["inputs"]["af3_output_dirs"]):
        raise StructureAnnotationError("duplicate AF3 output roots")
    level = config["logging"]["level"].upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise StructureAnnotationError("invalid logging.level")
    config["logging"]["level"] = level
    if "plots" in config:
        plots = config["plots"]
        if not set(plots["formats"]) <= {"png", "pdf", "svg"} or plots["dpi"] <= 0:
            raise StructureAnnotationError(
                "plots require png/pdf/svg formats and positive dpi"
            )
    if actual == "dssp":
        paths = config["paths"]
        temporary = Path(paths["temporary_dir"])
        if temporary.name != "tmp":
            raise StructureAnnotationError("paths.temporary_dir must end with 'tmp'")
        if len(set(paths.values())) != len(paths):
            raise StructureAnnotationError("DSSP output paths must be distinct")
    if actual == "pesto":
        q, plots = config["pesto"], config["plots"]
        if config["inputs"]["pdb_dir"] in config["paths"].values():
            raise StructureAnnotationError(
                "PeSTo output directories must differ from the input PDB directory"
            )
        if q["device"] not in {"cpu", "cuda"} or q["threads"] < 1:
            raise StructureAnnotationError(
                "pesto requires cpu/cuda and positive threads"
            )
        if not 0 <= plots["min_plddt"] <= 100 or not 0 < plots["min_coverage"] <= 1:
            raise StructureAnnotationError("invalid plotting thresholds")
    config["_config_path"] = str(path)
    return config


def setup_logging(config):
    path = Path(config["logging"]["log_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=config["logging"]["level"],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(path)],
        force=True,
    )
    logging.info("stage=%s config=%s", config["stage"], config["_config_path"])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_receipt(path, signature, outputs):
    atomic_write_text(
        path,
        json.dumps(
            {
                "signature": signature,
                "outputs": {str(Path(p).resolve()): sha256(p) for p in outputs},
            },
            sort_keys=True,
            indent=2,
        ),
    )


def verify_receipt(path, signature, outputs):
    try:
        saved = json.loads(Path(path).read_text())
        expected = json.loads(json.dumps(signature))
        if saved["signature"] != expected or saved["outputs"] != {
            str(Path(p).resolve()): sha256(p) for p in outputs
        }:
            raise ValueError("input, settings or output changed")
    except (OSError, ValueError, KeyError) as exc:
        raise StructureAnnotationError(
            f"stale/incomplete output provenance at {path}; set overwrite: true to regenerate ({exc})"
        ) from exc


def read_tsv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path, rows):
    if not rows:
        raise StructureAnnotationError(f"refusing empty table: {path}")
    atomic_write_text(path, render_tsv(tuple(rows[0]), rows))


def save_figure(fig, stem, config):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in config["plots"]["formats"]:
        destination = Path(str(stem) + "." + extension)
        descriptor, temporary = tempfile.mkstemp(
            dir=stem.parent, suffix="." + extension
        )
        os.close(descriptor)
        try:
            fig.savefig(temporary, dpi=config["plots"]["dpi"], bbox_inches="tight")
            Path(temporary).replace(destination)
        finally:
            Path(temporary).unlink(missing_ok=True)


def get_config_value(config: Mapping[str, Any], dotted_key: str) -> Any:
    """Return one scalar configuration value for fixed batch wrappers."""

    value: Any = config
    for key in dotted_key.split("."):
        if not isinstance(value, Mapping) or key not in value:
            raise StructureAnnotationError(f"unknown configuration key: {dotted_key}")
        value = value[key]
    if isinstance(value, (Mapping, list)):
        raise StructureAnnotationError(f"configuration key is not scalar: {dotted_key}")
    if isinstance(value, bool):
        return str(value).lower()
    return value


def render_tsv(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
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
