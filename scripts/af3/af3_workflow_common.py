#!/usr/bin/env python3
"""Small shared utilities for the three-stage AF3 monomer workflow."""

from __future__ import annotations

import csv
import errno
import json
import os
import shutil
import string
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

import yaml


MANIFEST_VERSION = "2"
MODEL_PARAMETER_FILENAME = "af3.bin.zstd"


class AF3WorkflowError(RuntimeError):
    """Raised when a workflow contract, configuration, or output is invalid."""


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    message: str
    sequence: str | None = None


CommandRunner = Callable[[Sequence[str], Path], int]
T = TypeVar("T")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")


def require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AF3WorkflowError(f"{context} must be a YAML mapping")
    return value


def validate_exact_keys(
    mapping: Mapping[str, Any], expected: frozenset[str], context: str
) -> None:
    unknown = sorted(set(mapping) - expected)
    missing = sorted(expected - set(mapping))
    if unknown:
        raise AF3WorkflowError(f"{context} contains unknown keys: {', '.join(unknown)}")
    if missing:
        raise AF3WorkflowError(f"{context} is missing required keys: {', '.join(missing)}")


def require_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AF3WorkflowError(f"{context} must be a non-empty string")
    if any(character in value for character in ("\t", "\n", "\r")):
        raise AF3WorkflowError(f"{context} must not contain tabs or newlines")
    return value


def require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise AF3WorkflowError(f"{context} must be true or false")
    return value


def require_positive_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AF3WorkflowError(f"{context} must be a positive integer")
    return value


def require_safe_job_name(value: Any, context: str = "af3_job_name") -> str:
    job_name = require_string(value, context)
    if (
        job_name in {".", "..", ".tmp", ".invalid", ".replaced"}
        or "/" in job_name
        or "\\" in job_name
    ):
        raise AF3WorkflowError(
            f"{context} is not a safe output-directory name: {job_name!r}"
        )
    return job_name


def resolve_path(value: Any, context: str, config_dir: Path) -> str:
    path = Path(require_string(value, context)).expanduser()
    if not path.is_absolute():
        path = config_dir / path
    return str(path.resolve(strict=False))


def load_yaml(path: str | Path) -> tuple[Path, Mapping[str, Any]]:
    config_path = Path(path).expanduser().resolve(strict=False)
    if not config_path.is_file():
        raise AF3WorkflowError(f"configuration file not found: {config_path}")
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise AF3WorkflowError(f"invalid YAML in {config_path}: {exc}") from exc
    return config_path, require_mapping(payload, "configuration")


def logging_level(value: Any, context: str = "logging.level") -> str:
    level = require_string(value, context).upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise AF3WorkflowError(f"unsupported {context}: {level}")
    return level


def atomic_write_text(path: str | Path, content: str) -> None:
    """Write, fsync, and atomically replace a file in its destination directory."""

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
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def clean_field(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " | ")


def render_tsv(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=columns,
        delimiter="\t",
        lineterminator="\n",
        extrasaction="ignore",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({column: clean_field(row.get(column, "")) for column in columns})
    return stream.getvalue()


def atomic_write_tsv(
    path: str | Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    atomic_write_text(path, render_tsv(columns, rows))


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_manifest(
    path: str | Path,
    required_columns: Sequence[str],
    *,
    key: str = "af3_job_name",
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    manifest = Path(path)
    if not manifest.is_file():
        raise AF3WorkflowError(f"manifest not found: {manifest}")
    try:
        with manifest.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            actual = reader.fieldnames or []
            missing = [column for column in required_columns if column not in actual]
            if missing:
                raise AF3WorkflowError(
                    f"manifest {manifest} is missing columns: {', '.join(missing)}"
                )
            rows = [dict(row) for row in reader]
    except UnicodeDecodeError as exc:
        raise AF3WorkflowError(f"manifest is not valid UTF-8: {manifest}") from exc
    indexed: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        row_key = row.get(key, "")
        if not row_key:
            raise AF3WorkflowError(
                f"manifest {manifest}:{line_number} has an empty {key}"
            )
        if row_key in indexed:
            raise AF3WorkflowError(
                f"manifest {manifest} contains duplicate {key} {row_key!r}"
            )
        indexed[row_key] = row
    return rows, indexed


def parse_attempt_count(row: Mapping[str, str] | None) -> int:
    if not row or not row.get("attempt_count"):
        return 0
    try:
        value = int(row["attempt_count"])
    except ValueError as exc:
        raise AF3WorkflowError(
            f"invalid attempt_count {row['attempt_count']!r} for "
            f"{row.get('af3_job_name', 'unknown target')}"
        ) from exc
    if value < 0:
        raise AF3WorkflowError("attempt_count must not be negative")
    return value


def chunks(items: Sequence[T], size: int) -> list[list[T]]:
    return [list(items[index : index + size]) for index in range(0, len(items), size)]


def validate_model_parameters(model_dir: str | Path) -> Path:
    path = Path(model_dir) / MODEL_PARAMETER_FILENAME
    if not path.is_file():
        raise AF3WorkflowError(f"model parameter file not found: {path}")
    if path.stat().st_size <= 0:
        raise AF3WorkflowError(f"model parameter file is empty: {path}")
    return path


def ensure_inference_model_alias(model_dir: str | Path) -> Path:
    """Provide the .zst alias required by the configured LRZ image."""

    model_parameter = validate_model_parameters(model_dir)
    alias = model_parameter.with_name("af3.bin.zst")
    if alias.exists() or alias.is_symlink():
        try:
            if not alias.samefile(model_parameter):
                raise AF3WorkflowError(
                    f"model alias {alias} does not resolve to {model_parameter}"
                )
        except FileNotFoundError as exc:
            raise AF3WorkflowError(f"model alias is broken: {alias}") from exc
        return alias
    alias.symlink_to(model_parameter.name)
    return alias


def create_batch_directory(root: str | Path, batch_id: str) -> Path:
    batch_dir = Path(root) / batch_id
    try:
        (batch_dir / "input").mkdir(parents=True, exist_ok=False)
        (batch_dir / "output").mkdir()
    except FileExistsError as exc:
        raise AF3WorkflowError(f"batch staging directory already exists: {batch_dir}") from exc
    return batch_dir


def stage_input_symlink(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source).resolve(strict=True)
    destination_path = Path(destination)
    if destination_path.exists() or destination_path.is_symlink():
        raise AF3WorkflowError(f"batch input path already exists: {destination_path}")
    destination_path.symlink_to(source_path)


def promote_directory(
    candidate: str | Path,
    destination: str | Path,
    *,
    archive_label: str,
) -> Path | None:
    """Promote one validated target directory, preserving any old directory."""

    source = Path(candidate)
    final = Path(destination)
    if not source.is_dir():
        raise AF3WorkflowError(f"validated candidate directory is missing: {source}")
    final.parent.mkdir(parents=True, exist_ok=True)
    archived: Path | None = None
    if final.exists():
        archive_root = final.parent / f".{archive_label}"
        archive_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archived = archive_root / f"{final.name}.{stamp}.{uuid.uuid4().hex[:8]}"
        final.rename(archived)
    try:
        try:
            source.rename(final)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            transfer = final.parent / f".{final.name}.promoting.{uuid.uuid4().hex[:8]}"
            shutil.copytree(source, transfer, symlinks=True)
            os.replace(transfer, final)
            shutil.rmtree(source)
    except BaseException:
        if archived is not None and archived.exists() and not final.exists():
            archived.rename(final)
        raise
    return archived


def clean_successful_batch_input(batch_dir: str | Path) -> None:
    """Remove only a fully successful batch's private symlink input directory."""

    input_dir = Path(batch_dir) / "input"
    if input_dir.is_dir():
        shutil.rmtree(input_dir)


def cleanup_temporary_tree(path: str | Path, expected_name: str) -> None:
    """Remove a stage-owned temporary root and its empty shared parent."""

    root = Path(path).expanduser().resolve(strict=False)
    if root.name != expected_name:
        raise AF3WorkflowError(
            f"refusing temporary cleanup outside {expected_name!r}: {root}"
        )
    if root.exists():
        shutil.rmtree(root)
    try:
        root.parent.rmdir()
    except OSError:
        pass


def run_logged_command(command: Sequence[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            list(command),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return completed.returncode


def _read_nonempty_json(path: str | Path) -> tuple[Any | None, ValidationResult | None]:
    json_path = Path(path)
    if not json_path.is_file():
        return None, ValidationResult(False, f"file does not exist: {json_path}")
    if json_path.stat().st_size <= 0:
        return None, ValidationResult(False, f"file is empty: {json_path}")
    try:
        return json.loads(json_path.read_text(encoding="utf-8")), None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, ValidationResult(False, f"invalid JSON in {json_path}: {exc}")


def _validate_monomer_structure(
    payload: Any,
    path: str | Path,
    *,
    expected_job_name: str | None,
    expected_sequence: str | None,
    expected_length: int | None,
) -> tuple[ValidationResult | None, Mapping[str, Any] | None, str | None]:
    if not isinstance(payload, Mapping):
        return ValidationResult(False, f"JSON root is not an object: {path}"), None, None
    if payload.get("dialect") != "alphafold3":
        return ValidationResult(False, f"unexpected or missing AF3 dialect: {path}"), None, None
    if expected_job_name is not None and payload.get("name") != expected_job_name:
        return (
            ValidationResult(
                False,
                f"JSON name {payload.get('name')!r} does not match {expected_job_name!r}",
            ),
            None,
            None,
        )
    sequences = payload.get("sequences")
    if not isinstance(sequences, list) or len(sequences) != 1:
        return ValidationResult(False, "expected exactly one AF3 monomer sequence"), None, None
    entity = sequences[0]
    if not isinstance(entity, Mapping) or set(entity) != {"protein"}:
        return ValidationResult(False, "expected exactly one protein entity"), None, None
    protein = entity.get("protein")
    if not isinstance(protein, Mapping):
        return ValidationResult(False, "protein entity is not an object"), None, None
    if protein.get("id") != "A":
        return ValidationResult(False, "monomer protein chain ID must be 'A'"), None, None
    sequence = protein.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        return ValidationResult(False, "protein sequence is missing or empty"), None, None
    if not set(sequence) <= set(string.ascii_letters):
        return ValidationResult(False, "protein sequence contains invalid characters"), None, None
    if expected_sequence is not None and sequence != expected_sequence:
        return ValidationResult(False, "protein sequence differs from upstream"), None, None
    if expected_length is not None and len(sequence) != expected_length:
        return (
            ValidationResult(
                False,
                f"protein length {len(sequence)} differs from manifest length {expected_length}",
            ),
            None,
            None,
        )
    return None, protein, sequence


def validate_raw_json(
    path: str | Path,
    *,
    expected_job_name: str | None = None,
    expected_sequence: str | None = None,
    expected_length: int | None = None,
) -> ValidationResult:
    payload, error = _read_nonempty_json(path)
    if error:
        return error
    structure_error, _protein, sequence = _validate_monomer_structure(
        payload,
        path,
        expected_job_name=expected_job_name,
        expected_sequence=expected_sequence,
        expected_length=expected_length,
    )
    if structure_error:
        return structure_error
    assert isinstance(payload, Mapping)
    seeds = payload.get("modelSeeds")
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        return ValidationResult(False, "modelSeeds must be a non-empty integer list")
    if not isinstance(payload.get("version"), int):
        return ValidationResult(False, "AF3 input version is missing or invalid")
    return ValidationResult(True, "valid", sequence)


def validate_processed_json(
    path: str | Path,
    *,
    expected_job_name: str,
    expected_sequence: str | None = None,
    expected_length: int | None = None,
) -> ValidationResult:
    payload, error = _read_nonempty_json(path)
    if error:
        return error
    structure_error, protein, sequence = _validate_monomer_structure(
        payload,
        path,
        expected_job_name=expected_job_name,
        expected_sequence=expected_sequence,
        expected_length=expected_length,
    )
    if structure_error:
        return structure_error
    assert protein is not None
    assert isinstance(payload, Mapping)
    seeds = payload.get("modelSeeds")
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        return ValidationResult(False, "processed modelSeeds are missing or invalid")
    if not isinstance(payload.get("version"), int):
        return ValidationResult(False, "processed AF3 version is missing or invalid")
    for field in ("unpairedMsa", "pairedMsa"):
        if field not in protein or not isinstance(protein[field], str):
            return ValidationResult(False, f"processed protein lacks string {field}")
    if not protein["unpairedMsa"].strip():
        return ValidationResult(False, "processed protein has an empty unpairedMsa")
    if "templates" not in protein or not isinstance(protein["templates"], list):
        return ValidationResult(False, "processed protein lacks a templates list")
    return ValidationResult(True, "valid", sequence)


def validate_inference_output(
    output_dir: str | Path,
    job_name: str,
    *,
    require_model_cif: bool,
    require_ranking_scores: bool,
    require_summary_confidences: bool,
) -> tuple[ValidationResult, dict[str, Path]]:
    root = Path(output_dir)
    paths = {
        "model_cif": root / f"{job_name}_model.cif",
        "ranking_scores": root / f"{job_name}_ranking_scores.csv",
        "summary_confidences": root / f"{job_name}_summary_confidences.json",
    }
    required: list[tuple[str, Path]] = []
    if require_model_cif:
        required.append(("model CIF", paths["model_cif"]))
    if require_ranking_scores:
        required.append(("ranking scores", paths["ranking_scores"]))
    if require_summary_confidences:
        required.append(("summary confidences", paths["summary_confidences"]))
    for label, path in required:
        if not path.is_file() or path.stat().st_size <= 0:
            return ValidationResult(False, f"missing or empty {label}: {path}"), paths
    if require_model_cif:
        try:
            meaningful = next(
                (
                    line.strip()
                    for line in paths["model_cif"].read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ),
                "",
            )
        except (OSError, UnicodeDecodeError) as exc:
            return ValidationResult(False, f"model CIF is not readable text: {exc}"), paths
        if not meaningful.lower().startswith("data_"):
            return ValidationResult(False, "model CIF lacks an mmCIF data_ block"), paths
    if require_ranking_scores:
        try:
            with paths["ranking_scores"].open(encoding="utf-8", newline="") as handle:
                ranking_rows = list(csv.DictReader(handle))
            if not ranking_rows or "ranking_score" not in ranking_rows[0]:
                return ValidationResult(False, "ranking scores contain no ranked model"), paths
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            return ValidationResult(False, f"invalid ranking scores: {exc}"), paths
    if require_summary_confidences:
        payload, error = _read_nonempty_json(paths["summary_confidences"])
        if error:
            return error, paths
        if not isinstance(payload, Mapping):
            return ValidationResult(False, "summary confidences JSON is not an object"), paths
    return ValidationResult(True, "valid"), paths
