#!/usr/bin/env python3
"""Build one validated, resumable AlphaFold 3 JSON per FASTA record."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import string
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from af3_workflow_common import (  # noqa: E402
    AF3WorkflowError,
    MANIFEST_VERSION,
    atomic_write_json,
    atomic_write_text,
    atomic_write_tsv,
    load_yaml,
    logging_level,
    read_manifest,
    require_bool,
    require_mapping,
    require_safe_job_name,
    resolve_path,
    utc_now,
    validate_exact_keys,
    validate_raw_json,
)


LOGGER = logging.getLogger("af3_build_inputs")
AF3_DIALECT = "alphafold3"
AF3_SUPPORTED_INPUT_VERSIONS = frozenset({1, 2, 3, 4})
JOB_NAME_CHARACTERS = frozenset(string.ascii_letters + string.digits + "_-." )
AF3_SEQUENCE_CHARACTERS = frozenset(string.ascii_letters)

TOP_LEVEL_KEYS = frozenset(
    {"inputs", "paths", "alphafold3", "execution", "validation", "logging"}
)
SECTION_KEYS = {
    "inputs": frozenset({"fastas"}),
    "paths": frozenset({"input_json_dir", "manifest_path"}),
    "alphafold3": frozenset({"model_seeds", "input_version"}),
    "execution": frozenset({"resume", "overwrite_existing"}),
    "validation": frozenset(
        {"fail_on_duplicate_ids", "fail_on_invalid_amino_acids"}
    ),
    "logging": frozenset({"level"}),
}

BUILD_MANIFEST_COLUMNS = (
    "manifest_version",
    "sequence_id",
    "af3_job_name",
    "source_fasta",
    "sequence_length_aa",
    "raw_json_path",
    "sequence_sha256",
    "build_status",
    "validation_status",
    "build_timestamp",
    "notes",
)


class AF3InputError(AF3WorkflowError):
    """Raised when build-stage input or configuration validation fails."""


@dataclass(frozen=True)
class FastaRecord:
    sequence_id: str
    full_header: str
    sequence: str
    source_fasta: Path
    record_number: int

    @property
    def sequence_length(self) -> int:
        return len(self.sequence)

    @property
    def sequence_sha256(self) -> str:
        return hashlib.sha256(self.sequence.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Target:
    record: FastaRecord
    job_name: str
    raw_json: Path


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and strictly validate the build-stage-only configuration."""

    path, root = load_yaml(config_path)
    try:
        validate_exact_keys(root, TOP_LEVEL_KEYS, "configuration")
        config: dict[str, Any] = {}
        for section_name, expected_keys in SECTION_KEYS.items():
            section = require_mapping(root[section_name], section_name)
            validate_exact_keys(section, expected_keys, section_name)
            config[section_name] = dict(section)

        fastas = config["inputs"]["fastas"]
        if not isinstance(fastas, list) or not fastas:
            raise AF3InputError("inputs.fastas must contain one or more FASTA paths")
        config["inputs"]["fastas"] = [
            resolve_path(item, f"inputs.fastas[{index}]", path.parent)
            for index, item in enumerate(fastas)
        ]
        for fasta in config["inputs"]["fastas"]:
            if not Path(fasta).is_file():
                raise AF3InputError(f"configured FASTA file not found: {fasta}")

        for key in SECTION_KEYS["paths"]:
            config["paths"][key] = resolve_path(
                config["paths"][key], f"paths.{key}", path.parent
            )

        seeds = config["alphafold3"]["model_seeds"]
        if not isinstance(seeds, list) or not seeds:
            raise AF3InputError("alphafold3.model_seeds must be a non-empty list")
        if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
            raise AF3InputError("alphafold3.model_seeds must contain only integers")
        if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
            raise AF3InputError("alphafold3.model_seeds must be between 0 and 2^32-1")
        if len(set(seeds)) != len(seeds):
            raise AF3InputError("alphafold3.model_seeds must not contain duplicates")

        version = config["alphafold3"]["input_version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise AF3InputError("alphafold3.input_version must be an integer")
        if version not in AF3_SUPPORTED_INPUT_VERSIONS:
            supported = ", ".join(map(str, sorted(AF3_SUPPORTED_INPUT_VERSIONS)))
            raise AF3InputError(
                f"unsupported alphafold3.input_version {version}; expected {supported}"
            )

        for key in SECTION_KEYS["execution"]:
            config["execution"][key] = require_bool(
                config["execution"][key], f"execution.{key}"
            )
        for key in SECTION_KEYS["validation"]:
            config["validation"][key] = require_bool(
                config["validation"][key], f"validation.{key}"
            )
        config["logging"]["level"] = logging_level(config["logging"]["level"])
        config["_config_path"] = str(path)
        return config
    except AF3WorkflowError as exc:
        if isinstance(exc, AF3InputError):
            raise
        raise AF3InputError(str(exc)) from exc


def read_fasta(path: str | Path) -> list[FastaRecord]:
    fasta = Path(path).expanduser().resolve(strict=False)
    if not fasta.is_file():
        raise AF3InputError(f"FASTA file not found: {fasta}")
    try:
        lines = fasta.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise AF3InputError(f"FASTA is not valid UTF-8: {fasta}") from exc

    records: list[FastaRecord] = []
    current_header: str | None = None
    sequence_lines: list[str] = []

    def finish_record() -> None:
        if current_header is None:
            return
        sequence = "".join(sequence_lines).upper()
        records.append(
            FastaRecord(
                sequence_id=current_header.split(maxsplit=1)[0] if current_header else "",
                full_header=current_header,
                sequence=sequence,
                source_fasta=fasta,
                record_number=len(records) + 1,
            )
        )

    for line_number, line in enumerate(lines, start=1):
        if line.startswith(">"):
            finish_record()
            current_header = line[1:].strip()
            sequence_lines = []
        elif current_header is None:
            if line.strip():
                raise AF3InputError(
                    f"{fasta}:{line_number}: sequence data occurs before a header"
                )
        else:
            sequence_lines.append("".join(line.split()))
    finish_record()
    if not records:
        raise AF3InputError(f"FASTA contains no sequence records: {fasta}")
    return records


def sanitise_job_name(sequence_id: str) -> str:
    spaceless = sequence_id.replace(" ", "_")
    return "".join(character for character in spaceless if character in JOB_NAME_CHARACTERS)


def validate_records(
    records: Sequence[FastaRecord],
    *,
    fail_on_duplicate_ids: bool = True,
    fail_on_invalid_amino_acids: bool = True,
) -> list[tuple[FastaRecord, str]]:
    errors: list[str] = []
    identifiers: dict[str, list[FastaRecord]] = {}
    job_names: dict[str, list[FastaRecord]] = {}
    validated: list[tuple[FastaRecord, str]] = []
    for record in records:
        location = f"{record.source_fasta} record {record.record_number}"
        if not record.sequence_id:
            errors.append(f"{location}: protein ID is empty")
        if not record.sequence:
            errors.append(f"{location} ({record.sequence_id!r}): sequence is empty")
        invalid = sorted(set(record.sequence) - AF3_SEQUENCE_CHARACTERS)
        if invalid and fail_on_invalid_amino_acids:
            errors.append(
                f"{location} ({record.sequence_id!r}): invalid sequence characters: "
                + ", ".join(repr(item) for item in invalid)
            )
        job_name = sanitise_job_name(record.sequence_id)
        if not job_name:
            errors.append(f"{location}: ID has no AF3 filename-safe characters")
        else:
            try:
                require_safe_job_name(job_name)
            except AF3WorkflowError as exc:
                errors.append(f"{location}: {exc}")
        identifiers.setdefault(record.sequence_id, []).append(record)
        job_names.setdefault(job_name, []).append(record)
        validated.append((record, job_name))

    for sequence_id, occurrences in identifiers.items():
        if len(occurrences) > 1:
            sources = ", ".join(
                f"{record.source_fasta} record {record.record_number}"
                for record in occurrences
            )
            qualifier = "" if fail_on_duplicate_ids else " cannot safely share output"
            errors.append(f"duplicate protein ID {sequence_id!r}{qualifier}: {sources}")
    for job_name, occurrences in job_names.items():
        distinct_ids = sorted({record.sequence_id for record in occurrences})
        if job_name and len(distinct_ids) > 1:
            errors.append(
                f"sanitised AF3 job-name collision {job_name!r}: "
                + ", ".join(repr(item) for item in distinct_ids)
            )
    if errors:
        raise AF3InputError("FASTA validation failed:\n- " + "\n- ".join(errors))
    return validated


def collect_targets(config: Mapping[str, Any]) -> list[Target]:
    records: list[FastaRecord] = []
    for fasta in config["inputs"]["fastas"]:
        records.extend(read_fasta(fasta))
    validated = validate_records(
        records,
        fail_on_duplicate_ids=config["validation"]["fail_on_duplicate_ids"],
        fail_on_invalid_amino_acids=config["validation"][
            "fail_on_invalid_amino_acids"
        ],
    )
    input_dir = Path(config["paths"]["input_json_dir"])
    return [
        Target(record, job_name, input_dir / f"{job_name}.json")
        for record, job_name in validated
    ]


def make_fold_input(target: Target, config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": target.job_name,
        "modelSeeds": list(config["alphafold3"]["model_seeds"]),
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": target.record.sequence,
                    "description": target.record.full_header,
                }
            }
        ],
        "dialect": AF3_DIALECT,
        "version": config["alphafold3"]["input_version"],
    }


def _previous_rows(manifest_path: Path) -> dict[str, dict[str, str]]:
    if not manifest_path.exists():
        return {}
    _rows, indexed = read_manifest(
        manifest_path,
        (
            "sequence_id",
            "af3_job_name",
            "raw_json_path",
            "sequence_sha256",
            "build_status",
            "validation_status",
        ),
    )
    return indexed


def _matches_successful_previous(target: Target, prior: Mapping[str, str] | None) -> bool:
    return bool(
        prior
        and prior.get("build_status") == "success"
        and prior.get("validation_status") == "valid"
        and prior.get("sequence_id") == target.record.sequence_id
        and prior.get("raw_json_path") == str(target.raw_json)
        and prior.get("sequence_length_aa") == str(target.record.sequence_length)
        and prior.get("sequence_sha256") == target.record.sequence_sha256
    )


def build_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build only missing, malformed, stale, or previously failed target JSONs."""

    targets = collect_targets(config)
    if not targets:
        raise AF3InputError("configured FASTAs contain no protein targets")
    input_dir = Path(config["paths"]["input_json_dir"])
    manifest_path = Path(config["paths"]["manifest_path"])
    input_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    previous = _previous_rows(manifest_path)
    rows_by_job: dict[str, dict[str, Any]] = {}
    counts = {
        "fasta_count": len(config["inputs"]["fastas"]),
        "protein_count": len(targets),
        "valid_existing_json_count": 0,
        "newly_generated_json_count": 0,
        "rebuilt_stale_json_count": 0,
        "failed_count": 0,
    }

    for target in targets:
        prior = previous.get(target.job_name)
        existed_before = target.raw_json.exists()
        existing = validate_raw_json(
            target.raw_json,
            expected_job_name=target.job_name,
            expected_sequence=target.record.sequence,
            expected_length=target.record.sequence_length,
        )
        unchanged_success = (
            config["execution"]["resume"]
            and not config["execution"]["overwrite_existing"]
            and _matches_successful_previous(target, prior)
            and existing.valid
        )
        if unchanged_success:
            counts["valid_existing_json_count"] += 1
            rows_by_job[target.job_name] = {
                column: prior.get(column, "") for column in BUILD_MANIFEST_COLUMNS
            }
            LOGGER.info("target=%s action=skip_valid_existing", target.job_name)
            continue

        reason = (
            "forced_overwrite"
            if existing.valid and config["execution"]["overwrite_existing"]
            else "sequence_changed"
            if prior and prior.get("sequence_sha256") != target.record.sequence_sha256
            else "previous_build_not_successful"
            if prior and prior.get("build_status") != "success"
            else "invalid_or_missing_json"
        )
        try:
            atomic_write_text(
                target.raw_json,
                json.dumps(make_fold_input(target, config), indent=2) + "\n",
            )
            verified = validate_raw_json(
                target.raw_json,
                expected_job_name=target.job_name,
                expected_sequence=target.record.sequence,
                expected_length=target.record.sequence_length,
            )
            if not verified.valid:
                raise AF3InputError(
                    f"written raw JSON failed validation: {verified.message}"
                )
            if existed_before:
                counts["rebuilt_stale_json_count"] += 1
            else:
                counts["newly_generated_json_count"] += 1
            status = "success"
            validation_status = "valid"
            notes = reason
        except (AF3WorkflowError, OSError) as exc:
            counts["failed_count"] += 1
            status = "failed"
            validation_status = "invalid"
            notes = str(exc)
        rows_by_job[target.job_name] = {
            "manifest_version": MANIFEST_VERSION,
            "sequence_id": target.record.sequence_id,
            "af3_job_name": target.job_name,
            "source_fasta": target.record.source_fasta,
            "sequence_length_aa": target.record.sequence_length,
            "raw_json_path": target.raw_json,
            "sequence_sha256": target.record.sequence_sha256,
            "build_status": status,
            "validation_status": validation_status,
            "build_timestamp": utc_now(),
            "notes": notes,
        }
        atomic_write_tsv(
            manifest_path,
            BUILD_MANIFEST_COLUMNS,
            (rows_by_job[item.job_name] for item in targets if item.job_name in rows_by_job),
        )

    atomic_write_tsv(
        manifest_path,
        BUILD_MANIFEST_COLUMNS,
        (rows_by_job[target.job_name] for target in targets),
    )
    summary = {
        "manifest_version": MANIFEST_VERSION,
        "stage": "build_inputs",
        "generated_at": utc_now(),
        "config_path": config["_config_path"],
        "manifest_path": str(manifest_path),
        **counts,
    }
    atomic_write_json(manifest_path.with_name("build_inputs_summary.json"), summary)
    LOGGER.info("build summary %s", " ".join(f"{key}={value}" for key, value in counts.items()))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="build-stage YAML path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"]),
            format="%(asctime)s %(levelname)s %(message)s",
        )
        summary = build_inputs(config)
        return 1 if summary["failed_count"] else 0
    except (AF3WorkflowError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
