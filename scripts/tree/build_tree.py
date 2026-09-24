#!/usr/bin/env python3
"""Combine protein FASTAs, align them with MAFFT, and infer an IQ-TREE tree."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml


LOGGER = logging.getLogger("tree")

DEFAULT_CONFIG: dict[str, Any] = {
    "inputs": {"fastas": []},
    "output": {"directory": None, "prefix": "hd_tree"},
    "mafft": {"executable": "mafft", "mode": "auto"},
    "iqtree": {
        "executable": "auto",
        "model": "MFP",
        "bootstrap_replicates": 1000,
        "alrt_replicates": 1000,
        "threads": "AUTO",
    },
    "validation": {"fail_on_duplicate_ids": True, "minimum_sequences": 3},
    "execution": {"overwrite": False},
    "logging": {"level": "INFO"},
}

MANIFEST_COLUMNS = (
    "sequence_id", "source_fasta", "sequence_length_aa", "input_order",
)
ALLOWED_PROTEIN_CHARACTERS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO*-?.")
SAFE_PREFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
IQTREE_SUFFIXES = (
    ".treefile", ".iqtree", ".log", ".mldist", ".model.gz",
    ".splits.nex", ".contree", ".ckp.gz", ".bionj", ".uniqueseq.phy",
    ".best_scheme.nex", ".model", ".runtrees", ".boottrees", ".splits",
    ".ufboot", ".suptree", ".rootstrap.nex", ".rootstrap.tsv",
    ".siteprob", ".state", ".ancestral.gz",
)


class TreeError(ValueError):
    """Indicate invalid configuration, inputs, tool output, or run state."""


class FastaValidationError(TreeError):
    """Indicate invalid FASTA content."""


class ExternalToolError(TreeError):
    """Indicate a failed MAFFT or IQ-TREE execution."""

    def __init__(
        self, message: str, *, tool: str = "", returncode: int | None = None
    ) -> None:
        super().__init__(message)
        self.tool = tool
        self.returncode = returncode


@dataclass(frozen=True)
class SequenceRecord:
    """One validated protein record with source provenance and stable order."""

    sequence_id: str
    header: str
    sequence: str
    source_fasta: str
    input_order: int


@dataclass(frozen=True)
class DuplicateId:
    """One repeated ID and the first and subsequent source paths."""

    sequence_id: str
    first_source_fasta: str
    second_source_fasta: str


def strict_merge(template: Any, user: Any, path: str = "") -> Any:
    """Merge user YAML into a template while rejecting unknown keys."""
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise TreeError(f"{path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            raise TreeError(
                f"{path or 'config'}: unknown keys: {', '.join(unknown)}"
            )
        return {
            key: strict_merge(value, user[key], f"{path}.{key}".strip("."))
            if key in user else value
            for key, value in template.items()
        }
    return user


def _resolve_path(value: str, config_path: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = config_path.parent / expanded
    return expanded.resolve()


def _require_bool(config: dict[str, Any], section: str, key: str) -> None:
    if not isinstance(config[section][key], bool):
        raise TreeError(f"{section}.{key} must be true or false")


def _optional_nonnegative_integer(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TreeError(f"{name} must be null or a non-negative integer")
    return value


def load_config(path: Path | str) -> dict[str, Any]:
    """Load, strictly validate, and path-resolve ``configs/tree.yaml``."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        user = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise TreeError(f"Invalid YAML in {config_path}: {exc}") from exc
    config = strict_merge(DEFAULT_CONFIG, user)

    fastas = config["inputs"]["fastas"]
    if not isinstance(fastas, list) or not fastas:
        raise TreeError("inputs.fastas must be a list of one or more paths")
    resolved_fastas: list[str] = []
    for index, value in enumerate(fastas):
        if not isinstance(value, str) or not value.strip():
            raise TreeError(f"inputs.fastas[{index}] must be a non-empty path")
        resolved = _resolve_path(value, config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Configured FASTA not found: {resolved}")
        resolved_fastas.append(str(resolved))
    config["inputs"]["fastas"] = resolved_fastas

    output = config["output"]["directory"]
    if not isinstance(output, str) or not output.strip():
        raise TreeError("output.directory is required")
    config["output"]["directory"] = str(_resolve_path(output, config_path))
    prefix = config["output"]["prefix"]
    if not isinstance(prefix, str) or not SAFE_PREFIX.fullmatch(prefix):
        raise TreeError(
            "output.prefix must be a filename-safe token beginning with a letter or digit"
        )

    mafft_executable = config["mafft"]["executable"]
    if not isinstance(mafft_executable, str) or not mafft_executable.strip():
        raise TreeError("mafft.executable must be a non-empty string")
    config["mafft"]["executable"] = mafft_executable.strip()
    if config["mafft"]["mode"] != "auto":
        raise TreeError("mafft.mode currently supports only: auto")

    iqtree_executable = config["iqtree"]["executable"]
    if not isinstance(iqtree_executable, str) or not iqtree_executable.strip():
        raise TreeError("iqtree.executable must be 'auto' or a non-empty executable")
    config["iqtree"]["executable"] = iqtree_executable.strip()
    model = config["iqtree"]["model"]
    if not isinstance(model, str) or not model.strip():
        raise TreeError("iqtree.model must be a non-empty string")
    config["iqtree"]["model"] = model.strip()
    for key in ("bootstrap_replicates", "alrt_replicates"):
        config["iqtree"][key] = _optional_nonnegative_integer(
            config["iqtree"][key], f"iqtree.{key}"
        )
    threads = config["iqtree"]["threads"]
    if isinstance(threads, str):
        if threads.upper() != "AUTO":
            raise TreeError("iqtree.threads must be AUTO or a positive integer")
        config["iqtree"]["threads"] = "AUTO"
    elif isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise TreeError("iqtree.threads must be AUTO or a positive integer")

    _require_bool(config, "validation", "fail_on_duplicate_ids")
    minimum = config["validation"]["minimum_sequences"]
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        raise TreeError("validation.minimum_sequences must be a positive integer")
    _require_bool(config, "execution", "overwrite")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise TreeError(f"Invalid logging.level: {level!r}")
    config["_config_path"] = str(config_path)
    return config


def _validate_sequence(sequence: str, path: Path, sequence_id: str) -> None:
    invalid = sorted(set(sequence.upper()) - ALLOWED_PROTEIN_CHARACTERS)
    if invalid:
        display = "".join(invalid)
        raise FastaValidationError(
            f"{path}: {sequence_id}: non-protein sequence character(s): {display!r}"
        )


def read_fasta(path: Path, starting_order: int = 1) -> list[SequenceRecord]:
    """Read one protein FASTA without changing headers or residues."""
    records: list[SequenceRecord] = []
    header: str | None = None
    sequence_lines: list[str] = []

    def finish_record() -> None:
        if header is None:
            return
        sequence_id = header.split(None, 1)[0].strip()
        if not sequence_id:
            raise FastaValidationError(f"{path}: FASTA header has no sequence ID")
        sequence = "".join(sequence_lines)
        if not sequence:
            raise FastaValidationError(f"{path}: {sequence_id}: empty sequence")
        _validate_sequence(sequence, path, sequence_id)
        records.append(SequenceRecord(
            sequence_id=sequence_id,
            header=header,
            sequence=sequence,
            source_fasta=str(path.resolve()),
            input_order=starting_order + len(records),
        ))

    with path.open(encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if line.startswith(">"):
                finish_record()
                header = line[1:]
                sequence_lines = []
                if not header.strip():
                    raise FastaValidationError(
                        f"{path}:{line_number}: empty FASTA header"
                    )
            elif header is None:
                if line.strip():
                    raise FastaValidationError(
                        f"{path}:{line_number}: sequence before first FASTA header"
                    )
            else:
                sequence_lines.append("".join(line.split()))
    finish_record()
    if not records:
        raise FastaValidationError(f"{path}: FASTA contains no sequence records")
    return records


def load_fasta_collection(
    paths: Sequence[str], fail_on_duplicate_ids: bool = True,
) -> tuple[list[SequenceRecord], list[DuplicateId]]:
    """Load all FASTAs in YAML/record order and detect collection-wide IDs."""
    records: list[SequenceRecord] = []
    first_sources: dict[str, str] = {}
    duplicates: list[DuplicateId] = []
    for value in paths:
        fasta_records = read_fasta(Path(value), len(records) + 1)
        for record in fasta_records:
            if record.sequence_id in first_sources:
                duplicates.append(DuplicateId(
                    record.sequence_id,
                    first_sources[record.sequence_id],
                    record.source_fasta,
                ))
            else:
                first_sources[record.sequence_id] = record.source_fasta
            records.append(record)
    if duplicates and fail_on_duplicate_ids:
        details = "; ".join(
            f"duplicate ID={item.sequence_id!r}, first source FASTA="
            f"{item.first_source_fasta}, second source FASTA={item.second_source_fasta}"
            for item in duplicates
        )
        raise FastaValidationError(details)
    return records, duplicates


def validate_minimum_sequences(
    records: Sequence[SequenceRecord], minimum_sequences: int,
) -> None:
    """Require the configured number of unique sequence IDs."""
    unique = len({record.sequence_id for record in records})
    if unique < minimum_sequences:
        raise FastaValidationError(
            f"Too few unique sequences: found {unique}, require at least "
            f"{minimum_sequences}"
        )


def render_combined_fasta(records: Sequence[SequenceRecord]) -> str:
    """Render validated records in deterministic YAML/record order."""
    lines: list[str] = []
    for record in records:
        lines.append(">" + record.header)
        lines.extend(
            record.sequence[offset:offset + 80]
            for offset in range(0, len(record.sequence), 80)
        )
    return "\n".join(lines) + ("\n" if lines else "")


def render_manifest(records: Sequence[SequenceRecord]) -> str:
    """Render one provenance row per input sequence."""
    rows = ({
        "sequence_id": record.sequence_id,
        "source_fasta": record.source_fasta,
        "sequence_length_aa": len(record.sequence),
        "input_order": record.input_order,
    } for record in records)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.seek(0)
        return handle.read()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
        prefix=f".{path.name}.", delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def resolve_executable(
    configured: str,
    which: Callable[[str], str | None] | None = None,
) -> str:
    """Resolve one configured executable name or path."""
    finder = which or shutil.which
    found = finder(configured)
    if not found:
        raise ExternalToolError(f"Executable not found on PATH: {configured}")
    return str(Path(found).resolve())


def resolve_iqtree_executable(
    configured: str,
    which: Callable[[str], str | None] | None = None,
) -> str:
    """Resolve auto as iqtree2 then iqtree, or resolve an explicit value."""
    finder = which or shutil.which
    if configured != "auto":
        return resolve_executable(configured, finder)
    for candidate in ("iqtree2", "iqtree"):
        found = finder(candidate)
        if found:
            return str(Path(found).resolve())
    raise ExternalToolError(
        "IQ-TREE not found on PATH (tried iqtree2, then iqtree)"
    )


def resolve_threads(configured: str | int, environ: dict[str, str] | None = None) -> str | int:
    """Resolve AUTO from Slurm and cap explicit threads to the allocation."""
    environment = environ if environ is not None else os.environ
    allocated_raw = environment.get("SLURM_CPUS_PER_TASK", "").strip()
    allocated: int | None = None
    if allocated_raw:
        try:
            allocated = int(allocated_raw)
        except ValueError as exc:
            raise TreeError(
                f"Invalid SLURM_CPUS_PER_TASK value: {allocated_raw!r}"
            ) from exc
        if allocated < 1:
            raise TreeError(f"Invalid SLURM_CPUS_PER_TASK value: {allocated_raw!r}")
    if configured == "AUTO":
        return allocated if allocated is not None else "AUTO"
    if allocated is not None and configured > allocated:
        LOGGER.warning(
            "Capping iqtree.threads=%d to SLURM_CPUS_PER_TASK=%d",
            configured, allocated,
        )
        return allocated
    return configured


def build_mafft_command(executable: str, mode: str, input_fasta: Path) -> list[str]:
    """Build the deliberately small supported MAFFT command."""
    if mode != "auto":
        raise TreeError(f"Unsupported MAFFT mode: {mode}")
    return [executable, "--auto", str(input_fasta)]


def build_iqtree_command(
    executable: str,
    alignment: Path,
    output_prefix: Path,
    model: str,
    bootstrap_replicates: int | None,
    alrt_replicates: int | None,
    threads: str | int,
) -> list[str]:
    """Build the IQ-TREE 2/3 command used for protein inference."""
    command = [executable, "-s", str(alignment), "-m", model]
    if bootstrap_replicates:
        command.extend(["-B", str(bootstrap_replicates)])
    if alrt_replicates:
        command.extend(["--alrt", str(alrt_replicates)])
    command.extend(["-T", str(threads), "--prefix", str(output_prefix)])
    return command


def command_text(command: Sequence[str]) -> str:
    """Return an exact shell-readable representation for logs and summaries."""
    return shlex.join(command)


def executable_version(executable: str) -> str:
    """Return the first useful line from ``--version`` without shell use."""
    result = subprocess.run(
        [executable, "--version"], text=True, capture_output=True, check=False
    )
    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    return output.splitlines()[0].strip() if output else f"return_code={result.returncode}"


def validate_alignment(
    alignment_path: Path,
    input_records: Sequence[SequenceRecord],
) -> tuple[int, int]:
    """Validate MAFFT output membership, multiplicity, and aligned lengths."""
    if not alignment_path.is_file() or alignment_path.stat().st_size == 0:
        raise TreeError(f"MAFFT alignment is missing or empty: {alignment_path}")
    aligned = read_fasta(alignment_path)
    input_ids = Counter(record.sequence_id for record in input_records)
    aligned_ids = Counter(record.sequence_id for record in aligned)
    if input_ids != aligned_ids:
        missing = sorted((input_ids - aligned_ids).elements())
        unexpected = sorted((aligned_ids - input_ids).elements())
        raise TreeError(
            "Alignment IDs do not match input IDs exactly: "
            f"missing={missing}; unexpected_or_repeated={unexpected}"
        )
    lengths = {len(record.sequence) for record in aligned}
    if len(lengths) != 1:
        raise TreeError(
            "Aligned sequences do not have equal lengths: "
            + ", ".join(str(value) for value in sorted(lengths))
        )
    return len(aligned), next(iter(lengths))


def owned_output_paths(output_dir: Path, prefix: str) -> list[Path]:
    """Return only files this utility is authorized to replace."""
    paths = [
        output_dir / f"{prefix}.input.faa",
        output_dir / f"{prefix}.sequence_manifest.tsv",
        output_dir / f"{prefix}.aligned.faa",
        output_dir / f"{prefix}.mafft.log",
        output_dir / f"{prefix}.iqtree.runner.log",
        output_dir / "run_summary.json",
        output_dir / "run_config.resolved.yaml",
    ]
    paths.extend(output_dir / f"{prefix}{suffix}" for suffix in IQTREE_SUFFIXES)
    return paths


def prepare_output(config: dict[str, Any]) -> Path:
    """Enforce controlled existing-output behavior and create the directory."""
    output_dir = Path(config["output"]["directory"])
    owned = owned_output_paths(output_dir, config["output"]["prefix"])
    existing = [path for path in owned if path.exists()]
    if existing and not config["execution"]["overwrite"]:
        raise FileExistsError(
            "Tree outputs already exist and execution.overwrite=false: "
            + ", ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if config["execution"]["overwrite"]:
        for path in existing:
            if path.is_file() or path.is_symlink():
                path.unlink()
    return output_dir


def _public_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def _write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    _atomic_write(
        output_dir / "run_summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


def run_mafft(
    command: Sequence[str], alignment_path: Path, log_path: Path,
) -> int:
    """Run MAFFT, sending alignment and diagnostic streams to separate files."""
    temporary_alignment = alignment_path.with_name(f".{alignment_path.name}.tmp")
    LOGGER.info("MAFFT command: %s", command_text(command))
    with temporary_alignment.open("w", encoding="utf-8") as alignment_handle, log_path.open(
        "w", encoding="utf-8"
    ) as log_handle:
        result = subprocess.run(
            list(command), stdout=alignment_handle, stderr=log_handle,
            text=True, check=False,
        )
    if result.returncode != 0:
        temporary_alignment.unlink(missing_ok=True)
        raise ExternalToolError(
            f"MAFFT failed with return code {result.returncode}; see {log_path}",
            tool="mafft", returncode=result.returncode,
        )
    os.replace(temporary_alignment, alignment_path)
    return result.returncode


def run_iqtree(command: Sequence[str], runner_log_path: Path) -> int:
    """Run IQ-TREE with combined console output retained separately."""
    LOGGER.info("IQ-TREE command: %s", command_text(command))
    with runner_log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            list(command), stdout=handle, stderr=subprocess.STDOUT,
            text=True, check=False,
        )
    if result.returncode != 0:
        raise ExternalToolError(
            f"IQ-TREE failed with return code {result.returncode}; see {runner_log_path}",
            tool="iqtree", returncode=result.returncode,
        )
    return result.returncode


def run_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Run FASTA validation, one MAFFT alignment, and one IQ-TREE inference."""
    output_dir = prepare_output(config)
    prefix = config["output"]["prefix"]
    input_path = output_dir / f"{prefix}.input.faa"
    manifest_path = output_dir / f"{prefix}.sequence_manifest.tsv"
    alignment_path = output_dir / f"{prefix}.aligned.faa"
    mafft_log_path = output_dir / f"{prefix}.mafft.log"
    iqtree_runner_log = output_dir / f"{prefix}.iqtree.runner.log"
    tree_prefix = output_dir / prefix
    treefile_path = output_dir / f"{prefix}.treefile"

    summary: dict[str, Any] = {
        "status": "running",
        "input_fasta_count": len(config["inputs"]["fastas"]),
        "input_fasta_paths": list(config["inputs"]["fastas"]),
        "minimum_sequence_requirement": config["validation"]["minimum_sequences"],
        "mafft_return_status": None,
        "iqtree_return_status": None,
    }
    try:
        records, duplicates = load_fasta_collection(
            config["inputs"]["fastas"], fail_on_duplicate_ids=False
        )
        summary.update({
            "total_sequence_count": len(records),
            "unique_sequence_count": len({record.sequence_id for record in records}),
            "duplicate_count": len(duplicates),
            "duplicates": [
                {
                    "sequence_id": item.sequence_id,
                    "first_source_fasta": item.first_source_fasta,
                    "second_source_fasta": item.second_source_fasta,
                }
                for item in duplicates
            ],
        })
        if duplicates and config["validation"]["fail_on_duplicate_ids"]:
            details = "; ".join(
                f"duplicate ID={item.sequence_id!r}, first source FASTA="
                f"{item.first_source_fasta}, second source FASTA="
                f"{item.second_source_fasta}"
                for item in duplicates
            )
            raise FastaValidationError(details)
        validate_minimum_sequences(records, config["validation"]["minimum_sequences"])
        _atomic_write(input_path, render_combined_fasta(records))
        _atomic_write(manifest_path, render_manifest(records))

        mafft_executable = resolve_executable(config["mafft"]["executable"])
        iqtree_executable = resolve_iqtree_executable(config["iqtree"]["executable"])
        threads = resolve_threads(config["iqtree"]["threads"])
        mafft_version = executable_version(mafft_executable)
        iqtree_version = executable_version(iqtree_executable)
        mafft_command = build_mafft_command(
            mafft_executable, config["mafft"]["mode"], input_path
        )
        iqtree_command = build_iqtree_command(
            iqtree_executable,
            alignment_path,
            tree_prefix,
            config["iqtree"]["model"],
            config["iqtree"]["bootstrap_replicates"],
            config["iqtree"]["alrt_replicates"],
            threads,
        )
        summary.update({
            "mafft_executable_path": mafft_executable,
            "mafft_version": mafft_version,
            "mafft_command": command_text(mafft_command),
            "iqtree_executable_path": iqtree_executable,
            "iqtree_version": iqtree_version,
            "iqtree_model_setting": config["iqtree"]["model"],
            "bootstrap_replicates": config["iqtree"]["bootstrap_replicates"],
            "alrt_replicates": config["iqtree"]["alrt_replicates"],
            "thread_count": threads,
            "iqtree_command": command_text(iqtree_command),
            "primary_treefile_path": str(treefile_path),
        })
        resolved = yaml.safe_load(yaml.safe_dump(_public_config(config)))
        resolved["mafft"]["executable"] = mafft_executable
        resolved["iqtree"]["executable"] = iqtree_executable
        resolved["iqtree"]["threads"] = threads
        _atomic_write(
            output_dir / "run_config.resolved.yaml",
            yaml.safe_dump(resolved, sort_keys=False),
        )

        summary["mafft_return_status"] = run_mafft(
            mafft_command, alignment_path, mafft_log_path
        )
        aligned_count, alignment_length = validate_alignment(alignment_path, records)
        summary["alignment_sequence_count"] = aligned_count
        summary["alignment_length"] = alignment_length

        summary["iqtree_return_status"] = run_iqtree(
            iqtree_command, iqtree_runner_log
        )
        if not treefile_path.is_file() or treefile_path.stat().st_size == 0:
            raise ExternalToolError(
                f"IQ-TREE returned success but primary treefile is missing: {treefile_path}"
            )
        summary["status"] = "completed"
        _write_summary(output_dir, summary)
        LOGGER.info("Tree completed: %s", treefile_path)
        return summary
    except Exception as exc:
        if isinstance(exc, ExternalToolError) and exc.returncode is not None:
            summary[f"{exc.tool}_return_status"] = exc.returncode
        summary["status"] = "failed"
        summary["error"] = str(exc)
        _write_summary(output_dir, summary)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path,
        help="Tree YAML containing all input, output, and analysis settings",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"].upper()),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        summary = run_pipeline(config)
    except (TreeError, FileNotFoundError, FileExistsError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
