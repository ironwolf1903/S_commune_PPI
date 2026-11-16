#!/usr/bin/env python3
"""Assign deterministic, globally unique primary IDs to FASTA records.

The utility never deduplicates records.  Each output record receives a
terminal ``__hash_<digest>`` suffix derived from its source file, one-based
record index, complete original header, and sequence.  Including source and
record index keeps even exact duplicate records distinct, while the mapping
manifest preserves full provenance.

Outputs are prepared and validated before any target is installed. Existing
targets can only be replaced with ``--overwrite`` and are archived first;
rewriting an input path additionally requires the explicit ``--in-place``
guard.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from textwrap import wrap
from typing import Iterable, Iterator, TextIO


HASH_SCHEME = "blake2b-record-v1"
HASH_SUFFIX_RE = re.compile(r"__hash_[0-9a-f]{16,64}$", re.IGNORECASE)
FASTA_EXTENSIONS = {".fa", ".faa", ".fasta", ".fas", ".fsa"}
MANIFEST_COLUMNS = (
    "new_id",
    "record_hash",
    "original_id",
    "original_header",
    "source_file",
    "source_record_index",
    "sequence_length",
    "sequence_hash",
    "original_id_occurrences",
    "sequence_occurrences",
    "exact_record_occurrences",
    "output_file",
)


class UniqueFastaIdError(ValueError):
    """Indicate an invalid input or an unsafe output state."""


@dataclass(frozen=True)
class FastaRecord:
    """One parsed FASTA record."""

    header: str
    primary_id: str
    description: str
    sequence: str


@dataclass(frozen=True)
class FilePair:
    """One input FASTA and its output FASTA."""

    input_path: Path
    output_path: Path
    source_label: str
    output_label: str


@dataclass(frozen=True)
class AssignedRecord:
    """One input record and its assigned unique output identity."""

    source_label: str
    output_label: str
    source_record_index: int
    original: FastaRecord
    new_id: str
    record_hash: str
    sequence_hash: str
    original_id_occurrences: int
    sequence_occurrences: int
    exact_record_occurrences: int

    @property
    def new_header(self) -> str:
        if self.original.description:
            return f"{self.new_id} {self.original.description}"
        return self.new_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Assign collision-checked terminal hashes to FASTA IDs without "
            "removing or merging any records."
        )
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Root used to resolve relative paths and encode stable source labels.",
    )
    parser.add_argument(
        "--pair",
        required=True,
        nargs=2,
        action="append",
        metavar=("INPUT", "OUTPUT"),
        help="Input/output FASTA pair, relative to --root unless absolute. Repeatable.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("fasta_header_hash_manifest.tsv"),
        help="Mapping TSV, relative to --root unless absolute.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("fasta_header_hash_summary.json"),
        help="Run summary JSON, relative to --root unless absolute.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("header_hash_archive"),
        help="Where replaced outputs/manifests are archived, relative to --root.",
    )
    parser.add_argument(
        "--digest-bytes",
        type=int,
        default=16,
        help="BLAKE2b digest size in bytes (8-32; default: 16, yielding 32 hex characters).",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=80,
        help="Output FASTA sequence line width (default: 80).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help=(
            "Permit an OUTPUT to equal its INPUT. The original is archived and "
            "replacement remains atomic."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs after archiving them.",
    )
    return parser


def resolve_under_root(value: Path, root: Path, label: str) -> tuple[Path, str]:
    path = value if value.is_absolute() else root / value
    path = path.resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise UniqueFastaIdError(f"{label} must be inside --root ({root}): {path}") from exc
    return path, relative.as_posix()


def validate_paths(args: argparse.Namespace) -> tuple[Path, list[FilePair], Path, Path, Path]:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise UniqueFastaIdError(f"Root directory does not exist: {root}")
    if not 8 <= args.digest_bytes <= 32:
        raise UniqueFastaIdError("--digest-bytes must be between 8 and 32")
    if args.line_width < 1:
        raise UniqueFastaIdError("--line-width must be a positive integer")

    pairs: list[FilePair] = []
    input_paths: set[Path] = set()
    output_paths: set[Path] = set()
    for raw_input, raw_output in args.pair:
        input_path, source_label = resolve_under_root(Path(raw_input), root, "Input FASTA")
        output_path, output_label = resolve_under_root(Path(raw_output), root, "Output FASTA")
        if input_path.suffix.lower() not in FASTA_EXTENSIONS:
            raise UniqueFastaIdError(f"Unsupported input FASTA extension: {input_path}")
        if output_path.suffix.lower() not in FASTA_EXTENSIONS:
            raise UniqueFastaIdError(f"Unsupported output FASTA extension: {output_path}")
        if not input_path.is_file():
            raise UniqueFastaIdError(f"Input FASTA does not exist: {input_path}")
        if input_path == output_path and not args.in_place:
            raise UniqueFastaIdError(
                f"Input and output are identical; pass --in-place explicitly: {input_path}"
            )
        if input_path in input_paths:
            raise UniqueFastaIdError(f"Input FASTA was supplied more than once: {input_path}")
        if output_path in output_paths:
            raise UniqueFastaIdError(f"Output FASTA was supplied more than once: {output_path}")
        input_paths.add(input_path)
        output_paths.add(output_path)
        pairs.append(FilePair(input_path, output_path, source_label, output_label))

    allowed_in_place = {
        pair.input_path for pair in pairs if pair.input_path == pair.output_path
    }
    unexpected_overlap = (input_paths & output_paths) - allowed_in_place
    if unexpected_overlap:
        overlap = sorted(str(path) for path in unexpected_overlap)
        raise UniqueFastaIdError(
            "An output may only overlap its own paired input in --in-place mode: "
            + ", ".join(overlap)
        )

    manifest, _ = resolve_under_root(args.manifest, root, "Manifest")
    summary, _ = resolve_under_root(args.summary, root, "Summary")
    archive_dir, _ = resolve_under_root(args.archive_dir, root, "Archive directory")
    targets = output_paths | {manifest, summary}
    existing = sorted(path for path in targets if path.exists())
    if existing and not args.overwrite:
        raise UniqueFastaIdError(
            "Outputs already exist; pass --overwrite to archive and replace them: "
            + ", ".join(str(path) for path in existing)
        )
    return root, pairs, manifest, summary, archive_dir


def parse_fasta(path: Path) -> Iterator[FastaRecord]:
    header: str | None = None
    sequence_lines: list[str] = []

    def emit(current_header: str, lines: Iterable[str]) -> FastaRecord:
        pieces = current_header.split(maxsplit=1)
        primary_id = pieces[0]
        description = pieces[1] if len(pieces) == 2 else ""
        sequence = "".join(lines)
        if not primary_id:
            raise UniqueFastaIdError(f"{path}: FASTA record has an empty primary ID")
        if HASH_SUFFIX_RE.search(primary_id):
            raise UniqueFastaIdError(
                f"{path}: input ID is already terminally hashed; refusing to double-hash: {primary_id}"
            )
        if not sequence:
            raise UniqueFastaIdError(f"{path}: FASTA record {primary_id!r} has an empty sequence")
        return FastaRecord(current_header, primary_id, description, sequence)

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if line.startswith(">"):
                if header is not None:
                    yield emit(header, sequence_lines)
                header = line[1:].strip()
                sequence_lines = []
                if not header:
                    raise UniqueFastaIdError(f"{path}:{line_number}: empty FASTA header")
            elif header is None:
                if line.strip():
                    raise UniqueFastaIdError(
                        f"{path}:{line_number}: sequence content precedes the first header"
                    )
            else:
                compact = "".join(line.split())
                if compact:
                    sequence_lines.append(compact)
    if header is None:
        raise UniqueFastaIdError(f"{path}: no FASTA records found")
    yield emit(header, sequence_lines)


def update_framed(hasher: object, text: str) -> None:
    encoded = text.encode("utf-8")
    hasher.update(len(encoded).to_bytes(8, "big"))
    hasher.update(encoded)


def record_digest(
    source_label: str,
    record_index: int,
    header: str,
    sequence: str,
    digest_bytes: int,
) -> str:
    hasher = hashlib.blake2b(digest_size=digest_bytes, person=b"ScPredFastaIDv1")
    for value in (HASH_SCHEME, source_label, str(record_index), header, sequence):
        update_framed(hasher, value)
    return hasher.hexdigest()


def sequence_digest(sequence: str) -> str:
    return hashlib.blake2b(
        sequence.encode("utf-8"), digest_size=16, person=b"ScPredSeqHashv1"
    ).hexdigest()


def assign_records(
    pairs: list[FilePair], digest_bytes: int
) -> tuple[dict[Path, list[AssignedRecord]], dict[str, int]]:
    parsed: dict[Path, list[FastaRecord]] = {
        pair.input_path: list(parse_fasta(pair.input_path)) for pair in pairs
    }
    all_records = [record for pair in pairs for record in parsed[pair.input_path]]
    original_id_counts = Counter(record.primary_id for record in all_records)
    sequence_counts = Counter(record.sequence for record in all_records)
    exact_counts = Counter((record.header, record.sequence) for record in all_records)

    assignments: dict[Path, list[AssignedRecord]] = {}
    seen_new_ids: dict[str, tuple[str, int]] = {}
    for pair in pairs:
        assigned: list[AssignedRecord] = []
        for index, record in enumerate(parsed[pair.input_path], start=1):
            digest = record_digest(
                pair.source_label, index, record.header, record.sequence, digest_bytes
            )
            new_id = f"{record.primary_id}__hash_{digest}"
            prior = seen_new_ids.get(new_id)
            if prior is not None:
                raise UniqueFastaIdError(
                    "Generated-ID collision; no outputs were written. "
                    f"{new_id} maps to both {prior[0]} record {prior[1]} and "
                    f"{pair.source_label} record {index}. Increase --digest-bytes."
                )
            seen_new_ids[new_id] = (pair.source_label, index)
            assigned.append(
                AssignedRecord(
                    source_label=pair.source_label,
                    output_label=pair.output_label,
                    source_record_index=index,
                    original=record,
                    new_id=new_id,
                    record_hash=digest,
                    sequence_hash=sequence_digest(record.sequence),
                    original_id_occurrences=original_id_counts[record.primary_id],
                    sequence_occurrences=sequence_counts[record.sequence],
                    exact_record_occurrences=exact_counts[(record.header, record.sequence)],
                )
            )
        assignments[pair.output_path] = assigned

    summary_counts = {
        "records": len(all_records),
        "unique_original_ids": len(original_id_counts),
        "duplicate_original_id_groups": sum(count > 1 for count in original_id_counts.values()),
        "records_beyond_unique_original_ids": len(all_records) - len(original_id_counts),
        "unique_sequences": len(sequence_counts),
        "duplicate_sequence_groups": sum(count > 1 for count in sequence_counts.values()),
        "records_beyond_unique_sequences": len(all_records) - len(sequence_counts),
        "exact_duplicate_record_groups": sum(count > 1 for count in exact_counts.values()),
    }
    return assignments, summary_counts


def write_fasta(path: Path, records: Iterable[AssignedRecord], line_width: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(f">{record.new_header}\n")
            for line in wrap(record.original.sequence, width=line_width):
                handle.write(f"{line}\n")


def temporary_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.tmp.", dir=target.parent
    )
    os.close(descriptor)
    return Path(name)


def write_manifest(path: Path, assignments: dict[Path, list[AssignedRecord]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for output_path in sorted(assignments, key=str):
            for record in assignments[output_path]:
                writer.writerow(
                    {
                        "new_id": record.new_id,
                        "record_hash": record.record_hash,
                        "original_id": record.original.primary_id,
                        "original_header": record.original.header,
                        "source_file": record.source_label,
                        "source_record_index": record.source_record_index,
                        "sequence_length": len(record.original.sequence),
                        "sequence_hash": record.sequence_hash,
                        "original_id_occurrences": record.original_id_occurrences,
                        "sequence_occurrences": record.sequence_occurrences,
                        "exact_record_occurrences": record.exact_record_occurrences,
                        "output_file": record.output_label,
                    }
                )


def validate_prepared_outputs(
    prepared: dict[Path, Path], assignments: dict[Path, list[AssignedRecord]]
) -> None:
    seen_ids: set[str] = set()
    for output_path, temporary in prepared.items():
        observed = list(parse_fasta_allow_hashes(temporary))
        expected = assignments[output_path]
        if len(observed) != len(expected):
            raise UniqueFastaIdError(
                f"Prepared output count mismatch for {output_path}: {len(observed)} != {len(expected)}"
            )
        for observed_record, expected_record in zip(observed, expected):
            if observed_record.primary_id != expected_record.new_id:
                raise UniqueFastaIdError(
                    f"Prepared ID mismatch in {output_path}: {observed_record.primary_id}"
                )
            if observed_record.sequence != expected_record.original.sequence:
                raise UniqueFastaIdError(
                    f"Prepared sequence changed in {output_path}: {expected_record.new_id}"
                )
            if observed_record.primary_id in seen_ids:
                raise UniqueFastaIdError(
                    f"Prepared outputs contain a duplicate primary ID: {observed_record.primary_id}"
                )
            seen_ids.add(observed_record.primary_id)
    expected_total = sum(len(records) for records in assignments.values())
    if len(seen_ids) != expected_total:
        raise UniqueFastaIdError(
            f"Global unique-ID validation failed: {len(seen_ids)} IDs for {expected_total} records"
        )


def parse_fasta_allow_hashes(path: Path) -> Iterator[FastaRecord]:
    """Parse generated FASTA without the double-hashing guard."""
    header: str | None = None
    sequence_lines: list[str] = []

    def emit(current_header: str, lines: Iterable[str]) -> FastaRecord:
        pieces = current_header.split(maxsplit=1)
        primary_id = pieces[0]
        description = pieces[1] if len(pieces) == 2 else ""
        sequence = "".join(lines)
        if not primary_id or not sequence:
            raise UniqueFastaIdError(f"Invalid generated FASTA record in {path}")
        return FastaRecord(current_header, primary_id, description, sequence)

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line.startswith(">"):
                if header is not None:
                    yield emit(header, sequence_lines)
                header = line[1:].strip()
                sequence_lines = []
            elif header is not None:
                compact = "".join(line.split())
                if compact:
                    sequence_lines.append(compact)
    if header is not None:
        yield emit(header, sequence_lines)


def archive_existing(
    targets: Iterable[Path], root: Path, archive_dir: Path
) -> tuple[Path | None, dict[Path, Path]]:
    existing = [path for path in targets if path.exists()]
    if not existing:
        return None, {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = archive_dir / f"{stamp}_{os.getpid()}"
    archived: dict[Path, Path] = {}
    for path in existing:
        destination = run_dir / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        archived[path] = destination
    return run_dir, archived


def install_transaction(
    prepared: dict[Path, Path],
    root: Path,
    archive_dir: Path,
) -> Path | None:
    targets = list(prepared)
    archive_run, archived = archive_existing(targets, root, archive_dir)
    existed_before = {path: path in archived for path in targets}
    installed: list[Path] = []
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(prepared[target], target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            if existed_before[target]:
                shutil.copy2(archived[target], target)
            else:
                target.unlink(missing_ok=True)
        raise
    return archive_run


def cleanup_temporaries(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def run(args: argparse.Namespace) -> dict[str, object]:
    root, pairs, manifest, summary_path, archive_dir = validate_paths(args)
    lock_path = root / ".assign_unique_fasta_ids.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise UniqueFastaIdError(
                f"Another unique-ID transaction is active for {root}"
            ) from exc

        assignments, counts = assign_records(pairs, args.digest_bytes)
        prepared: dict[Path, Path] = {}
        try:
            for pair in pairs:
                temporary = temporary_path(pair.output_path)
                prepared[pair.output_path] = temporary
                write_fasta(temporary, assignments[pair.output_path], args.line_width)
            validate_prepared_outputs(
                {pair.output_path: prepared[pair.output_path] for pair in pairs}, assignments
            )

            manifest_temp = temporary_path(manifest)
            prepared[manifest] = manifest_temp
            write_manifest(manifest_temp, assignments)

            summary_temp = temporary_path(summary_path)
            prepared[summary_path] = summary_temp
            summary_payload: dict[str, object] = {
                "schema_version": 1,
                "status": "success",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "root": str(root),
                "hash_scheme": HASH_SCHEME,
                "digest_bytes": args.digest_bytes,
                "hash_suffix_format": "<original_id>__hash_<hex_digest>",
                "inputs": [pair.source_label for pair in pairs],
                "outputs": [pair.output_label for pair in pairs],
                "manifest": manifest.relative_to(root).as_posix(),
                **counts,
                "output_records": {
                    pair.output_label: len(assignments[pair.output_path]) for pair in pairs
                },
            }
            summary_temp.write_text(
                json.dumps(summary_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            archive_run = install_transaction(prepared, root, archive_dir)
            summary_payload["archive_run"] = str(archive_run) if archive_run else None
        finally:
            cleanup_temporaries(prepared.values())

    print(f"Input records: {counts['records']}")
    print(f"Unique output IDs: {counts['records']}")
    print(f"Duplicate original-ID groups: {counts['duplicate_original_id_groups']}")
    print(f"Unique biological sequences: {counts['unique_sequences']}")
    for pair in pairs:
        print(f"Output FASTA: {pair.output_path}")
    print(f"Manifest: {manifest}")
    print(f"Summary: {summary_path}")
    if archive_run:
        print(f"Replaced outputs archived under: {archive_run}")
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, UniqueFastaIdError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
