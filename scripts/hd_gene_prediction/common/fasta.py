"""Strict FASTA parsing and deterministic record-level work-unit helpers."""

from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path
from typing import Iterator, TextIO

from .models import FastaRecord

FASTA_SUFFIXES = (".fa", ".fasta", ".fna", ".fa.gz", ".fasta.gz", ".fna.gz")


def safe_identifier(value: str) -> str:
    """Convert arbitrary text to a conservative filesystem-safe identifier.

    Args:
        value: Text to sanitize.

    Returns:
        A nonempty identifier containing letters, numbers, dots, underscores,
        and hyphens only.
    """
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "record"


def open_fasta_text(path: Path) -> TextIO:
    """Open an uncompressed or gzip-compressed FASTA as UTF-8 text.

    Args:
        path: FASTA path.

    Returns:
        Readable text handle.

    Raises:
        FileNotFoundError: If ``path`` is not a regular file.
    """
    if not path.is_file():
        raise FileNotFoundError(f"FASTA file does not exist: {path}")
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def iter_raw_fasta(path: Path) -> Iterator[tuple[int, str, str]]:
    """Yield every FASTA record without collapsing multi-record files.

    Args:
        path: Input FASTA file.

    Yields:
        Tuples of one-based record index, full header without ``>``, and the
        whitespace-normalized sequence.

    Raises:
        ValueError: If a header is empty, sequence precedes a header, a record
            has no sequence, or the file contains no records.
    """
    header: str | None = None
    parts: list[str] = []
    record_index = 0
    with open_fasta_text(path) as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    sequence = "".join(parts)
                    if not sequence:
                        raise ValueError(f"{path}: record {record_index} is empty")
                    yield record_index, header, sequence
                header = line[1:].strip()
                if not header:
                    raise ValueError(f"{path}:{line_number}: empty FASTA header")
                record_index += 1
                parts = []
            elif header is None:
                raise ValueError(
                    f"{path}:{line_number}: sequence occurs before a header"
                )
            else:
                parts.append("".join(line.split()))
    if header is None:
        raise ValueError(f"FASTA contains no records: {path}")
    sequence = "".join(parts)
    if not sequence:
        raise ValueError(f"{path}: record {record_index} is empty")
    yield record_index, header, sequence


def parse_header_metadata(header: str) -> tuple[str, dict[str, str], tuple[str, ...]]:
    """Parse an identifier, key-value metadata, and bare flags from a header.

    Args:
        header: Full FASTA header without the leading ``>``.

    Returns:
        Original record ID, normalized metadata dictionary, and ordered flags.

    Raises:
        ValueError: If the header or a key-value token is malformed.
    """
    tokens = header.split()
    if not tokens:
        raise ValueError("FASTA header is empty")
    metadata: dict[str, str] = {}
    flags: list[str] = []
    for token in tokens[1:]:
        if "=" not in token:
            flags.append(token)
            continue
        key, value = token.split("=", 1)
        key = key.strip().lower()
        if not key or not value:
            raise ValueError(f"Malformed header metadata token: {token!r}")
        if key in metadata:
            raise ValueError(f"Duplicate header metadata key: {key}")
        metadata[key] = value
    return tokens[0], metadata, tuple(flags)


def infer_region_type(metadata: dict[str, str], flags: tuple[str, ...]) -> str:
    """Infer the record-local region type from metadata and bare flags.

    Args:
        metadata: Parsed header key-value fields.
        flags: Parsed bare header tokens.

    Returns:
        ``full_scaffold``, ``clipped``, or ``unknown``.
    """
    declared = metadata.get("type", metadata.get("region_type", "")).lower()
    values = {flag.lower() for flag in flags}
    if declared:
        values.add(declared)
    if "full_scaffold" in values:
        return "full_scaffold"
    if values.intersection({"clipped", "clipped_at_start", "clipped_at_end"}):
        return "clipped"
    return "unknown"


def make_record_key(
    source_fasta: Path,
    record_index: int,
    original_id: str,
    sample: str,
    locus: str,
) -> str:
    """Build a stable key that distinguishes repeated IDs in one FASTA.

    Args:
        source_fasta: Source file path.
        record_index: One-based record position in that file.
        original_id: Unmodified FASTA record identifier.
        sample: Resolved sample label.
        locus: Resolved locus label.

    Returns:
        Filesystem-safe record key with a twelve-character SHA-256 suffix.
    """
    key_input = (
        f"{source_fasta.resolve()}|{record_index}|{original_id}|{sample}|{locus}"
    )
    digest = hashlib.sha256(key_input.encode("utf-8")).hexdigest()[:12]
    return f"{safe_identifier(original_id)}__r{record_index:06d}__{digest}"


def parse_fasta_records(
    path: Path,
    default_sample: str | None = None,
    default_locus: str | None = None,
) -> list[FastaRecord]:
    """Parse one FASTA into independently processable, validated records.

    Args:
        path: Input FASTA path.
        default_sample: Sample used when ``sample=`` is absent.
        default_locus: Locus used when ``locus=`` is absent.

    Returns:
        Records in deterministic source order.

    Raises:
        ValueError: If required metadata cannot be resolved or strand/locus is
            invalid.
    """
    resolved = path.expanduser().resolve()
    records: list[FastaRecord] = []
    for index, header, sequence in iter_raw_fasta(resolved):
        original_id, metadata, flags = parse_header_metadata(header)
        sample = metadata.get("sample", default_sample)
        locus = metadata.get("locus", default_locus)
        if not sample:
            raise ValueError(f"{resolved}: {original_id} lacks sample metadata")
        if not locus:
            raise ValueError(f"{resolved}: {original_id} lacks locus metadata")
        if locus not in {"mat_Aa", "mat_Ab"}:
            raise ValueError(f"{resolved}: {original_id} has invalid locus {locus!r}")
        strand = metadata.get("strand")
        if strand not in {None, "+", "-"}:
            raise ValueError(f"{resolved}: {original_id} has invalid strand {strand!r}")
        records.append(
            FastaRecord(
                source_fasta=resolved,
                record_index=index,
                original_id=original_id,
                full_header=header,
                sequence=sequence.upper(),
                sample=sample,
                locus=locus,
                region_type=infer_region_type(metadata, flags),
                strand=strand,
                metadata=metadata,
                flags=flags,
                record_key=make_record_key(
                    resolved, index, original_id, sample, locus
                ),
            )
        )
    return records


def write_single_fasta(record: FastaRecord, destination: Path) -> None:
    """Write exactly one record with its complete original header.

    Args:
        record: Record to write.
        destination: Output FASTA path.

    Raises:
        OSError: If the destination cannot be created or written.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        handle.write(f">{record.full_header}\n")
        for offset in range(0, record.sequence_length, 80):
            handle.write(record.sequence[offset : offset + 80] + "\n")
