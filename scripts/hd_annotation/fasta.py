"""FASTA parsing and extraction helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap
from typing import Callable, Iterable

from .config import InputConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProteinRecord:
    input_name: str
    protein_id: str
    header: str
    sequence: str
    source_fasta: Path

    @property
    def length(self) -> int:
        return len(self.sequence)


def read_fasta(input_config: InputConfig) -> list[ProteinRecord]:
    """Read a FASTA file while preserving full original headers."""

    try:
        from Bio import SeqIO
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("BioPython is required for FASTA parsing. Install `biopython`.") from exc

    if not input_config.fasta.exists():
        raise FileNotFoundError(f"Input FASTA does not exist: {input_config.fasta}")

    records: list[ProteinRecord] = []
    with input_config.fasta.open("r", encoding="utf-8") as handle:
        for seq_record in SeqIO.parse(handle, "fasta"):
            records.append(
                ProteinRecord(
                    input_name=input_config.name,
                    protein_id=seq_record.id,
                    header=seq_record.description,
                    sequence=str(seq_record.seq),
                    source_fasta=input_config.fasta,
                )
            )
    LOGGER.info("Read %s proteins from %s", len(records), input_config.fasta)
    return records


def read_all_fastas(inputs: Iterable[InputConfig]) -> list[ProteinRecord]:
    records: list[ProteinRecord] = []
    for input_config in inputs:
        records.extend(read_fasta(input_config))
    return records


def records_by_key(records: Iterable[ProteinRecord]) -> dict[tuple[str, str], ProteinRecord]:
    by_key: dict[tuple[str, str], ProteinRecord] = {}
    seen: set[tuple[str, str]] = set()
    for record in records:
        key = (record.input_name, record.protein_id)
        if key in seen:
            LOGGER.warning(
                "Duplicate FASTA id `%s` in input `%s`; HMMER/DeepLoc mappings may be ambiguous.",
                record.protein_id,
                record.input_name,
            )
        seen.add(key)
        by_key[key] = record
    return by_key


def write_fasta(
    records: Iterable[ProteinRecord],
    output_path: Path,
    sequence_getter: Callable[[ProteinRecord], str] | None = None,
) -> None:
    """Write FASTA records, preserving original headers exactly."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for record in records:
        sequence = sequence_getter(record) if sequence_getter else record.sequence
        if sequence is None:
            continue
        lines.append(f">{record.header}\n")
        lines.extend(f"{chunk}\n" for chunk in wrap(str(sequence), width=80))
    content = "".join(lines)
    if output_path.exists() and output_path.read_text(encoding="utf-8") == content:
        return
    output_path.write_text(content, encoding="utf-8")


def write_combined_fasta(records: Iterable[ProteinRecord], output_path: Path) -> None:
    """Write all records to one FASTA for a single DeepLoc run."""

    write_fasta(records, output_path)


def write_nterm_plus_homeodomain(
    rows: Iterable[dict[str, object]],
    record_lookup: dict[tuple[str, str], ProteinRecord],
    output_path: Path,
) -> None:
    """Write sequence from amino acid 1 through selected_hd_end for proteins with an HD."""

    selected_records: list[ProteinRecord] = []
    end_by_key: dict[tuple[str, str], int] = {}
    for row in rows:
        if not bool(row.get("has_homeodomain")):
            continue
        key = (str(row["input_name"]), str(row["protein_id"]))
        record = record_lookup.get(key)
        if record is None:
            continue
        end = _safe_int(row.get("selected_hd_end"))
        if end is None:
            continue
        selected_records.append(record)
        end_by_key[key] = min(max(end, 0), record.length)

    write_fasta(
        selected_records,
        output_path,
        sequence_getter=lambda record: record.sequence[: end_by_key[(record.input_name, record.protein_id)]],
    )


def write_records_from_rows(
    rows: Iterable[dict[str, object]],
    record_lookup: dict[tuple[str, str], ProteinRecord],
    output_path: Path,
) -> None:
    selected_records: list[ProteinRecord] = []
    for row in rows:
        key = (str(row["input_name"]), str(row["protein_id"]))
        record = record_lookup.get(key)
        if record is not None:
            selected_records.append(record)
    write_fasta(selected_records, output_path)


def write_clipped_records_from_rows(
    rows: Iterable[dict[str, object]],
    record_lookup: dict[tuple[str, str], ProteinRecord],
    output_path: Path,
) -> None:
    """Write configured AF3 constructs with their original headers unchanged."""

    records: list[ProteinRecord] = []
    lengths: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (str(row.get("input_name", "")), str(row.get("protein_id", "")))
        record = record_lookup.get(key)
        clipped_length = _safe_int(row.get("clipped_length"))
        if record is None or clipped_length is None:
            continue
        records.append(record)
        lengths[key] = max(0, min(clipped_length, record.length))

    write_fasta(
        records,
        output_path,
        sequence_getter=lambda record: record.sequence[
            : lengths[(record.input_name, record.protein_id)]
        ],
    )


def _safe_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        if str(value).lower() == "nan":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None
