#!/usr/bin/env python3
"""Run record-isolated miniprot alignment as pipeline stage ``01_miniprot``.

This standalone stage discovers genomic FASTA inputs, creates one deterministic
work unit per record, runs miniprot independently against normalized protein
queries, parses its GFF3 plus embedded PAF records, calculates alignment
metrics, applies independent filters, and atomically writes compact per-contig
outputs plus an authoritative global stage manifest. It contains no candidate,
neighborhood, hint, AUGUSTUS, HMMER, or final-model logic.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import shlex
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

SCRIPT_PATH = Path(__file__).resolve()
SRC_ROOT = SCRIPT_PATH.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from miniprot_config import (  # noqa: E402
    DEFAULT_CONFIG,
    EVIDENCE_SCORE_CONFIG,
    MINIPROT_EXTRA_ARGS,
    load_config,
)
from hd_gene_prediction.common.config import write_resolved_config  # noqa: E402
from hd_gene_prediction.common.execution import (  # noqa: E402
    CommandExecutionError,
    discover_executable,
    executable_version,
    execute_parallel,
    resolve_cpu_allocation,
    run_subprocess,
)
from hd_gene_prediction.common.fasta import (  # noqa: E402
    FASTA_SUFFIXES,
    iter_raw_fasta,
    parse_fasta_records,
    write_single_fasta,
)
from hd_gene_prediction.common.intervals import overlap_length  # noqa: E402
from hd_gene_prediction.common.logging import configure_stage_logging  # noqa: E402
from hd_gene_prediction.common.models import (  # noqa: E402
    AlignmentFilterResult,
    MiniprotAlignment,
    WorkUnit,
    WorkUnitResult,
)
from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    atomic_write_tsv,
    collect_software_versions,
    configuration_hash,
    file_provenance,
    relative_path,
    sha256_file,
    load_contig_manifest,
    update_contig_manifest,
    utc_timestamp,
)
from hd_gene_prediction.common.paths import (  # noqa: E402
    LAYOUT_VERSION,
    SCHEMA_VERSION,
    PipelinePaths,
)

LOGGER = logging.getLogger("hd_gene_prediction.01_miniprot")
STAGE_NAME = "01_miniprot"
STAGE_VERSION = "3.2"
ALIGNMENT_COLUMNS = (
    "alignment_id",
    "work_unit_id",
    "sample",
    "locus",
    "source_fasta",
    "source_record",
    "scaffold",
    "query_id",
    "target_start",
    "target_end",
    "strand",
    "query_start",
    "query_end",
    "query_length",
    "aligned_query_aa",
    "matches",
    "mismatches",
    "identity",
    "query_coverage",
    "alignment_score",
    "relative_alignment_score",
    "evidence_score",
    "mapping_quality",
    "frameshifts",
    "stop_codons",
    "intron_count",
    "maximum_intron_bp",
    "cds_intervals",
    "raw_attributes",
    "raw_line",
    "filter_status",
    "rejection_reasons",
)
CLEANUP_AUDIT_COLUMNS = (
    "sample", "sublocus", "contig", "processing_status",
    "n_raw_miniprot_hits", "n_passing_miniprot_hits",
    "cleanup_enabled", "final_action",
)


class MiniprotParseError(ValueError):
    """Indicate malformed or internally inconsistent miniprot output."""


from hd_gene_prediction.common.array_jobs import (
    add_array_arguments, prepare_plan, verify_plan, worker_keys, code_hash,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone stage command-line parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path", nargs="?", type=Path)
    parser.add_argument("--config", dest="named_config", type=Path)
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", action="store_true", default=None)
    resume_group.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--overwrite", action="store_true", default=None)
    parser.add_argument("--total-cpus", type=int)
    parser.add_argument("--fail-fast", action="store_true", default=None)
    parser.add_argument("--log-level")
    parser.add_argument("--dry-run", action="store_true")
    add_array_arguments(parser)
    return parser


def select_config_path(arguments: argparse.Namespace) -> Path:
    """Resolve positional or named configuration input without ambiguity.

    Args:
        arguments: Parsed CLI namespace.

    Returns:
        Resolved YAML path.

    Raises:
        ValueError: If neither or both configuration forms are supplied.
    """
    if arguments.config_path and arguments.named_config:
        raise ValueError("Use either positional CONFIG or --config, not both")
    selected = arguments.named_config or arguments.config_path
    if selected is None:
        raise ValueError("A configuration path is required")
    return selected.expanduser().resolve()


def apply_cli_overrides(
    config: dict[str, Any], arguments: argparse.Namespace
) -> dict[str, Any]:
    """Apply explicit CLI execution overrides to a resolved configuration.

    Args:
        config: Resolved YAML configuration.
        arguments: Parsed CLI namespace.

    Returns:
        Updated configuration dictionary.
    """
    if arguments.resume is not None:
        config["execution"]["resume"] = arguments.resume
    if arguments.overwrite is not None:
        config["execution"]["overwrite"] = arguments.overwrite
    if arguments.total_cpus is not None:
        config["execution"]["total_cpus"] = arguments.total_cpus
    if arguments.fail_fast is not None:
        config["execution"]["fail_fast"] = arguments.fail_fast
    if arguments.log_level is not None:
        config["logging"]["level"] = arguments.log_level.upper()
    return config


def discover_fasta_files(config: dict[str, Any], config_path: Path) -> list[Path]:
    """Discover input FASTAs from YAML-relative globs in deterministic order.

    Args:
        config: Resolved configuration.
        config_path: Source YAML path.

    Returns:
        Unique sorted absolute FASTA paths.

    Raises:
        FileNotFoundError: If a matched path is not a regular file.
        ValueError: If no FASTA files match.
    """
    discovered: set[Path] = set()
    for pattern in config["inputs"]["fasta_globs"]:
        expanded = os.path.expandvars(os.path.expanduser(pattern))
        pattern_path = Path(expanded)
        if not pattern_path.is_absolute():
            pattern_path = config_path.parent / pattern_path
        for value in glob.glob(str(pattern_path), recursive=True):
            path = Path(value).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Matched input is not a file: {path}")
            if str(path).lower().endswith(FASTA_SUFFIXES):
                discovered.add(path)
    files = sorted(discovered, key=lambda path: str(path))
    if not files:
        raise ValueError("inputs.fasta_globs matched no FASTA files")
    return files


def create_work_units(
    fasta_files: Sequence[Path],
    stage_root: Path,
    default_sample: str | None,
    default_locus: str | None,
) -> list[WorkUnit]:
    """Flatten all FASTA records into deterministic independent work units.

    Args:
        fasta_files: Sorted input FASTA paths.
        stage_root: Stage output root.
        default_sample: Configured fallback sample.
        default_locus: Configured fallback locus.

    Returns:
        Work units sorted by source path and source record index.
    """
    units: list[WorkUnit] = []
    for fasta_path in fasta_files:
        records = parse_fasta_records(
            fasta_path,
            default_sample=default_sample,
            default_locus=default_locus,
        )
        LOGGER.debug("Input FASTA %s contains %d record(s)", fasta_path, len(records))
        for record in records:
            work_dir = PipelinePaths(stage_root).contig(
                record.sample, record.locus, record.contig_key
            ).miniprot_dir
            units.append(
                WorkUnit(
                    work_unit_id=record.record_key,
                    record=record,
                    work_dir=work_dir,
                    input_record_fasta=work_dir / ".input_record.fasta",
                )
            )
    return sorted(
        units,
        key=lambda unit: (
            str(unit.record.source_fasta),
            unit.record.record_index,
            unit.work_unit_id,
        ),
    )


def normalize_query_fastas(paths: Sequence[Path], destination: Path) -> None:
    """Combine protein queries while retaining unique deterministic IDs.

    Args:
        paths: Query FASTAs in configured order.
        destination: Combined FASTA destination.

    Raises:
        ValueError: If a query is empty, has an internal stop, or repeats an ID.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    lines = []
    for path in paths:
        for _, header, sequence in iter_raw_fasta(path):
            query_id = header.split()[0]
            normalized = sequence.upper().rstrip("*")
            if query_id in seen:
                raise ValueError(f"Duplicate query FASTA identifier: {query_id}")
            if not normalized:
                raise ValueError(f"Empty query protein: {query_id}")
            if "*" in normalized:
                raise ValueError(f"Internal stop in query protein: {query_id}")
            seen.add(query_id)
            lines.append(f">{header}")
            lines.extend(normalized[offset:offset + 80] for offset in range(0, len(normalized), 80))
    atomic_write_text(destination, "\n".join(lines) + ("\n" if lines else ""))


def build_miniprot_commands(
    executable: Path,
    config: dict[str, Any],
    work_unit: WorkUnit,
    query_fasta: Path,
) -> tuple[list[str], list[str]]:
    """Build corrected index and alignment commands for one record.

    Args:
        executable: Resolved miniprot executable.
        config: Resolved stage configuration.
        work_unit: Single-record work unit.
        query_fasta: Combined protein-query FASTA.

    Returns:
        Index command and GFF-producing alignment command.
    """
    settings = config["miniprot"]
    index_path = work_unit.work_dir / "record.mpi"
    index_command = [
        str(executable),
        "-d",
        str(index_path),
        str(work_unit.input_record_fasta),
    ]
    alignment_command = [
        str(executable),
        "--gff",
        "-t",
        str(settings["threads"]),
        "-j",
        str(settings["splice_model"]),
        "-G",
        str(settings["maximum_intron_bp"]),
        "-N",
        str(settings["maximum_secondary_alignments"]),
        "--outn",
        str(settings["maximum_output_alignments"]),
        "--outs",
        str(settings["minimum_relative_score"]),
        "--outc",
        str(settings["minimum_query_coverage_for_output"]),
        "-F",
        str(settings["frameshift_stop_penalty"]),
        *MINIPROT_EXTRA_ARGS,
        str(index_path),
        str(query_fasta),
    ]
    return index_command, alignment_command


def parse_attributes(text: str) -> dict[str, str]:
    """Parse semicolon-delimited GFF3 key-value attributes.

    Args:
        text: Raw ninth GFF3 column.

    Returns:
        Attribute mapping.

    Raises:
        MiniprotParseError: If a nonempty attribute lacks ``=``.
    """
    attributes: dict[str, str] = {}
    for item in text.strip().strip(";").split(";"):
        if not item:
            continue
        if "=" not in item:
            raise MiniprotParseError(f"Malformed GFF3 attribute: {item!r}")
        key, value = item.split("=", 1)
        attributes[key] = value
    return attributes


def parse_paf_tags(fields: Sequence[str]) -> dict[str, str]:
    """Parse typed optional PAF tags while retaining their string values.

    Args:
        fields: Optional PAF columns after mapping quality.

    Returns:
        Tag-name to value mapping.
    """
    tags: dict[str, str] = {}
    for field in fields:
        parts = field.split(":", 2)
        if len(parts) == 3:
            tags[parts[0]] = parts[2]
    return tags


def _numeric_attribute(attributes: dict[str, str], key: str) -> float | None:
    """Read a numeric GFF attribute and normalize percentages.

    Args:
        attributes: Parsed GFF attributes.
        key: Attribute name.

    Returns:
        Fractional value or ``None`` when absent.

    Raises:
        MiniprotParseError: If the value is nonnumeric.
    """
    value = attributes.get(key)
    if value is None or value == "":
        return None
    try:
        number = float(value.rstrip("%"))
    except ValueError as exc:
        raise MiniprotParseError(f"Invalid numeric {key} attribute: {value}") from exc
    return number / 100 if number > 1 else number


def _intron_lengths(cds_intervals: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    """Infer intron lengths between sorted 1-based inclusive CDS intervals.

    Args:
        cds_intervals: CDS intervals on one scaffold.

    Returns:
        Positive gaps between adjacent CDS blocks.
    """
    ordered = sorted(cds_intervals)
    return tuple(
        max(0, next_start - current_end - 1)
        for (_, current_end), (next_start, _) in zip(ordered, ordered[1:])
    )


def extract_paf(gff_path: Path, paf_path: Path) -> None:
    """Extract embedded ``##PAF`` rows from miniprot GFF output.

    Args:
        gff_path: Raw miniprot GFF3 path.
        paf_path: Plain PAF destination.

    Raises:
        OSError: If either file cannot be read or written.
    """
    with gff_path.open(encoding="utf-8") as source, paf_path.open(
        "w", encoding="utf-8"
    ) as destination:
        for raw_line in source:
            if raw_line.startswith("##PAF\t"):
                destination.write(raw_line[len("##PAF\t") :])


def parse_miniprot_output(
    gff_path: Path,
    work_unit: WorkUnit,
) -> list[MiniprotAlignment]:
    """Parse transcripts by deterministically pairing GFF Target and PAF rows.

    Args:
        gff_path: Raw miniprot GFF3 containing embedded ``##PAF`` rows.
        work_unit: Record-level provenance.

    Returns:
        Alignments sorted deterministically by scaffold and coordinates.

    Raises:
        MiniprotParseError: If output is malformed, a transcript lacks CDS, no
            compatible PAF exists, coordinates are invalid, or GFF/PAF event
            counts disagree.
    """
    paf_by_query: dict[str, list[list[str]]] = defaultdict(list)
    parents: dict[str, tuple[str, int, int, str, dict[str, str], str, str]] = {}
    children: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gff_path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            stripped = raw_line.rstrip("\n")
            if stripped.startswith("##PAF\t"):
                fields = stripped.split("\t")[1:]
                if len(fields) < 12:
                    raise MiniprotParseError(
                        f"{gff_path}:{line_number}: malformed embedded PAF"
                    )
                paf_by_query[fields[0]].append(fields)
                continue
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split("\t")
            if len(fields) != 9:
                raise MiniprotParseError(
                    f"{gff_path}:{line_number}: expected 9 GFF3 columns"
                )
            attributes = parse_attributes(fields[8])
            if fields[2] in {"mRNA", "transcript"}:
                parent_id = attributes.get("ID")
                if not parent_id:
                    raise MiniprotParseError(
                        f"{gff_path}:{line_number}: transcript lacks ID"
                    )
                if parent_id in parents:
                    raise MiniprotParseError(f"Duplicate transcript ID: {parent_id}")
                parents[parent_id] = (
                    fields[0], int(fields[3]), int(fields[4]), fields[6],
                    attributes, fields[8], stripped,
                )
            elif fields[2] == "CDS":
                parent_value = attributes.get("Parent")
                if not parent_value:
                    raise MiniprotParseError(
                        f"{gff_path}:{line_number}: CDS lacks Parent"
                    )
                for parent_id in parent_value.split(","):
                    children[parent_id].append((int(fields[3]), int(fields[4])))
    alignments: list[MiniprotAlignment] = []
    for parent_id, parent in sorted(parents.items()):
        scaffold, target_start, target_end, strand, attributes, raw_attrs, raw_line = parent
        target_fields = attributes.get("Target", "").split()
        if len(target_fields) < 3:
            raise MiniprotParseError(f"{parent_id}: missing valid Target attribute")
        query_id = target_fields[0]
        try:
            query_start = int(target_fields[1]) - 1
            query_end = int(target_fields[2])
        except ValueError as exc:
            raise MiniprotParseError(f"{parent_id}: nonnumeric Target coordinates") from exc
        candidates = [
            paf
            for paf in paf_by_query.get(query_id, [])
            if paf[5] == scaffold
            and paf[4] == strand
            and int(paf[2]) <= query_end
            and int(paf[3]) >= query_start
            and int(paf[7]) < target_end
            and int(paf[8]) > target_start - 1
        ]
        if not candidates:
            raise MiniprotParseError(
                f"{parent_id}: no compatible PAF row for query={query_id}, "
                f"target={scaffold}, strand={strand}, "
                f"query_interval={query_start}-{query_end}"
            )

        def candidate_rank(paf: list[str]) -> tuple[int, int, int, float, str]:
            """Rank compatible PAF rows with exact matches first."""
            tags = parse_paf_tags(paf[12:])
            query_exact = int(int(paf[2]) == query_start and int(paf[3]) == query_end)
            genomic_exact = int(
                int(paf[7]) == target_start - 1 and int(paf[8]) == target_end
            )
            genomic_overlap = overlap_length(
                (target_start, target_end),
                (int(paf[7]) + 1, int(paf[8])),
                inclusive=True,
            )
            coordinate_difference = (
                abs(int(paf[2]) - query_start)
                + abs(int(paf[3]) - query_end)
                + abs(int(paf[7]) - (target_start - 1))
                + abs(int(paf[8]) - target_end)
            )
            score = float(tags.get("AS", "-inf"))
            return (
                query_exact + genomic_exact,
                genomic_overlap,
                -coordinate_difference,
                score,
                "\t".join(paf),
            )

        paf = max(candidates, key=candidate_rank)
        tags = parse_paf_tags(paf[12:])
        query_length = int(paf[1])
        if not 0 <= query_start <= query_end <= query_length:
            raise MiniprotParseError(
                f"{parent_id}: invalid query coordinates "
                f"0 <= {query_start} <= {query_end} <= {query_length}"
            )
        cds = tuple(sorted(children.get(parent_id, [])))
        if not cds:
            raise MiniprotParseError(f"{parent_id}: transcript has no CDS children")
        frameshifts = int(attributes.get("Frameshift", "0"))
        stop_codons = int(attributes.get("StopCodon", "0"))
        if "fs" in tags and frameshifts != int(tags["fs"]):
            raise MiniprotParseError(
                f"{parent_id}: GFF Frameshift={frameshifts} disagrees with "
                f"PAF fs:i:{tags['fs']}"
            )
        if "st" in tags and stop_codons != int(tags["st"]):
            raise MiniprotParseError(
                f"{parent_id}: GFF StopCodon={stop_codons} disagrees with "
                f"PAF st:i:{tags['st']}"
            )
        introns = _intron_lengths(cds)
        aligned_query_aa = query_end - query_start
        identity = _numeric_attribute(attributes, "Identity")
        matches = int(paf[9]) if paf[9] != "*" else None
        block_length = int(paf[10]) if paf[10] != "*" else None
        if identity is None and matches is not None and block_length:
            identity = matches / block_length
        alignment_score = (
            float(tags["AS"]) if "AS" in tags else None
        )
        alignments.append(
            MiniprotAlignment(
                alignment_id="",
                work_unit_id=work_unit.work_unit_id,
                sample=work_unit.record.sample,
                locus=work_unit.record.locus,
                source_fasta=work_unit.record.source_fasta,
                source_record=work_unit.record.original_id,
                scaffold=scaffold,
                query_id=query_id,
                target_start=target_start,
                target_end=target_end,
                strand=strand,
                query_start=query_start,
                query_end=query_end,
                query_length=query_length,
                aligned_query_aa=aligned_query_aa,
                matches=matches,
                mismatches=None,
                identity=identity,
                query_coverage=aligned_query_aa / query_length,
                alignment_score=alignment_score,
                mapping_quality=int(paf[11]) if paf[11] != "*" else None,
                frameshifts=frameshifts,
                stop_codons=stop_codons,
                intron_count=len(introns),
                maximum_intron_bp=max(introns, default=0),
                raw_attributes=raw_attrs,
                raw_line=raw_line,
                cds_intervals=cds,
            )
        )
    alignments.sort(
        key=lambda item: (
            item.scaffold,
            item.target_start,
            item.target_end,
            item.strand,
            item.query_id,
            item.query_start,
            item.query_end,
            item.raw_line,
        )
    )
    for index, alignment in enumerate(alignments, 1):
        alignment.alignment_id = f"{work_unit.work_unit_id}__aln_{index:06d}"
    return alignments


def filter_alignment(
    alignment: MiniprotAlignment,
    config: dict[str, Any],
) -> AlignmentFilterResult:
    """Apply every configured alignment filter and retain all failure reasons.

    Args:
        alignment: Parsed alignment.
        config: ``alignment_filter`` configuration mapping.

    Returns:
        PASS/REJECT status and deterministic rejection-reason tuple.
    """
    reasons: list[str] = []
    if alignment.identity is None or alignment.identity < config["minimum_identity"]:
        reasons.append("identity_below_minimum")
    if alignment.query_coverage < config["minimum_query_coverage"]:
        reasons.append("query_coverage_below_minimum")
    if alignment.aligned_query_aa < config["minimum_aligned_query_aa"]:
        reasons.append("aligned_query_aa_below_minimum")
    if alignment.frameshifts is None or alignment.frameshifts > config["maximum_frameshifts"]:
        reasons.append("too_many_frameshifts")
    if alignment.stop_codons is None or alignment.stop_codons > config["maximum_stop_codons"]:
        reasons.append("too_many_stop_codons")
    if (
        alignment.maximum_intron_bp is None
        or alignment.maximum_intron_bp > config["maximum_intron_bp"]
    ):
        reasons.append("intron_above_maximum")
    return AlignmentFilterResult("REJECT" if reasons else "PASS", tuple(reasons))


def apply_filters(
    alignments: Sequence[MiniprotAlignment],
    filter_config: dict[str, Any],
) -> None:
    """Annotate parsed alignments in place with configured filter results.

    Args:
        alignments: Parsed alignment objects.
        filter_config: Alignment-filter configuration mapping.
    """
    for alignment in alignments:
        result = filter_alignment(alignment, filter_config)
        alignment.filter_status = result.filter_status
        alignment.rejection_reasons = result.rejection_reasons


def calculate_evidence_scores(
    alignments: Sequence[MiniprotAlignment],
    config: dict[str, Any],
) -> None:
    """Calculate the existing normalized 0–1 evidence score in stage 01.

    Args:
        alignments: Parsed alignments to annotate in place.
        config: Evidence-score configuration.
    """
    if not alignments:
        return
    by_query: dict[str, list[MiniprotAlignment]] = defaultdict(list)
    for alignment in alignments:
        by_query[alignment.query_id].append(alignment)
    weights = config["weights"]
    penalties = config["penalties"]
    saturation = float(config["aligned_aa_saturation"])
    for query_alignments in by_query.values():
        best_score = max(
            (item.alignment_score or 0.0 for item in query_alignments),
            default=0.0,
        )
        for alignment in query_alignments:
            relative = (
                (alignment.alignment_score or 0.0) / best_score
                if best_score > 0
                else 0.0
            )
            alignment.relative_alignment_score = relative
            positive = (
                weights["identity"] * (alignment.identity or 0.0)
                + weights["query_coverage"] * alignment.query_coverage
                + weights["aligned_query_aa"]
                * min(1.0, alignment.aligned_query_aa / saturation)
                + weights["relative_alignment_score"] * relative
            )
            penalty = (
                penalties["per_frameshift"] * (alignment.frameshifts or 0)
                + penalties["per_stop"] * (alignment.stop_codons or 0)
            )
            alignment.evidence_score = max(0.0, min(1.0, positive - penalty))


def alignment_to_row(
    alignment: MiniprotAlignment,
    stage_root: Path,
) -> dict[str, Any]:
    """Convert an alignment to the stable global table schema.

    Args:
        alignment: Parsed and filtered alignment.
        stage_root: Stage root for relative provenance paths.

    Returns:
        TSV-ready row mapping.
    """
    row = asdict(alignment)
    row["source_fasta"] = relative_path(alignment.source_fasta, stage_root)
    row["cds_intervals"] = ",".join(
        f"{start}-{end}" for start, end in alignment.cds_intervals
    )
    row["rejection_reasons"] = ",".join(alignment.rejection_reasons)
    return {column: row[column] for column in ALIGNMENT_COLUMNS}


def write_work_unit_table(
    path: Path,
    alignments: Sequence[MiniprotAlignment],
    stage_root: Path,
) -> None:
    """Write one record's parsed alignments atomically for safe resume.

    Args:
        path: Per-record TSV path.
        alignments: Parsed and filtered alignments.
        stage_root: Stage root for relative paths.
    """
    atomic_write_tsv(
        path,
        ALIGNMENT_COLUMNS,
        [alignment_to_row(item, stage_root) for item in alignments],
    )


def read_work_unit_table(
    path: Path,
    work_unit: WorkUnit,
) -> list[MiniprotAlignment]:
    """Restore parsed alignments from a validated resumable TSV.

    Args:
        path: Per-record parsed table.
        work_unit: Work unit supplying immutable record provenance.

    Returns:
        Restored alignments in stored deterministic order.

    Raises:
        ValueError: If the header or a typed value is invalid.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != ALIGNMENT_COLUMNS:
            raise ValueError(f"Incompatible per-work-unit table header: {path}")
        rows = list(reader)
    optional_ints = {
        "matches", "mismatches", "mapping_quality", "frameshifts",
        "stop_codons", "intron_count", "maximum_intron_bp",
    }
    optional_floats = {"identity", "alignment_score"}
    alignments: list[MiniprotAlignment] = []
    for row in rows:
        cds = tuple(
            tuple(map(int, token.split("-", 1)))
            for token in row["cds_intervals"].split(",") if token
        )
        values: dict[str, Any] = dict(row)
        values.update({
            "source_fasta": work_unit.record.source_fasta,
            "target_start": int(row["target_start"]),
            "target_end": int(row["target_end"]),
            "query_start": int(row["query_start"]),
            "query_end": int(row["query_end"]),
            "query_length": int(row["query_length"]),
            "aligned_query_aa": int(row["aligned_query_aa"]),
            "query_coverage": float(row["query_coverage"]),
            "relative_alignment_score": float(row["relative_alignment_score"]),
            "evidence_score": float(row["evidence_score"]),
            "cds_intervals": cds,
            "rejection_reasons": tuple(filter(None, row["rejection_reasons"].split(","))),
        })
        for key in optional_ints:
            values[key] = int(row[key]) if row[key] != "" else None
        for key in optional_floats:
            values[key] = float(row[key]) if row[key] != "" else None
        alignments.append(MiniprotAlignment(**values))
    return alignments


def relevant_config_hash(config: dict[str, Any]) -> str:
    """Hash only settings that affect one work unit's parsed output.

    Args:
        config: Fully resolved stage configuration.

    Returns:
        Deterministic SHA-256 digest.
    """
    return configuration_hash(
        {
            "miniprot": config["miniprot"],
            "alignment_filter": config["alignment_filter"],
            "flank_evidence": config.get(
                "flank_evidence", DEFAULT_CONFIG["flank_evidence"]
            ),
            "alignment_evidence_score": EVIDENCE_SCORE_CONFIG,
            "cleanup_no_hit_contigs": config.get(
                "cleanup_no_hit_contigs",
                DEFAULT_CONFIG["cleanup_no_hit_contigs"],
            ),
            "miniprot_version": config.get("_resolved_miniprot_version"),
            "implementation": config.get("_implementation_sha256"),
        }
    )


def work_unit_paths(work_unit: WorkUnit) -> dict[str, Path]:
    """Return all raw and parsed paths belonging to one work unit.

    Args:
        work_unit: Record-level work unit.

    Returns:
        Named path mapping.
    """
    return {
        "gff": work_unit.work_dir / "miniprot.gff",
        "paf": work_unit.work_dir / ".miniprot.paf",
        "stdout": work_unit.work_dir / ".miniprot.stdout.log",
        "stderr": work_unit.work_dir / "miniprot.log",
        "table": work_unit.work_dir / "alignments.tsv",
        "index": work_unit.work_dir / "record.mpi",
        "flank_gff": work_unit.work_dir / "flank_miniprot.gff",
        "flank_paf": work_unit.work_dir / ".flank_miniprot.paf",
        "flank_stdout": work_unit.work_dir / ".flank_miniprot.stdout.log",
        "flank_stderr": work_unit.work_dir / "flank_miniprot.log",
        "flank_table": work_unit.work_dir / "flank_alignments.tsv",
    }


def cleanup_unsupported_contigs(
    results: Sequence[WorkUnitResult],
    pipeline_paths: PipelinePaths,
    enabled: bool,
) -> Path:
    """Optionally delete complete successful contig trees without passing hits.

    ``completed`` and ``no_hit`` are successful Stage-01 processing states;
    the latter means no alignment survived filtering. With cleanup enabled, a
    successful zero-pass work unit loses its complete canonical contig root,
    including its manifest and any generated child stage data. Failed,
    interrupted, incomplete, or otherwise non-successful states are retained.

    Args:
        results: Fully parsed and filtered work-unit results.
        pipeline_paths: Canonical sample-centric pipeline paths.
        enabled: Whether unsupported successful work units should be cleaned.

    Returns:
        Path to the global per-record cleanup audit TSV.

    Raises:
        ValueError: If a work unit does not point at its canonical Stage-01
            directory.
        RuntimeError: If the final cleanup filesystem invariant is violated.
        OSError: If owned trees cannot be deleted or audit state cannot be
            written.
    """
    rows: list[dict[str, Any]] = []
    for result in sorted(
        results,
        key=lambda item: (
            item.work_unit.record.sample,
            item.work_unit.record.locus,
            item.work_unit.record.original_id,
            item.work_unit.work_unit_id,
        ),
    ):
        unit = result.work_unit
        record = unit.record
        expected_paths = pipeline_paths.contig(
            record.sample, record.locus, record.contig_key
        )
        expected_dir = expected_paths.miniprot_dir
        contig_root = unit.work_dir.parent
        expected_root = expected_paths.contig_root
        if (
            unit.work_dir.resolve() != expected_dir.resolve()
            or contig_root.resolve() != expected_root.resolve()
            or contig_root.parent.resolve()
            != expected_paths.locus_root.resolve()
        ):
            raise ValueError(
                "Refusing cleanup outside canonical per-contig output tree: "
                f"work_dir={unit.work_dir}, contig_root={contig_root}, "
                f"expected_root={expected_root}"
            )

        passing = result.passing_count
        raw = len(result.alignments)
        successful = result.status in {"completed", "no_hit"}
        should_delete = enabled and successful and passing == 0
        if not successful:
            final_action = "retained_error"
        elif passing > 0:
            final_action = "retained_passing_hits"
        elif not enabled:
            final_action = "retained_cleanup_disabled"
        else:
            final_action = "deleted_success_zero_passing_hits"

        if should_delete and contig_root.exists():
            # The exact canonical root is derived from the current work unit;
            # recursive removal intentionally includes contig_manifest.json
            # and every generated child directory.
            shutil.rmtree(contig_root)

        rows.append({
            "sample": record.sample,
            "sublocus": record.locus,
            "contig": record.original_id,
            "processing_status": result.status,
            "n_raw_miniprot_hits": raw,
            "n_passing_miniprot_hits": passing,
            "cleanup_enabled": str(enabled).lower(),
            "final_action": final_action,
        })
        LOGGER.info(
            "Contig cleanup sample=%s locus=%s contig=%s raw=%d passing=%d "
            "status=%s",
            record.sample, record.locus, record.original_id, raw, passing,
            final_action,
        )

    if enabled:
        for result in results:
            successful = result.status in {"completed", "no_hit"}
            contig_root = result.work_unit.work_dir.parent
            if successful and result.passing_count == 0 and contig_root.exists():
                raise RuntimeError(
                    "Stage-01 cleanup invariant violated: successful zero-pass "
                    f"contig root still exists: {contig_root}"
                )
            if successful and result.passing_count > 0 and not contig_root.is_dir():
                raise RuntimeError(
                    "Stage-01 cleanup invariant violated: supported contig root "
                    f"is missing: {contig_root}"
                )

    audit_path = pipeline_paths.summaries / "contig_cleanup.tsv"
    atomic_write_tsv(audit_path, CLEANUP_AUDIT_COLUMNS, rows)
    return audit_path


def resume_status_valid(
    work_unit: WorkUnit,
    status_path: Path,
    query_hashes: dict[str, str],
    config_hash: str,
    verify_hashes: bool,
) -> bool:
    """Validate every condition required to reuse a prior work unit.

    Args:
        work_unit: Current work-unit definition.
        status_path: Per-work-unit status JSON.
        query_hashes: Current query path-to-hash mapping.
        config_hash: Current relevant configuration hash.
        verify_hashes: Verify all recorded output hashes when true.

    Returns:
        True only when the prior result is safe to reuse.
    """
    if not status_path.is_file():
        return False
    try:
        manifest = load_contig_manifest(status_path, work_unit.work_unit_id)
        status = manifest["stages"][STAGE_NAME]
        if status.get("status") not in {"completed", "no_hit"}:
            return False
        if manifest["work_unit"].get("sequence_sha256") != (
            work_unit.record.sequence_sha256
        ):
            return False
        if status.get("query_sha256") != query_hashes:
            return False
        if status.get("config_sha256") != config_hash:
            return False
        paths = work_unit_paths(work_unit)
        required = ("gff", "stderr") if status["status"] == "no_hit" else (
            "gff", "stderr", "table"
        )
        if any(not paths[key].is_file() for key in required):
            return False
        if verify_hashes:
            pipeline_root = status_path.parents[4]
            for entry in status.get("outputs", {}).values():
                output = pipeline_root / entry["path"]
                if not output.is_file() or (
                    entry.get("sha256")
                    and sha256_file(output) != entry["sha256"]
                ):
                    return False
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    return True


def work_unit_identity(work_unit: WorkUnit, pipeline_root: Path) -> dict[str, Any]:
    """Return the immutable manifest identity for a record work unit.

    Args:
        work_unit: Current work unit.
        pipeline_root: Root used for relative source provenance.

    Returns:
        Contig-manifest work-unit mapping.
    """
    record = work_unit.record
    return {
        "work_unit_id": work_unit.work_unit_id,
        "sample": record.sample,
        "locus": record.locus,
        "source_fasta": relative_path(record.source_fasta, pipeline_root),
        "source_record": record.original_id,
        "source_record_index": record.record_index,
        "contig_id": record.original_id,
        "contig_key": record.contig_key,
        "region_type": record.region_type,
        "sequence_length": record.sequence_length,
        "sequence_sha256": record.sequence_sha256,
    }


def write_unit_status(
    work_unit: WorkUnit,
    result: WorkUnitResult,
    stage_root: Path,
    status_path: Path,
    query_hashes: dict[str, str],
    config_hash: str,
    hash_outputs: bool,
) -> None:
    """Atomically write diagnostic and resumable status for one work unit.

    Args:
        work_unit: Work unit being recorded.
        result: Completed/no-hit/failed result.
        stage_root: Stage output root.
        status_path: Small status JSON destination.
        query_hashes: Query input hashes.
        config_hash: Relevant configuration hash.
        hash_outputs: Record hashes of existing work-unit outputs when true.
    """
    paths = work_unit_paths(work_unit)
    output_names = {
        "alignments": "table",
        "miniprot_gff": "gff",
        "log": "stderr",
        "flank_alignments": "flank_table",
        "flank_miniprot_gff": "flank_gff",
        "flank_log": "flank_stderr",
    }
    outputs = {
        name: {
            "path": relative_path(paths[key], stage_root),
            "sha256": sha256_file(paths[key]) if hash_outputs else None,
            "size_bytes": paths[key].stat().st_size,
        }
        for name, key in output_names.items()
        if paths[key].is_file()
    }
    section = {
        "status": result.status,
        "started_at": None,
        "completed_at": utc_timestamp(),
        "error": result.error,
        "query_sha256": query_hashes,
        "config_sha256": config_hash,
        "software_version": None,
        "input_signature": configuration_hash({
            "sequence": work_unit.record.sequence_sha256,
            "queries": query_hashes,
            "config": config_hash,
        }),
        "commands": {f"command_{index}": command for index, command in enumerate(result.commands, 1)},
        "alignment_count_total": len(result.alignments),
        "alignment_count_passing": result.passing_count,
        "alignment_count_rejected": result.rejected_count,
        "flank_alignment_count_total": len(result.flank_alignments),
        "flank_alignment_count_passing": result.passing_flank_count,
        "outputs": outputs,
    }
    update_contig_manifest(
        status_path,
        work_unit_identity(work_unit, stage_root),
        STAGE_NAME,
        section,
    )


def process_work_unit(
    work_unit: WorkUnit,
    executable: Path,
    query_fasta: Path,
    query_hashes: dict[str, str],
    config: dict[str, Any],
    stage_root: Path,
    flank_query_fasta: Path | None = None,
    dry_run: bool = False,
) -> WorkUnitResult:
    """Run, parse, filter, and record one complete miniprot work unit.

    Args:
        work_unit: Single FASTA record work unit.
        executable: Resolved miniprot executable.
        query_fasta: Combined query FASTA.
        query_hashes: Original query provenance hashes.
        config: Resolved stage configuration.
        stage_root: Stage output root.
        dry_run: Resolve and log commands without executing them.

    Returns:
        Completed or no-hit result.

    Raises:
        CommandExecutionError: If indexing or alignment fails.
        MiniprotParseError: If successful output is malformed.
        OSError: If work-unit files cannot be written.
    """
    write_single_fasta(work_unit.record, work_unit.input_record_fasta)
    index_command, alignment_command = build_miniprot_commands(
        executable, config, work_unit, query_fasta
    )
    flank_command: list[str] | None = None
    if flank_query_fasta is not None:
        _, flank_command = build_miniprot_commands(
            executable, config, work_unit, flank_query_fasta
        )
    LOGGER.info("Work unit %s index command: %s", work_unit.work_unit_id,
                shlex.join(index_command))
    LOGGER.info("Work unit %s alignment command: %s", work_unit.work_unit_id,
                shlex.join(alignment_command))
    if flank_command is not None:
        LOGGER.info("Work unit %s isolated flank command: %s",
                    work_unit.work_unit_id, shlex.join(flank_command))
    commands = [index_command, alignment_command]
    if flank_command is not None:
        commands.append(flank_command)
    if dry_run:
        return WorkUnitResult(
            work_unit, "completed", commands=commands
        )
    paths = work_unit_paths(work_unit)
    run_subprocess(index_command, paths["stdout"], paths["stderr"])
    run_subprocess(
        alignment_command,
        paths["gff"],
        paths["stderr"],
    )
    extract_paf(paths["gff"], paths["paf"])
    alignments = parse_miniprot_output(paths["gff"], work_unit)
    calculate_evidence_scores(alignments, EVIDENCE_SCORE_CONFIG)
    apply_filters(alignments, config["alignment_filter"])
    if alignments:
        write_work_unit_table(paths["table"], alignments, stage_root)
    else:
        paths["table"].unlink(missing_ok=True)
    flank_alignments: list[MiniprotAlignment] = []
    if flank_command is not None:
        run_subprocess(
            flank_command,
            paths["flank_gff"],
            paths["flank_stderr"],
        )
        extract_paf(paths["flank_gff"], paths["flank_paf"])
        flank_alignments = parse_miniprot_output(paths["flank_gff"], work_unit)
        for alignment in flank_alignments:
            alignment.alignment_id = f"flank.{alignment.alignment_id}"
        calculate_evidence_scores(flank_alignments, EVIDENCE_SCORE_CONFIG)
        apply_filters(
            flank_alignments,
            config["flank_evidence"]["alignment_filter"],
        )
        if flank_alignments:
            write_work_unit_table(
                paths["flank_table"], flank_alignments, stage_root
            )
        else:
            paths["flank_table"].unlink(missing_ok=True)
    status = "no_hit" if not any(
        item.filter_status == "PASS" for item in alignments
    ) else "completed"
    result = WorkUnitResult(
        work_unit=work_unit,
        status=status,
        alignments=alignments,
        commands=commands,
        error=None,
        flank_alignments=flank_alignments,
    )
    status_path = work_unit.work_dir.parent / "contig_manifest.json"
    write_unit_status(
        work_unit,
        result,
        stage_root,
        status_path,
        query_hashes,
        relevant_config_hash(config),
        True,
    )
    for temporary in (
        work_unit.input_record_fasta,
        paths["paf"],
        paths["stdout"],
        paths["index"],
        paths["flank_paf"],
        paths["flank_stdout"],
    ):
        temporary.unlink(missing_ok=True)
    return result


def load_resumed_result(
    work_unit: WorkUnit,
    stage_root: Path,
) -> WorkUnitResult:
    """Load a work-unit result after full resume validation.

    Args:
        work_unit: Validated resumable work unit.
        stage_root: Stage output root.

    Returns:
        Restored result marked ``reused=True``.

    Raises:
        OSError: If status or table cannot be read.
        ValueError: If stored data are malformed.
    """
    paths = work_unit_paths(work_unit)
    manifest = load_contig_manifest(
        work_unit.work_dir.parent / "contig_manifest.json", work_unit.work_unit_id
    )
    status = manifest["stages"][STAGE_NAME]
    alignments = (
        read_work_unit_table(paths["table"], work_unit)
        if paths["table"].is_file()
        else []
    )
    flank_alignments = (
        read_work_unit_table(paths["flank_table"], work_unit)
        if paths["flank_table"].is_file()
        else []
    )
    return WorkUnitResult(
        work_unit=work_unit,
        status=status["status"],
        alignments=alignments,
        commands=[
            list(command)
            for _, command in sorted(status.get("commands", {}).items())
        ],
        error=None,
        reused=True,
        flank_alignments=flank_alignments,
    )


def record_failed_unit(
    work_unit: WorkUnit,
    exception: Exception,
    stage_root: Path,
    query_hashes: dict[str, str],
    config: dict[str, Any],
) -> WorkUnitResult:
    """Record a genuine work-unit failure without masking its diagnostics.

    Args:
        work_unit: Failed unit.
        exception: Raised exception.
        stage_root: Stage output root.
        query_hashes: Query provenance hashes.
        config: Resolved stage configuration.

    Returns:
        Failed result for aggregation.
    """
    commands = (
        [list(exception.command)]
        if isinstance(exception, CommandExecutionError)
        else []
    )
    result = WorkUnitResult(
        work_unit=work_unit,
        status="failed",
        commands=commands,
        error=f"{type(exception).__name__}: {exception}",
    )
    write_unit_status(
        work_unit,
        result,
        stage_root,
        work_unit.work_dir.parent / "contig_manifest.json",
        query_hashes,
        relevant_config_hash(config),
        True,
    )
    paths = work_unit_paths(work_unit)
    for temporary in (
        work_unit.input_record_fasta,
        paths["paf"],
        paths["stdout"],
        paths["index"],
        paths["flank_paf"],
        paths["flank_stdout"],
    ):
        temporary.unlink(missing_ok=True)
    return result


def run_stage(config_path: Path, arguments: argparse.Namespace) -> int:
    """Execute discovery, parallel work, aggregation, and final manifest write.

    Args:
        config_path: Selected configuration YAML.
        arguments: Parsed CLI arguments.

    Returns:
        Zero when all units succeed or have no hits; one when genuine failures
        were collected; two is reserved by :func:`main` for setup failures.
    """
    started_at = utc_timestamp()
    config = apply_cli_overrides(load_config(config_path), arguments)
    paths = PipelinePaths.from_configured_root(
        Path(config["pipeline"]["output_root"])
    )
    pipeline_root = paths.root
    configure_stage_logging(
        pipeline_root,
        STAGE_NAME,
        config["logging"]["level"],
        dry_run=arguments.dry_run,
    )
    fasta_files = discover_fasta_files(config, config_path)
    work_units = create_work_units(
        fasta_files,
        pipeline_root,
        config["inputs"]["default_sample"],
        config["inputs"]["default_locus"],
    )
    executable = discover_executable(config["miniprot"]["executable"])
    tool_version = executable_version(executable)
    config["_resolved_miniprot_version"] = tool_version
    config["_implementation_sha256"] = code_hash(SCRIPT_PATH.parent.parent)
    allocation = resolve_cpu_allocation(
        config["execution"]["total_cpus"],
        config["miniprot"]["threads"],
        config["array"]["workers_per_task"],
        len(work_units),
    )
    LOGGER.info(
        "Execution plan: files=%d records=%d total_cpus=%d "
        "threads_per_worker=%d parallel_units=%d cpu_source=%s",
        len(fasta_files), len(work_units), allocation.total_cpus,
        allocation.threads_per_worker,
        allocation.maximum_parallel_work_units, allocation.cpu_source,
    )
    query_paths = [Path(value) for value in config["inputs"]["query_fastas"]]
    flank_source = (
        Path(config["flank_evidence"]["query_fasta"])
        if config["flank_evidence"]["enabled"] else None
    )
    query_hashes = {
        str(path): sha256_file(path) for path in sorted(query_paths, key=str)
    }
    if flank_source is not None:
        query_hashes[f"flank::{flank_source}"] = sha256_file(flank_source)
    phase = getattr(arguments, "phase", "all")
    plan_path = getattr(arguments, "array_plan", None)
    if phase == "prepare" and plan_path is not None and plan_path.exists():
        raise FileExistsError(f"Array plan already exists; choose a new run path: {plan_path}")
    query_fasta = (plan_path.with_suffix(".queries.faa") if plan_path is not None
                   else pipeline_root / ".miniprot_queries.faa")
    flank_query_fasta = (
        plan_path.with_suffix(".flank_queries.faa")
        if flank_source is not None and plan_path is not None
        else pipeline_root / ".miniprot_flank_queries.faa"
        if flank_source is not None
        else None
    )
    if arguments.dry_run:
        for unit in work_units:
            _, command = build_miniprot_commands(
                executable, config, unit, query_fasta
            )
            LOGGER.info("DRY RUN %s", shlex.join(command))
            if flank_query_fasta is not None:
                _, flank_command = build_miniprot_commands(
                    executable, config, unit, flank_query_fasta
                )
                LOGGER.info("DRY RUN isolated flank %s", shlex.join(flank_command))
        return 0
    pipeline_root.mkdir(parents=True, exist_ok=True)
    serializable_config = {
        key: value for key, value in config.items() if not key.startswith("_")
    }
    if phase in {"all", "prepare"}:
        write_resolved_config(serializable_config, paths.resolved_config, STAGE_NAME)
        query_fasta.parent.mkdir(parents=True, exist_ok=True)
        normalize_query_fastas(query_paths, query_fasta)
        if flank_source is not None and flank_query_fasta is not None:
            normalize_query_fastas([flank_source], flank_query_fasta)
    config_digest = relevant_config_hash(config)
    fingerprint = {
        "config": config_digest, "queries": query_hashes,
        "array": config["array"],
        "inputs": {str(p): sha256_file(p) for p in fasta_files},
        "prepared_query_sha256": sha256_file(query_fasta),
        "prepared_flank_query_sha256": (
            sha256_file(flank_query_fasta)
            if flank_query_fasta is not None else None
        ),
        "code": config["_implementation_sha256"],
        "executable": str(executable),
    }
    if phase != "all":
        if plan_path is None:
            raise ValueError("--array-plan is required for array phases")
        if phase == "prepare":
            plan = prepare_plan(plan_path, STAGE_NAME,
                                {u.work_unit_id: len(u.record.sequence) for u in work_units},
                                config["array"]["work_units_per_task"], fingerprint)
            atomic_write_json(paths.stage_manifest(STAGE_NAME), {
                "stage": STAGE_NAME, "status": "running", "array_plan": str(plan_path),
            })
            LOGGER.info("Prepared %d array tasks: %s", len(plan["partitions"]), plan_path)
            return 0
        plan = verify_plan(plan_path, STAGE_NAME,
                           [u.work_unit_id for u in work_units], fingerprint)
        if phase == "worker":
            selected = worker_keys(plan, arguments.array_index)
            work_units = [u for u in work_units if u.work_unit_id in selected]
        else:
            for index in range(len(plan["partitions"])):
                receipt = json.loads(plan_path.with_suffix(f".task_{index}.json").read_text())
                if receipt.get("plan_sha256") != sha256_file(plan_path) or receipt.get("status") != "completed":
                    raise ValueError(f"Array task {index} did not complete this run")
    reusable: list[WorkUnitResult] = []
    pending: list[WorkUnit] = []
    for unit in work_units:
        status_path = unit.work_dir.parent / "contig_manifest.json"
        if (phase == "collect" or config["execution"]["resume"]) and resume_status_valid(
            unit,
            status_path,
            query_hashes,
            config_digest,
            True,
        ):
            reusable.append(load_resumed_result(unit, pipeline_root))
            LOGGER.debug("Reusing completed work unit %s", unit.work_unit_id)
        else:
            if phase == "collect":
                raise ValueError(f"Cannot collect incomplete/changed Miniprot unit {unit.work_unit_id}")
            pending.append(unit)
    worker = lambda unit: process_work_unit(
        unit, executable, query_fasta, query_hashes, config, pipeline_root,
        flank_query_fasta=flank_query_fasta,
    )
    successes, failures = execute_parallel(
        pending,
        worker,
        allocation.maximum_parallel_work_units,
        config["execution"]["fail_fast"],
    )
    results = reusable + [result for _, result in successes]
    for failure in failures:
        LOGGER.exception(
            "Work unit failed: %s", failure.item.work_unit_id,
            exc_info=(
                type(failure.exception), failure.exception,
                failure.exception.__traceback__,
            ),
        )
        results.append(
            record_failed_unit(
                failure.item, failure.exception, pipeline_root, query_hashes, config
            )
        )
    processed_keys = {result.work_unit.work_unit_id for result in results}
    for unit in work_units:
        if unit.work_unit_id not in processed_keys:
            cancelled = RuntimeError("Cancelled by fail-fast execution")
            results.append(
                record_failed_unit(
                    unit, cancelled, pipeline_root, query_hashes, config
                )
            )
    results.sort(key=lambda result: result.work_unit.work_unit_id)
    if phase == "worker":
        failed = any(item.status == "failed" for item in results)
        summary = {"samples_processed": len({u.record.sample for u in work_units}),
                   "work_units": len(results), "raw_alignments": sum(len(r.alignments) for r in results),
                   "passing_alignments": sum(r.passing_count for r in results),
                   "work_units_resumed": sum(r.reused for r in results),
                   "work_units_failed": sum(r.status == "failed" for r in results)}
        atomic_write_json(plan_path.with_suffix(f".task_{arguments.array_index}.json"), {
            "plan_sha256": sha256_file(plan_path),
            "status": "failed" if failed else "completed",
            "summary": summary,
        })
        LOGGER.info("Array worker end: %s", summary)
        return 1 if failed else 0
    cleanup_audit = cleanup_unsupported_contigs(
        results,
        paths,
        config["cleanup_no_hit_contigs"]["enabled"],
    )
    if phase == "all":
        query_fasta.unlink(missing_ok=True)
        if flank_query_fasta is not None:
            flank_query_fasta.unlink(missing_ok=True)
    hash_inputs = True
    hash_outputs = True
    input_provenance = [
        asdict(file_provenance(path, pipeline_root, hash_inputs))
        for path in fasta_files
    ]
    query_provenance = [
        asdict(file_provenance(path, pipeline_root, hash_inputs))
        for path in sorted(query_paths, key=str)
    ]
    flank_provenance = (
        asdict(file_provenance(flank_source, pipeline_root, hash_inputs))
        if flank_source is not None else None
    )
    result_by_key = {result.work_unit.work_unit_id: result for result in results}
    manifest_entries = []
    for unit in work_units:
        result = result_by_key.get(unit.work_unit_id)
        if result is None:
            result = WorkUnitResult(
                unit, "failed", error="Cancelled by fail-fast execution"
            )
        manifest_entries.append({
            "work_unit_id": unit.work_unit_id,
            "sample": unit.record.sample,
            "locus": unit.record.locus,
            "contig_key": unit.record.contig_key,
            "status": result.status,
            "contig_manifest": relative_path(
                unit.work_dir.parent / "contig_manifest.json", pipeline_root
            ),
            "error": result.error,
        })
    summary = {
        "input_fasta_files": len(fasta_files),
        "fasta_records": len(work_units),
        "work_units_completed": sum(item.status == "completed" for item in results),
        "work_units_no_hit": sum(item.status == "no_hit" for item in results),
        "work_units_failed": sum(item.status == "failed" for item in results),
        "raw_alignments": sum(len(item.alignments) for item in results),
        "passing_alignments": sum(item.passing_count for item in results),
        "rejected_alignments": sum(item.rejected_count for item in results),
        "raw_flank_alignments": sum(
            len(item.flank_alignments) for item in results
        ),
        "passing_flank_alignments": sum(
            item.passing_flank_count for item in results
        ),
        "supported_contigs": len({
            (
                item.work_unit.record.sample,
                item.work_unit.record.locus,
                item.work_unit.record.original_id,
            )
            for item in results if item.passing_count > 0
        }),
    }
    repository_root = SCRIPT_PATH.parents[3]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "stage": STAGE_NAME,
        "stage_version": STAGE_VERSION,
        "status": "completed" if not summary["work_units_failed"] else "failed",
        "started_at": started_at,
        "completed_at": utc_timestamp(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "config": {
            "source_path": str(config_path.resolve()),
            "resolved_path": relative_path(paths.resolved_config, pipeline_root),
            "sha256": sha256_file(config_path),
            "relevant_sha256": config_digest,
        },
        "upstream": None,
        "software": collect_software_versions(repository_root, tool_version),
        "inputs": {
            "fasta_files": input_provenance,
            "query_fastas": query_provenance,
            "flank_query_fasta": flank_provenance,
        },
        "outputs": {
            "root": str(pipeline_root),
            "required_files": [asdict(file_provenance(
                cleanup_audit, pipeline_root, hash_outputs
            ))],
        },
        "summary": summary,
        "work_unit_count": len(work_units),
        "completed_count": summary["work_units_completed"],
        "empty_count": summary["work_units_no_hit"],
        "failed_count": summary["work_units_failed"],
        "work_units": manifest_entries,
    }
    atomic_write_json(paths.stage_manifest(STAGE_NAME), manifest)
    LOGGER.info("Stage summary: %s", summary)
    return 1 if summary["work_units_failed"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the standalone miniprot stage CLI.

    Args:
        argv: Optional argument sequence for tests.

    Returns:
        Process exit code: zero for success, one for collected work failures,
        and two for setup/configuration failures.
    """
    try:
        arguments = build_parser().parse_args(argv)
        config_path = select_config_path(arguments)
        return run_stage(config_path, arguments)
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Miniprot stage failed before successful aggregation")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
