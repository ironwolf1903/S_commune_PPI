#!/usr/bin/env python3
"""Rename and export final Stage-04 HD proteins without changing sequences.

Stage 05 reads exactly one configured consolidated protein FASTA, validates
its Stage-04 metadata plus optional instance fields, resolves accession-to-
strain mappings, and writes separate Aa and Ab FASTA files plus a report. It
does not infer alleles, classify proteins, or perform biological filtering.

Strain normalization removes all whitespace, prepends ``Sc`` when absent, and
then replaces characters outside ``A-Za-z0-9._-`` with underscores. For a
mapped or unresolved accession, the final token is retained in the identifier;
when ``sample=`` already supplies a strain name, that duplicate sample token is
omitted rather than inventing an accession. Complex-sample ``tiN``/``aiN``
suffixes are concatenated directly to the normalized strain without an
underscore; simple samples have no suffix.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

SCRIPT_PATH = Path(__file__).resolve()
SRC_ROOT = SCRIPT_PATH.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hd_gene_prediction.common.fasta import iter_raw_fasta  # noqa: E402

LOGGER = logging.getLogger("hd_gene_prediction.05_rename_and_save")

DEFAULT_CONFIG: dict[str, Any] = {
    "input": {"fasta": None},
    "lookup": {
        "table": None,
        "strain_column": "Strain_name",
        "accession_column": "sample_accession",
    },
    "output": {"repository": None},
    "execution": {"overwrite": False},
    "logging": {"level": "INFO"},
}

REQUIRED_HEADER_FIELDS = (
    "source", "sample", "locus", "hd_type", "strand", "gene_id",
)
REPORT_COLUMNS = (
    "old_protein_id", "old_gene_id", "sample_input", "lookup_status",
    "lookup_strain_raw", "base_strain", "instance_type", "instance_number",
    "instance_suffix", "final_strain", "strain_normalized", "locus", "hd_type", "source",
    "strand", "strand_code", "short_gene_id", "short_protein_id", "new_id",
    "input_fasta", "output_fasta", "warning", "contig", "work_unit_id",
    "transcript_id", "record_key", "candidate_ids", "inferred_sublocus",
    "instance_id", "instance_status",
)
ACCESSION_PATTERN = re.compile(
    r"^(?:GC[AF]_\d+(?:\.\d+)?|SAM[NDE]\d+)$", re.IGNORECASE
)


class RenameStageError(ValueError):
    """Indicate malformed configuration, input, or identifier collisions."""


@dataclass(frozen=True)
class LookupTable:
    """Validated accession-to-strain mapping and input-row statistics."""

    accession_to_strain: dict[str, str]
    rows_loaded: int
    identical_duplicate_rows: int


@dataclass(frozen=True)
class Stage04Protein:
    """One validated final Stage-04 protein FASTA record."""

    protein_id: str
    header: str
    sequence: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class RenamedProtein:
    """One validated output record and its report row."""

    new_id: str
    sequence: str
    locus: str
    report: dict[str, str]
    emit: bool = True


@dataclass
class RunSummary:
    """Counters logged after a successful atomic export."""

    fasta_records_read: int = 0
    aa_records_written: int = 0
    ab_records_written: int = 0
    lookup_rows_loaded: int = 0
    unique_accessions_loaded: int = 0
    lookup_accessions_used: int = 0
    lookup_accessions_unused: int = 0
    records_resolved_from_accession: int = 0
    records_using_supplied_strain_name: int = 0
    unresolved_accession_fallback_records: int = 0
    identical_duplicates_skipped: int = 0
    warnings: int = 0
    used_accessions: set[str] = field(default_factory=set, repr=False)


def strict_merge(template: Any, user: Any, path: str = "") -> Any:
    """Merge a YAML mapping while rejecting every unsupported key.

    Args:
        template: Expected configuration shape.
        user: User-supplied value.
        path: Dotted location used in validation errors.

    Returns:
        Strictly merged configuration value.

    Raises:
        RenameStageError: If a mapping has the wrong type or unknown keys.
    """
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise RenameStageError(f"{path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            raise RenameStageError(
                f"{path or 'config'}: unknown keys: {', '.join(unknown)}"
            )
        return {
            key: strict_merge(value, user[key], f"{path}.{key}".strip("."))
            if key in user else value
            for key, value in template.items()
        }
    return user


def resolve_path(value: str, config_path: Path) -> Path:
    """Resolve environment, home, and YAML-relative path syntax."""
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = config_path.parent / expanded
    return expanded.resolve()


def load_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate the small Stage-05 YAML configuration.

    Args:
        path: Configuration YAML path.

    Returns:
        Validated configuration with absolute input/output paths.

    Raises:
        FileNotFoundError: If the YAML or configured inputs do not exist.
        RenameStageError: If the YAML schema or values are invalid.
    """
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        user = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise RenameStageError(f"Invalid YAML in {config_path}: {exc}") from exc
    config = strict_merge(DEFAULT_CONFIG, user)
    for section, key in (
        ("input", "fasta"), ("lookup", "table"),
        ("output", "repository"),
    ):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise RenameStageError(f"{section}.{key} is required")
        config[section][key] = str(resolve_path(value, config_path))
    for key in ("strain_column", "accession_column"):
        value = config["lookup"][key]
        if not isinstance(value, str) or not value.strip():
            raise RenameStageError(f"lookup.{key} must be a non-empty string")
    if not isinstance(config["execution"]["overwrite"], bool):
        raise RenameStageError("execution.overwrite must be true or false")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise RenameStageError(f"Invalid logging.level: {level!r}")
    for key in (config["input"]["fasta"], config["lookup"]["table"]):
        if not Path(key).is_file():
            raise FileNotFoundError(f"Configured input file not found: {key}")
    return config


def parse_stage04_header(header: str) -> tuple[str, dict[str, str]]:
    """Parse and validate one standardized final Stage-04 FASTA header.

    Args:
        header: Header without the leading ``>``.

    Returns:
        Stage-04 protein ID and metadata mapping.

    Raises:
        RenameStageError: If tokens, required fields, or enumerations are bad.
    """
    tokens = header.split()
    if not tokens or not tokens[0]:
        raise RenameStageError("Stage-04 FASTA header has no protein ID")
    metadata: dict[str, str] = {}
    for token in tokens[1:]:
        if "=" not in token:
            raise RenameStageError(f"Malformed Stage-04 header token: {token!r}")
        key, value = token.split("=", 1)
        if not key or not value:
            raise RenameStageError(f"Malformed Stage-04 header token: {token!r}")
        if key in metadata:
            raise RenameStageError(f"Duplicate Stage-04 header field: {key}")
        metadata[key] = value
    missing = [key for key in REQUIRED_HEADER_FIELDS if not metadata.get(key)]
    if missing:
        raise RenameStageError(
            f"{tokens[0]}: missing required field(s): {', '.join(missing)}"
        )
    if metadata["locus"] not in {"mat_Aa", "mat_Ab"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported locus {metadata['locus']!r}"
        )
    if metadata["strand"] not in {"+", "-"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported strand {metadata['strand']!r}"
        )
    if metadata["hd_type"] not in {"HD1", "HD2"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported hd_type {metadata['hd_type']!r}"
        )
    return tokens[0], metadata


def load_lookup(
    path: Path, strain_column: str, accession_column: str,
) -> LookupTable:
    """Load a TSV lookup, allowing exact duplicates but rejecting conflicts.

    Args:
        path: Lookup TSV path.
        strain_column: Column containing canonical strain names.
        accession_column: Column containing accessions used by Stage 04.

    Returns:
        Deduplicated forward mapping and row statistics.

    Raises:
        RenameStageError: If columns, rows, or mappings are malformed.
    """
    mapping: dict[str, str] = {}
    rows_loaded = 0
    duplicate_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise RenameStageError(f"Lookup table is empty: {path}")
        missing = {strain_column, accession_column} - set(reader.fieldnames)
        if missing:
            raise RenameStageError(
                f"Lookup table missing column(s): {', '.join(sorted(missing))}"
            )
        for line_number, row in enumerate(reader, 2):
            strain = (row.get(strain_column) or "").strip()
            accession = (row.get(accession_column) or "").strip()
            if not strain and not accession:
                continue
            if not strain or not accession:
                raise RenameStageError(
                    f"{path}:{line_number}: empty strain or accession"
                )
            rows_loaded += 1
            previous = mapping.get(accession)
            if previous is None:
                mapping[accession] = strain
            elif previous == strain:
                duplicate_rows += 1
            else:
                raise RenameStageError(
                    f"Conflicting lookup: accession {accession!r} maps to "
                    f"both {previous!r} and {strain!r}"
                )
    return LookupTable(mapping, rows_loaded, duplicate_rows)


def normalize_strain(strain: str) -> str:
    """Remove strain whitespace, sanitize punctuation, and ensure ``Sc``.

    Whitespace is deleted rather than converted to an underscore. Remaining
    characters outside letters, digits, dots, hyphens, and underscores become
    a single underscore.
    """
    compact = re.sub(r"\s+", "", strain.strip())
    if not compact:
        raise RenameStageError("Strain name is empty after whitespace removal")
    prefixed = compact if compact.startswith("Sc") else f"Sc{compact}"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", prefixed)
    safe = re.sub(r"_+", "_", safe).strip("._-")
    if not safe:
        raise RenameStageError(f"Unsafe empty strain identifier from {strain!r}")
    return safe


def safe_component(value: str, field_name: str) -> str:
    """Sanitize a non-strain identifier component deterministically."""
    safe = re.sub(r"\s+", "_", value.strip())
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", safe)
    safe = re.sub(r"_+", "_", safe).strip("._-")
    if not safe:
        raise RenameStageError(f"{field_name} is empty after sanitization")
    return safe


def short_protein_id(protein_id: str) -> str:
    """Convert a standardized ``.aug.protein.N`` identifier to ``pN``."""
    match = re.search(r"\.aug\.protein\.(\d+)$", protein_id)
    if match is None:
        raise RenameStageError(
            f"Malformed Stage-04 protein ID {protein_id!r}; expected "
            "'.aug.protein.<number>' suffix"
        )
    return f"p{match.group(1)}"


def short_gene_id(gene_id: str) -> str:
    """Convert a standardized ``.aug.gene.N`` identifier to ``gN``."""
    match = re.search(r"\.aug\.gene\.(\d+)$", gene_id)
    if match is None:
        raise RenameStageError(
            f"Malformed Stage-04 gene ID {gene_id!r}; expected "
            "'.aug.gene.<number>' suffix"
        )
    return f"g{match.group(1)}"


def looks_like_accession(sample: str) -> bool:
    """Return whether a sample has a supported assembly/BioSample syntax."""
    return ACCESSION_PATTERN.fullmatch(sample.strip()) is not None


def resolve_strain(
    sample: str, lookup: LookupTable,
) -> tuple[str, str, str, str]:
    """Resolve strain, lookup status, optional warning, and sample component."""
    raw = sample.strip()
    if raw in lookup.accession_to_strain:
        return (
            lookup.accession_to_strain[raw], "resolved_from_accession", "", raw
        )
    if looks_like_accession(raw):
        return raw, "unresolved_accession_fallback", (
            "lookup_accession_unresolved"
        ), raw
    # A supplied strain has no separate accession, so the final identifier
    # omits a redundant sample component instead of fabricating one.
    return raw, "supplied_strain_name", "", ""


def render_fasta(records: Iterable[RenamedProtein]) -> str:
    """Render renamed proteins with unchanged sequences and 80-column wrapping."""
    lines: list[str] = []
    for record in records:
        lines.append(f">{record.new_id}")
        lines.extend(
            record.sequence[offset:offset + 80]
            for offset in range(0, len(record.sequence), 80)
        )
    return "\n".join(lines) + ("\n" if lines else "")


def prepare_records(
    fasta_path: Path, lookup: LookupTable, output_repository: Path,
) -> tuple[list[RenamedProtein], RunSummary]:
    """Validate every record, resolve names, and detect final-ID collisions.

    No output is written by this function, ensuring all structural errors are
    discovered before installation begins.
    """
    prepared: list[RenamedProtein] = []
    summary = RunSummary(
        lookup_rows_loaded=lookup.rows_loaded,
        unique_accessions_loaded=len(lookup.accession_to_strain),
    )
    seen: dict[str, str] = {}
    try:
        source_records = iter_raw_fasta(fasta_path)
        for _, header, sequence in source_records:
            summary.fasta_records_read += 1
            protein_id, metadata = parse_stage04_header(header)
            sample = metadata["sample"].strip()
            strain_raw, lookup_status, warning, sample_component = resolve_strain(
                sample, lookup
            )
            if lookup_status == "resolved_from_accession":
                summary.records_resolved_from_accession += 1
                summary.used_accessions.add(sample)
            elif lookup_status == "supplied_strain_name":
                summary.records_using_supplied_strain_name += 1
            else:
                summary.unresolved_accession_fallback_records += 1
                summary.warnings += 1
            base_strain = normalize_strain(strain_raw)
            instance_id = metadata.get("instance_id", "")
            instance_suffix = metadata.get("instance_suffix", "")
            if instance_suffix and not re.fullmatch(r"(?:ti|ai)\d+", instance_suffix):
                raise RenameStageError(
                    f"{protein_id}: malformed instance_suffix {instance_suffix!r}"
                )
            if instance_id and not instance_suffix:
                match = re.search(r"_((?:ti|ai)\d+)$", instance_id)
                if not match:
                    raise RenameStageError(
                        f"{protein_id}: malformed instance_id {instance_id!r}"
                    )
                instance_suffix = match.group(1)
            # The suffix is part of one strain token; no underscore is inserted.
            strain = base_strain + instance_suffix
            short_gene = short_gene_id(metadata["gene_id"])
            short_protein = short_protein_id(protein_id)
            final_locus = metadata.get("inferred_sublocus", metadata["locus"])
            if final_locus not in {"mat_Aa", "mat_Ab"}:
                raise RenameStageError(
                    f"{protein_id}: unsupported inferred_sublocus {final_locus!r}"
                )
            locus_prefix = {
                "mat_Aa": "Aax", "mat_Ab": "Abx"
            }[final_locus]
            strand_code = {"+": "F", "-": "R"}[metadata["strand"]]
            components = [
                locus_prefix, metadata["hd_type"], "pred",
                safe_component(metadata["source"], "source"), short_gene,
                short_protein, strain, strand_code,
            ]
            if sample_component:
                components.append(safe_component(sample_component, "sample"))
            new_id = "_".join(components)
            target = (
                output_repository / "matAa" / "mat_Aa.renamed.faa"
                if final_locus == "mat_Aa"
                else output_repository / "matAb" / "mat_Ab.renamed.faa"
            )
            report = {
                "old_protein_id": protein_id,
                "old_gene_id": metadata["gene_id"],
                "sample_input": sample,
                "lookup_status": lookup_status,
                "lookup_strain_raw": strain_raw,
                "base_strain": base_strain,
                "instance_type": metadata.get("instance_type", ""),
                "instance_number": metadata.get("instance_number", ""),
                "instance_suffix": instance_suffix,
                "final_strain": strain,
                "strain_normalized": strain,
                "locus": final_locus,
                "hd_type": metadata["hd_type"],
                "source": metadata["source"],
                "strand": metadata["strand"],
                "strand_code": strand_code,
                "short_gene_id": short_gene,
                "short_protein_id": short_protein,
                "new_id": new_id,
                "input_fasta": str(fasta_path),
                "output_fasta": str(target),
                "warning": warning,
                "contig": metadata.get("contig", ""),
                "work_unit_id": metadata.get("work_unit_id", ""),
                "transcript_id": metadata.get("transcript_id", ""),
                "record_key": metadata.get("record_key", ""),
                "candidate_ids": metadata.get("candidate_ids", ""),
                "inferred_sublocus": metadata.get("inferred_sublocus", ""),
                "instance_id": instance_id,
                "instance_status": metadata.get("instance_status", ""),
            }
            previous = seen.get(new_id)
            if previous is not None:
                if previous != sequence:
                    raise RenameStageError(
                        "Final identifier collision with different sequences: "
                        f"{new_id}"
                    )
                summary.identical_duplicates_skipped += 1
                report["warning"] = ";".join(filter(None, (
                    report["warning"], "identical_duplicate_skipped"
                )))
                summary.warnings += 1
                prepared.append(RenamedProtein(
                    new_id, sequence, final_locus, report, False
                ))
            else:
                seen[new_id] = sequence
                prepared.append(RenamedProtein(
                    new_id, sequence, final_locus, report
                ))
    except ValueError as exc:
        if isinstance(exc, RenameStageError):
            raise
        raise RenameStageError(f"Malformed FASTA {fasta_path}: {exc}") from exc
    summary.lookup_accessions_used = len(summary.used_accessions)
    summary.lookup_accessions_unused = (
        summary.unique_accessions_loaded - summary.lookup_accessions_used
    )
    summary.aa_records_written = sum(
        r.emit and r.locus == "mat_Aa" for r in prepared
    )
    summary.ab_records_written = sum(
        r.emit and r.locus == "mat_Ab" for r in prepared
    )
    return prepared, summary


def render_report(records: Iterable[RenamedProtein]) -> str:
    """Render the deterministic rename report as UTF-8 TSV text."""
    rows = [record.report for record in records]
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=REPORT_COLUMNS, delimiter="\t",
            extrasaction="raise", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.seek(0)
        return handle.read()


def install_outputs(
    output_repository: Path,
    records: list[RenamedProtein],
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    """Stage all three outputs, then atomically install each completed file."""
    aa_path = output_repository / "matAa" / "mat_Aa.renamed.faa"
    ab_path = output_repository / "matAb" / "mat_Ab.renamed.faa"
    report_path = output_repository / "rename_report.tsv"
    finals = (aa_path, ab_path, report_path)
    existing = [path for path in finals if path.exists()]
    if existing and not overwrite:
        raise RenameStageError(
            "Output exists and execution.overwrite is false: "
            + ", ".join(map(str, existing))
        )
    aa_records = [
        record for record in records if record.emit and record.locus == "mat_Aa"
    ]
    ab_records = [
        record for record in records if record.emit and record.locus == "mat_Ab"
    ]
    payloads = (
        render_fasta(aa_records), render_fasta(ab_records),
        render_report(records),
    )
    staging_root = Path(tempfile.mkdtemp(
        prefix=".05_rename_and_save.", dir=output_repository.parent
    ))
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    try:
        for index, payload in enumerate(payloads):
            path = staging_root / f"output_{index}"
            with path.open("w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            staged.append(path)
        for destination in finals:
            destination.parent.mkdir(parents=True, exist_ok=True)
        # Move old files aside first so an installation error can restore the
        # complete previous output set instead of leaving mixed generations.
        for index, destination in enumerate(finals):
            if destination.exists():
                backup = staging_root / f"backup_{index}"
                os.replace(destination, backup)
                backups[destination] = backup
        for source, destination in zip(staged, finals):
            os.replace(source, destination)
            installed.append(destination)
        return finals
    except Exception:
        for destination in installed:
            destination.unlink(missing_ok=True)
        for destination, backup in backups.items():
            if backup.exists():
                os.replace(backup, destination)
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)
        staging_root.rmdir()


def log_summary(summary: RunSummary) -> None:
    """Log all requested successful-run counts without per-unused-row noise."""
    for label, value in (
        ("FASTA records read", summary.fasta_records_read),
        ("Aa records written", summary.aa_records_written),
        ("Ab records written", summary.ab_records_written),
        ("lookup mappings loaded", summary.lookup_rows_loaded),
        ("unique lookup accessions", summary.unique_accessions_loaded),
        ("lookup accessions used", summary.lookup_accessions_used),
        ("unused lookup accessions", summary.lookup_accessions_unused),
        ("records resolved from accession", summary.records_resolved_from_accession),
        ("records using supplied strain name", summary.records_using_supplied_strain_name),
        ("unresolved-accession fallback records", summary.unresolved_accession_fallback_records),
        ("identical duplicates skipped", summary.identical_duplicates_skipped),
        ("warnings", summary.warnings),
    ):
        LOGGER.info("%s: %d", label, value)


def run(config: dict[str, Any]) -> RunSummary:
    """Validate, rename, and atomically install all Stage-05 outputs."""
    fasta = Path(config["input"]["fasta"])
    lookup = load_lookup(
        Path(config["lookup"]["table"]),
        config["lookup"]["strain_column"],
        config["lookup"]["accession_column"],
    )
    output_repository = Path(config["output"]["repository"])
    output_repository.parent.mkdir(parents=True, exist_ok=True)
    records, summary = prepare_records(fasta, lookup, output_repository)
    install_outputs(
        output_repository, records, config["execution"]["overwrite"]
    )
    log_summary(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the intentionally small Stage-05 command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--overwrite", action="store_true", default=None,
        help="Override execution.overwrite for this run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Stage 05 and return a shell-compatible status code."""
    arguments = build_parser().parse_args(argv)
    try:
        config = load_config(arguments.config)
        if arguments.overwrite is not None:
            config["execution"]["overwrite"] = arguments.overwrite
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"].upper()),
            format="%(asctime)s %(levelname)s %(message)s",
            force=True,
        )
        run(config)
        return 0
    except (OSError, RenameStageError) as exc:
        logging.basicConfig(level=logging.ERROR, force=True)
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
