#!/usr/bin/env python3
"""Collect and preliminarily rename S. commune mating-type proteins.

The lookup table is a tab-separated file with columns named ``Strain_name``
and ``sample_accession``. Every non-empty strain/accession mapping is loaded;
whitespace and exact duplicate mappings are tolerated. Accessions may use any
format present in the table, including SAMN..., SAMD..., and GCA_.... Each input
FASTA header must start with an original gene identifier
and then contain whitespace-delimited ``source=``, ``sample=``, ``locus=``,
``hd_type=``, and ``strand=`` fields, for example
``g132 source=augustus sample=SAMN02585339 locus=mat_Ab hd_type=HD1 strand=-``.

Some source FASTAs put an accession after ``sample=``; others put a strain name
there. Values are classified by lookup-table membership rather than by prefix:
known accessions resolve directly to strains, while known strain names resolve
through the reverse lookup only when exactly one accession maps to that strain.
Lookup mappings that are not referenced by any input FASTA are retained and
silently ignored; only FASTA records are required to resolve through the table.
All records across all inputs are validated before output staging. Without
``--skip-invalid``, mapping and header errors are reported together and no FASTA
outputs are written. With ``--write-report``, failed validation also produces
``rename_validation_errors.tsv``. With ``--skip-invalid``, all invalid records
are included in ``rename_report.tsv`` and valid records continue to output.

Output identifiers have the form
``Aax_<hd_type>_pred_<source>_<gene>_<strain>_<F_or_R>_<sample>`` for ``mat_Aa`` and
``Abx_<hd_type>_pred_<source>_<gene>_<strain>_<F_or_R>_<sample>`` for ``mat_Ab``.
``Aax`` and ``Abx`` represent the unresolved allele state; ``hd_type`` is taken
from ``hd_type=`` and preserves subtypes such as ``HD1.1`` and ``HD2.2``;
``F`` means ``strand=+`` and ``R`` means ``strand=-``; and more than two HD
proteins per strain/locus are allowed and retained. Results are separated into
``mat_Aa.renamed.faa`` and ``mat_Ab.renamed.faa``.

Input files may use .fa, .faa, .fasta, .fa.gz, .faa.gz, or .fasta.gz. Example::

    python src/preprocessing/01_rename/mating_type_fasta_renamer.py \
      --lookup-table samples.tsv --input-fasta calls.faa.gz \
      --output-dir data/preprocessing/mating_types --write-report
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, TextIO

VALID_FASTA_SUFFIXES = (".fa", ".faa", ".fasta", ".fa.gz", ".faa.gz", ".fasta.gz")
REQUIRED_FIELDS = ("source", "sample", "locus", "hd_type", "strand")
REPORT_COLUMNS = (
    "input_file", "old_header", "original_gene_id", "raw_sample_field",
    "raw_hd_type", "normalized_hd_type", "raw_strand", "strand_code",
    "resolved_sample", "resolved_strain", "sample_interpretation", "source",
    "locus", "new_header", "status", "reason",
)
VALIDATION_COLUMNS = (
    "input_file", "old_header", "raw_sample_value", "raw_hd_type",
    "raw_strand", "locus", "error_type", "reason",
)


class RenamerError(Exception):
    """Base class for expected input and processing errors."""


class RecordError(RenamerError):
    """Error confined to one FASTA record."""

    def __init__(self, message: str, error_type: str = "invalid_header") -> None:
        super().__init__(message)
        self.error_type = error_type


class ValidationFailure(RenamerError):
    """Aggregate failure raised after all FASTA records have been validated."""

    def __init__(self, issues: list["ValidationIssue"]) -> None:
        super().__init__(f"{len(issues)} unresolved or invalid record(s) were found")
        self.issues = issues


@dataclass(frozen=True)
class Lookup:
    """Forward and reverse strain/sample lookup mappings."""

    accession_to_strain: dict[str, str]
    strain_to_accessions: dict[str, frozenset[str]]


@dataclass(frozen=True)
class FastaRecord:
    """One parsed FASTA record."""

    header: str
    sequence: str


@dataclass(frozen=True)
class ValidationIssue:
    """Structured validation failure for one input FASTA record."""

    input_file: Path
    old_header: str
    raw_sample_value: str
    raw_hd_type: str
    raw_strand: str
    locus: str
    error_type: str
    reason: str


@dataclass(frozen=True)
class PreparedRecord:
    """A FASTA record and the result of pre-validating its header."""

    input_file: Path
    record: FastaRecord
    identifier: str | None
    metadata: dict[str, str]
    issue: ValidationIssue | None = None


@dataclass
class Summary:
    """Counters printed at the end of a successful run."""

    records_read: int = 0
    aa_written: int = 0
    ab_written: int = 0
    from_samples: int = 0
    from_strains: int = 0
    identical_duplicates: int = 0
    invalid_skipped: int = 0
    lookup_mappings_loaded: int = 0
    lookup_mappings_used: int = 0
    unused_lookup_mappings: int = 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line argument parser."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lookup-table", required=True, type=Path)
    parser.add_argument("--input-fasta", action="append", default=[], type=Path)
    parser.add_argument("--fasta-list", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--skip-invalid", action="store_true")
    return parser


def sanitize_component(value: str) -> str:
    """Convert a header component into a safe, nonempty FASTA token component."""

    value = re.sub(r"\s+", "-", value.strip())
    value = re.sub(r"[^A-Za-z0-9._:-]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-.:_")
    return value


def load_lookup(path: Path) -> Lookup:
    """Load, validate, and deduplicate the TSV lookup table."""

    accession_to_strain: dict[str, str] = {}
    reverse: dict[str, set[str]] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None:
                raise RenamerError(f"Lookup table is empty: {path}")
            normalized = {name.strip(): name for name in reader.fieldnames}
            missing = {"Strain_name", "sample_accession"} - normalized.keys()
            if missing:
                raise RenamerError(f"Lookup table missing column(s): {', '.join(sorted(missing))}")
            for row in reader:
                strain = (row.get(normalized["Strain_name"]) or "").strip()
                accession = (row.get(normalized["sample_accession"]) or "").strip()
                if not strain or not accession:
                    continue
                previous = accession_to_strain.get(accession)
                if previous is not None and previous != strain:
                    raise RenamerError(
                        f"Conflicting lookup (conflicting_accession_to_strain): "
                        f"accession {accession} maps to both "
                        f"{previous!r} and {strain!r}"
                    )
                accession_to_strain[accession] = strain
                reverse.setdefault(strain, set()).add(accession)
    except OSError as exc:
        raise RenamerError(f"Cannot read lookup table {path}: {exc}") from exc
    return Lookup(
        accession_to_strain,
        {key: frozenset(value) for key, value in reverse.items()},
    )


def open_fasta(path: Path) -> TextIO:
    """Open a supported plain or gzip-compressed FASTA for text reading."""

    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open(encoding="utf-8", newline="")


def iter_fasta(path: Path) -> Iterator[FastaRecord]:
    """Yield records from a FASTA, joining sequence lines without modification."""

    header: str | None = None
    sequence: list[str] = []
    try:
        with open_fasta(path) as handle:
            for line_number, raw in enumerate(handle, start=1):
                line = raw.rstrip("\r\n")
                if line.startswith(">"):
                    if header is not None:
                        yield FastaRecord(header, "".join(sequence))
                    header, sequence = line[1:], []
                elif not line:
                    continue
                elif header is None:
                    raise RenamerError(f"Sequence before first header in {path}:{line_number}")
                else:
                    sequence.append(line)
    except (OSError, UnicodeError) as exc:
        raise RenamerError(f"Cannot read FASTA {path}: {exc}") from exc
    if header is not None:
        yield FastaRecord(header, "".join(sequence))


def parse_header(header: str) -> tuple[str, dict[str, str]]:
    """Parse the gene token and whitespace-delimited key=value fields."""

    tokens = header.split()
    gene = tokens[0] if tokens else ""
    fields: dict[str, str] = {}
    for token in tokens[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return gene, fields


def resolve_sample(raw: str, lookup: Lookup) -> tuple[str, str, str]:
    """Resolve a raw sample field to sample, strain, and interpretation."""

    raw = raw.strip()
    if raw in lookup.accession_to_strain:
        return raw, lookup.accession_to_strain[raw], "accession"
    if raw in lookup.strain_to_accessions:
        accessions = lookup.strain_to_accessions[raw]
        if len(accessions) != 1:
            raise RecordError(
                f"strain name maps ambiguously to multiple accessions: "
                f"{raw} -> {', '.join(sorted(accessions))}",
                "ambiguous_strain_to_accession",
            )
        return next(iter(accessions)), raw, "strain_name"
    raise RecordError(
        f"sample value is neither a known accession nor a known strain: {raw}",
        "unknown_accession_or_strain",
    )


def normalize_hd_type(raw: str) -> str:
    """Normalize an HD type to the canonical form expected in output identifiers."""

    value = raw.strip()
    match = re.fullmatch(r"HD([12])(?:\.([1-9][0-9]*))?", value, re.IGNORECASE)
    if match is None:
        raise RecordError(
            f"invalid HD type {value!r}; expected pattern ^HD[12](?:\\.[1-9][0-9]*)?$"
        )
    subtype = match.group(2)
    return f"HD{match.group(1)}" if subtype is None else f"HD{match.group(1)}.{subtype}"


def normalize_strand(raw: str) -> str:
    """Translate a strand token into the output strand code."""

    value = raw.strip()
    try:
        return {"+": "F", "-": "R"}[value]
    except KeyError as exc:
        raise RecordError(f"unsupported strand {value!r}; expected '+' or '-'") from exc


def renamed_identifier(header: str, lookup: Lookup) -> tuple[str, dict[str, str]]:
    """Validate one header and return its new identifier and report metadata."""

    gene, fields = parse_header(header)
    missing = [key for key in REQUIRED_FIELDS if not fields.get(key)]
    if missing:
        raise RecordError(f"missing or empty required field(s): {', '.join(missing)}")
    locus = fields["locus"]
    if locus not in {"mat_Aa", "mat_Ab"}:
        raise RecordError(f"unsupported locus {locus!r}; expected mat_Aa or mat_Ab")
    sample, strain, interpretation = resolve_sample(fields["sample"], lookup)
    normalized_hd_type = normalize_hd_type(fields["hd_type"])
    strand_code = normalize_strand(fields["strand"])
    gene_part = sanitize_component(gene)
    locus_prefix = "Aax" if locus == "mat_Aa" else "Abx"
    components = [
        locus_prefix,
        normalized_hd_type,
        "pred",
        sanitize_component(fields["source"]),
        gene_part,
        sanitize_component(strain),
        strand_code,
        sanitize_component(sample),
    ]
    if not all(components):
        raise RecordError("final identifier has an empty component after sanitization")
    identifier = "_".join(components)
    if re.search(r"\s", identifier):
        raise RecordError("final identifier contains whitespace")
    return identifier, {
        "original_gene_id": gene,
        "raw_sample_field": fields["sample"],
        "raw_hd_type": fields["hd_type"],
        "normalized_hd_type": normalized_hd_type,
        "raw_strand": fields["strand"],
        "strand_code": strand_code,
        "resolved_sample": sample,
        "resolved_strain": strain,
        "sample_interpretation": interpretation,
        "source": fields["source"],
        "locus": locus,
        "reason": "",
    }


def collect_input_paths(direct: Iterable[Path], list_path: Path | None) -> list[Path]:
    """Collect and deduplicate FASTA paths from CLI arguments and a list file."""

    paths = list(direct)
    if list_path is not None:
        try:
            for raw in list_path.read_text(encoding="utf-8").splitlines():
                value = raw.strip()
                if value and not value.startswith("#"):
                    candidate = Path(value)
                    paths.append(candidate if candidate.is_absolute() else list_path.parent / candidate)
        except OSError as exc:
            raise RenamerError(f"Cannot read FASTA list {list_path}: {exc}") from exc
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    if not unique:
        raise RenamerError("Provide at least one --input-fasta or --fasta-list entry")
    return unique


def validate_paths(inputs: list[Path], lookup: Path, outputs: list[Path], overwrite: bool) -> None:
    """Validate input types, existence, path separation, and output overwrite policy."""

    input_resolved = {path.resolve() for path in [lookup, *inputs]}
    for path in [lookup, *inputs]:
        if not path.is_file():
            raise RenamerError(f"Input file does not exist or is not a regular file: {path}")
    for path in inputs:
        if not any(path.name.lower().endswith(suffix) for suffix in VALID_FASTA_SUFFIXES):
            raise RenamerError(f"Unsupported FASTA extension: {path}")
    for output in outputs:
        if output.resolve() in input_resolved:
            raise RenamerError(f"Input and output must not be the same path: {output}")
        if output.exists() and not overwrite:
            raise RenamerError(f"Output exists: {output}. Use --overwrite to replace it")


def report_row(path: Path, header: str) -> dict[str, str]:
    """Return an initialized report row for a record."""

    gene, fields = parse_header(header)
    return {column: "" for column in REPORT_COLUMNS} | {
        "input_file": str(path),
        "old_header": header,
        "original_gene_id": gene,
        "raw_sample_field": fields.get("sample", ""),
        "raw_hd_type": fields.get("hd_type", ""),
        "raw_strand": fields.get("strand", ""),
        "source": fields.get("source", ""),
        "locus": fields.get("locus", ""),
    }


def write_record(handle: TextIO, identifier: str, sequence: str) -> None:
    """Write a FASTA record with sequence wrapped at 80 characters."""

    handle.write(f">{identifier}\n")
    for start in range(0, len(sequence), 80):
        handle.write(sequence[start:start + 80] + "\n")
    if not sequence:
        handle.write("\n")


def validate_records(
    inputs: list[Path], lookup: Lookup,
) -> tuple[list[PreparedRecord], list[ValidationIssue]]:
    """Read and validate every input record without creating output files."""

    prepared: list[PreparedRecord] = []
    issues: list[ValidationIssue] = []
    for path in inputs:
        for record in iter_fasta(path):
            _, fields = parse_header(record.header)
            try:
                identifier, metadata = renamed_identifier(record.header, lookup)
                prepared.append(PreparedRecord(path, record, identifier, metadata))
            except RecordError as exc:
                issue = ValidationIssue(
                    input_file=path,
                    old_header=record.header,
                    raw_sample_value=fields.get("sample", "").strip(),
                    raw_hd_type=fields.get("hd_type", "").strip(),
                    raw_strand=fields.get("strand", "").strip(),
                    locus=fields.get("locus", "").strip(),
                    error_type=exc.error_type,
                    reason=str(exc),
                )
                issues.append(issue)
                prepared.append(PreparedRecord(path, record, None, {}, issue))
    return prepared, issues


def write_validation_report(
    path: Path, issues: list[ValidationIssue], overwrite: bool,
) -> bool:
    """Atomically write validation issues, returning false if overwrite is refused."""

    if path.exists() and not overwrite:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=VALIDATION_COLUMNS,
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            for issue in issues:
                writer.writerow({
                    "input_file": str(issue.input_file),
                    "old_header": issue.old_header,
                    "raw_sample_value": issue.raw_sample_value,
                    "raw_hd_type": issue.raw_hd_type,
                    "raw_strand": issue.raw_strand,
                    "locus": issue.locus,
                    "error_type": issue.error_type,
                    "reason": issue.reason,
                })
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def process(
    prepared: list[PreparedRecord], lookup: Lookup, aa_handle: TextIO,
    ab_handle: TextIO, report_handle: TextIO | None,
) -> Summary:
    """Write pre-validated records into staged handles and return counters."""

    summary = Summary(lookup_mappings_loaded=len(lookup.accession_to_strain))
    seen: dict[str, tuple[str, Path]] = {}
    used_accessions: set[str] = set()
    writer = csv.DictWriter(report_handle, fieldnames=REPORT_COLUMNS, delimiter="\t", lineterminator="\n") if report_handle else None
    if writer:
        writer.writeheader()
    for item in prepared:
        summary.records_read += 1
        row = report_row(item.input_file, item.record.header)
        if item.issue is not None:
            summary.invalid_skipped += 1
            row["status"] = "invalid_skipped"
            row["reason"] = item.issue.reason
        else:
            identifier = item.identifier
            assert identifier is not None
            metadata = item.metadata
            row.update(metadata)
            row["new_header"] = identifier
            used_accessions.add(metadata["resolved_sample"])
            if metadata["sample_interpretation"] == "accession":
                summary.from_samples += 1
            else:
                summary.from_strains += 1
            previous = seen.get(identifier)
            if previous:
                previous_sequence, previous_path = previous
                if previous_sequence != item.record.sequence:
                    raise RenamerError(
                        f"Identifier collision with different sequences for {identifier}: "
                        f"{previous_path} and {item.input_file}"
                    )
                summary.identical_duplicates += 1
                row["status"] = "duplicate_identical_skipped"
                row["reason"] = "identical sequence already written"
            else:
                seen[identifier] = (item.record.sequence, item.input_file)
                target = aa_handle if metadata["locus"] == "mat_Aa" else ab_handle
                write_record(target, identifier, item.record.sequence)
                if metadata["locus"] == "mat_Aa":
                    summary.aa_written += 1
                else:
                    summary.ab_written += 1
                row["status"] = "renamed"
        if writer:
            writer.writerow({
                key: str(row.get(key, "")).replace("\t", " ").replace("\n", " ")
                for key in REPORT_COLUMNS
            })
    summary.lookup_mappings_used = len(used_accessions)
    summary.unused_lookup_mappings = (
        summary.lookup_mappings_loaded - summary.lookup_mappings_used
    )
    return summary


def run(args: argparse.Namespace) -> tuple[Summary, list[Path], Path | None]:
    """Validate arguments, stage all outputs, and install them atomically."""

    inputs = collect_input_paths(args.input_fasta, args.fasta_list)
    output_dir: Path = args.output_dir
    aa_path, ab_path = output_dir / "mat_Aa.renamed.faa", output_dir / "mat_Ab.renamed.faa"
    report_path = output_dir / "rename_report.tsv" if args.write_report else None
    validation_report = output_dir / "rename_validation_errors.tsv"
    finals = [aa_path, ab_path] + ([report_path] if report_path else [])
    validate_paths(inputs, args.lookup_table, [], args.overwrite)
    lookup = load_lookup(args.lookup_table)
    prepared, issues = validate_records(inputs, lookup)
    if issues and not args.skip_invalid:
        if args.write_report:
            write_validation_report(validation_report, issues, args.overwrite)
        raise ValidationFailure(issues)
    validate_paths(inputs, args.lookup_table, finals, args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_paths: list[Path] = []
    handles: list[TextIO] = []
    try:
        for final in finals:
            descriptor, name = tempfile.mkstemp(prefix=f".{final.name}.", suffix=".tmp", dir=output_dir)
            os.close(descriptor)
            temp_paths.append(Path(name))
        handles = [path.open("w", encoding="utf-8", newline="") for path in temp_paths]
        summary = process(
            prepared, lookup, handles[0], handles[1],
            handles[2] if report_path else None,
        )
        for handle in handles:
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()
        for temporary, final in zip(temp_paths, finals):
            os.replace(temporary, final)
        temp_paths.clear()
        return summary, inputs, report_path
    finally:
        for handle in handles:
            handle.close()
        for path in temp_paths:
            path.unlink(missing_ok=True)


def print_summary(summary: Summary, inputs: list[Path], output_dir: Path, report: Path | None) -> None:
    """Print the requested terminal summary."""

    print(f"input files processed: {len(inputs)}")
    print(f"records read: {summary.records_read}")
    print(f"Aa records written: {summary.aa_written}")
    print(f"Ab records written: {summary.ab_written}")
    print(f"records resolved from sample accessions: {summary.from_samples}")
    print(f"records resolved from strain names: {summary.from_strains}")
    print(f"identical duplicates skipped: {summary.identical_duplicates}")
    print(f"invalid records skipped: {summary.invalid_skipped}")
    print(f"lookup mappings loaded: {summary.lookup_mappings_loaded}")
    print(f"lookup mappings used: {summary.lookup_mappings_used}")
    print(f"unused lookup mappings: {summary.unused_lookup_mappings}")
    print(f"output paths: {output_dir / 'mat_Aa.renamed.faa'}, {output_dir / 'mat_Ab.renamed.faa'}")
    print(f"report path: {report if report else 'not requested'}")


def print_validation_errors(issues: list[ValidationIssue]) -> None:
    """Print validation issues grouped by category and raw sample value."""

    print(
        f"ERROR: {len(issues)} unresolved or invalid strain/sample mapping(s) "
        "were found.",
        file=sys.stderr,
    )
    headings = (
        ("unknown_accession_or_strain", "Unknown accession or strain values"),
        ("ambiguous_strain_to_accession", "Ambiguous strain names"),
        ("invalid_header", "Invalid FASTA headers"),
    )
    for error_type, heading in headings:
        category = [issue for issue in issues if issue.error_type == error_type]
        if not category:
            continue
        print(f"\n{heading}:", file=sys.stderr)
        grouped: dict[str, list[ValidationIssue]] = {}
        for issue in category:
            key = issue.raw_sample_value or "<missing sample value>"
            grouped.setdefault(key, []).append(issue)
        for value, affected in grouped.items():
            label = value
            if error_type == "ambiguous_strain_to_accession":
                accessions = affected[0].reason.rsplit(" -> ", 1)
                if len(accessions) == 2:
                    label = f"{value} -> {accessions[1]}"
            print(f"  {label}", file=sys.stderr)
            for issue in affected:
                print(
                    f"    - {issue.input_file.name}: >{issue.old_header}",
                    file=sys.stderr,
                )


def main(argv: list[str] | None = None) -> int:
    """Run the command-line application and return its process exit code."""

    args = build_parser().parse_args(argv)
    try:
        summary, inputs, report = run(args)
        print_summary(summary, inputs, args.output_dir, report)
        return 0
    except ValidationFailure as exc:
        print_validation_errors(exc.issues)
        return 1
    except (RenamerError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
