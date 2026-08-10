#!/usr/bin/env python3
"""FASTA gatherer for predicted mating-type proteins.

This utility collects protein FASTA records from Bart pipeline outputs and
splits them into mating-type FASTA files for downstream analyses.

Inputs
------
The script expects a plain text folders file with one input folder per line.
Empty lines and lines beginning with ``#`` are ignored. Only the listed
folders are searched, recursively.

Searched FASTA files
--------------------
Only basenames ending in ``_hd_proteins.faa``, ``_hd_proteins.fasta``,
``_hd_proteins.fa``, or the corresponding ``.gz`` variants are processed.
Unrelated FASTA files and ``_all_proteins`` outputs are ignored.

Classification
--------------
Records are classified from the whitespace-delimited ``locus=`` header field.
Loci containing ``mat_Aa``, ``mat_Aalpha``, or ``mat_A`` are written to
``mat_Aa.fasta``. Loci containing ``mat_Ab``, ``mat_Abeta``, or ``mat_B`` are
written to ``mat_Ab.fasta``. Records without a recognized locus are written to
``unclassified.fasta``.

Outputs
-------
``mat_Aa.fasta``, ``mat_Ab.fasta``, and ``unclassified.fasta`` are always
created in the output directory. ``--write-report`` additionally writes
``fasta_gatherer_report.tsv`` with per-file counts. ``--write-log``
additionally writes ``fasta_gatherer.log`` with run summaries, skipped files,
and parsing warnings.

Command-line arguments
----------------------
Use ``--folders-file`` to provide the folder list, ``--output-dir`` to choose
the output directory, ``--overwrite`` to replace requested existing outputs,
and ``--write-report`` / ``--write-log`` to opt into optional metadata files.

Example
-------
``python src/utils/fasta_gatherer.py --folders-file config/fasta_gatherer_folders.txt --output-dir results/fasta_gathered --write-report --write-log --overwrite``

This utility is intended for preprocessing Bart Nieuwenhuis' predicted
Schizophyllum commune mating-type protein datasets prior to downstream allele
assignment analyses.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap
from typing import Iterable, Iterator, TextIO


MATCHING_SUFFIXES = (
    "_hd_proteins.faa",
    "_hd_proteins.fasta",
    "_hd_proteins.fa",
    "_hd_proteins.faa.gz",
    "_hd_proteins.fasta.gz",
    "_hd_proteins.fa.gz",
)

FASTA_OUTPUT_FILENAMES = (
    "mat_Aa.fasta",
    "mat_Ab.fasta",
    "unclassified.fasta",
)

REPORT_OUTPUT_FILENAME = "fasta_gatherer_report.tsv"
LOG_OUTPUT_FILENAME = "fasta_gatherer.log"


@dataclass(frozen=True)
class FastaRecord:
    """A FASTA record with the original header and joined sequence."""

    header: str
    sequence: str


@dataclass
class FileCounts:
    """Per-file record counts for the TSV report."""

    file_path: Path
    records_total: int = 0
    records_mat_Aa: int = 0
    records_mat_Ab: int = 0
    records_unclassified: int = 0


@dataclass
class GatherSummary:
    """Run-level counters and warnings."""

    folders_total: int
    matching_files_total: int
    total_proteins: int = 0
    total_mat_Aa: int = 0
    total_mat_Ab: int = 0
    total_unclassified: int = 0
    skipped_files: list[str] | None = None
    parsing_warnings: list[str] | None = None

    def __post_init__(self) -> None:
        if self.skipped_files is None:
            self.skipped_files = []
        if self.parsing_warnings is None:
            self.parsing_warnings = []


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Collect Bart pipeline HD protein FASTA records into mat_Aa, mat_Ab, and unclassified FASTA files."
    )
    parser.add_argument(
        "--folders-file",
        required=True,
        type=Path,
        help="Plain text file with one input folder per line. Empty lines and lines beginning with # are ignored.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where gathered FASTA files will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite requested gatherer outputs in the output directory.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write fasta_gatherer_report.tsv with per-file record counts.",
    )
    parser.add_argument(
        "--write-log",
        action="store_true",
        help="Write fasta_gatherer.log with run summary, skipped files, and parsing warnings.",
    )
    return parser


def read_input_folders(folders_file: Path) -> list[Path]:
    """Read input folders, ignoring empty lines and comments."""

    if not folders_file.exists():
        raise FileNotFoundError(f"Folders file does not exist: {folders_file}")
    if not folders_file.is_file():
        raise ValueError(f"Folders path is not a file: {folders_file}")

    folders: list[Path] = []
    with folders_file.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            folder = Path(line).expanduser()
            if not folder.exists():
                raise FileNotFoundError(f"Input folder from line {line_number} does not exist: {folder}")
            if not folder.is_dir():
                raise NotADirectoryError(f"Input path from line {line_number} is not a folder: {folder}")
            folders.append(folder)
    if not folders:
        raise ValueError(f"No input folders found in {folders_file}")
    return folders


def is_matching_fasta(path: Path) -> bool:
    """Return True when the basename matches Bart's HD protein FASTA outputs."""

    return path.name.endswith(MATCHING_SUFFIXES)


def find_matching_fastas(folders: Iterable[Path]) -> tuple[list[Path], list[str]]:
    """Recursively find matching FASTA files within the listed folders only."""

    matches: list[Path] = []
    skipped: list[str] = []
    for folder in folders:
        try:
            for path in folder.rglob("*"):
                try:
                    if path.is_file() and is_matching_fasta(path):
                        matches.append(path)
                except OSError as exc:
                    skipped.append(f"{path}: {exc}")
        except OSError as exc:
            skipped.append(f"{folder}: {exc}")
    return sorted(matches), skipped


def open_text(path: Path) -> TextIO:
    """Open plain text or gzipped FASTA as text."""

    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_fasta(path: Path, warnings: list[str]) -> Iterator[FastaRecord]:
    """Parse FASTA records from a file, supporting multiline sequences."""

    header: str | None = None
    sequence_lines: list[str] = []

    try:
        with open_text(path) as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.rstrip("\n\r")
                if line.startswith(">"):
                    if header is not None:
                        yield FastaRecord(header=header, sequence="".join(sequence_lines))
                    header = line[1:]
                    sequence_lines = []
                    if not header:
                        warnings.append(f"{path}:{line_number}: empty FASTA header")
                elif header is None:
                    if line.strip():
                        warnings.append(f"{path}:{line_number}: sequence text before first FASTA header was ignored")
                else:
                    sequence_lines.append(line)
        if header is not None:
            yield FastaRecord(header=header, sequence="".join(sequence_lines))
        else:
            warnings.append(f"{path}: no FASTA records found")
    except OSError as exc:
        warnings.append(f"{path}: could not read FASTA file: {exc}")


def extract_locus(header: str) -> str | None:
    """Extract the whitespace-delimited locus= value from a FASTA header."""

    for field in header.split():
        if field.startswith("locus="):
            return field.removeprefix("locus=")
    return None


def classify_record(header: str, warnings: list[str], source_path: Path) -> str:
    """Classify a record as mat_Aa, mat_Ab, or unclassified from its locus field."""

    locus = extract_locus(header)
    if locus is None:
        warnings.append(f"{source_path}: header has no locus= field: >{header}")
        return "unclassified"

    locus_lower = locus.lower()
    if any(marker in locus_lower for marker in ("mat_abeta", "mat_ab", "mat_b")):
        return "mat_Ab"
    if any(marker in locus_lower for marker in ("mat_aalpha", "mat_aa", "mat_a")):
        return "mat_Aa"

    warnings.append(f"{source_path}: unclassified locus `{locus}` in header: >{header}")
    return "unclassified"


def check_output_paths(output_dir: Path, overwrite: bool, write_report: bool, write_log: bool) -> dict[str, Path]:
    """Create the output directory and safely validate overwrite behavior."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_names = list(FASTA_OUTPUT_FILENAMES)
    if write_report:
        output_names.append(REPORT_OUTPUT_FILENAME)
    if write_log:
        output_names.append(LOG_OUTPUT_FILENAME)
    output_paths = {name: output_dir / name for name in output_names}
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        existing_list = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Output files already exist. Re-run with --overwrite to replace them:\n" + existing_list
        )
    return output_paths


def write_fasta_record(handle: TextIO, record: FastaRecord) -> None:
    """Write one FASTA record, preserving header text and wrapping sequence to 80 columns."""

    handle.write(f">{record.header}\n")
    if record.sequence:
        for chunk in wrap(record.sequence, width=80):
            handle.write(f"{chunk}\n")
    else:
        handle.write("\n")


def write_report(report_path: Path, counts_by_file: Iterable[FileCounts]) -> None:
    """Write the per-file TSV report."""

    columns = ["file_path", "records_total", "records_mat_Aa", "records_mat_Ab", "records_unclassified"]
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for counts in counts_by_file:
            handle.write(
                "\t".join(
                    [
                        str(counts.file_path),
                        str(counts.records_total),
                        str(counts.records_mat_Aa),
                        str(counts.records_mat_Ab),
                        str(counts.records_unclassified),
                    ]
                )
                + "\n"
            )


def configure_logging(log_path: Path) -> None:
    """Configure logging to write a gatherer log file."""

    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )


def log_summary(summary: GatherSummary) -> None:
    """Write run summary, skipped files, and parsing warnings to the log."""

    logging.info("Number of input folders: %s", summary.folders_total)
    logging.info("Number of matching FASTA files found: %s", summary.matching_files_total)
    logging.info("Total proteins gathered: %s", summary.total_proteins)
    logging.info("Total mat_Aa proteins: %s", summary.total_mat_Aa)
    logging.info("Total mat_Ab proteins: %s", summary.total_mat_Ab)
    logging.info("Total unclassified proteins: %s", summary.total_unclassified)

    if summary.skipped_files:
        logging.warning("Skipped files or folders:")
        for skipped in summary.skipped_files:
            logging.warning("  %s", skipped)
    else:
        logging.info("Skipped files: none")

    if summary.parsing_warnings:
        logging.warning("Parsing warnings:")
        for warning in summary.parsing_warnings:
            logging.warning("  %s", warning)
    else:
        logging.info("Parsing warnings: none")


def gather_fastas(
    folders_file: Path,
    output_dir: Path,
    overwrite: bool,
    write_report_file: bool,
    write_log_file: bool,
) -> GatherSummary:
    """Gather matching FASTA records into mat_Aa, mat_Ab, and unclassified outputs."""

    folders = read_input_folders(folders_file)
    output_paths = check_output_paths(
        output_dir,
        overwrite=overwrite,
        write_report=write_report_file,
        write_log=write_log_file,
    )
    if write_log_file:
        configure_logging(output_paths[LOG_OUTPUT_FILENAME])

    matching_files, skipped_files = find_matching_fastas(folders)
    parsing_warnings: list[str] = []
    summary = GatherSummary(
        folders_total=len(folders),
        matching_files_total=len(matching_files),
        skipped_files=skipped_files,
        parsing_warnings=parsing_warnings,
    )
    counts_by_file: list[FileCounts] = []

    with (
        output_paths["mat_Aa.fasta"].open("w", encoding="utf-8") as mat_aa_handle,
        output_paths["mat_Ab.fasta"].open("w", encoding="utf-8") as mat_ab_handle,
        output_paths["unclassified.fasta"].open("w", encoding="utf-8") as unclassified_handle,
    ):
        for fasta_path in matching_files:
            counts = FileCounts(file_path=fasta_path)
            for record in parse_fasta(fasta_path, parsing_warnings):
                counts.records_total += 1
                summary.total_proteins += 1
                classification = classify_record(record.header, parsing_warnings, fasta_path)
                if classification == "mat_Aa":
                    counts.records_mat_Aa += 1
                    summary.total_mat_Aa += 1
                    write_fasta_record(mat_aa_handle, record)
                elif classification == "mat_Ab":
                    counts.records_mat_Ab += 1
                    summary.total_mat_Ab += 1
                    write_fasta_record(mat_ab_handle, record)
                else:
                    counts.records_unclassified += 1
                    summary.total_unclassified += 1
                    write_fasta_record(unclassified_handle, record)
            counts_by_file.append(counts)

    if write_report_file:
        write_report(output_paths[REPORT_OUTPUT_FILENAME], counts_by_file)
    if write_log_file:
        log_summary(summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the command-line FASTA gatherer."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = gather_fastas(
            folders_file=args.folders_file,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            write_report_file=args.write_report,
            write_log_file=args.write_log,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        "FASTA gatherer complete: "
        f"{summary.total_proteins} proteins from {summary.matching_files_total} matching files "
        f"({summary.total_mat_Aa} mat_Aa, {summary.total_mat_Ab} mat_Ab, "
        f"{summary.total_unclassified} unclassified)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
