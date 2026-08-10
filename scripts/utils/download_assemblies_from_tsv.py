#!/usr/bin/env python3
"""
Download and organize genome assemblies listed in a strain/accession TSV.

Description
-----------
This script automates the retrieval of genome assemblies from NCBI using the
NCBI Datasets CLI. It reads a two-column input table containing strain names
and assembly accessions, downloads each assembly package, extracts it, locates
the genomic FASTA, and writes a standardized copy as:

    <outdir>/<strain>/<strain>.genomic.fna

The input file may be tab-separated or whitespace-separated. Empty lines,
comment lines beginning with '#', and an optional header containing
'strain' and 'accession' are supported.

By default, the downloaded ZIP archive, extracted ncbi_dataset directory,
README.md, and md5sum.txt are preserved.

When the optional ``--cleanup`` flag is supplied, the script removes the ZIP
archive, the extracted ncbi_dataset directory, and README.md after confirming
that the standardized genome FASTA exists and is non-empty. The md5sum.txt file
is intentionally retained.

If a genome FASTA already exists for a strain, the download is skipped.
When ``--cleanup`` is enabled, any leftover temporary download files from
previous runs are still removed for that strain.

A summary of all processed assemblies is written to:

    <outdir>/download_summary.tsv

This script performs only download, extraction, organization, and optional
cleanup. It does not perform annotation or downstream analyses.

Inputs
------
Input TSV format:

    strain    accession

Example:

    S103    GCA_123456789.1
    S206    GCA_987654321.1

Outputs
-------
For each strain:

    <outdir>/<strain>/
        <strain>.genomic.fna
        md5sum.txt
        download_summary.tsv (written once per run)

Optional (--cleanup disabled):
    <strain>.zip
    README.md
    ncbi_dataset/

Optional (--cleanup enabled):
    <strain>.genomic.fna
    md5sum.txt

Usage
-----

Basic usage:

    python download_assemblies_from_tsv.py \
        --input-tsv configs/download_assemblies/chu_assemblies.tsv \
        --outdir data/assemblies/chu_assemblies

Cleanup temporary download files:

    python download_assemblies_from_tsv.py \
        --input-tsv configs/download_assemblies/chu_assemblies.tsv \
        --outdir data/assemblies/chu_assemblies \
        --cleanup
"""

from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path


SUMMARY_FILENAME = "download_summary.tsv"
GENOME_FASTA_SUFFIXES = (
    ".fna",
    ".fna.gz",
    ".fa",
    ".fa.gz",
    ".fasta",
    ".fasta.gz",
)


@dataclass(frozen=True)
class AssemblyRecord:
    """One requested strain/accession pair."""

    strain: str
    accession: str
    line_number: int


@dataclass(frozen=True)
class DownloadResult:
    """Summary information for one processed row."""

    strain: str
    accession: str
    status: str
    genome_fasta_path: str
    cleanup_status: str
    message: str


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Download NCBI genome assemblies from a strain/accession TSV using the Datasets CLI."
    )
    parser.add_argument(
        "--input-tsv",
        "-i",
        required=True,
        type=Path,
        help="Input table with strain and accession columns.",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        default=Path("assemblies"),
        type=Path,
        help='Output directory for downloaded assemblies. Default: "assemblies".',
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download assemblies even when the normalized genome FASTA already exists.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="After confirming the normalized genome FASTA is non-empty, remove ZIP, README.md, and ncbi_dataset.",
    )
    return parser


def configure_logging() -> None:
    """Configure concise terminal logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def check_datasets_available() -> None:
    """Raise a helpful error if the NCBI Datasets CLI is unavailable."""

    if shutil.which("datasets") is None:
        raise RuntimeError(
            "NCBI Datasets CLI executable 'datasets' was not found in PATH. "
            "Install it and make sure the environment containing 'datasets' is active before running this script."
        )


def parse_input_tsv(input_tsv: Path, cleanup_requested: bool) -> tuple[list[AssemblyRecord], list[DownloadResult]]:
    """Read strain/accession records, accepting tabs or general whitespace."""

    if not input_tsv.exists():
        raise FileNotFoundError(f"Input TSV does not exist: {input_tsv}")
    if not input_tsv.is_file():
        raise ValueError(f"Input path is not a file: {input_tsv}")

    records: list[AssemblyRecord] = []
    invalid_results: list[DownloadResult] = []
    header_seen = False

    with input_tsv.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            fields = line.split()
            lowered = [field.lower() for field in fields]
            if not header_seen and "strain" in lowered and "accession" in lowered:
                header_seen = True
                continue

            if len(fields) < 2:
                message = f"Line {line_number} has fewer than two columns"
                logging.warning("%s: %s", message, line)
                invalid_results.append(
                    DownloadResult(
                        strain=fields[0] if fields else f"line_{line_number}",
                        accession="",
                        status="failed",
                        genome_fasta_path="",
                        cleanup_status="skipped" if cleanup_requested else "not_requested",
                        message=message,
                    )
                )
                continue

            records.append(AssemblyRecord(strain=fields[0], accession=fields[1], line_number=line_number))

    return records, invalid_results


def run_datasets_download(accession: str, zip_path: Path) -> subprocess.CompletedProcess[str]:
    """Run the NCBI Datasets CLI download command."""

    command = [
        "datasets",
        "download",
        "genome",
        "accession",
        accession,
        "--include",
        "genome",
        "--filename",
        str(zip_path),
    ]
    return subprocess.run(command, check=False, capture_output=True, text=True)


def has_genome_suffix(path: Path) -> bool:
    """Return True if path looks like a genomic FASTA by extension."""

    lower_name = path.name.lower()
    return lower_name.endswith(GENOME_FASTA_SUFFIXES)


def find_genome_fasta(dataset_dir: Path) -> Path:
    """Find the genomic FASTA file in an extracted NCBI Datasets package."""

    candidates = sorted(path for path in dataset_dir.rglob("*") if path.is_file() and has_genome_suffix(path))
    if not candidates:
        raise FileNotFoundError(f"No genomic FASTA found under extracted package: {dataset_dir}")

    genomic_named = [path for path in candidates if "genomic" in path.name.lower()]
    if genomic_named:
        return genomic_named[0]
    return candidates[0]


def copy_or_decompress_fasta(source: Path, destination: Path) -> None:
    """Copy plain FASTA or decompress gzipped FASTA to destination."""

    if source.name.lower().endswith(".gz"):
        with gzip.open(source, "rb") as source_handle, destination.open("wb") as destination_handle:
            shutil.copyfileobj(source_handle, destination_handle)
    else:
        shutil.copy2(source, destination)


def extract_zip(zip_path: Path, strain_dir: Path) -> Path:
    """Extract a Datasets ZIP package and return the expected dataset directory."""

    with zipfile.ZipFile(zip_path, "r") as zip_handle:
        zip_handle.extractall(strain_dir)

    dataset_dir = strain_dir / "ncbi_dataset"
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Extracted package did not contain the expected ncbi_dataset directory: {dataset_dir}"
        )
    return dataset_dir


def genome_fasta_is_ready(genome_fasta_path: Path) -> bool:
    """Return True only when the normalized genome FASTA exists and is non-empty."""

    return genome_fasta_path.exists() and genome_fasta_path.is_file() and genome_fasta_path.stat().st_size > 0


def cleanup_strain_dir(strain_dir: Path, genome_fasta_path: Path) -> str:
    """Remove cleanup targets only after confirming the normalized FASTA is non-empty."""

    if not genome_fasta_is_ready(genome_fasta_path):
        logging.warning(
            "[%s] cleanup skipped because genome FASTA is missing or empty: %s",
            strain_dir.name,
            genome_fasta_path,
        )
        return "cleanup_failed"

    targets: list[Path] = []
    targets.extend(sorted(strain_dir.glob("*.zip")))
    targets.append(strain_dir / "README.md")
    targets.append(strain_dir / "ncbi_dataset")

    deleted_any = False
    try:
        for target in targets:
            if not target.exists():
                continue
            if target.is_dir():
                shutil.rmtree(target)
                logging.info("[%s] deleted directory: %s", strain_dir.name, target)
            else:
                target.unlink()
                logging.info("[%s] deleted file: %s", strain_dir.name, target)
            deleted_any = True
    except OSError as exc:
        logging.error("[%s] cleanup failed: %s", strain_dir.name, exc)
        return "cleanup_failed"

    if deleted_any:
        return "cleaned"
    logging.info("[%s] cleanup requested, but no cleanup targets were present", strain_dir.name)
    return "skipped"


def process_record(record: AssemblyRecord, outdir: Path, force: bool, cleanup: bool) -> DownloadResult:
    """Download, extract, and normalize one assembly."""

    strain_dir = outdir / record.strain
    strain_dir.mkdir(parents=True, exist_ok=True)

    zip_path = strain_dir / f"{record.strain}.zip"
    genome_fasta_path = strain_dir / f"{record.strain}.genomic.fna"
    dataset_dir = strain_dir / "ncbi_dataset"

    if genome_fasta_path.exists() and not force:
        cleanup_status = cleanup_strain_dir(strain_dir, genome_fasta_path) if cleanup else "not_requested"
        message = "Genome FASTA already exists; use --force to re-download"
        logging.info("[%s] skipped existing genome FASTA: %s", record.strain, genome_fasta_path)
        return DownloadResult(
            strain=record.strain,
            accession=record.accession,
            status="skipped_existing",
            genome_fasta_path=str(genome_fasta_path),
            cleanup_status=cleanup_status,
            message=message,
        )

    if force and dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    if zip_path.exists():
        zip_path.unlink()

    logging.info("[%s] downloading accession %s", record.strain, record.accession)
    completed = run_datasets_download(record.accession, zip_path)
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "datasets download failed"
        logging.error("[%s] download failed: %s", record.strain, message)
        return DownloadResult(
            strain=record.strain,
            accession=record.accession,
            status="failed",
            genome_fasta_path="",
            cleanup_status="not_requested" if not cleanup else "skipped",
            message=message,
        )

    try:
        logging.info("[%s] extracting %s", record.strain, zip_path)
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        extracted_dataset_dir = extract_zip(zip_path, strain_dir)

        source_fasta = find_genome_fasta(extracted_dataset_dir)
        logging.info("[%s] writing normalized genome FASTA: %s", record.strain, genome_fasta_path)
        copy_or_decompress_fasta(source_fasta, genome_fasta_path)
        if not genome_fasta_is_ready(genome_fasta_path):
            raise OSError(f"Normalized genome FASTA is missing or empty: {genome_fasta_path}")
    except (OSError, zipfile.BadZipFile, FileNotFoundError) as exc:
        logging.error("[%s] post-download processing failed: %s", record.strain, exc)
        return DownloadResult(
            strain=record.strain,
            accession=record.accession,
            status="failed",
            genome_fasta_path="",
            cleanup_status="not_requested" if not cleanup else "cleanup_failed",
            message=str(exc),
        )

    cleanup_status = cleanup_strain_dir(strain_dir, genome_fasta_path) if cleanup else "not_requested"

    return DownloadResult(
        strain=record.strain,
        accession=record.accession,
        status="downloaded",
        genome_fasta_path=str(genome_fasta_path),
        cleanup_status=cleanup_status,
        message="ok",
    )


def write_summary(summary_path: Path, results: list[DownloadResult]) -> None:
    """Write the run summary TSV."""

    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("strain\taccession\tstatus\tgenome_fasta_path\tcleanup_status\tmessage\n")
        for result in results:
            message = result.message.replace("\t", " ").replace("\n", " ")
            handle.write(
                f"{result.strain}\t{result.accession}\t{result.status}\t{result.genome_fasta_path}\t"
                f"{result.cleanup_status}\t{message}\n"
            )


def main() -> int:
    """Run the command-line workflow."""

    configure_logging()
    args = build_parser().parse_args()

    try:
        check_datasets_available()
        records, results = parse_input_tsv(args.input_tsv, args.cleanup)
        args.outdir.mkdir(parents=True, exist_ok=True)

        if not records and not results:
            raise ValueError(f"No assembly records found in input TSV: {args.input_tsv}")

        logging.info("Found %d assembly record(s) in %s", len(records), args.input_tsv)
        for record in records:
            results.append(process_record(record, args.outdir, args.force, args.cleanup))

        summary_path = args.outdir / SUMMARY_FILENAME
        write_summary(summary_path, results)
        logging.info("Wrote summary TSV: %s", summary_path)

        failed_count = sum(1 for result in results if result.status == "failed")
        if failed_count:
            logging.warning("Completed with %d failed row(s); see summary for details", failed_count)
        else:
            logging.info("Completed successfully")
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        logging.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
