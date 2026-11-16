"""Sequential remote BLASTP and compact NCBI protein retrieval."""

from __future__ import annotations

import io
import logging
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from Bio import Entrez, SeqIO

from hd_gene_prediction.common.provenance import atomic_write_text

from .io_utils import (
    normalize_protein, read_tsv, render_tsv, write_fasta_atomic, write_tsv_atomic,
)
from hd_gene_prediction.common.fasta import iter_raw_fasta
from .models import BlastHsp, BlastMatch, DownloadedProtein

LOGGER = logging.getLogger("hd_reference_expansion.blast")

BLAST_COLUMNS = (
    "query_id", "accession", "all_sequence_ids", "identity_percent",
    "alignment_length", "identical_residues", "query_start", "query_end",
    "subject_start", "subject_end", "evalue", "bit_score", "query_length",
    "subject_length", "query_coverage_percent", "taxids", "scientific_names",
    "title",
)

BLAST_OUTFMT = "6 " + " ".join((
    "qseqid", "saccver", "sallseqid", "pident", "length", "nident",
    "qstart", "qend", "sstart", "send", "evalue", "bitscore", "qlen",
    "slen", "qcovs", "staxids", "sscinames", "stitle",
))

METADATA_COLUMNS = (
    "accession", "description", "length", "organism", "strain", "isolate",
    "coded_by", "database_cross_references",
)


def build_blast_command(executable: str, query: Path, output: Path, config: dict) -> list[str]:
    """Build one transparent NCBI remote command; calls are run sequentially."""
    return [
        executable,
        "-remote",
        "-db", str(config["database"]),
        # BLAST+ rejects -taxids together with -remote. Entrez queries are the
        # supported remote-search mechanism for taxonomy restrictions.
        "-entrez_query", f"txid{config['taxid']}[ORGN]",
        "-query", str(query),
        "-evalue", str(config["evalue"]),
        "-max_target_seqs", str(config["max_target_sequences"]),
        "-outfmt", BLAST_OUTFMT,
        "-out", str(output),
    ]


def run_remote_blast(executable: str, query: Path, destination: Path, config: dict) -> list[str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    command = build_blast_command(executable, query, temporary, config)
    try:
        LOGGER.info("Running remote BLASTP: query=%s", query)
        subprocess.run(command, check=True)
        hsps = parse_blast_tsv(temporary, locus="")
        atomic_write_text(destination, render_tsv(BLAST_COLUMNS, (hsp_row(hsp) for hsp in hsps)))
    finally:
        temporary.unlink(missing_ok=True)
    return command


def parse_blast_tsv(path: Path, locus: str) -> list[BlastHsp]:
    hits: list[BlastHsp] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            if fields[0] == "query_id":
                continue
            if len(fields) != len(BLAST_COLUMNS):
                raise ValueError(f"{path}:{line_number}: expected {len(BLAST_COLUMNS)} fields, got {len(fields)}")
            hit = BlastHsp(
                locus=locus,
                query_id=fields[0], accession=fields[1], all_sequence_ids=fields[2],
                identity_percent=float(fields[3]), alignment_length=int(fields[4]),
                identical_residues=int(fields[5]), query_start=int(fields[6]),
                query_end=int(fields[7]), subject_start=int(fields[8]),
                subject_end=int(fields[9]), evalue=float(fields[10]),
                bit_score=float(fields[11]), query_length=int(fields[12]),
                subject_length=int(fields[13]), query_coverage_percent=float(fields[14]),
                taxids=fields[15], scientific_names=fields[16], title=fields[17],
            )
            if not hit.query_id or not hit.accession or hit.query_length < 1 or hit.subject_length < 1:
                raise ValueError(f"{path}:{line_number}: invalid BLAST identifiers or lengths")
            if not (
                1 <= hit.query_start <= hit.query_length
                and 1 <= hit.query_end <= hit.query_length
                and 1 <= hit.subject_start <= hit.subject_length
                and 1 <= hit.subject_end <= hit.subject_length
            ):
                raise ValueError(f"{path}:{line_number}: alignment coordinates exceed sequence bounds")
            if not 0.0 <= hit.identity_percent <= 100.0 or not 0.0 <= hit.query_coverage_percent <= 100.0:
                raise ValueError(f"{path}:{line_number}: identity/coverage must be between 0 and 100")
            hits.append(hit)
    return sorted(hits, key=lambda item: (item.query_id, item.accession, item.evalue, -item.bit_score))


def hsp_row(hit: BlastHsp) -> dict[str, object]:
    return {
        "query_id": hit.query_id, "accession": hit.accession,
        "all_sequence_ids": hit.all_sequence_ids,
        "identity_percent": hit.identity_percent,
        "alignment_length": hit.alignment_length,
        "identical_residues": hit.identical_residues,
        "query_start": hit.query_start, "query_end": hit.query_end,
        "subject_start": hit.subject_start, "subject_end": hit.subject_end,
        "evalue": hit.evalue, "bit_score": hit.bit_score,
        "query_length": hit.query_length, "subject_length": hit.subject_length,
        "query_coverage_percent": hit.query_coverage_percent,
        "taxids": hit.taxids, "scientific_names": hit.scientific_names,
        "title": hit.title,
    }


def _covered_length(intervals: Iterable[tuple[int, int]]) -> int:
    merged: list[list[int]] = []
    for start, end in sorted((min(a, b), max(a, b)) for a, b in intervals):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start + 1 for start, end in merged)


def aggregate_hsps(hsps: Iterable[BlastHsp]) -> list[BlastMatch]:
    grouped: dict[tuple[str, str, str], list[BlastHsp]] = defaultdict(list)
    for hit in hsps:
        grouped[(hit.locus, hit.query_id, hit.accession)].append(hit)
    matches: list[BlastMatch] = []
    for (locus, query_id, accession), group in sorted(grouped.items()):
        best = min(group, key=lambda item: (item.evalue, -item.bit_score, -item.identity_percent))
        subject_coverage = 100.0 * _covered_length(
            (item.subject_start, item.subject_end) for item in group
        ) / best.subject_length
        matches.append(BlastMatch(
            locus=locus, query_id=query_id, accession=accession,
            identity_percent=best.identity_percent,
            query_coverage_percent=max(item.query_coverage_percent for item in group),
            subject_coverage_percent=min(100.0, subject_coverage),
            evalue=min(item.evalue for item in group),
            bit_score=max(item.bit_score for item in group),
            query_length=best.query_length, subject_length=best.subject_length,
            hsp_count=len(group), title=best.title, taxids=best.taxids,
            scientific_names=best.scientific_names,
        ))
    return matches


def _first_qualifier(record, feature_type: str, name: str) -> str:
    for feature in record.features:
        if feature.type == feature_type and feature.qualifiers.get(name):
            return str(feature.qualifiers[name][0])
    return ""


def _all_db_xrefs(record) -> tuple[str, ...]:
    values = {
        str(value)
        for feature in record.features
        for value in feature.qualifiers.get("db_xref", [])
    }
    return tuple(sorted(values))


def fetch_proteins(
    accessions: Iterable[str], *, email: str, api_key: str | None = None,
    batch_size: int = 100,
) -> dict[str, DownloadedProtein]:
    """Fetch GenPept batches in memory and retain only compact FASTA/metadata outputs."""
    requested = sorted(set(accessions))
    if not requested:
        return {}
    Entrez.email = email
    Entrez.tool = "S_commune_HD_reference_expansion"
    Entrez.api_key = api_key
    Entrez.max_tries = 5
    Entrez.sleep_between_tries = 15
    result: dict[str, DownloadedProtein] = {}
    aliases: dict[str, str] = {}
    for offset in range(0, len(requested), batch_size):
        batch = requested[offset:offset + batch_size]
        LOGGER.info("Fetching NCBI proteins %d-%d of %d", offset + 1, offset + len(batch), len(requested))
        with Entrez.efetch(db="protein", id=",".join(batch), rettype="gb", retmode="text") as handle:
            text = handle.read()
        for record in SeqIO.parse(io.StringIO(text), "genbank"):
            accession = record.id
            protein = DownloadedProtein(
                accession=accession,
                description=record.description,
                sequence=normalize_protein(str(record.seq), accession),
                organism=str(record.annotations.get("organism", "")),
                strain=_first_qualifier(record, "source", "strain"),
                isolate=_first_qualifier(record, "source", "isolate"),
                coded_by=_first_qualifier(record, "CDS", "coded_by"),
                database_cross_references=_all_db_xrefs(record),
            )
            result[accession] = protein
            aliases[accession.rsplit(".", 1)[0]] = accession
    missing: list[str] = []
    normalized: dict[str, DownloadedProtein] = {}
    for accession in requested:
        resolved = accession if accession in result else aliases.get(accession.rsplit(".", 1)[0])
        if resolved is None:
            missing.append(accession)
        else:
            normalized[accession] = result[resolved]
    if missing:
        raise ValueError("NCBI did not return requested protein accessions: " + ", ".join(missing[:20]))
    return normalized


def write_downloads(
    proteins: dict[str, DownloadedProtein], fasta_path: Path, metadata_path: Path,
) -> None:
    write_fasta_atomic(fasta_path, (
        (accession, protein.description, protein.sequence)
        for accession, protein in sorted(proteins.items())
    ))
    write_tsv_atomic(metadata_path, METADATA_COLUMNS, (
        {
            "accession": accession, "description": protein.description,
            "length": len(protein.sequence), "organism": protein.organism,
            "strain": protein.strain, "isolate": protein.isolate,
            "coded_by": protein.coded_by,
            "database_cross_references": ";".join(protein.database_cross_references),
        }
        for accession, protein in sorted(proteins.items())
    ))


def load_downloads(fasta_path: Path, metadata_path: Path) -> dict[str, DownloadedProtein]:
    sequences = {
        header.split()[0]: normalize_protein(sequence, header.split()[0])
        for _, header, sequence in iter_raw_fasta(fasta_path)
    }
    metadata = {row["accession"]: row for row in read_tsv(metadata_path)}
    if set(sequences) != set(metadata):
        raise ValueError(f"Downloaded FASTA/metadata accession mismatch for {fasta_path}")
    return {
        accession: DownloadedProtein(
            accession=accession,
            description=metadata[accession]["description"],
            sequence=sequence,
            organism=metadata[accession]["organism"],
            strain=metadata[accession]["strain"],
            isolate=metadata[accession]["isolate"],
            coded_by=metadata[accession]["coded_by"],
            database_cross_references=tuple(filter(None, metadata[accession]["database_cross_references"].split(";"))),
        )
        for accession, sequence in sequences.items()
    }
