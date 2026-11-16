"""Deterministic FASTA/TSV I/O and the intentionally small output layout."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from hd_gene_prediction.common.fasta import iter_raw_fasta, safe_identifier
from hd_gene_prediction.common.provenance import atomic_write_text

from .models import GENE_TO_LOCUS_HD, ReferenceProtein


@dataclass(frozen=True)
class OutputLayout:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def filtered(self) -> Path:
        return self.root / "filtered"

    @property
    def cleaned(self) -> Path:
        return self.root / "cleaned"

    @property
    def plots(self) -> Path:
        return self.root / "plots"

    @property
    def library(self) -> Path:
        return self.root / "library"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def guide(self) -> Path:
        return self.root / "OUTPUTS.md"

    def blast_table(self, locus: str) -> Path:
        return self.raw / locus / "blast_hits.tsv"

    def downloaded_fasta(self, locus: str) -> Path:
        return self.raw / locus / "nr_hit_sequences.faa"

    def downloaded_metadata(self, locus: str) -> Path:
        return self.raw / locus / "nr_hit_metadata.tsv"

    def create(self) -> None:
        for directory in (
            self.raw, self.cleaned, self.filtered, self.tables,
            self.plots, self.library, self.logs,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        for directory in (
            self.raw, self.cleaned, self.filtered, self.tables, self.plots, self.library,
        ):
            for locus in ("mat_Aa", "mat_Ab"):
                (directory / locus).mkdir(parents=True, exist_ok=True)


OUTPUT_GUIDE = """# HD reference expansion outputs

- `raw/mat_Aa/` and `raw/mat_Ab/`: complete taxon-limited BLAST tables plus
  one deduplicated downloaded FASTA and compact NCBI metadata table.
- `cleaned/`: Stage-01 exact-sequence groups after reference/self-hit removal,
  before biological similarity filtering.
- `filtered/`: exact-sequence-deduplicated proteins that pass the configured
  identity, bidirectional coverage, and bit-score/E-value gates.
- `tables/`: cleanup audit, HMM assignment, component validation, MMseqs
  clusters, conservative homology labels, cross-locus review, and commands.
- `plots/`: BLAST, HD-assignment, clustering, and Aa-versus-Ab diagnostics.
- `library/`: additions and extended Miniprot FASTAs; curated references are
  retained and inferred records are explicitly marked as nonvoting.
- `logs/`: one structured Python log per run.

Large MMseqs databases, HMMER text outputs, and retrieved GenPept batches are
temporary. They use `$SLURM_TMPDIR` when available and are deleted at the end.
The raw BLAST tables and compact downloaded proteins are retained for audit and
resume. `manifest.json` and `raw/manifest.json` contain hashes and provenance.
"""


GENE_PATTERN = re.compile(r"(?:^|_)([YZQRSTUV])(\d+)(?:_|$)")
VALID_AA = frozenset("ABCDEFGHIKLMNPQRSTVWXYZJUO*")


def normalize_protein(sequence: str, context: str) -> str:
    sequence = "".join(sequence.split()).upper()
    if sequence.endswith("*"):
        sequence = sequence[:-1]
    if not sequence or "*" in sequence:
        raise ValueError(f"{context}: empty protein or internal stop codon")
    invalid = sorted(set(sequence) - VALID_AA)
    if invalid:
        raise ValueError(f"{context}: invalid amino-acid symbols: {''.join(invalid)}")
    return sequence


def read_references(path: Path, locus: str) -> list[ReferenceProtein]:
    records: list[ReferenceProtein] = []
    seen: set[str] = set()
    for _, header, raw_sequence in iter_raw_fasta(path):
        query_id = header.split()[0]
        if query_id in seen:
            raise ValueError(f"{path}: duplicate query identifier {query_id!r}")
        match = GENE_PATTERN.search(query_id)
        if not match:
            raise ValueError(f"{path}: cannot extract Y/Z/Q/R/S/T/U label from {query_id!r}")
        gene = match.group(1)
        expected_locus, hd_type = GENE_TO_LOCUS_HD[gene]
        if locus != expected_locus:
            raise ValueError(f"{path}: {query_id} has {gene} label incompatible with {locus}")
        records.append(ReferenceProtein(
            locus=locus,
            query_id=query_id,
            header=header,
            sequence=normalize_protein(raw_sequence, f"{path}:{query_id}"),
            gene_label=gene,
            hd_type=hd_type,
        ))
        seen.add(query_id)
    return records


def render_fasta(records: Iterable[tuple[str, str, str]], width: int = 80) -> str:
    lines: list[str] = []
    for identifier, description, sequence in records:
        identifier = safe_identifier(identifier)
        header = identifier if not description else f"{identifier} {description.strip()}"
        lines.append(f">{header}")
        lines.extend(sequence[offset:offset + width] for offset in range(0, len(sequence), width))
    return "\n".join(lines) + ("\n" if lines else "")


def write_fasta_atomic(path: Path, records: Iterable[tuple[str, str, str]]) -> None:
    atomic_write_text(path, render_fasta(records))


def render_tsv(columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(columns), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def write_tsv_atomic(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    atomic_write_text(path, render_tsv(columns, rows))


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def extract_header_accessions(references: Iterable[ReferenceProtein]) -> set[str]:
    """Return exact tokens and accession-without-version variants from headers."""
    values: set[str] = set()
    for reference in references:
        for token in re.split(r"[^A-Za-z0-9_.-]+", reference.header):
            if token:
                values.add(token)
                values.add(token.rsplit(".", 1)[0])
    return values


def accession_in_reference_headers(
    accession: str, references: Iterable[ReferenceProtein],
) -> bool:
    """Match an accession as a delimited identifier inside a reference header.

    Reference query identifiers use underscores as field separators, while NCBI
    accessions can themselves contain underscores.  Splitting headers into generic
    tokens therefore cannot recover identifiers such as ``XP_003037384.1``.  Match
    the accession directly instead, accepting an omitted numeric version.
    """
    base = re.sub(r"\.\d+$", "", accession)
    pattern = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(base)}(?:\.\d+)?(?![A-Za-z0-9])"
    )
    return any(pattern.search(reference.header) is not None for reference in references)
