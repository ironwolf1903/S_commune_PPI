"""Explicit contracts for the MAT reference-expansion workflow."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReferenceProtein:
    locus: str
    query_id: str
    header: str
    sequence: str
    gene_label: str
    hd_type: str


@dataclass(frozen=True)
class BlastHsp:
    locus: str
    query_id: str
    accession: str
    all_sequence_ids: str
    identity_percent: float
    alignment_length: int
    identical_residues: int
    query_start: int
    query_end: int
    subject_start: int
    subject_end: int
    evalue: float
    bit_score: float
    query_length: int
    subject_length: int
    query_coverage_percent: float
    taxids: str
    scientific_names: str
    title: str


@dataclass(frozen=True)
class BlastMatch:
    locus: str
    query_id: str
    accession: str
    identity_percent: float
    query_coverage_percent: float
    subject_coverage_percent: float
    evalue: float
    bit_score: float
    query_length: int
    subject_length: int
    hsp_count: int
    title: str
    taxids: str
    scientific_names: str


@dataclass(frozen=True)
class DownloadedProtein:
    accession: str
    description: str
    sequence: str
    organism: str = ""
    strain: str = ""
    isolate: str = ""
    coded_by: str = ""
    database_cross_references: tuple[str, ...] = ()


@dataclass
class CandidateProtein:
    locus: str
    accession: str
    sequence: str
    sequence_sha256: str
    description: str
    organism: str
    strain: str
    isolate: str
    coded_by: str
    all_accessions: tuple[str, ...]
    query_ids: tuple[str, ...]
    query_count: int
    alignment_count: int
    best_identity_percent: float
    best_query_coverage_percent: float
    best_subject_coverage_percent: float
    best_bit_score: float
    best_evalue: float
    self_hit_reasons: tuple[str, ...] = ()
    passes_similarity_filter: bool = False
    cross_locus: bool = False
    hd_assignment: str = "HD_unk"
    full_hd1_score: float | None = None
    full_hd1_evalue: float | None = None
    full_hd1_valid: bool = False
    full_hd2_score: float | None = None
    full_hd2_evalue: float | None = None
    full_hd2_valid: bool = False
    cluster_id: str = ""
    anchor_gene_labels: tuple[str, ...] = ()
    gene_label: str = ""
    annotation_status: str = "unresolved"
    auxiliary_status: str = "not_run"
    auxiliary_flags: tuple[str, ...] = ()
    library_eligible: bool = False
    library_exclusion_reasons: tuple[str, ...] = field(default_factory=tuple)
    renamed_id: str = ""


GENE_TO_LOCUS_HD = {
    "Y": ("mat_Aa", "HD2"),
    "Z": ("mat_Aa", "HD1"),
    "Q": ("mat_Ab", "HD1"),
    "R": ("mat_Ab", "HD2"),
    "S": ("mat_Ab", "HD1"),
    "T": ("mat_Ab", "HD1"),
    "U": ("mat_Ab", "HD1"),
    "V": ("mat_Ab", "HD2"),
}
