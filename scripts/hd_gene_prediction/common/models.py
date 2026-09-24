"""Typed data models shared by HD gene-prediction pipeline stages."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FastaRecord:
    """Represent one validated FASTA record and parsed header metadata.

    Attributes:
        source_fasta: Absolute source FASTA path.
        record_index: One-based position within the source FASTA.
        original_id: First token of the original header.
        full_header: Complete header without the leading ``>``.
        sequence: Uppercase, whitespace-normalized sequence.
        sample: Resolved sample label.
        locus: Resolved ``mat_Aa`` or ``mat_Ab`` locus.
        region_type: Record-local full, clipped, or unknown type.
        strand: Optional header strand.
        metadata: Parsed key-value header fields.
        flags: Ordered bare header tokens.
        record_key: Deterministic filesystem-safe work key.
    """

    source_fasta: Path
    record_index: int
    original_id: str
    full_header: str
    sequence: str
    sample: str
    locus: str
    region_type: str
    strand: str | None
    metadata: dict[str, str]
    flags: tuple[str, ...]
    record_key: str

    @property
    def sequence_length(self) -> int:
        """Return the sequence length in residues or nucleotides.

        Returns:
            Number of characters in the whitespace-normalized sequence.
        """
        return len(self.sequence)

    @property
    def contig_id(self) -> str:
        """Return the exact original FASTA record identifier."""
        return self.original_id

    @property
    def contig_key(self) -> str:
        """Return the deterministic collision-safe hierarchy key."""
        return self.record_key

    @property
    def sequence_sha256(self) -> str:
        """Return the SHA-256 digest of the normalized record sequence."""
        return hashlib.sha256(self.sequence.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class WorkUnit:
    """Describe one independently executable single-record miniprot job.

    Attributes:
        work_unit_id: Stable identifier equal to the record key.
        record: Source FASTA record.
        work_dir: Isolated raw-output directory.
        input_record_fasta: Generated one-record FASTA path.
    """

    work_unit_id: str
    record: FastaRecord
    work_dir: Path
    input_record_fasta: Path

    @property
    def sample(self) -> str:
        """Return the explicit sample label."""
        return self.record.sample

    @property
    def locus(self) -> str:
        """Return the explicit locus label."""
        return self.record.locus

    @property
    def contig_id(self) -> str:
        """Return the exact FASTA record identifier."""
        return self.record.contig_id

    @property
    def contig_key(self) -> str:
        """Return the deterministic sample-centric path key."""
        return self.record.contig_key


@dataclass
class MiniprotAlignment:
    """Preserve one parsed miniprot transcript alignment and its metrics.

    Miniprot does not report a conventional BLAST-style E-value, so this model
    deliberately has no E-value field. Metrics unavailable in an output row
    remain ``None``. Fields preserve work-unit provenance, query and genomic
    coordinates, PAF/GFF metrics, CDS intervals, raw evidence, and filtering.
    """

    alignment_id: str
    work_unit_id: str
    sample: str
    locus: str
    source_fasta: Path
    source_record: str
    scaffold: str
    query_id: str
    target_start: int
    target_end: int
    strand: str
    query_start: int
    query_end: int
    query_length: int
    aligned_query_aa: int
    matches: int | None
    mismatches: int | None
    identity: float | None
    query_coverage: float
    alignment_score: float | None
    mapping_quality: int | None
    frameshifts: int | None
    stop_codons: int | None
    intron_count: int | None
    maximum_intron_bp: int | None
    raw_attributes: str
    raw_line: str
    relative_alignment_score: float = 0.0
    evidence_score: float = 0.0
    cds_intervals: tuple[tuple[int, int], ...] = ()
    filter_status: str = "PASS"
    rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class AlignmentFilterResult:
    """Describe the independent filter decisions for one alignment.

    Attributes:
        filter_status: ``PASS`` or ``REJECT``.
        rejection_reasons: Every independently failed criterion.
    """

    filter_status: str
    rejection_reasons: tuple[str, ...]


@dataclass
class WorkUnitResult:
    """Contain a completed or failed work unit and all parsed alignments.

    Attributes:
        work_unit: Executed record unit.
        status: ``completed``, ``no_hit``, or ``failed``.
        alignments: Parsed and filtered alignments.
        commands: Exact external argument vectors used.
        error: Failure description, otherwise ``None``.
        reused: Whether validated resume data supplied this result.
    """

    work_unit: WorkUnit
    status: str
    alignments: list[MiniprotAlignment] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)
    error: str | None = None
    reused: bool = False

    @property
    def passing_count(self) -> int:
        """Return the number of passing alignments.

        Returns:
            Count with ``filter_status`` equal to ``PASS``.
        """
        return sum(item.filter_status == "PASS" for item in self.alignments)

    @property
    def rejected_count(self) -> int:
        """Return the number of rejected alignments.

        Returns:
            Count with ``filter_status`` equal to ``REJECT``.
        """
        return sum(item.filter_status == "REJECT" for item in self.alignments)


@dataclass(frozen=True)
class FileProvenance:
    """Describe a file recorded in a stage manifest.

    Attributes:
        path: Preferably stage-relative file path.
        sha256: Optional content digest.
        size_bytes: File size at manifest creation.
    """

    path: str
    sha256: str | None
    size_bytes: int


@dataclass(frozen=True)
class CandidateMember:
    """Represent one candidate-to-alignment membership relationship.

    Attributes:
        candidate_id: Parent candidate ID.
        alignment_id: Stage-01 member alignment ID.
        membership_order: Deterministic one-based member position.
        query_id: Protein query ID.
        alignment_start: Zero-based genomic start.
        alignment_end: Zero-based exclusive genomic end.
        strand: Alignment strand.
        evidence_score: Unchanged upstream score on the 0–1 scale.
    """

    candidate_id: str
    alignment_id: str
    membership_order: int
    query_id: str
    alignment_start: int
    alignment_end: int
    strand: str
    evidence_score: float
    identity: float | None
    query_coverage: float
    aligned_query_aa: int
    frameshifts: int | None
    stop_codons: int | None


@dataclass
class GeneCandidate:
    """Represent compatible protein alignments at one probable gene locus.

    Attributes:
        candidate_id: Deterministic record-local ID.
        record_key: Source record key.
        scaffold: Original genomic scaffold.
        start: Zero-based candidate start.
        end: Zero-based exclusive candidate end.
        alignment_ids: All retained member alignments.
        query_ids: Sorted distinct supporting queries.
        best_evidence_score: Strongest unchanged stage-01 evidence score.
        candidate_flags: Non-fatal broadness or query-count flags.
    """

    candidate_id: str
    work_unit_id: str
    record_key: str
    sample: str
    locus: str
    source_fasta: Path
    source_record: str
    scaffold: str
    region_type: str
    strand: str
    start: int
    end: int
    span_bp: int
    alignment_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    alignment_count: int
    distinct_query_count: int
    best_alignment_id: str
    best_evidence_score: float
    maximum_query_coverage: float
    maximum_identity: float | None
    maximum_aligned_query_aa: int
    minimum_frameshifts: int | None
    minimum_stop_codons: int | None
    candidate_flags: tuple[str, ...] = ()
    original_sublocus: str = ""
    inferred_sublocus: str = ""
    reassigned: bool = False


@dataclass(frozen=True)
class NeighborhoodMember:
    """Represent one neighborhood-to-candidate membership relationship.

    Attributes:
        neighborhood_id: Parent neighborhood ID.
        candidate_id: Member candidate ID.
        membership_order: Deterministic one-based member position.
        candidate_start: Zero-based candidate start.
        candidate_end: Zero-based exclusive candidate end.
        candidate_strand: Candidate strand summary.
        candidate_best_evidence_score: Strongest member evidence score.
    """

    neighborhood_id: str
    candidate_id: str
    membership_order: int
    candidate_start: int
    candidate_end: int
    candidate_strand: str
    candidate_best_evidence_score: float


@dataclass
class CandidateNeighborhood:
    """Represent one constrained local group of gene candidates.

    Attributes:
        neighborhood_id: Deterministic record-local ID.
        scaffold: Original genomic scaffold.
        start: Zero-based neighborhood start.
        end: Zero-based exclusive neighborhood end.
        candidate_ids: Ordered member candidates.
        selected: Whether record-local selection retained this neighborhood.
        selection_policy: Applied region/locus policy.
        selection_reason: Auditable selected or unselected explanation.
    """

    neighborhood_id: str
    work_unit_id: str
    record_key: str
    sample: str
    locus: str
    source_fasta: Path
    source_record: str
    scaffold: str
    region_type: str
    strand_summary: str
    start: int
    end: int
    span_bp: int
    candidate_ids: tuple[str, ...]
    candidate_count: int
    distinct_query_ids: tuple[str, ...]
    best_evidence_score: float
    selected: bool = False
    selection_policy: str = "unselected"
    selection_reason: str = "not_evaluated"
    neighborhood_flags: tuple[str, ...] = ()
    original_sublocus: str = ""
    inferred_sublocus: str = ""
    reassigned: bool = False


@dataclass(frozen=True)
class CandidateSelectionResult:
    """Contain selected neighborhood IDs and non-fatal selection alerts.

    Attributes:
        selected_neighborhood_ids: Deterministically selected IDs.
        policy: Applied selection policy.
        alerts: Non-fatal structured alert rows.
    """

    selected_neighborhood_ids: tuple[str, ...]
    policy: str
    alerts: tuple[dict[str, Any], ...] = ()


@dataclass
class CandidateWorkUnitResult:
    """Contain all stage-02 outputs for one record-level work unit.

    Attributes:
        record_key: Source work-unit key.
        status: ``completed``, ``empty``, or ``failed``.
        candidates: All detected candidates.
        candidate_members: All alignment memberships.
        neighborhoods: All selected and unselected neighborhoods.
        neighborhood_members: All candidate memberships.
        alerts: Non-fatal record alerts.
        error: Genuine failure message, otherwise ``None``.
        reused: Whether validated resume data supplied the result.
    """

    record_key: str
    status: str
    candidates: list[GeneCandidate] = field(default_factory=list)
    candidate_members: list[CandidateMember] = field(default_factory=list)
    neighborhoods: list[CandidateNeighborhood] = field(default_factory=list)
    neighborhood_members: list[NeighborhoodMember] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    reused: bool = False
    sublocus_reassignments: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ProteinHint:
    """Represent one AUGUSTUS protein-derived structural hint.

    Attributes:
        hint_id: Deterministic record-local hint identifier.
        group_id: Alignment-specific AUGUSTUS hint group.
        alignment_id: Source stage-01 alignment identifier for ``CDSpart``;
            empty for candidate-level structural hints.
        candidate_id: Selected stage-02 candidate identifier.
        neighborhood_id: Selected stage-02 neighborhood identifier.
        record_key: Source FASTA record key.
        sample: Sample label.
        locus: Mating-type sublocus.
        scaffold: Original FASTA record identifier used as the GFF seqid.
        feature_type: ``CDSpart``, ``intron``, ``genicpart``, or ``irpart``.
        start: Zero-based included genomic start.
        end: Zero-based excluded genomic end.
        strand: Original miniprot alignment strand.
        score: Unchanged normalized alignment or candidate evidence score.
        priority: AUGUSTUS priority derived from the configured score bins.
        source: AUGUSTUS protein-hint source code.
        selected: Whether the owning neighborhood was selected upstream.
        phase: Native miniprot CDS phase for ``CDSpart`` or ``.`` for intron
            and candidate-level non-frame-specific hints.
        extra_attributes: Deterministically ordered feature-specific GFF3
            attributes, used for inferred terminal-extension diagnostics.
    """

    hint_id: str
    group_id: str
    alignment_id: str
    candidate_id: str
    neighborhood_id: str
    record_key: str
    sample: str
    locus: str
    scaffold: str
    feature_type: str
    start: int
    end: int
    strand: str
    score: float
    priority: int
    source: str
    selected: bool = True
    phase: str = "."
    extra_attributes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class HintGroup:
    """Summarize one logical alignment or candidate-structure hint group.

    Attributes:
        group_id: Deterministic AUGUSTUS group identifier.
        alignment_id: Source alignment identifier, or empty for candidate
            structural evidence.
        candidate_id: Owning selected candidate.
        segment_count: Number of distinct features in the group.
        minimum_start: Minimum one-based inclusive hint start.
        maximum_end: Maximum one-based inclusive hint end.
        strand: Alignment strand shared by all group segments.
        evidence_score: Unchanged normalized alignment or candidate score.
    """

    group_id: str
    alignment_id: str
    candidate_id: str
    segment_count: int
    minimum_start: int
    maximum_end: int
    strand: str
    evidence_score: float


@dataclass
class HintWorkUnitResult:
    """Contain stage-03 outputs for one record-level work unit.

    Attributes:
        record_key: Source FASTA record key.
        status: ``completed``, ``empty``, or ``failed``.
        hints: Deterministically ordered distinct protein hints.
        hint_groups: Alignment-level hint summaries.
        alerts: Non-fatal audit alerts.
        error: Genuine failure description, otherwise ``None``.
        reused: Whether validated resume state supplied this result.
        statistics: Record-local hint-type and clipping audit counters.
        diagnostics: Candidate-level adaptive-expansion audit rows.
        alignment_rankings: Parent-alignment selection and emission audit rows.
    """

    record_key: str
    status: str
    hints: list[ProteinHint] = field(default_factory=list)
    hint_groups: list[HintGroup] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    reused: bool = False
    statistics: dict[str, int] = field(default_factory=dict)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    alignment_rankings: list[dict[str, Any]] = field(default_factory=list)
