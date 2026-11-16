"""Convert selected Miniprot alignments into minimal AUGUSTUS evidence.

The module intentionally models only direct structural evidence: exact
``CDSpart`` blocks, exact introns between coherent adjacent blocks, and an
optional rigorously checked start and stop codons.  Alignment coordinates can still be
useful when reading-frame evidence is damaged; in that case CDSpart phase is
written as unknown (``.``) instead of asserting a frame.

All internal coordinates are zero-based, half-open.  Conversion to GFF3's
one-based, inclusive convention occurs only in :func:`render_hints_gff`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


HINT_SOURCE = "P"
VALID_PHASES = {"0", "1", "2", "."}


@dataclass(frozen=True, order=True)
class CdsBlock:
    """One exact Miniprot CDS child in zero-based half-open coordinates."""

    start: int
    end: int
    phase: str = "."


@dataclass(frozen=True)
class AlignmentEvidence:
    """Selected Miniprot evidence required to build AUGUSTUS hints."""

    alignment_id: str
    query_id: str
    candidate_id: str
    neighborhood_id: str
    record_key: str
    sample: str
    locus: str
    scaffold: str
    strand: str
    score: float
    query_start: int
    reference_protein: str
    frameshifts: int
    stop_codons: int
    high_confidence: bool
    disruption_near_start: bool
    cds_blocks: tuple[CdsBlock, ...]
    query_end: int | None = None
    evidence_role: str = "hd"
    stop_codon_interval: tuple[int, int] | None = None


@dataclass(frozen=True)
class AugustusHint:
    """One minimal AUGUSTUS hint in zero-based half-open coordinates."""

    hint_id: str
    group_id: str
    alignment_id: str
    query_id: str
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
    phase: str
    source: str = HINT_SOURCE
    evidence_role: str = "hd"


@dataclass(frozen=True)
class StartCodonDecision:
    """Record whether the optional start hint was emitted and why."""

    emitted: bool
    reason: str
    genomic_codon: str = ""


@dataclass(frozen=True)
class StopCodonDecision:
    """Record whether the optional strict stop hint was emitted and why."""

    emitted: bool
    reason: str
    genomic_codon: str = ""


@dataclass(frozen=True)
class HintBuildResult:
    """Hints and the auditable optional-start decision for one alignment."""

    hints: tuple[AugustusHint, ...]
    start_decision: StartCodonDecision
    stop_decision: StopCodonDecision


def reverse_complement(sequence: str) -> str:
    """Return an uppercase reverse complement for an unambiguous codon."""

    return sequence.upper().translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _validated_blocks(
    alignment: AlignmentEvidence, sequence_length: int
) -> tuple[CdsBlock, ...]:
    """Validate and genomically sort an alignment's exact CDS children."""

    if alignment.strand not in {"+", "-"}:
        raise ValueError(
            f"{alignment.alignment_id}: strand must be '+' or '-'"
        )
    if not 0.0 <= float(alignment.score) <= 1.0:
        raise ValueError(
            f"{alignment.alignment_id}: evidence score must be in [0, 1]"
        )
    if not alignment.cds_blocks:
        raise ValueError(f"{alignment.alignment_id}: no CDS blocks")
    blocks = tuple(sorted(alignment.cds_blocks, key=lambda item: (item.start, item.end)))
    previous_end: int | None = None
    for block in blocks:
        if block.phase not in VALID_PHASES:
            raise ValueError(
                f"{alignment.alignment_id}: invalid CDS phase {block.phase!r}"
            )
        if not 0 <= block.start < block.end <= sequence_length:
            raise ValueError(
                f"{alignment.alignment_id}: CDS [{block.start}, {block.end}) "
                f"is outside a sequence of length {sequence_length}"
            )
        if previous_end is not None and block.start < previous_end:
            raise ValueError(
                f"{alignment.alignment_id}: overlapping CDS blocks do not "
                "define a coherent splice chain"
            )
        previous_end = block.end
    return blocks


def _start_decision(
    alignment: AlignmentEvidence,
    blocks: Sequence[CdsBlock],
    genomic_sequence: str,
) -> tuple[StartCodonDecision, tuple[int, int] | None]:
    """Apply every strict high-confidence start-codon requirement."""

    if alignment.query_start != 0:
        return StartCodonDecision(
            False, "query_does_not_start_at_residue_1"
        ), None
    if not alignment.reference_protein or alignment.reference_protein[0].upper() != "M":
        return StartCodonDecision(
            False, "reference_does_not_begin_with_methionine"
        ), None
    if not alignment.high_confidence:
        return StartCodonDecision(False, "alignment_not_high_confidence"), None
    if alignment.frameshifts > 0 or alignment.disruption_near_start:
        return StartCodonDecision(
            False, "frameshift_or_disruption_near_start"
        ), None

    first = blocks[0] if alignment.strand == "+" else blocks[-1]
    if first.phase != "0" or first.end - first.start < 3:
        return StartCodonDecision(False, "start_frame_is_not_compatible"), None
    if alignment.strand == "+":
        interval = (first.start, first.start + 3)
        codon = genomic_sequence[interval[0]:interval[1]].upper()
    else:
        interval = (first.end - 3, first.end)
        codon = reverse_complement(
            genomic_sequence[interval[0]:interval[1]]
        )
    if len(codon) != 3:
        return StartCodonDecision(False, "start_codon_outside_sequence", codon), None
    if codon != "ATG":
        return StartCodonDecision(
            False, "genomic_start_codon_is_not_atg", codon
        ), None
    return StartCodonDecision(True, "accepted", codon), interval


def _stop_decision(
    alignment: AlignmentEvidence,
    blocks: Sequence[CdsBlock],
    genomic_sequence: str,
) -> tuple[StopCodonDecision, tuple[int, int] | None]:
    """Emit a stop only for a complete, undamaged, frame-compatible hit."""

    if alignment.query_end is None or alignment.query_end != len(
        alignment.reference_protein
    ):
        return StopCodonDecision(False, "query_does_not_reach_reference_end"), None
    if not alignment.high_confidence:
        return StopCodonDecision(False, "alignment_not_high_confidence"), None
    if alignment.frameshifts > 0 or alignment.stop_codons > 0:
        return StopCodonDecision(False, "frameshift_or_internal_stop"), None
    if sum(block.end - block.start for block in blocks) % 3:
        return StopCodonDecision(False, "terminal_frame_is_not_compatible"), None
    if alignment.stop_codon_interval is None:
        return StopCodonDecision(False, "native_stop_codon_not_reported"), None

    interval = alignment.stop_codon_interval
    if len(interval) != 2 or interval[1] - interval[0] != 3:
        return StopCodonDecision(False, "native_stop_codon_is_not_three_bases"), None
    terminal = blocks[-1] if alignment.strand == "+" else blocks[0]
    expected = (
        (terminal.end - 3, terminal.end)
        if alignment.strand == "+"
        else (terminal.start, terminal.start + 3)
    )
    if interval != expected:
        return StopCodonDecision(
            False, "native_stop_codon_not_at_terminal_cds_boundary"
        ), None
    if not 0 <= interval[0] < interval[1] <= len(genomic_sequence):
        return StopCodonDecision(False, "stop_codon_outside_sequence"), None
    codon = genomic_sequence[interval[0]:interval[1]].upper()
    if alignment.strand == "-":
        codon = reverse_complement(codon)
    if len(codon) != 3:
        return StopCodonDecision(False, "stop_codon_outside_sequence", codon), None
    if codon not in {"TAA", "TAG", "TGA"}:
        return StopCodonDecision(
            False, "native_stop_codon_triplet_is_not_stop", codon
        ), None
    return StopCodonDecision(True, "accepted", codon), interval


def _hint(
    alignment: AlignmentEvidence,
    feature_type: str,
    start: int,
    end: int,
    phase: str,
    suffix: str,
) -> AugustusHint:
    """Create one deterministic hint without a custom priority level."""

    group_id = f"{alignment.record_key}.{alignment.alignment_id}"
    return AugustusHint(
        hint_id=f"{group_id}.{suffix}",
        group_id=group_id,
        alignment_id=alignment.alignment_id,
        query_id=alignment.query_id,
        candidate_id=alignment.candidate_id,
        neighborhood_id=alignment.neighborhood_id,
        record_key=alignment.record_key,
        sample=alignment.sample,
        locus=alignment.locus,
        scaffold=alignment.scaffold,
        feature_type=feature_type,
        start=start,
        end=end,
        strand=alignment.strand,
        score=float(alignment.score),
        phase=phase,
        evidence_role=alignment.evidence_role,
    )


def build_alignment_hints(
    alignment: AlignmentEvidence,
    genomic_sequence: str,
    *,
    introns: bool,
    minimum_intron_length_bp: int,
    start_codon_enabled: bool,
    stop_codon_enabled: bool = False,
) -> HintBuildResult:
    """Build minimal structural hints from one selected alignment.

    Exact genomic blocks remain useful for location even when an alignment is
    frameshifted.  Native phase is trusted only for alignments without a
    reported frameshift; otherwise each CDSpart phase is ``.``.  Introns are
    emitted only for gaps between validated adjacent CDS blocks that meet the
    configured minimum length.
    """

    if (
        isinstance(minimum_intron_length_bp, bool)
        or not isinstance(minimum_intron_length_bp, int)
        or minimum_intron_length_bp < 1
    ):
        raise ValueError("minimum_intron_length_bp must be a positive integer")
    sequence = genomic_sequence.upper()
    blocks = _validated_blocks(alignment, len(sequence))
    frame_trustworthy = alignment.frameshifts == 0
    hints: list[AugustusHint] = []
    for index, block in enumerate(blocks, 1):
        phase = block.phase if frame_trustworthy else "."
        hints.append(_hint(
            alignment, "CDSpart", block.start, block.end, phase,
            f"cds.{index:03d}",
        ))
        if introns and index < len(blocks):
            right = blocks[index]
            if right.start - block.end >= minimum_intron_length_bp:
                hints.append(_hint(
                    alignment, "intron", block.end, right.start, ".",
                    f"intron.{index:03d}",
                ))

    if start_codon_enabled:
        decision, interval = _start_decision(alignment, blocks, sequence)
        if interval is not None:
            hints.append(_hint(
                alignment, "start", interval[0], interval[1], "0", "start"
            ))
    else:
        decision = StartCodonDecision(False, "disabled")
    if stop_codon_enabled:
        stop_decision, interval = _stop_decision(alignment, blocks, sequence)
        if interval is not None:
            hints.append(_hint(
                alignment, "stop", interval[0], interval[1], "0", "stop"
            ))
    else:
        stop_decision = StopCodonDecision(False, "disabled")
    return HintBuildResult(tuple(hints), decision, stop_decision)


def _gff_escape(value: object) -> str:
    """Percent-escape reserved GFF3 attribute delimiters."""

    return (
        str(value).replace("%", "%25").replace(";", "%3B")
        .replace("=", "%3D").replace(",", "%2C")
        .replace("\t", "%09").replace("\n", "%0A")
    )


def hint_sort_key(hint: AugustusHint) -> tuple[object, ...]:
    """Return the deterministic public ordering for hint output."""

    type_order = {"start": 0, "CDSpart": 1, "intron": 2, "stop": 3}
    return (
        hint.scaffold, hint.start, hint.end,
        type_order.get(hint.feature_type, 99), hint.group_id, hint.hint_id,
    )


def render_hints_gff(hints: Iterable[AugustusHint]) -> str:
    """Render minimal source-``P`` hints as deterministic GFF3 text."""

    lines = ["##gff-version 3"]
    for hint in sorted(hints, key=hint_sort_key):
        attributes = (
            f"src={_gff_escape(hint.source)};"
            f"grp={_gff_escape(hint.group_id)};"
            f"alignment_id={_gff_escape(hint.alignment_id)};"
            f"query_id={_gff_escape(hint.query_id)};"
            f"candidate_id={_gff_escape(hint.candidate_id)};"
            f"neighborhood_id={_gff_escape(hint.neighborhood_id)};"
            f"evidence_role={_gff_escape(hint.evidence_role)}"
        )
        lines.append(
            f"{hint.scaffold}\t{hint.source}\t{hint.feature_type}\t"
            f"{hint.start + 1}\t{hint.end}\t{hint.score:.12g}\t"
            f"{hint.strand}\t{hint.phase}\t{attributes}"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "AlignmentEvidence",
    "AugustusHint",
    "CdsBlock",
    "HintBuildResult",
    "StartCodonDecision",
    "StopCodonDecision",
    "build_alignment_hints",
    "hint_sort_key",
    "render_hints_gff",
]
