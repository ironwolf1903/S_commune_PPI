"""Parse AUGUSTUS GFF3 and retain useful hint-support diagnostics."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from hd_gene_prediction.common.fasta import safe_identifier


class PredictionContext(Protocol):
    """Minimal record interface required by :func:`parse_augustus_gff`."""

    record_key: str
    sample: str
    locus: str
    region_type: str
    source_fasta: Path
    source_record: str
    sequence_length: int


class AugustusParseError(ValueError):
    """Indicate malformed or internally inconsistent AUGUSTUS output."""


@dataclass
class AugustusPrediction:
    """One independently retained AUGUSTUS transcript model."""

    prediction_id: str
    gene_id: str
    transcript_id: str
    protein_id: str
    original_augustus_gene_id: str
    original_augustus_transcript_id: str
    record_key: str
    sample: str
    locus: str
    region_type: str
    scaffold: str
    strand: str
    gene_start: int
    gene_end: int
    cds_parts: tuple[tuple[int, int, int], ...]
    exon_count: int
    intron_count: int
    protein: str
    cds_sequence: str
    start_codon_complete: bool
    stop_codon_complete: bool
    internal_stop_count: int
    source_fasta: Path
    source_record: str
    augustus_probability: float | None = None
    hint_support_percent: float | None = None
    supported_cds_exons: int | None = None
    total_cds_exons: int | None = None
    supported_cds_introns: int | None = None
    total_cds_introns: int | None = None
    fully_obeyed_hint_groups: int | None = None
    incompatible_hint_groups: int | None = None
    translation_flags: tuple[str, ...] = ()
    associated_candidate_ids: tuple[str, ...] = ()
    associated_neighborhood_ids: tuple[str, ...] = ()

    @property
    def protein_length(self) -> int:
        return len(self.protein)

    @property
    def cds_length_nt(self) -> int:
        return len(self.cds_sequence)


COMPLEMENT = str.maketrans("ACGTRYMKBDHVN", "TGCAYRKMVHDBN")
BASES = "TCAG"
AAS = (
    "FFLLSSSSYY**CC*W" "LLLLPPPPHHQQRRRR" "IIIMTTTTNNKKSSRR"
    "VVVVAAAADDEEGGGG"
)
CODONS = {
    a + b + c: AAS[index]
    for index, (a, b, c) in enumerate(
        (a, b, c) for a in BASES for b in BASES for c in BASES
    )
}


def reverse_complement(sequence: str) -> str:
    """Return the uppercase reverse complement of IUPAC DNA."""

    return sequence.upper().translate(COMPLEMENT)[::-1]


def translate_cds(
    sequence: str,
    cds_parts: Sequence[tuple[int, int, int]],
    strand: str,
) -> tuple[str, str, int, tuple[str, ...]]:
    """Translate a phase-consistent multi-exon CDS."""

    if not cds_parts:
        raise AugustusParseError("Transcript has no CDS parts")
    if strand not in {"+", "-"}:
        raise AugustusParseError(f"Invalid transcript strand: {strand}")
    ordered = sorted(cds_parts, key=lambda item: item[0], reverse=strand == "-")
    pieces: list[str] = []
    cumulative = 0
    first_phase = ordered[0][2]
    for index, (start, end, phase) in enumerate(ordered):
        if not 0 <= start < end <= len(sequence) or phase not in {0, 1, 2}:
            raise AugustusParseError(
                f"Invalid CDS interval/phase: {start}, {end}, {phase}"
            )
        expected = (3 - cumulative % 3) % 3
        if index and phase != expected:
            raise AugustusParseError(
                f"Inconsistent phase at CDS part {index + 1}: "
                f"observed {phase}, expected {expected}"
            )
        piece = sequence[start:end]
        pieces.append(reverse_complement(piece) if strand == "-" else piece)
        cumulative += len(piece) - (first_phase if index == 0 else 0)
    nucleotide = "".join(pieces)[first_phase:]
    flags: list[str] = []
    if len(nucleotide) % 3:
        flags.append("trailing_partial_codon")
    translated = "".join(
        CODONS.get(nucleotide[index:index + 3], "X")
        for index in range(0, len(nucleotide) - 2, 3)
    )
    protein = translated[:-1] if translated.endswith("*") else translated
    return nucleotide, protein, protein.count("*"), tuple(flags)


def parse_gff_attributes(text: str) -> dict[str, str]:
    """Parse semicolon-delimited GFF3 key-value attributes."""

    attributes: dict[str, str] = {}
    for token in filter(None, text.strip().strip(";").split(";")):
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        attributes[key] = value
    return attributes


def parse_augustus_evidence_comment(
    text: str, metrics: dict[str, int | float | None]
) -> bool:
    """Parse AUGUSTUS's stable transcript support comments."""

    body = text.lstrip().lstrip("#").strip()
    percent = re.match(
        r"%\s*of\s+transcript\s+supported\s+by\s+hints\s*"
        r"\(\s*any\s+source\s*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
        body,
        re.IGNORECASE,
    )
    if percent:
        metrics["hint_support_percent"] = float(percent.group(1))
        return True
    ratio = re.match(
        r"CDS\s+(exons|introns)\s*:\s*(\d+)\s*/\s*(\d+)\s*$",
        body,
        re.IGNORECASE,
    )
    if ratio:
        stem = "cds_exons" if ratio.group(1).lower() == "exons" else "cds_introns"
        metrics[f"supported_{stem}"] = int(ratio.group(2))
        metrics[f"total_{stem}"] = int(ratio.group(3))
        return True
    count = re.match(
        r"(hint\s+groups\s+fully\s+obeyed|incompatible\s+hint\s+groups)"
        r"\s*:\s*(\d+)\s*$",
        body,
        re.IGNORECASE,
    )
    if count:
        key = (
            "fully_obeyed_hint_groups"
            if count.group(1).lower().startswith("hint")
            else "incompatible_hint_groups"
        )
        metrics[key] = int(count.group(2))
        return True
    return False


def parse_augustus_gff(
    path: Path,
    context: PredictionContext,
    sequence: str,
) -> list[AugustusPrediction]:
    """Parse all AUGUSTUS transcripts without ranking alternatives."""

    genes: dict[str, dict[str, Any]] = {}
    transcripts: dict[str, dict[str, Any]] = {}
    cds: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    exons: dict[str, int] = defaultdict(int)
    starts: set[str] = set()
    stops: set[str] = set()
    evidence: dict[str, dict[str, int | float | None]] = defaultdict(dict)
    current_transcript: str | None = None
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            if raw.lstrip().startswith("#"):
                if current_transcript is not None:
                    parse_augustus_evidence_comment(raw, evidence[current_transcript])
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise AugustusParseError(f"{path}:{line_number}: malformed GFF3")
            scaffold, _, feature, start_text, end_text, score_text, strand, phase, attr = fields
            if scaffold != context.source_record:
                raise AugustusParseError(
                    f"{path}:{line_number}: scaffold {scaffold!r} differs from "
                    f"{context.source_record!r}"
                )
            start, end = int(start_text) - 1, int(end_text)
            if not 0 <= start < end <= context.sequence_length:
                raise AugustusParseError(
                    f"{path}:{line_number}: feature outside complete record"
                )
            attrs = parse_gff_attributes(attr)
            if feature == "gene":
                identifier = attrs.get("ID")
                if not identifier:
                    raise AugustusParseError(f"{path}:{line_number}: gene lacks ID")
                genes[identifier] = {
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "probability": None if score_text == "." else float(score_text),
                }
            elif feature in {"mRNA", "transcript"}:
                identifier = attrs.get("ID")
                if not identifier:
                    raise AugustusParseError(
                        f"{path}:{line_number}: transcript lacks ID"
                    )
                transcripts[identifier] = {
                    "gene": attrs.get("Parent", identifier.rsplit(".", 1)[0]),
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "probability": None if score_text == "." else float(score_text),
                }
                current_transcript = identifier
            elif feature in {"CDS", "exon", "start_codon", "stop_codon"}:
                parents = attrs.get("Parent", "").split(",")
                if not parents or not parents[0]:
                    raise AugustusParseError(
                        f"{path}:{line_number}: {feature} lacks Parent"
                    )
                for parent in parents:
                    if feature == "CDS":
                        parsed_phase = 0 if phase == "." else int(phase)
                        cds[parent].append((start, end, parsed_phase))
                    elif feature == "exon":
                        exons[parent] += 1
                    elif feature == "start_codon":
                        starts.add(parent)
                    else:
                        stops.add(parent)

    missing = sorted(set(transcripts) - set(cds))
    if missing:
        raise AugustusParseError(
            "AUGUSTUS transcripts lack CDS features: " + ", ".join(missing)
        )
    parsed: list[tuple[Any, ...]] = []
    for original_tx in sorted(cds):
        parts = tuple(cds[original_tx])
        tx = transcripts.get(original_tx, {})
        original_gene = tx.get("gene", original_tx.rsplit(".", 1)[0])
        gene = genes.get(original_gene, {})
        strand = tx.get("strand", gene.get("strand"))
        if strand not in {"+", "-"}:
            raise AugustusParseError(f"{original_tx}: missing valid strand")
        gene_start = gene.get("start", min(item[0] for item in parts))
        gene_end = gene.get("end", max(item[1] for item in parts))
        nucleotide, protein, internal_stops, flags = translate_cds(
            sequence, parts, strand
        )
        parsed.append((
            gene_start, gene_end, strand, original_gene, original_tx, parts,
            nucleotide, protein, internal_stops, flags,
            tx.get("probability", gene.get("probability")),
            evidence.get(original_tx, {}),
        ))
    parsed.sort(key=lambda item: item[:5])
    prefix = safe_identifier(context.record_key)
    predictions: list[AugustusPrediction] = []
    for index, item in enumerate(parsed, 1):
        (
            gene_start, gene_end, strand, original_gene, original_tx, parts,
            nucleotide, protein, internal_stops, flags, probability, support,
        ) = item
        gene_id = f"{prefix}.aug.gene.{index:03d}"
        transcript_id = f"{prefix}.aug.tx.{index:03d}"
        protein_id = f"{prefix}.aug.protein.{index:03d}"
        predictions.append(AugustusPrediction(
            prediction_id=protein_id,
            gene_id=gene_id,
            transcript_id=transcript_id,
            protein_id=protein_id,
            original_augustus_gene_id=original_gene,
            original_augustus_transcript_id=original_tx,
            record_key=context.record_key,
            sample=context.sample,
            locus=context.locus,
            region_type=context.region_type,
            scaffold=context.source_record,
            strand=strand,
            gene_start=gene_start,
            gene_end=gene_end,
            cds_parts=tuple(parts),
            exon_count=exons.get(original_tx, len(parts)),
            intron_count=max(0, len(parts) - 1),
            protein=protein,
            cds_sequence=nucleotide,
            start_codon_complete=original_tx in starts,
            stop_codon_complete=original_tx in stops,
            internal_stop_count=internal_stops,
            source_fasta=context.source_fasta,
            source_record=context.source_record,
            augustus_probability=probability,
            hint_support_percent=support.get("hint_support_percent"),
            supported_cds_exons=support.get("supported_cds_exons"),
            total_cds_exons=support.get("total_cds_exons"),
            supported_cds_introns=support.get("supported_cds_introns"),
            total_cds_introns=support.get("total_cds_introns"),
            fully_obeyed_hint_groups=support.get("fully_obeyed_hint_groups"),
            incompatible_hint_groups=support.get("incompatible_hint_groups"),
            translation_flags=flags,
        ))
    return predictions


__all__ = [
    "AugustusParseError",
    "AugustusPrediction",
    "parse_augustus_evidence_comment",
    "parse_augustus_gff",
    "parse_gff_attributes",
    "reverse_complement",
    "translate_cds",
]
