"""Self-hit cleanup, strict filtering, exact deduplication, and locus overlap."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict
from typing import Iterable

from .io_utils import accession_in_reference_headers
from .models import BlastMatch, CandidateProtein, DownloadedProtein, ReferenceProtein


AUDIT_COLUMNS = (
    "locus", "canonical_accession", "all_accessions", "sequence_sha256",
    "description", "organism", "strain", "isolate", "coded_by",
    "query_count", "query_ids", "alignment_count", "best_identity_percent",
    "best_query_coverage_percent", "best_subject_coverage_percent",
    "best_bit_score", "best_evalue", "self_hit", "self_hit_reasons",
    "passes_similarity_filter", "cross_locus",
)

CLEANUP_COLUMNS = (
    "locus", "canonical_accession", "all_accessions", "sequence_sha256",
    "description", "organism", "strain", "isolate", "coded_by",
    "query_count", "query_ids", "alignment_count", "best_identity_percent",
    "best_query_coverage_percent", "best_subject_coverage_percent",
    "best_bit_score", "best_evalue", "self_hit", "self_hit_reasons",
    "retained_after_cleanup", "cross_locus",
)

CROSS_COLUMNS = (
    "sequence_sha256", "mat_Aa_accessions", "mat_Ab_accessions",
    "mat_Aa_query_count", "mat_Ab_query_count", "same_accession",
    "same_sequence", "review_status",
)


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def _score_passes(match: BlastMatch, rules: dict) -> bool:
    if rules["score_metric"] == "bit_score":
        score_ok = match.bit_score >= float(rules["score_threshold"])
    else:
        score_ok = match.evalue <= float(rules["score_threshold"])
    return (
        match.identity_percent >= float(rules["minimum_identity_percent"])
        and match.query_coverage_percent >= float(rules["minimum_query_coverage_percent"])
        and match.subject_coverage_percent >= float(rules["minimum_subject_coverage_percent"])
        and score_ok
    )


def build_candidates(
    locus: str,
    matches: Iterable[BlastMatch],
    proteins: dict[str, DownloadedProtein],
    references: Iterable[ReferenceProtein],
) -> list[CandidateProtein]:
    """Perform non-biological cleanup and retain one record per exact sequence."""
    references = tuple(references)
    match_by_accession: dict[str, list[BlastMatch]] = defaultdict(list)
    for match in matches:
        match_by_accession[match.accession].append(match)
    unknown = sorted(set(match_by_accession) - set(proteins))
    if unknown:
        raise ValueError("Downloaded FASTA lacks BLAST accessions: " + ", ".join(unknown[:20]))
    reference_sequences = {item.sequence for item in references}
    by_hash: dict[str, list[str]] = defaultdict(list)
    for accession, protein in proteins.items():
        by_hash[sequence_hash(protein.sequence)].append(accession)
    candidates: list[CandidateProtein] = []
    for digest, accessions in sorted(by_hash.items()):
        accessions = sorted(accessions)
        canonical = accessions[0]
        protein = proteins[canonical]
        group_matches = [item for accession in accessions for item in match_by_accession.get(accession, ())]
        if not group_matches:
            continue
        reasons: set[str] = set()
        for accession in accessions:
            if accession_in_reference_headers(accession, references):
                reasons.add("reference_accession_in_query_header")
        if protein.sequence in reference_sequences:
            reasons.add("exact_reference_sequence")
        if any(
            item.identity_percent == 100.0
            and item.query_coverage_percent == 100.0
            and item.subject_coverage_percent == 100.0
            and item.query_length == item.subject_length
            for item in group_matches
        ):
            reasons.add("blast_100_identity_and_coverage")
        query_ids = tuple(sorted({item.query_id for item in group_matches}))
        candidates.append(CandidateProtein(
            locus=locus,
            accession=canonical,
            sequence=protein.sequence,
            sequence_sha256=digest,
            description=protein.description,
            organism=protein.organism,
            strain=protein.strain,
            isolate=protein.isolate,
            coded_by=protein.coded_by,
            all_accessions=tuple(accessions),
            query_ids=query_ids,
            query_count=len(query_ids),
            alignment_count=len(group_matches),
            best_identity_percent=max(item.identity_percent for item in group_matches),
            best_query_coverage_percent=max(item.query_coverage_percent for item in group_matches),
            best_subject_coverage_percent=max(item.subject_coverage_percent for item in group_matches),
            best_bit_score=max(item.bit_score for item in group_matches),
            best_evalue=min(item.evalue for item in group_matches),
            self_hit_reasons=tuple(sorted(reasons)),
        ))
    return candidates


def apply_similarity_filter(
    candidates: Iterable[CandidateProtein],
    matches: Iterable[BlastMatch],
    rules: dict,
) -> None:
    """Apply the biological similarity gate to already-cleaned sequence groups."""
    match_by_accession: dict[str, list[BlastMatch]] = defaultdict(list)
    for match in matches:
        match_by_accession[match.accession].append(match)
    for candidate in candidates:
        evidence = [
            match
            for accession in candidate.all_accessions
            for match in match_by_accession.get(accession, ())
        ]
        if not evidence:
            raise ValueError(
                f"No BLAST evidence remains for cleaned candidate {candidate.locus}:{candidate.accession}"
            )
        candidate.passes_similarity_filter = (
            not candidate.self_hit_reasons
            and any(_score_passes(match, rules) for match in evidence)
        )


def mark_cross_locus(
    aa: list[CandidateProtein], ab: list[CandidateProtein],
) -> list[dict[str, object]]:
    aa_by_hash = {item.sequence_sha256: item for item in aa}
    ab_by_hash = {item.sequence_sha256: item for item in ab}
    aa_accessions = {acc: item for item in aa for acc in item.all_accessions}
    ab_accessions = {acc: item for item in ab for acc in item.all_accessions}
    shared_hashes = set(aa_by_hash) & set(ab_by_hash)
    shared_accessions = set(aa_accessions) & set(ab_accessions)
    for item in aa + ab:
        item.cross_locus = (
            item.sequence_sha256 in shared_hashes
            or any(acc in shared_accessions for acc in item.all_accessions)
        )
    rows: list[dict[str, object]] = []
    for digest in sorted(shared_hashes):
        left, right = aa_by_hash[digest], ab_by_hash[digest]
        same_accession = bool(set(left.all_accessions) & set(right.all_accessions))
        rows.append({
            "sequence_sha256": digest,
            "mat_Aa_accessions": ";".join(left.all_accessions),
            "mat_Ab_accessions": ";".join(right.all_accessions),
            "mat_Aa_query_count": left.query_count,
            "mat_Ab_query_count": right.query_count,
            "same_accession": str(same_accession).lower(),
            "same_sequence": "true",
            "review_status": "pending_annotation_cross_check",
        })
    # An accession shared with discordant downloaded sequences is an integrity failure.
    for accession in sorted(shared_accessions):
        if aa_accessions[accession].sequence_sha256 != ab_accessions[accession].sequence_sha256:
            raise ValueError(f"NCBI accession {accession} resolved to different sequences across loci")
    return rows


def resolve_cross_locus_reviews(
    rows: list[dict[str, object]],
    aa: list[CandidateProtein],
    ab: list[CandidateProtein],
) -> None:
    """Replace the provisional overlap status after HMM/anchor annotation."""
    aa_by_hash = {item.sequence_sha256: item for item in aa}
    ab_by_hash = {item.sequence_sha256: item for item in ab}
    for row in rows:
        digest = str(row["sequence_sha256"])
        left = aa_by_hash[digest]
        right = ab_by_hash[digest]
        if left.gene_label and right.gene_label:
            status = (
                "same_gene_label_in_both_loci"
                if left.gene_label == right.gene_label
                else "conflicting_gene_labels"
            )
        elif left.gene_label:
            status = "mat_Aa_supported_by_anchor_and_hmm"
        elif right.gene_label:
            status = "mat_Ab_supported_by_anchor_and_hmm"
        else:
            status = "sublocus_unresolved"
        row["review_status"] = status


def audit_row(candidate: CandidateProtein) -> dict[str, object]:
    return {
        "locus": candidate.locus,
        "canonical_accession": candidate.accession,
        "all_accessions": ";".join(candidate.all_accessions),
        "sequence_sha256": candidate.sequence_sha256,
        "description": candidate.description,
        "organism": candidate.organism,
        "strain": candidate.strain,
        "isolate": candidate.isolate,
        "coded_by": candidate.coded_by,
        "query_count": candidate.query_count,
        "query_ids": ";".join(candidate.query_ids),
        "alignment_count": candidate.alignment_count,
        "best_identity_percent": candidate.best_identity_percent,
        "best_query_coverage_percent": candidate.best_query_coverage_percent,
        "best_subject_coverage_percent": candidate.best_subject_coverage_percent,
        "best_bit_score": candidate.best_bit_score,
        "best_evalue": candidate.best_evalue,
        "self_hit": str(bool(candidate.self_hit_reasons)).lower(),
        "self_hit_reasons": ";".join(candidate.self_hit_reasons),
        "passes_similarity_filter": str(candidate.passes_similarity_filter).lower(),
        "cross_locus": str(candidate.cross_locus).lower(),
    }


def cleanup_row(candidate: CandidateProtein) -> dict[str, object]:
    """Render the Stage-01 non-biological cleanup decision."""
    row = audit_row(candidate)
    row["retained_after_cleanup"] = str(not candidate.self_hit_reasons).lower()
    row.pop("passes_similarity_filter")
    return row
