"""Pure HD assignment and class-specific HMM validation logic.

Only the two general full-length HMM sequence metrics assign HD1 or HD2. Auxiliary
HMMs are independent QC signals: they may add warnings, but they never change
the primary assignment and are never combined into a ranking score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class FullLengthThresholds:
    """Independent full-length HMM thresholds using one explicit metric."""

    hd1: float
    hd2: float
    metric: str = "bit_score"

    def __post_init__(self) -> None:
        if self.metric not in {"bit_score", "evalue"}:
            raise ValueError("Full-length HMM threshold metric must be bit_score or evalue")
        if self.metric == "bit_score" and (self.hd1 < 0 or self.hd2 < 0):
            raise ValueError("Full-length HMM bit-score thresholds must be nonnegative")
        if self.metric == "evalue" and (self.hd1 <= 0 or self.hd2 <= 0):
            raise ValueError("Full-length HMM E-value thresholds must be positive")


@dataclass(frozen=True)
class HdAssignment:
    """Auditable outcome of the two full-length HMM comparisons."""

    assignment: str
    hd1_score: float | None
    hd1_threshold: float
    hd1_valid: bool
    hd2_score: float | None
    hd2_threshold: float
    hd2_valid: bool
    reason: str
    flags: tuple[str, ...] = ()
    threshold_metric: str = "bit_score"
    ranking_metric: str = "bit_score"
    hd1_evalue: float | None = None
    hd2_evalue: float | None = None


@dataclass(frozen=True)
class DomainFragment:
    """One or more compatible inclusive HMM alignment fragments."""

    start: int
    end: int
    score: float
    fragment_count: int = 1
    best_evalue: float | None = None

    def __post_init__(self) -> None:
        if self.start < 1 or self.end < self.start:
            raise ValueError("Domain fragment coordinates must be 1-based inclusive")
        if self.fragment_count < 1:
            raise ValueError("fragment_count must be positive")


@dataclass(frozen=True)
class AuxiliaryEvidence:
    """One class-specific HMM validation result."""

    model_key: str
    hmm_name: str
    score: float | None
    threshold: float
    valid: bool
    regions: tuple[DomainFragment, ...] = ()


@dataclass(frozen=True)
class ProteinValidation:
    """Compact Stage-04 validation result for one AUGUSTUS protein."""

    sample: str
    contig: str
    candidate_id: str
    protein_id: str
    mat_sublocus: str
    hd_assignment: str
    final_class: str
    full_hd1_score: float | None
    full_hd1_threshold: float
    full_hd1_valid: bool
    full_hd2_score: float | None
    full_hd2_threshold: float
    full_hd2_valid: bool
    aa_nterm_hmm: str = ""
    aa_nterm_score: float | None = None
    aa_nterm_valid: bool | None = None
    homeodomain_hmm: str = ""
    homeodomain_score: float | None = None
    homeodomain_valid: bool | None = None
    validation_status: str = "UNRESOLVED"
    validation_flags: tuple[str, ...] = field(default_factory=tuple)
    threshold_metric: str = "bit_score"
    ranking_metric: str = "bit_score"
    full_hd1_evalue: float | None = None
    full_hd2_evalue: float | None = None
    homeodomain_start: int | None = None
    pre_hd_length: int | None = None
    nterm_before_homeodomain: bool | None = None
    auxiliary_results: str = "[]"

    def to_row(self) -> dict[str, object]:
        """Return a compact deterministic TSV-ready mapping."""

        row = {
            "sample": self.sample,
            "contig": self.contig,
            "candidate_id": self.candidate_id,
            "protein_id": self.protein_id,
            "mat_sublocus": self.mat_sublocus,
            "hd_assignment": self.hd_assignment,
            "final_class": self.final_class,
            "full_hd1_score": "" if self.full_hd1_score is None else self.full_hd1_score,
            "full_hd1_threshold": self.full_hd1_threshold,
            "full_hd1_valid": str(self.full_hd1_valid).lower(),
            "full_hd2_score": "" if self.full_hd2_score is None else self.full_hd2_score,
            "full_hd2_threshold": self.full_hd2_threshold,
            "full_hd2_valid": str(self.full_hd2_valid).lower(),
            "aa_nterm_hmm": self.aa_nterm_hmm,
            "aa_nterm_score": "" if self.aa_nterm_score is None else self.aa_nterm_score,
            "aa_nterm_valid": (
                "" if self.aa_nterm_valid is None
                else str(self.aa_nterm_valid).lower()
            ),
            "homeodomain_hmm": self.homeodomain_hmm,
            "homeodomain_score": (
                "" if self.homeodomain_score is None else self.homeodomain_score
            ),
            "homeodomain_valid": (
                "" if self.homeodomain_valid is None
                else str(self.homeodomain_valid).lower()
            ),
            "validation_status": self.validation_status,
            "validation_flags": ";".join(self.validation_flags),
        }
        for key in ("threshold_metric", "ranking_metric", "full_hd1_evalue", "full_hd2_evalue",
                    "homeodomain_start", "pre_hd_length", "nterm_before_homeodomain", "auxiliary_results"):
            value = getattr(self, key)
            row[key] = "" if value is None else value
        return row


VALIDATION_COLUMNS = tuple(ProteinValidation.__dataclass_fields__)


def assign_hd_type(
    hd1_score: float | None,
    hd2_score: float | None,
    thresholds: FullLengthThresholds,
    *, ranking_metric: str = "bit_score",
    hd1_evalue: float | None = None,
    hd2_evalue: float | None = None,
) -> HdAssignment:
    """Gate on explicit independent thresholds, then compare the chosen metric."""

    if ranking_metric not in {"bit_score", "evalue"}:
        raise ValueError("ranking_metric must be bit_score or evalue")
    score1 = None if hd1_score is None else float(hd1_score)
    score2 = None if hd2_score is None else float(hd2_score)
    if thresholds.metric == "bit_score":
        hd1_valid = score1 is not None and score1 >= thresholds.hd1
        hd2_valid = score2 is not None and score2 >= thresholds.hd2
    else:
        hd1_valid = hd1_evalue is not None and hd1_evalue <= thresholds.hd1
        hd2_valid = hd2_evalue is not None and hd2_evalue <= thresholds.hd2
    rank1, rank2 = score1, score2
    if ranking_metric == "evalue":
        hd1_valid = hd1_valid and hd1_evalue is not None
        hd2_valid = hd2_valid and hd2_evalue is not None
        rank1 = -hd1_evalue if hd1_evalue is not None else None
        rank2 = -hd2_evalue if hd2_evalue is not None else None
    if not hd1_valid and not hd2_valid:
        assignment = "HD_unk"
        reason = "neither_full_length_hmm_passed"
        flags = ("full_length_support_below_threshold",)
    elif hd1_valid and not hd2_valid:
        assignment = "HD1"
        reason = "only_full_length_hd1_passed"
        flags = ()
    elif hd2_valid and not hd1_valid:
        assignment = "HD2"
        reason = "only_full_length_hd2_passed"
        flags = ()
    elif rank1 == rank2:
        assignment = "HD_unk"
        reason = "full_length_score_tie" if ranking_metric == "bit_score" else "full_length_evalue_tie"
        flags = (reason,)
    elif rank1 is not None and rank2 is not None and rank1 > rank2:
        assignment = "HD1"
        reason = "both_passed_hd1_score_higher" if ranking_metric == "bit_score" else "both_passed_hd1_evalue_lower"
        flags = ()
    else:
        assignment = "HD2"
        reason = "both_passed_hd2_score_higher" if ranking_metric == "bit_score" else "both_passed_hd2_evalue_lower"
        flags = ()
    return HdAssignment(
        assignment=assignment,
        hd1_score=score1,
        hd1_threshold=thresholds.hd1,
        hd1_valid=hd1_valid,
        hd2_score=score2,
        hd2_threshold=thresholds.hd2,
        hd2_valid=hd2_valid,
        reason=reason,
        flags=flags,
        threshold_metric=thresholds.metric,
        ranking_metric=ranking_metric,
        hd1_evalue=hd1_evalue,
        hd2_evalue=hd2_evalue,
    )


def final_class(mat_sublocus: str, assignment: str) -> str:
    """Combine the inferred MAT sublocus with the primary HD assignment."""

    prefixes = {"mat_Aa": "Aa", "mat_Ab": "Ab"}
    if mat_sublocus not in prefixes:
        raise ValueError(f"Unsupported MAT sublocus: {mat_sublocus!r}")
    if assignment not in {"HD1", "HD2", "HD_unk"}:
        raise ValueError(f"Unsupported HD assignment: {assignment!r}")
    return f"{prefixes[mat_sublocus]}{assignment}"


def auxiliary_model_keys(
    mat_sublocus: str, assignment: str, available: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return the fixed class-specific auxiliary-validation matrix."""

    domains = tuple(sorted(key for key in (available or (
        "homeodomain_pfam", "homeodomain_kn", "homeodomain_cath",
        "homeodomain_smart", "homeodomain_superfamily")) if key.startswith("homeodomain_")))
    matrix = {
        ("mat_Aa", "HD1"): (
            "aa_hd1_nterm", "degenerate_hd1_homeodomain"
        ),
        ("mat_Aa", "HD2"): ("aa_hd2_nterm",) + tuple(k for k in domains if k != "homeodomain_kn"),
        ("mat_Ab", "HD1"): domains,
        ("mat_Ab", "HD2"): domains,
        ("mat_Aa", "HD_unk"): (),
        ("mat_Ab", "HD_unk"): (),
    }
    try:
        return matrix[(mat_sublocus, assignment)]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported locus/assignment pair: {mat_sublocus}/{assignment}"
        ) from exc


def validation_status(
    assignment: HdAssignment, auxiliary_validity: Sequence[bool]
) -> str:
    """Return PASS, PASS_WITH_WARNINGS, or UNRESOLVED without reassigning."""

    if assignment.assignment == "HD_unk":
        return "UNRESOLVED"
    return "PASS" if all(auxiliary_validity) else "PASS_WITH_WARNINGS"


def merge_adjacent_fragments(
    fragments: Iterable[DomainFragment], *, maximum_gap: int = 0
) -> tuple[DomainFragment, ...]:
    """Merge overlapping/contiguous degenerate-HD1 domain fragments.

    Coordinates are one-based inclusive.  With the default ``maximum_gap=0``,
    ``111-142`` and ``143-180`` merge, while separated regions remain distinct.
    Scores are summed because the fragments cover disjoint pieces of one
    support region; the best (smallest) available E-value is retained.
    """

    if maximum_gap < 0:
        raise ValueError("maximum_gap must be nonnegative")
    ordered = sorted(fragments, key=lambda item: (item.start, item.end, -item.score))
    merged: list[DomainFragment] = []
    for item in ordered:
        if not merged or item.start > merged[-1].end + maximum_gap + 1:
            merged.append(item)
            continue
        previous = merged[-1]
        evalues = [
            value for value in (previous.best_evalue, item.best_evalue)
            if value is not None
        ]
        merged[-1] = DomainFragment(
            start=previous.start,
            end=max(previous.end, item.end),
            score=previous.score + item.score,
            fragment_count=previous.fragment_count + item.fragment_count,
            best_evalue=min(evalues) if evalues else None,
        )
    return tuple(merged)


def build_protein_validation(
    *,
    sample: str,
    contig: str,
    candidate_id: str,
    protein_id: str,
    mat_sublocus: str,
    assignment: HdAssignment,
    auxiliary: Mapping[str, AuxiliaryEvidence],
) -> ProteinValidation:
    """Combine primary assignment and expected auxiliary results compactly."""

    expected = auxiliary_model_keys(mat_sublocus, assignment.assignment, auxiliary)
    flags = list(assignment.flags)
    validity: list[bool] = []
    nterm: AuxiliaryEvidence | None = None
    homeodomain: AuxiliaryEvidence | None = None
    domain_evidence = []
    for key in expected:
        evidence = auxiliary.get(key)
        if evidence is None:
            validity.append(False)
            flags.append(f"missing_{key}")
            continue
        validity.append(evidence.valid)
        if not evidence.valid and key.endswith("nterm"):
            flags.append(f"weak_{key}")
        if key.endswith("nterm"):
            nterm = evidence
        else:
            domain_evidence.append(evidence)
    # The InterPro profiles are alternative domain detectors, not independent
    # mandatory gates. Preserve every result, require support from at least one.
    domain_valid = any(e.valid for e in domain_evidence)
    if domain_evidence:
        validity = ([nterm.valid if nterm else False] if assignment.assignment != "HD_unk"
                    and mat_sublocus == "mat_Aa" else []) + [domain_valid]
    supported = [(region.best_evalue if region.best_evalue is not None else float("inf"),
                  -region.score, region.start, evidence, region)
                 for evidence in domain_evidence if evidence.valid
                 for region in evidence.regions if region.score >= evidence.threshold]
    supported.sort(key=lambda x: (x[0], x[1], x[2], x[3].model_key))
    start = None
    ordered = None
    if supported:
        homeodomain, region = supported[0][3:]
        start = region.start
        if nterm is not None and nterm.valid:
            ordered = any(r.score >= nterm.threshold and r.end < start for r in nterm.regions)
            if not ordered:
                flags.append("nterm_not_before_homeodomain")
                validity.append(False)
    if not domain_valid and assignment.assignment != "HD_unk":
        flags.append("missing_homeodomain_support")
    status = validation_status(assignment, validity)
    return ProteinValidation(
        sample=sample,
        contig=contig,
        candidate_id=candidate_id,
        protein_id=protein_id,
        mat_sublocus=mat_sublocus,
        hd_assignment=assignment.assignment,
        final_class=final_class(mat_sublocus, assignment.assignment),
        full_hd1_score=assignment.hd1_score,
        full_hd1_threshold=assignment.hd1_threshold,
        full_hd1_valid=assignment.hd1_valid,
        full_hd2_score=assignment.hd2_score,
        full_hd2_threshold=assignment.hd2_threshold,
        full_hd2_valid=assignment.hd2_valid,
        aa_nterm_hmm="" if nterm is None else nterm.hmm_name,
        aa_nterm_score=None if nterm is None else nterm.score,
        aa_nterm_valid=None if nterm is None else nterm.valid,
        homeodomain_hmm=(
            "" if homeodomain is None else homeodomain.hmm_name
        ),
        homeodomain_score=(
            None if homeodomain is None else homeodomain.score
        ),
        homeodomain_valid=(
            None if homeodomain is None else homeodomain.valid
        ),
        validation_status=status,
        validation_flags=tuple(flags),
        threshold_metric=assignment.threshold_metric,
        ranking_metric=assignment.ranking_metric,
        full_hd1_evalue=assignment.hd1_evalue,
        full_hd2_evalue=assignment.hd2_evalue,
        homeodomain_start=start,
        pre_hd_length=None if start is None else start - 1,
        nterm_before_homeodomain=ordered,
        auxiliary_results=json.dumps([
            {"model": e.hmm_name, "key": e.model_key, "score": e.score,
             "threshold": e.threshold, "valid": e.valid,
             "regions": [{"start": r.start, "end": r.end, "score": r.score,
                          "evalue": r.best_evalue} for r in e.regions]}
            for e in auxiliary.values()], sort_keys=True),
    )


__all__ = [
    "AuxiliaryEvidence",
    "DomainFragment",
    "FullLengthThresholds",
    "HdAssignment",
    "ProteinValidation",
    "VALIDATION_COLUMNS",
    "assign_hd_type",
    "auxiliary_model_keys",
    "build_protein_validation",
    "final_class",
    "merge_adjacent_fragments",
    "validation_status",
]
