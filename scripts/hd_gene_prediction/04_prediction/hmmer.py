"""Small HMMER command and domtblout parser for Stage-04 validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from validation import AuxiliaryEvidence, DomainFragment, merge_adjacent_fragments


class HmmerParseError(ValueError):
    """Indicate malformed HMMER tabular output."""


@dataclass(frozen=True)
class HmmModel:
    """One configured full-length or auxiliary validation HMM."""

    key: str
    path: Path
    minimum_score: float | None
    maximum_domain_evalue: float | None = None
    maximum_full_sequence_evalue: float | None = None


@dataclass(frozen=True)
class HmmHit:
    """One HMMER domain hit with bit score and target coordinates."""

    protein_id: str
    model_key: str
    model_name: str
    full_sequence_evalue: float
    full_sequence_score: float
    independent_domain_evalue: float
    domain_score: float
    domain_index: int
    domain_count: int
    hmm_start: int
    hmm_end: int
    alignment_start: int
    alignment_end: int
    target_length: int
    hmm_length: int


HMM_HIT_COLUMNS = tuple(HmmHit.__dataclass_fields__)


def build_hmmsearch_command(
    executable: Path,
    model: HmmModel,
    protein_fasta: Path,
    domtblout: Path,
    cpu: int,
) -> list[str]:
    """Build a transparent search that retains weak hits for local thresholds."""

    if cpu < 1:
        raise ValueError("HMMER CPU count must be positive")
    return [
        str(executable),
        "--noali",
        "--cpu", str(cpu),
        "-E", "1000",
        "--domE", "1000",
        "--incE", "1000",
        "--incdomE", "1000",
        "--domtblout", str(domtblout),
        str(model.path),
        str(protein_fasta),
    ]


def parse_domtblout(path: Path, model_key: str) -> list[HmmHit]:
    """Parse every HMMER domain row without premature threshold filtering."""

    hits: list[HmmHit] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if raw.startswith("#") or not raw.strip():
                continue
            fields = raw.split(maxsplit=22)
            if len(fields) < 22:
                raise HmmerParseError(f"{path}:{line_number}: malformed domtblout")
            target_length = int(fields[2])
            hmm_length = int(fields[5])
            hmm_start, hmm_end = int(fields[15]), int(fields[16])
            alignment_start, alignment_end = int(fields[17]), int(fields[18])
            if not 1 <= alignment_start <= alignment_end <= target_length:
                raise HmmerParseError(
                    f"{path}:{line_number}: invalid target coordinates"
                )
            if not 1 <= hmm_start <= hmm_end <= hmm_length:
                raise HmmerParseError(
                    f"{path}:{line_number}: invalid HMM coordinates"
                )
            hits.append(HmmHit(
                protein_id=fields[0],
                model_key=model_key,
                model_name=fields[3],
                full_sequence_evalue=float(fields[6]),
                full_sequence_score=float(fields[7]),
                independent_domain_evalue=float(fields[12]),
                domain_score=float(fields[13]),
                domain_index=int(fields[9]),
                domain_count=int(fields[10]),
                hmm_start=hmm_start,
                hmm_end=hmm_end,
                alignment_start=alignment_start,
                alignment_end=alignment_end,
                target_length=target_length,
                hmm_length=hmm_length,
            ))
    return sorted(
        hits,
        key=lambda item: (
            item.protein_id, item.model_key, item.alignment_start,
            item.alignment_end, -item.domain_score,
        ),
    )


def strongest_domain_score(hits: Iterable[HmmHit]) -> float | None:
    """Return the strongest domain bit score, preserving the prior score type."""

    scores = [item.domain_score for item in hits]
    return max(scores) if scores else None


def full_sequence_metrics(hits: Iterable[HmmHit]) -> tuple[float | None, float | None]:
    """Use the target-level scores (repeated across domain rows), not domain scores."""
    hits = list(hits)
    if not hits:
        return None, None
    return max(h.full_sequence_score for h in hits), min(h.full_sequence_evalue for h in hits)


def discover_homeodomain_models(directory: Path) -> dict[str, HmmModel]:
    """Use all profiles, GA domain cutoffs where supplied, otherwise i-E <= 1e-5."""
    names = {"deg_hd1": "degenerate_hd1_homeodomain", "KN_Homeodomain_PF05920": "homeodomain_kn",
             "Homeodomain_PF00046": "homeodomain_pfam", "SMART_HOX": "homeodomain_smart",
             "Homeodomain_like_G3DSA_1.10.10.60": "homeodomain_cath",
             "superfam_SSF46689": "homeodomain_superfamily"}
    result = {}
    for path in sorted(directory.glob("*.hmm")):
        key = names.get(path.stem, "homeodomain_" + path.stem)
        cutoff = None
        with path.open() as handle:
            for line in handle:
                if line.startswith("GA "):
                    cutoff = float(line.split()[2].rstrip(";"))
                    break
                if line.startswith("HMM "):
                    break
        result[key] = HmmModel(key, path, cutoff if cutoff is not None else 0.0,
                               None if cutoff is not None else 1e-5)
    if not {"degenerate_hd1_homeodomain", "homeodomain_kn"} <= result.keys() or len(result) < 3:
        raise ValueError("Homeodomain directory requires deg_hd1, KN and general domain HMMs")
    return result


def auxiliary_evidence(
    model: HmmModel,
    hits: Iterable[HmmHit],
    *,
    merge_fragments: bool = False,
    maximum_domain_evalue: float | None = None,
) -> AuxiliaryEvidence:
    """Summarize a class-specific model without affecting HD assignment.

    Most auxiliary profiles use their configured minimum bit score as their
    sole acceptance rule.  A model with an established independent-domain
    E-value rule may additionally provide ``maximum_domain_evalue``.
    """

    if maximum_domain_evalue is not None and maximum_domain_evalue <= 0:
        raise ValueError("maximum_domain_evalue must be positive")
    if model.minimum_score is None:
        raise ValueError(f"{model.key}: auxiliary minimum_score is required")
    selected = [
        item for item in hits
        if maximum_domain_evalue is None
        or item.independent_domain_evalue <= maximum_domain_evalue
    ]
    if merge_fragments:
        regions = merge_adjacent_fragments(
            DomainFragment(
                item.alignment_start,
                item.alignment_end,
                item.domain_score,
                best_evalue=item.independent_domain_evalue,
            )
            for item in selected
        )
        score = max((item.score for item in regions), default=None)
    else:
        regions = tuple(
            DomainFragment(
                item.alignment_start,
                item.alignment_end,
                item.domain_score,
                best_evalue=item.independent_domain_evalue,
            )
            for item in selected
        )
        score = strongest_domain_score(selected)
    return AuxiliaryEvidence(
        model_key=model.key,
        hmm_name=model.path.name,
        score=score,
        threshold=model.minimum_score,
        valid=score is not None and score >= model.minimum_score,
        regions=regions,
    )


__all__ = [
    "HMM_HIT_COLUMNS",
    "HmmHit",
    "HmmModel",
    "HmmerParseError",
    "auxiliary_evidence",
    "build_hmmsearch_command",
    "parse_domtblout",
    "strongest_domain_score",
]
