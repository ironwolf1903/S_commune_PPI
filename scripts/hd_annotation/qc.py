"""Quality-control reporting for homeodomain and DeepLoc predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .config import QCConfig


@dataclass(frozen=True)
class QCWarning:
    input_name: str
    protein_id: str
    category: str
    message: str
    value: object = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_qc_warnings(
    rows: Iterable[dict[str, object]],
    qc_config: QCConfig,
    deeploc_enabled: bool | None = None,
) -> list[QCWarning]:
    """Build failure and descriptive biology warnings without altering annotations."""

    del deeploc_enabled  # availability is represented per row
    warnings: list[QCWarning] = []
    for row in rows:
        input_name = str(row.get("input_name", ""))
        protein_id = str(row.get("protein_id", ""))
        has_hd = bool(row.get("has_homeodomain"))
        raw_hit_count = _to_int(row.get("number_of_raw_hmm_hits")) or 0
        candidate_count = _to_int(row.get("number_of_hd_candidates")) or 0
        supporting_count = _to_int(row.get("number_of_supporting_hmms")) or 0

        if not has_hd:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="no_hd_detected",
                    message="No homeodomain passed the configured HMMER thresholds.",
                )
            )

        if candidate_count > 1:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="multiple_biological_hd_candidates",
                    message=f"{candidate_count} non-overlapping biological HD candidates were detected.",
                    value=candidate_count,
                )
            )

        if supporting_count > 1:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="multiple_hmms_support_same_hd",
                    message=f"{supporting_count} configured HMMs support the selected biological HD.",
                    value=supporting_count,
                )
            )

        if _to_bool(row.get("hmm_header_type_disagreement")) is True:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="hmm_header_type_disagreement",
                    message="The selected profile's configured expected HD type disagrees with the header annotation; the header type was retained.",
                    value=row.get("selected_hmm", ""),
                )
            )

        hd_length = _to_float(row.get("selected_hd_length"))
        if hd_length is not None:
            if hd_length < qc_config.unusually_short_hd:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="unusually_short_hd_alignment",
                        message="Selected HMM alignment is shorter than the QC threshold.",
                        value=hd_length,
                    )
                )
            if hd_length > qc_config.unusually_long_hd:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="unusually_long_hd_alignment",
                        message="Selected HMM alignment is longer than the QC threshold.",
                        value=hd_length,
                    )
                )

        nterm_length = _to_float(row.get("n_terminal_length_before_hd"))
        if nterm_length is not None and nterm_length < qc_config.unusually_short_n_terminal:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="unusually_short_n_terminal_region",
                    message="N-terminal region before the selected homeodomain is shorter than the QC threshold.",
                    value=nterm_length,
                )
            )

        coverage = _to_float(row.get("selected_hmm_coverage"))
        if coverage is not None and coverage < qc_config.low_hmm_coverage:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="low_hmm_coverage",
                    message="Selected alignment covers less of the HMM than the QC threshold.",
                    value=coverage,
                )
            )

        env_minus_alignment = _to_int(row.get("selected_env_minus_ali"))
        if env_minus_alignment is not None and env_minus_alignment > qc_config.envelope_minus_alignment:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="envelope_much_larger_than_alignment",
                    message="The representative HMM envelope is substantially broader than its alignment.",
                    value=env_minus_alignment,
                )
            )

        protein_length = _to_float(row.get("protein_length"))
        hd_start = _to_float(row.get("selected_hd_start"))
        hd_end = _to_float(row.get("selected_hd_end"))
        if has_hd and protein_length is not None and hd_start is not None and hd_end is not None:
            if hd_start < 1 or hd_end > protein_length or hd_start > hd_end:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="hd_extends_outside_protein_length",
                        message="Selected homeodomain coordinates are outside the protein sequence bounds.",
                        value=f"{hd_start}-{hd_end} of {protein_length}",
                    )
                )

        clipping_reason = str(row.get("clipping_reason", ""))
        if clipping_reason == "disorder_overlaps_hd_retain_through_hd":
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="disorder_overlaps_hd",
                    message="MobiDB-lite disorder overlaps and extends beyond the selected HD; construct retains through HD end.",
                )
            )
        if (
            clipping_reason == "no_post_hd_disorder_keep_full_length"
            and str(row.get("mobidb_status", "")).lower() == "predicted"
        ):
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="no_post_hd_disorder",
                    message="No post-HD MobiDB-lite consensus disorder region was found; full length is retained.",
                )
            )

        deep_nls = _to_bool(row.get("deeploc_has_nls_signal"))
        mono = _to_bool(row.get("cnls_monopartite_present"))
        bipartite = _to_bool(row.get("cnls_bipartite_present"))
        classical = None if mono is None or bipartite is None else mono or bipartite
        if deep_nls is True and classical is False:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="deeploc_nls_without_classical_cnls",
                    message="DeepLoc predicts an NLS sorting signal but cNLS Mapper predicts no classical motif.",
                )
            )
        if deep_nls is False and classical is True:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="classical_cnls_without_deeploc_nls",
                    message="cNLS Mapper predicts a classical motif but DeepLoc predicts no NLS sorting signal.",
                )
            )
        if bipartite is not None:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="bipartite_cnls_present" if bipartite else "bipartite_cnls_absent",
                    message=(
                        "A bipartite classical NLS was predicted."
                        if bipartite
                        else "No bipartite classical NLS was predicted."
                    ),
                )
            )
    return warnings


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if str(value).lower() == "nan" or str(value) == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: object) -> int | None:
    numeric = _to_float(value)
    if numeric is None:
        return None
    return int(numeric)


def _to_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None
