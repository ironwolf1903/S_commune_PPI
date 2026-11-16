"""Reproducible group-level statistics and categorical count tables."""

from __future__ import annotations

from typing import Iterable

from .hd_types import ANALYSIS_GROUPS


METRICS = (
    ("original_protein_length", "protein_length"),
    ("n_terminal_length_before_selected_hd", "n_terminal_length_before_hd"),
    ("selected_hmm_alignment_length", "selected_hd_length"),
    ("selected_construct_length", "clipped_length"),
    ("retained_fraction", "retained_fraction"),
)


def build_group_statistics(frame):
    """Return long-form descriptive statistics for aggregate QC plotting."""

    import pandas as pd

    rows: list[dict[str, object]] = []
    for group in ANALYSIS_GROUPS:
        group_frame = frame[frame["analysis_group"] == group]
        for metric, column in METRICS:
            values = _numeric_series(pd, group_frame, column)
            rows.append({"analysis_group": group, "metric": metric, **_describe(values)})
    return pd.DataFrame(rows)


def build_nterminal_summary(frame):
    """Summarize the sequence region before the selected HD in each group."""

    import pandas as pd

    rows: list[dict[str, object]] = []
    for group in ANALYSIS_GROUPS:
        group_frame = frame[frame["analysis_group"] == group]
        values = _numeric_series(pd, group_frame, "n_terminal_length_before_hd")
        rows.append({"analysis_group": group, **_describe(values)})
    return pd.DataFrame(rows)


def build_short_nterminal_candidates(frame):
    columns = [
        "protein_id",
        "original_header",
        "analysis_group",
        "n_terminal_length_before_hd",
        "selected_hmm",
        "selected_hd_start",
        "selected_hd_end",
    ]
    selected = frame[frame["n_terminal_length_before_hd"].notna()].copy()
    return selected.sort_values(
        ["n_terminal_length_before_hd", "analysis_group", "protein_id"],
        kind="stable",
    )[columns]


def build_nls_group_counts(frame):
    """Count DeepLoc, cNLS, and descriptive disagreement states per group."""

    import pandas as pd

    rows: list[dict[str, object]] = []
    for group in ANALYSIS_GROUPS:
        group_frame = frame[frame["analysis_group"] == group]

        deep_values = [_to_bool(value) for value in group_frame.get("deeploc_has_nls_signal", [])]
        deep_values = [value for value in deep_values if value is not None]
        for category, wanted in (("nls_predicted", True), ("no_nls_predicted", False)):
            rows.append(_count_row(group, "deeploc", category, sum(value is wanted for value in deep_values), len(deep_values)))

        cnls_values = [
            str(value)
            for value in group_frame.get("cnls_category", [])
            if str(value) in {"none", "monopartite_only", "bipartite_only", "both"}
        ]
        for category in ("none", "monopartite_only", "bipartite_only", "both"):
            rows.append(_count_row(group, "cnls_mapper", category, cnls_values.count(category), len(cnls_values)))

        paired: list[tuple[bool, bool]] = []
        for _, protein in group_frame.iterrows():
            deep = _to_bool(protein.get("deeploc_has_nls_signal"))
            mono = _to_bool(protein.get("cnls_monopartite_present"))
            bi = _to_bool(protein.get("cnls_bipartite_present"))
            if deep is None or mono is None or bi is None:
                continue
            paired.append((deep, mono or bi))
        disagreement_categories = (
            ("deeploc_yes_classical_yes", (True, True)),
            ("deeploc_yes_classical_no", (True, False)),
            ("deeploc_no_classical_yes", (False, True)),
            ("deeploc_no_classical_no", (False, False)),
        )
        for category, wanted in disagreement_categories:
            rows.append(_count_row(group, "disagreement", category, paired.count(wanted), len(paired)))
    return pd.DataFrame(rows)


def build_clipping_summary(frame):
    import pandas as pd

    rows: list[dict[str, object]] = []
    configured_reasons = (
        "pre_homeodomain",
        "homeodomain_end",
        "homeodomain_end_plus_margin",
        "first_post_hd_mobidb_disorder",
        "no_post_hd_disorder_keep_full_length",
        "disorder_overlaps_hd_retain_through_hd",
        "no_hd_no_clip",
    )
    observed_reasons = tuple(
        str(value)
        for value in frame.get("clipping_reason", []).dropna().unique()
        if str(value)
    )
    reasons = tuple(dict.fromkeys((*configured_reasons, *observed_reasons)))
    for group in ANALYSIS_GROUPS:
        group_frame = frame[frame["analysis_group"] == group]
        total = len(group_frame)
        for reason in reasons:
            count = int((group_frame["clipping_reason"] == reason).sum())
            rows.append(_count_row(group, "clipping", reason, count, total))
    return pd.DataFrame(rows)


def _numeric_series(pd, frame, column: str):
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").dropna()


def _describe(values) -> dict[str, object]:
    if len(values) == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "min": None,
            "q1": None,
            "q3": None,
            "max": None,
        }
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "q1": float(values.quantile(0.25)),
        "q3": float(values.quantile(0.75)),
        "max": float(values.max()),
    }


def _count_row(group: str, predictor: str, category: str, count: int, total: int) -> dict[str, object]:
    return {
        "analysis_group": group,
        "predictor": predictor,
        "category": category,
        "count": count,
        "total": total,
        "fraction": count / total if total else None,
    }


def _to_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None
