"""Shared HD type inference and domain-plot palette helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

HD_TYPE_HD1 = "HD1"
HD_TYPE_HD2 = "HD2"
HD_TYPE_UNKNOWN = "Unknown/other"
ANALYSIS_GROUPS = ("AaHD1", "AaHD2", "AbHD1", "AbHD2")


@dataclass(frozen=True)
class HeaderAnnotation:
    """Identity fields parsed only from the standard FASTA identifier."""

    sublocus: str
    raw_header_hd_type: str
    normalized_hd_type: str
    analysis_group: str


def parse_standard_header(header: str) -> HeaderAnnotation:
    """Parse ``Aa/Ab..._HD...`` while retaining the header label verbatim."""

    protein_id = str(header).strip().lstrip(">").split()[0]
    components = protein_id.split("_")
    sublocus = components[0] if components else ""
    raw_hd_type = components[1] if len(components) > 1 else ""
    normalized = normalize_hd_type(raw_hd_type)

    if sublocus.lower().startswith("aa"):
        locus = "Aa"
    elif sublocus.lower().startswith("ab"):
        locus = "Ab"
    else:
        locus = ""
    group = f"{locus}{normalized}" if locus and normalized in {HD_TYPE_HD1, HD_TYPE_HD2} else ""
    return HeaderAnnotation(
        sublocus=sublocus,
        raw_header_hd_type=raw_hd_type,
        normalized_hd_type=normalized,
        analysis_group=group,
    )


def get_hd_type_palette() -> dict[str, str]:
    """Return the shared HD1/HD2/unknown palette for HMMER/domain plots."""

    return {
        HD_TYPE_HD1: "#4C78A8",
        HD_TYPE_HD2: "#F28E2B",
        HD_TYPE_UNKNOWN: "#8C8C8C",
    }


def normalize_hd_type(value: object) -> str:
    """Normalize a user- or parser-provided HD type label."""

    if value is None:
        return HD_TYPE_UNKNOWN
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>", "unknown", "other", "unknown/other"}:
        return HD_TYPE_UNKNOWN
    match = re.search(r"HD\s*([12])(?:\.\d+)?", text, flags=re.IGNORECASE)
    if match:
        return f"HD{match.group(1)}"
    upper = text.upper()
    if upper in {HD_TYPE_HD1, HD_TYPE_HD2}:
        return upper
    return HD_TYPE_UNKNOWN


def infer_hd_type(row: Mapping[str, object], patterns: Mapping[str, str] | None = None) -> str:
    """Infer HD type from explicit values, configured patterns, and common HD labels."""

    explicit = normalize_hd_type(row.get("hd_type"))
    if explicit != HD_TYPE_UNKNOWN:
        return explicit

    search_fields = (
        row.get("protein_id", ""),
        row.get("protein_header", ""),
        row.get("query_protein_id", ""),
        row.get("domain_id", ""),
        row.get("target_hmm_id", ""),
        row.get("hmm_name", ""),
        row.get("hmm_source", ""),
    )
    text = " ".join(str(value) for value in search_fields if value is not None)
    for label, pattern in (patterns or {}).items():
        if re.search(pattern, text):
            return normalize_hd_type(label)
    return normalize_hd_type(text)


def sorted_hd_labels(labels) -> list[str]:
    """Sort HD labels as HD1, HD2, other labels, Unknown/other."""

    unique = [normalize_hd_type(label) for label in labels]
    return sorted(set(unique), key=_hd_label_sort_key)


def _hd_label_sort_key(label: str) -> tuple[int, int, str]:
    if label == HD_TYPE_HD1:
        return (0, 1, label)
    if label == HD_TYPE_HD2:
        return (0, 2, label)
    if label == HD_TYPE_UNKNOWN:
        return (2, 0, label)
    return (1, 0, label)
