"""Homeodomain-anchored AlphaFold 3 construct selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class ClippingDecision:
    original_length: int
    first_post_hd_disorder_start: int | None
    first_post_hd_disorder_end: int | None
    clip_position: int | None
    clipped_length: int | None
    removed_length: int
    retained_fraction: float | None
    clipping_reason: str

    def to_columns(self) -> dict[str, object]:
        return asdict(self)


def choose_af3_construct(
    protein_length: int,
    selected_hd_start: int | None,
    selected_hd_end: int | None,
    disorder_regions: Iterable[tuple[int, int]],
) -> ClippingDecision:
    """Choose an N-terminal AF3 construct without ever truncating the selected HD."""

    length = max(0, int(protein_length))
    if selected_hd_start is None or selected_hd_end is None:
        return ClippingDecision(
            original_length=length,
            first_post_hd_disorder_start=None,
            first_post_hd_disorder_end=None,
            clip_position=None,
            clipped_length=None,
            removed_length=0,
            retained_fraction=None,
            clipping_reason="no_hd_no_clip",
        )

    hd_start, hd_end = sorted((int(selected_hd_start), int(selected_hd_end)))
    hd_start = max(1, min(hd_start, length))
    hd_end = max(hd_start, min(hd_end, length))
    regions = _normalized_regions(disorder_regions, length)

    for disorder_start, disorder_end in regions:
        if disorder_start <= hd_end < disorder_end and disorder_end >= hd_start:
            return _decision(
                length,
                disorder_start,
                disorder_end,
                hd_end,
                "disorder_overlaps_hd_retain_through_hd",
            )
        if disorder_start > hd_end:
            return _decision(
                length,
                disorder_start,
                disorder_end,
                disorder_start - 1,
                "first_post_hd_mobidb_disorder",
            )

    return _decision(
        length,
        None,
        None,
        length,
        "no_post_hd_disorder_keep_full_length",
    )


def _decision(
    original_length: int,
    disorder_start: int | None,
    disorder_end: int | None,
    clip_position: int,
    reason: str,
) -> ClippingDecision:
    clipped_length = max(0, min(int(clip_position), original_length))
    removed_length = original_length - clipped_length
    retained_fraction = clipped_length / original_length if original_length else None
    return ClippingDecision(
        original_length=original_length,
        first_post_hd_disorder_start=disorder_start,
        first_post_hd_disorder_end=disorder_end,
        clip_position=clipped_length,
        clipped_length=clipped_length,
        removed_length=removed_length,
        retained_fraction=retained_fraction,
        clipping_reason=reason,
    )


def _normalized_regions(
    disorder_regions: Iterable[tuple[int, int]],
    protein_length: int,
) -> list[tuple[int, int]]:
    normalized: list[tuple[int, int]] = []
    for raw_start, raw_end in disorder_regions:
        start, end = sorted((int(raw_start), int(raw_end)))
        start = max(1, min(start, protein_length))
        end = max(1, min(end, protein_length))
        if start <= end:
            normalized.append((start, end))
    return sorted(normalized)
