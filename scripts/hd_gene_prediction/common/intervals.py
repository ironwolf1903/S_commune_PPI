"""Generic interval operations with explicit genomic coordinate conventions."""

from __future__ import annotations

from collections.abc import Iterable

Interval = tuple[int, int]


def normalize_interval(start: int, end: int) -> Interval:
    """Return an ascending interval without changing its coordinate system.

    Args:
        start: Either interval endpoint.
        end: The other interval endpoint.

    Returns:
        ``(minimum_endpoint, maximum_endpoint)``.
    """
    return (start, end) if start <= end else (end, start)


def sort_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Normalize and deterministically sort intervals.

    Args:
        intervals: Intervals in one consistent coordinate convention.

    Returns:
        Normalized intervals sorted by start and then end.
    """
    return sorted(normalize_interval(*interval) for interval in intervals)


def overlap_length(first: Interval, second: Interval, inclusive: bool = True) -> int:
    """Calculate interval overlap length.

    Args:
        first: First normalized or unnormalized interval.
        second: Second normalized or unnormalized interval.
        inclusive: Treat endpoints as 1-based inclusive when true; otherwise
            treat intervals as 0-based half-open.

    Returns:
        Number of shared coordinate units.
    """
    first_start, first_end = normalize_interval(*first)
    second_start, second_end = normalize_interval(*second)
    adjustment = 1 if inclusive else 0
    return max(
        0,
        min(first_end, second_end) - max(first_start, second_start) + adjustment,
    )


def overlap_fraction(
    first: Interval,
    second: Interval,
    denominator: str = "shorter",
    inclusive: bool = True,
) -> float:
    """Calculate overlap divided by a selected interval length.

    Args:
        first: First interval.
        second: Second interval.
        denominator: One of ``shorter``, ``first``, ``second``, or ``union``.
        inclusive: Coordinate convention; see :func:`overlap_length`.

    Returns:
        Overlap fraction between zero and one.

    Raises:
        ValueError: If ``denominator`` is unsupported or an interval is empty.
    """
    adjustment = 1 if inclusive else 0
    first_start, first_end = normalize_interval(*first)
    second_start, second_end = normalize_interval(*second)
    first_length = first_end - first_start + adjustment
    second_length = second_end - second_start + adjustment
    shared = overlap_length(first, second, inclusive)
    choices = {
        "shorter": min(first_length, second_length),
        "first": first_length,
        "second": second_length,
        "union": first_length + second_length - shared,
    }
    if denominator not in choices:
        raise ValueError(f"Unsupported overlap denominator: {denominator}")
    if choices[denominator] <= 0:
        raise ValueError("Cannot calculate an overlap fraction for an empty interval")
    return shared / choices[denominator]


def interval_union(intervals: Iterable[Interval], inclusive: bool = True) -> list[Interval]:
    """Merge overlapping or touching intervals transitively.

    Args:
        intervals: Intervals using one consistent coordinate convention.
        inclusive: If true, adjacent 1-based inclusive intervals are merged.

    Returns:
        Sorted disjoint union intervals.
    """
    ordered = sort_intervals(intervals)
    merged: list[list[int]] = []
    adjacency = 1 if inclusive else 0
    for start, end in ordered:
        if merged and start <= merged[-1][1] + adjacency:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def contains(container: Interval, contained: Interval, inclusive: bool = True) -> bool:
    """Return whether one interval completely contains another.

    Args:
        container: Candidate outer interval.
        contained: Candidate inner interval.
        inclusive: Coordinate convention, included for API clarity.

    Returns:
        True when both inner endpoints lie inside the outer interval.
    """
    del inclusive
    outer_start, outer_end = normalize_interval(*container)
    inner_start, inner_end = normalize_interval(*contained)
    return outer_start <= inner_start and inner_end <= outer_end


def midpoint(interval: Interval) -> float:
    """Return the arithmetic midpoint of an interval's endpoints.

    Args:
        interval: Interval in either supported coordinate system.

    Returns:
        Floating-point midpoint coordinate.
    """
    start, end = normalize_interval(*interval)
    return (start + end) / 2


def half_open_to_inclusive(start: int, end: int) -> Interval:
    """Convert a 0-based half-open interval to 1-based inclusive coordinates.

    Args:
        start: Zero-based included start.
        end: Zero-based excluded end.

    Returns:
        One-based inclusive ``(start + 1, end)``.

    Raises:
        ValueError: If coordinates are negative or reversed.
    """
    if start < 0 or end < start:
        raise ValueError(f"Invalid 0-based half-open interval: {start}, {end}")
    return start + 1, end


def inclusive_to_half_open(start: int, end: int) -> Interval:
    """Convert a 1-based inclusive interval to 0-based half-open coordinates.

    Args:
        start: One-based included start.
        end: One-based included end.

    Returns:
        Zero-based half-open ``(start - 1, end)``.

    Raises:
        ValueError: If coordinates are below one or reversed.
    """
    if start < 1 or end < start:
        raise ValueError(f"Invalid 1-based inclusive interval: {start}, {end}")
    return start - 1, end
