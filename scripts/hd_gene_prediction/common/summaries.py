"""Deterministic aggregation helpers for sample- and contig-level reports."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence


def semicolon_join(values: Iterable[str]) -> str:
    """Return a deterministic semicolon-separated set of nonempty IDs.

    Args:
        values: Identifier values.

    Returns:
        Sorted unique identifiers joined by semicolons.
    """
    return ";".join(sorted({str(value) for value in values if str(value)}))


def count_by_locus(rows: Iterable[Mapping[str, Any]], locus: str) -> int:
    """Count rows belonging to an exact locus.

    Args:
        rows: Row mappings containing ``locus``.
        locus: Exact locus label.

    Returns:
        Number of matching rows.
    """
    return sum(row.get("locus") == locus for row in rows)


def group_by_sample(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    """Group rows by exact upstream sample label deterministically.

    Args:
        rows: Row mappings containing ``sample``.

    Returns:
        Lexicographically keyed sample groups.

    Raises:
        ValueError: If a row lacks a sample label.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        sample = str(row.get("sample", ""))
        if not sample:
            raise ValueError("Summary row lacks an explicit sample")
        grouped[sample].append(row)
    return {sample: grouped[sample] for sample in sorted(grouped)}


def difference(final_count: int, source_count: int) -> int:
    """Calculate a signed audit-count difference.

    Args:
        final_count: Downstream count.
        source_count: Upstream comparison count.

    Returns:
        ``final_count - source_count``.
    """
    return int(final_count) - int(source_count)


def sorted_rows(
    rows: Sequence[dict[str, Any]], keys: Sequence[str]
) -> list[dict[str, Any]]:
    """Sort table rows deterministically by named columns.

    Args:
        rows: Input row mappings.
        keys: Ordered sort columns.

    Returns:
        New sorted list.
    """
    return sorted(rows, key=lambda row: tuple(str(row.get(key, "")) for key in keys))
