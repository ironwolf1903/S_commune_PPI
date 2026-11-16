"""Build and plot candidate-level Stage-03 evidence quality summaries."""

from __future__ import annotations

import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


CANDIDATE_EVIDENCE_QC_COLUMNS = (
    "sample", "locus", "contig", "record_key", "candidate_id",
    "neighborhood_id", "strand", "all_parent_count", "selected_parent_count",
    "selection_mode", "selection_bin", "selection_parent_limit",
    "best_parent_identity", "best_parent_query_coverage",
    "all_identity_mean", "all_identity_median", "all_query_coverage_mean",
    "all_query_coverage_median", "selected_identity_mean",
    "selected_identity_median", "selected_query_coverage_mean",
    "selected_query_coverage_median", "all_frameshift_free_count",
    "all_frameshift_free_fraction", "selected_frameshift_free_count",
    "selected_frameshift_free_fraction", "all_internal_stop_free_count",
    "all_internal_stop_free_fraction", "selected_internal_stop_free_count",
    "selected_internal_stop_free_fraction", "selected_parents_with_introns",
    "selected_intron_hint_instances", "emitted_intron_hint_count",
    "distinct_selected_introns", "multi_parent_supported_intron_instances",
    "singleton_intron_instances", "multi_parent_intron_support_fraction",
    "distinct_splice_chain_count", "modal_splice_chain_parent_count",
    "modal_splice_chain_fraction", "identical_splice_chains",
    "splice_chain_status",
)

LOCUS_EVIDENCE_SUMMARY_COLUMNS = (
    "locus", "candidate_count", "all_parent_count", "selected_parent_count",
    "all_frameshift_free_count", "all_frameshift_free_fraction",
    "selected_frameshift_free_count", "selected_frameshift_free_fraction",
    "all_internal_stop_free_count", "all_internal_stop_free_fraction",
    "selected_internal_stop_free_count", "selected_internal_stop_free_fraction",
    "candidates_with_selected_introns", "identical_splice_chain_candidates",
    "identical_splice_chain_fraction", "candidates_with_singleton_introns",
    "selected_intron_hint_instances", "emitted_intron_hint_count",
    "multi_parent_supported_intron_instances", "singleton_intron_instances",
    "multi_parent_intron_support_fraction",
)

LOCUS_COLORS = {"mat_Aa": "#0072B2", "mat_Ab": "#D55E00"}
STATUS_COLORS = {
    "identical": "#009E73",
    "shared_with_variation": "#E69F00",
    "no_shared_junction": "#D55E00",
    "single_parent": "#CC79A7",
    "intronless": "#999999",
}


def _numeric(values: Iterable[Any]) -> list[float]:
    """Return finite numeric values while accepting TSV-style empty cells."""

    parsed: list[float] = []
    for value in values:
        if value in {None, ""}:
            continue
        number = float(value)
        if math.isfinite(number):
            parsed.append(number)
    return parsed


def _mean(values: Iterable[Any]) -> float | str:
    numbers = _numeric(values)
    return statistics.fmean(numbers) if numbers else ""


def _median(values: Iterable[Any]) -> float | str:
    numbers = _numeric(values)
    return statistics.median(numbers) if numbers else ""


def _fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _splice_chain(cds_intervals: str) -> tuple[tuple[int, int], ...]:
    """Convert one-based inclusive CDS blocks into exact intron intervals."""

    blocks: list[tuple[int, int]] = []
    for token in filter(None, str(cds_intervals).split(",")):
        try:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid CDS interval token: {token!r}") from exc
        if start < 1 or end < start:
            raise ValueError(f"Invalid CDS interval: {token!r}")
        blocks.append((start, end))
    blocks.sort()
    for left, right in zip(blocks, blocks[1:]):
        if right[0] <= left[1]:
            raise ValueError(
                f"Overlapping or unordered CDS intervals: {left}, {right}"
            )
    return tuple(
        (left[1] + 1, right[0] - 1)
        for left, right in zip(blocks, blocks[1:])
        if left[1] + 1 <= right[0] - 1
    )


def _splice_status(chains: Sequence[tuple[tuple[int, int], ...]]) -> str:
    if not any(chains):
        return "intronless"
    if len(chains) == 1:
        return "single_parent"
    if len(set(chains)) == 1:
        return "identical"
    junction_counts = Counter(junction for chain in chains for junction in set(chain))
    if any(count >= 2 for count in junction_counts.values()):
        return "shared_with_variation"
    return "no_shared_junction"


def build_candidate_evidence_rows(
    candidate_metadata: Sequence[Mapping[str, Any]],
    alignment_rankings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize all and selected parent evidence for every candidate."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in alignment_rankings:
        grouped[str(row["candidate_id"])].append(row)
    output: list[dict[str, Any]] = []
    for candidate in sorted(
        candidate_metadata,
        key=lambda row: (
            str(row["sample"]), str(row["locus"]), str(row["record_key"]),
            str(row["candidate_id"]),
        ),
    ):
        candidate_id = str(candidate["candidate_id"])
        all_rows = sorted(
            grouped.get(candidate_id, []), key=lambda row: int(row["rank"])
        )
        if not all_rows:
            raise ValueError(f"{candidate_id}: candidate has no ranking rows")
        selected = [
            row for row in all_rows
            if str(row["selected_for_hints"]).lower() == "true"
        ]
        if not selected:
            raise ValueError(f"{candidate_id}: candidate has no selected parents")
        best = all_rows[0]
        all_count, selected_count = len(all_rows), len(selected)
        all_clean = sum(int(row["frameshifts"]) == 0 for row in all_rows)
        selected_clean = sum(int(row["frameshifts"]) == 0 for row in selected)
        all_stop_free = sum(int(row["internal_stops"]) == 0 for row in all_rows)
        selected_stop_free = sum(
            int(row["internal_stops"]) == 0 for row in selected
        )
        chains = [_splice_chain(str(row["cds_intervals"])) for row in selected]
        junction_counts = Counter(
            junction for chain in chains for junction in set(chain)
        )
        intron_instances = sum(len(chain) for chain in chains)
        supported_instances = sum(
            count for count in junction_counts.values() if count >= 2
        )
        singleton_instances = sum(
            count for count in junction_counts.values() if count == 1
        )
        chain_counts = Counter(chains)
        modal_count = max(chain_counts.values(), default=0)
        status = _splice_status(chains)
        output.append({
            "sample": candidate["sample"],
            "locus": candidate["locus"],
            "contig": candidate["contig"],
            "record_key": candidate["record_key"],
            "candidate_id": candidate_id,
            "neighborhood_id": candidate["neighborhood_id"],
            "strand": candidate["strand"],
            "all_parent_count": all_count,
            "selected_parent_count": selected_count,
            "selection_mode": best["selection_mode"],
            "selection_bin": best["selection_bin"],
            "selection_parent_limit": best["selection_parent_limit"],
            "best_parent_identity": best["identity"],
            "best_parent_query_coverage": best["query_coverage"],
            "all_identity_mean": _mean(row["identity"] for row in all_rows),
            "all_identity_median": _median(row["identity"] for row in all_rows),
            "all_query_coverage_mean": _mean(
                row["query_coverage"] for row in all_rows
            ),
            "all_query_coverage_median": _median(
                row["query_coverage"] for row in all_rows
            ),
            "selected_identity_mean": _mean(row["identity"] for row in selected),
            "selected_identity_median": _median(
                row["identity"] for row in selected
            ),
            "selected_query_coverage_mean": _mean(
                row["query_coverage"] for row in selected
            ),
            "selected_query_coverage_median": _median(
                row["query_coverage"] for row in selected
            ),
            "all_frameshift_free_count": all_clean,
            "all_frameshift_free_fraction": _fraction(all_clean, all_count),
            "selected_frameshift_free_count": selected_clean,
            "selected_frameshift_free_fraction": _fraction(
                selected_clean, selected_count
            ),
            "all_internal_stop_free_count": all_stop_free,
            "all_internal_stop_free_fraction": _fraction(
                all_stop_free, all_count
            ),
            "selected_internal_stop_free_count": selected_stop_free,
            "selected_internal_stop_free_fraction": _fraction(
                selected_stop_free, selected_count
            ),
            "selected_parents_with_introns": sum(bool(chain) for chain in chains),
            "selected_intron_hint_instances": intron_instances,
            "emitted_intron_hint_count": sum(
                int(row["emitted_intron_hints"]) for row in selected
            ),
            "distinct_selected_introns": len(junction_counts),
            "multi_parent_supported_intron_instances": supported_instances,
            "singleton_intron_instances": singleton_instances,
            "multi_parent_intron_support_fraction": _fraction(
                supported_instances, intron_instances
            ),
            "distinct_splice_chain_count": len(chain_counts),
            "modal_splice_chain_parent_count": modal_count,
            "modal_splice_chain_fraction": _fraction(modal_count, selected_count),
            "identical_splice_chains": str(status == "identical").lower(),
            "splice_chain_status": status,
        })
    return output


def build_locus_evidence_summary(
    candidate_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate candidate evidence by inferred sublocus and overall."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        grouped[str(row["locus"])].append(row)
        grouped["all"].append(row)
    output: list[dict[str, Any]] = []
    for locus in [key for key in ("mat_Aa", "mat_Ab", "all") if key in grouped]:
        rows = grouped[locus]
        all_parents = sum(int(row["all_parent_count"]) for row in rows)
        selected_parents = sum(int(row["selected_parent_count"]) for row in rows)
        all_clean = sum(int(row["all_frameshift_free_count"]) for row in rows)
        selected_clean = sum(
            int(row["selected_frameshift_free_count"]) for row in rows
        )
        all_stop_free = sum(
            int(row["all_internal_stop_free_count"]) for row in rows
        )
        selected_stop_free = sum(
            int(row["selected_internal_stop_free_count"]) for row in rows
        )
        intron_instances = sum(
            int(row["selected_intron_hint_instances"]) for row in rows
        )
        supported = sum(
            int(row["multi_parent_supported_intron_instances"]) for row in rows
        )
        singletons = sum(int(row["singleton_intron_instances"]) for row in rows)
        identical = sum(row["identical_splice_chains"] == "true" for row in rows)
        output.append({
            "locus": locus,
            "candidate_count": len(rows),
            "all_parent_count": all_parents,
            "selected_parent_count": selected_parents,
            "all_frameshift_free_count": all_clean,
            "all_frameshift_free_fraction": _fraction(all_clean, all_parents),
            "selected_frameshift_free_count": selected_clean,
            "selected_frameshift_free_fraction": _fraction(
                selected_clean, selected_parents
            ),
            "all_internal_stop_free_count": all_stop_free,
            "all_internal_stop_free_fraction": _fraction(
                all_stop_free, all_parents
            ),
            "selected_internal_stop_free_count": selected_stop_free,
            "selected_internal_stop_free_fraction": _fraction(
                selected_stop_free, selected_parents
            ),
            "candidates_with_selected_introns": sum(
                int(row["selected_intron_hint_instances"]) > 0 for row in rows
            ),
            "identical_splice_chain_candidates": identical,
            "identical_splice_chain_fraction": _fraction(identical, len(rows)),
            "candidates_with_singleton_introns": sum(
                int(row["singleton_intron_instances"]) > 0 for row in rows
            ),
            "selected_intron_hint_instances": intron_instances,
            "emitted_intron_hint_count": sum(
                int(row["emitted_intron_hint_count"]) for row in rows
            ),
            "multi_parent_supported_intron_instances": supported,
            "singleton_intron_instances": singletons,
            "multi_parent_intron_support_fraction": _fraction(
                supported, intron_instances
            ),
        })
    return output


def _save_figure(figure: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.png")
    try:
        figure.savefig(temporary, format="png", dpi=180, bbox_inches="tight")
        os.replace(temporary, path)
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return path


def plot_candidate_evidence_qc(
    candidate_rows: Sequence[Mapping[str, Any]], directory: Path,
) -> list[Path]:
    """Write identity/coverage, parent-count, and splice-consensus PNGs."""

    if not candidate_rows:
        return []
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    directory.mkdir(parents=True, exist_ok=True)
    loci = [locus for locus in ("mat_Aa", "mat_Ab") if any(
        row["locus"] == locus for row in candidate_rows
    )]
    paths: list[Path] = []

    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]}
    )
    identity_distributions: list[list[float]] = []
    coverage_distributions: list[list[float]] = []
    identity_labels: list[str] = []
    coverage_labels: list[str] = []
    distribution_colors: list[str] = []
    for locus in loci:
        rows = [row for row in candidate_rows if row["locus"] == locus]
        plottable = [
            row for row in rows
            if row["all_identity_median"] not in {None, ""}
            and row["all_query_coverage_median"] not in {None, ""}
        ]
        identity = [float(row["all_identity_median"]) for row in plottable]
        coverage = [
            float(row["all_query_coverage_median"])
            for row in rows
            if row["all_query_coverage_median"] not in {None, ""}
        ]
        scatter_coverage = [
            float(row["all_query_coverage_median"]) for row in plottable
        ]
        sizes = [
            24 + 11 * math.sqrt(int(row["all_parent_count"]))
            for row in plottable
        ]
        axes[0].scatter(
            identity, scatter_coverage, s=sizes, color=LOCUS_COLORS[locus],
            alpha=.58, edgecolors="white", linewidths=.45,
            label=f"{locus} (n={len(plottable)})",
        )
        shifted = [
            row for row in plottable
            if float(row["all_frameshift_free_fraction"]) < 1
        ]
        if shifted:
            axes[0].scatter(
                [float(row["all_identity_median"]) for row in shifted],
                [float(row["all_query_coverage_median"]) for row in shifted],
                marker="x", s=42, color="#111111", linewidths=1.0,
            )
        identity_distributions.append(identity)
        coverage_distributions.append(coverage)
        identity_labels.append(f"{locus} (n={len(identity)})")
        coverage_labels.append(f"{locus} (n={len(coverage)})")
        distribution_colors.append(LOCUS_COLORS[locus])
    axes[1].hist(
        identity_distributions, bins=20, range=(0, 1), histtype="bar",
        color=distribution_colors, label=identity_labels, rwidth=.92,
        edgecolor="white", linewidth=.55, alpha=.92,
    )
    axes[2].hist(
        coverage_distributions, bins=20, range=(0, 1), histtype="bar",
        color=distribution_colors, label=coverage_labels, rwidth=.92,
        edgecolor="white", linewidth=.55, alpha=.92,
    )
    axes[0].set(
        xlabel="Median identity across all candidate hits",
        ylabel="Median query coverage across all candidate hits",
        xlim=(0, 1.01), ylim=(0, 1.01),
    )
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(xlabel="Candidate median identity", ylabel="Candidates", xlim=(0, 1))
    axes[2].set(xlabel="Candidate median query coverage", ylabel="Candidates", xlim=(0, 1))
    for axis in axes:
        axis.grid(alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[2].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"Per-candidate Miniprot identity and coverage (n={len(candidate_rows)})\n"
        "Point area scales with all parent evidence; × marks any frameshifted hit"
    )
    figure.tight_layout()
    paths.append(_save_figure(figure, directory / "candidate_identity_coverage.png"))

    adaptive_rows = [
        row for row in candidate_rows
        if row["best_parent_identity"] not in {None, ""}
        and row["best_parent_query_coverage"] not in {None, ""}
    ]
    if adaptive_rows:
        from matplotlib.colors import BoundaryNorm

        figure, axes = plt.subplots(
            1, 2, figsize=(13.5, 5.2),
            gridspec_kw={"width_ratios": [1.05, 1.35]},
        )
        maximum_selected = max(
            int(row["selected_parent_count"]) for row in adaptive_rows
        )
        color_map = plt.get_cmap("viridis", maximum_selected)
        color_norm = BoundaryNorm(
            [value + .5 for value in range(maximum_selected + 1)],
            color_map.N,
        )
        mappable = None
        markers = {"mat_Aa": "o", "mat_Ab": "^"}
        for locus in loci:
            rows = [row for row in adaptive_rows if row["locus"] == locus]
            if not rows:
                continue
            mappable = axes[0].scatter(
                [float(row["best_parent_identity"]) for row in rows],
                [float(row["best_parent_query_coverage"]) for row in rows],
                c=[int(row["selected_parent_count"]) for row in rows],
                cmap=color_map, norm=color_norm, marker=markers[locus],
                s=48, alpha=.72, edgecolors="#222222", linewidths=.35,
                label=f"{locus} (n={len(rows)})",
            )
        axes[0].set(
            xlabel="Best-ranked parent identity",
            ylabel="Best-ranked parent query coverage",
            xlim=(0, 1.01), ylim=(0, 1.01),
            title=f"Adaptive selector inputs (n={len(adaptive_rows)})",
        )
        axes[0].xaxis.set_major_formatter(PercentFormatter(1.0))
        axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[0].legend(frameon=False, fontsize=8)
        if mappable is not None:
            color_bar = figure.colorbar(
                mappable, ax=axes[0],
                ticks=range(1, maximum_selected + 1), pad=.02,
            )
            color_bar.set_label("Selected parent alignments")

        bins = sorted(
            {str(row["selection_bin"]) for row in candidate_rows},
            key=lambda name: (
                min(
                    int(row["selection_parent_limit"])
                    for row in candidate_rows
                    if str(row["selection_bin"]) == name
                ),
                name,
            ),
        )
        positions = list(range(len(bins)))
        width = .8 / max(1, len(loci))
        for locus_index, locus in enumerate(loci):
            rows = [row for row in candidate_rows if row["locus"] == locus]
            counts = [
                sum(str(row["selection_bin"]) == bin_name for row in rows)
                for bin_name in bins
            ]
            offsets = [
                position - .4 + width / 2 + locus_index * width
                for position in positions
            ]
            bars = axes[1].bar(
                offsets, counts, width=width, color=LOCUS_COLORS[locus],
                edgecolor="white", linewidth=.6,
                label=f"{locus} (n={len(rows)})",
            )
            axes[1].bar_label(bars, labels=[str(value) if value else "" for value in counts],
                              padding=2, fontsize=7)
        axes[1].set_xticks(positions, bins, rotation=25, ha="right")
        axes[1].set(
            xlabel="Applied identity/coverage selection bin",
            ylabel="Candidates",
            title=f"Adaptive-bin assignments (n={len(candidate_rows)})",
        )
        axes[1].legend(frameon=False, fontsize=8)
        for axis in axes:
            axis.grid(alpha=.18)
            axis.spines[["top", "right"]].set_visible(False)
        figure.suptitle(
            "Adaptive protein-hint selection\n"
            "Higher-quality best hits intentionally require fewer parent alignments"
        )
        figure.tight_layout()
        paths.append(_save_figure(
            figure, directory / "adaptive_hint_selection.png"
        ))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    maximum_all = max(int(row["all_parent_count"]) for row in candidate_rows)
    maximum_selected = max(int(row["selected_parent_count"]) for row in candidate_rows)
    rows_by_locus = [
        [row for row in candidate_rows if row["locus"] == locus]
        for locus in loci
    ]
    labels = [
        f"{locus} (n={len(rows)})"
        for locus, rows in zip(loci, rows_by_locus)
    ]
    colors = [LOCUS_COLORS[locus] for locus in loci]
    axes[0].hist(
        [[int(row["all_parent_count"]) for row in rows]
         for rows in rows_by_locus],
        bins=range(0, maximum_all + 2), histtype="bar", rwidth=.92,
        color=colors, label=labels, edgecolor="white", linewidth=.6,
        alpha=.94,
    )
    axes[1].hist(
        [[int(row["selected_parent_count"]) for row in rows]
         for rows in rows_by_locus],
        bins=range(0, maximum_selected + 2), histtype="bar", rwidth=.92,
        color=colors, label=labels, edgecolor="white", linewidth=.6,
        alpha=.94,
    )
    axes[0].set(xlabel="All passing parent alignments per candidate", ylabel="Candidates")
    axes[1].set(xlabel="Top-N parents selected for hints", ylabel="Candidates")
    for axis in axes:
        axis.grid(alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    figure.suptitle(
        f"Per-candidate parent-evidence counts (n={len(candidate_rows)})"
    )
    figure.tight_layout()
    paths.append(_save_figure(figure, directory / "parent_evidence_counts.png"))

    statuses = tuple(STATUS_COLORS)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    bottoms = [0] * len(loci)
    for status in statuses:
        values = [sum(
            row["locus"] == locus and row["splice_chain_status"] == status
            for row in candidate_rows
        ) for locus in loci]
        axes[0].bar(
            loci, values, bottom=bottoms, color=STATUS_COLORS[status],
            edgecolor="white", linewidth=.6, label=status.replace("_", " "),
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    axes[0].set(
        ylabel="Candidates",
        title=f"Whole-chain concordance (n={len(candidate_rows)})",
    )
    axes[0].legend(frameon=False, fontsize=8)
    junction_distributions: list[list[float]] = []
    junction_labels: list[str] = []
    for locus in loci:
        values = [
            float(row["multi_parent_intron_support_fraction"])
            for row in candidate_rows
            if row["locus"] == locus
            and int(row["selected_parent_count"]) >= 2
            and int(row["selected_intron_hint_instances"]) > 0
        ]
        junction_distributions.append(values)
        junction_labels.append(f"{locus} (n={len(values)})")
    axes[1].hist(
        junction_distributions, bins=20, range=(0, 1), histtype="bar",
        color=[LOCUS_COLORS[locus] for locus in loci],
        label=junction_labels, rwidth=.92, edgecolor="white",
        linewidth=.55, alpha=.92,
    )
    axes[1].set(
        xlabel="Exact intron-hint instances supported by ≥2 selected parents",
        ylabel="Candidates", xlim=(0, 1),
        title="Junction-level concordance\n"
        "(intron-bearing candidates with ≥2 selected parents)",
    )
    axes[1].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        f"Selected-parent splice-chain evidence (n={len(candidate_rows)})"
    )
    figure.tight_layout()
    paths.append(_save_figure(figure, directory / "splice_chain_concordance.png"))
    return paths


__all__ = [
    "CANDIDATE_EVIDENCE_QC_COLUMNS",
    "LOCUS_EVIDENCE_SUMMARY_COLUMNS",
    "build_candidate_evidence_rows",
    "build_locus_evidence_summary",
    "plot_candidate_evidence_qc",
]
