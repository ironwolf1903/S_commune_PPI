"""Compact research diagnostics for BLAST, HMM assignment, and clustering."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .models import BlastMatch, CandidateProtein, ReferenceProtein


def save_figure(fig, stem: Path, config: dict) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for extension in config["formats"]:
        destination = stem.with_suffix(f".{extension}")
        descriptor, name = tempfile.mkstemp(
            prefix=f".{destination.stem}.", suffix=f".{extension}", dir=destination.parent
        )
        os.close(descriptor)
        temporary = Path(name)
        try:
            fig.savefig(temporary, dpi=config["dpi"], bbox_inches="tight")
            temporary.replace(destination)
            outputs.append(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return outputs


def _jitter(value: str) -> float:
    integer = int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16)
    return (integer / 0xFFFFFFFF - 0.5) * 0.34


def cleaned_blast_plot_rows(
    matches: Iterable[BlastMatch], candidates: Iterable[CandidateProtein],
) -> list[tuple[BlastMatch, CandidateProtein]]:
    """Remove self hits and collapse exact-sequence aliases within each query."""
    candidate_by_accession = {
        accession: candidate
        for candidate in candidates
        for accession in candidate.all_accessions
    }
    cleaned: dict[tuple[str, str], tuple[BlastMatch, CandidateProtein]] = {}
    for match in matches:
        candidate = candidate_by_accession.get(match.accession)
        if candidate is None:
            raise ValueError(f"No cleanup record for BLAST accession {match.accession}")
        if candidate.self_hit_reasons:
            continue
        key = (match.query_id, candidate.sequence_sha256)
        previous = cleaned.get(key)
        if previous is None or (
            match.evalue, -match.bit_score, -match.identity_percent, match.accession
        ) < (
            previous[0].evalue, -previous[0].bit_score,
            -previous[0].identity_percent, previous[0].accession,
        ):
            cleaned[key] = (match, candidate)
    return [cleaned[key] for key in sorted(cleaned)]


def plot_blast_overview(
    locus: str, matches: list[BlastMatch], references: list[ReferenceProtein],
    candidates: list[CandidateProtein], stem: Path, config: dict,
) -> list[Path]:
    query_ids = [item.query_id for item in references]
    query_index = {query: index for index, query in enumerate(query_ids)}
    plot_rows = cleaned_blast_plot_rows(matches, candidates)
    height = max(5.5, 0.38 * len(query_ids))
    fig, axes = plt.subplots(1, 2, figsize=(17, height), sharey=True, layout="constrained")
    score_metric = config["score_metric"]
    y_values = [
        query_index[match.query_id] + _jitter(candidate.sequence_sha256)
        for match, candidate in plot_rows
    ]
    coverages = [
        min(match.query_coverage_percent, match.subject_coverage_percent)
        for match, _ in plot_rows
    ]
    scores = [
        match.bit_score
        if score_metric == "bit_score"
        else -math.log10(max(match.evalue, 1e-300))
        for match, _ in plot_rows
    ]
    shared = [candidate.query_count > 1 for _, candidate in plot_rows]
    for is_shared, marker in ((False, "o"), (True, "D")):
        selected = [index for index, value in enumerate(shared) if value == is_shared]
        scatter_options = {
            "c": [coverages[index] for index in selected],
            "cmap": "viridis", "vmin": 0, "vmax": 100,
            "s": 22 if is_shared else 18, "alpha": 0.75,
            "edgecolors": "#333333", "linewidths": 0.45,
            "marker": marker, "rasterized": True,
        }
        axes[0].scatter(
            [scores[index] for index in selected],
            [y_values[index] for index in selected], **scatter_options,
        )
        axes[1].scatter(
            [plot_rows[index][0].identity_percent for index in selected],
            [y_values[index] for index in selected], **scatter_options,
        )
    axes[0].set_yticks(np.arange(len(query_ids)), query_ids, fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Bit score" if score_metric == "bit_score" else "−log10(E-value)")
    axes[1].set_xlabel("Identity (%)")
    axes[1].set_xlim(0, 101)
    axes[0].set_ylabel("Reference query")
    for axis in axes:
        axis.grid(axis="y", color="#dddddd", linewidth=0.5)
    scalar = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 100))
    fig.colorbar(scalar, ax=axes, label="Minimum query/subject coverage (%)", shrink=0.8)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="None", markerfacecolor="#777777",
                   markeredgecolor="#333333", label="Hit from one reference query"),
            Line2D([], [], marker="D", linestyle="None", markerfacecolor="#777777",
                   markeredgecolor="#333333", label="Hit shared by ≥2 reference queries"),
        ],
        loc="outside upper right", title="Exact-sequence group",
    )
    fig.suptitle(
        f"{locus}: cleaned NCBI nr BLASTP hits\n"
        "reference/self hits removed; exact sequences deduplicated within each query"
    )
    return save_figure(fig, stem, config)


def plot_hd_assignment_pies(
    by_locus: dict[str, list[CandidateProtein]], stem: Path, config: dict,
) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    colors = {"HD1": "#d95f02", "HD2": "#1b9e77", "HD_unk": "#9e9e9e"}
    for axis, locus in zip(axes, ("mat_Aa", "mat_Ab")):
        counts = Counter(item.hd_assignment for item in by_locus[locus])
        labels = [label for label in ("HD1", "HD2", "HD_unk") if counts[label]]
        if labels:
            axis.pie(
                [counts[label] for label in labels], labels=labels,
                autopct=lambda value: f"{value:.1f}%", colors=[colors[label] for label in labels],
                startangle=90,
            )
        else:
            axis.text(0.5, 0.5, "No filtered proteins", ha="center", va="center")
        axis.set_title(f"{locus} ({sum(counts.values())} proteins)")
    fig.suptitle("Full-length HMM assignment")
    return save_figure(fig, stem, config)


def plot_cluster_diagnostics(
    cluster_rows: list[dict[str, object]], stem: Path, config: dict,
) -> list[Path]:
    clusters: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in cluster_rows:
        clusters[(str(row["locus"]), str(row["cluster_id"]))].append(row)
    ordered = sorted(
        clusters,
        key=lambda key: (-sum(row["member_type"] == "candidate" for row in clusters[key]), key),
    )[:60]
    labels = [f"{locus.replace('mat_', '')}:{cluster}" for locus, cluster in ordered]
    candidate_counts = [sum(row["member_type"] == "candidate" for row in clusters[key]) for key in ordered]
    reference_counts = [sum(row["member_type"] == "reference" for row in clusters[key]) for key in ordered]
    height = max(6, len(ordered) * 0.24)
    fig, axes = plt.subplots(1, 2, figsize=(16, height), sharey=True, layout="constrained")
    y = np.arange(len(ordered))
    axes[0].barh(y, candidate_counts, color="#4c78a8", label="candidate")
    axes[0].barh(y, reference_counts, left=candidate_counts, color="#f2a541", label="reference anchor")
    axes[0].set_yticks(y, labels, fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Cluster members")
    axes[0].legend()
    genes = list("YZQRSTUV")
    matrix = np.zeros((len(ordered), len(genes)))
    for row_index, key in enumerate(ordered):
        for row in clusters[key]:
            if row["member_type"] == "reference" and row["gene_label"] in genes:
                matrix[row_index, genes.index(str(row["gene_label"]))] += 1
    image = axes[1].imshow(matrix, aspect="auto", interpolation="nearest", cmap="magma")
    axes[1].set_xticks(np.arange(len(genes)), genes)
    axes[1].set_xlabel("Curated anchor gene")
    axes[1].set_title("Anchor composition")
    fig.colorbar(image, ax=axes[1], label="Reference count", shrink=0.7)
    fig.suptitle("MMseqs clusters (up to 60 clusters with most candidates)")
    return save_figure(fig, stem, config)


def plot_cross_locus_overlap(
    aa: list[CandidateProtein], ab: list[CandidateProtein], stem: Path, config: dict,
) -> list[Path]:
    aa_hashes = {item.sequence_sha256 for item in aa}
    ab_hashes = {item.sequence_sha256 for item in ab}
    shared = aa_hashes & ab_hashes
    counts = [len(aa_hashes - shared), len(ab_hashes - shared), len(shared)]
    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    bars = axis.bar(["Aa only", "Ab only", "Exact sequence\nin both"], counts,
                    color=["#e69f00", "#56b4e9", "#8b6bb1"])
    axis.bar_label(bars)
    axis.set_ylabel("Deduplicated proteins")
    axis.set_title("Cross-check of Aa and Ab BLAST-derived candidates")
    return save_figure(fig, stem, config)
