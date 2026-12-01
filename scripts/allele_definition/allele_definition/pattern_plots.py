"""Circular allele-pattern geometry and similarity ordering.

The chord diagram deliberately keeps every gene node on one annular track.
All relationships are routed into the circle, so links cannot cut through a
second radial row of gene boxes.  One outer radial bar per gene encodes that
gene's chord connectivity (incident shared-cluster relationships).
"""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from allele_definition.common import AlleleDefinitionError, natural_key, output_path


HD_COLORS = {"HD1": "#2563EB", "HD2": "#EA580C"}
EDGE_COLORS = {"HD1": "#93C5FD", "HD2": "#FDBA74"}


def _allele_components(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, set[str]]]:
    components: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"HD1": set(), "HD2": set()}
    )
    for row in rows:
        components[row["assigned_allele"]][row["hd_type"]].add(row["cluster_label"])
    return dict(components)


def _set_jaccard(left: set[str], right: set[str]) -> float | None:
    union = left | right
    return len(left & right) / len(union) if union else None


def _balanced_jaccard(
    left: dict[str, set[str]], right: dict[str, set[str]],
) -> float:
    """Average HD1 and HD2 Jaccard so neither family dominates by copy count."""
    values = [
        value
        for hd_type in ("HD1", "HD2")
        if (value := _set_jaccard(left[hd_type], right[hd_type])) is not None
    ]
    return sum(values) / len(values) if values else 1.0


def _circular_allele_order(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Order patterns by a Christofides cycle on balanced-Jaccard distance."""
    import networkx as nx

    components = _allele_components(rows)
    alleles = sorted(components, key=natural_key)
    if len(alleles) <= 2:
        return alleles
    graph = nx.Graph()
    graph.add_nodes_from(alleles)
    for left, right in itertools.combinations(alleles, 2):
        graph.add_edge(
            left, right,
            weight=1.0 - _balanced_jaccard(components[left], components[right]),
        )
    route = nx.approximation.traveling_salesman_problem(
        graph, cycle=True, method=nx.approximation.christofides, weight="weight"
    )
    if route and route[-1] == route[0]:
        route = route[:-1]
    if len(route) != len(alleles) or set(route) != set(alleles):
        raise AlleleDefinitionError("Christofides ordering did not visit every allele once")
    preferred = next(
        (allele for allele in ("Aa1", "Ab1") if allele in components),
        min(route, key=natural_key),
    )
    pivot = route.index(preferred)
    route = route[pivot:] + route[:pivot]
    reverse = [route[0], *reversed(route[1:])]
    return reverse if natural_key(reverse[1]) < natural_key(route[1]) else route


def _upright_tangential_rotation(angle: float) -> float:
    """Return quarter-aware tangential text rotation without inverted labels."""
    degrees = math.degrees(angle) % 360.0
    if degrees < 90.0:
        return degrees - 90.0       # upper-right: lean right
    if degrees < 180.0:
        return degrees - 90.0       # upper-left: lean left
    if degrees < 270.0:
        return degrees - 270.0      # lower-left: lean right
    return degrees - 270.0          # lower-right: lean left


def _short_allele_label(allele: str) -> str:
    """Compact plot-only novel names, for example AbNOVEL004 -> AbN4."""
    match = re.fullmatch(r"(Aa|Ab)NOVEL0*(\d+)", allele, flags=re.IGNORECASE)
    if not match:
        return allele
    locus = "Aa" if match.group(1).lower() == "aa" else "Ab"
    return f"{locus}N{int(match.group(2))}"


def _annular_wedge(
    axis: Any, angle: float, angular_width: float, inner: float, height: float,
    facecolor: str, edgecolor: str = "#111827", linewidth: float = 0.55,
    zorder: int = 4,
) -> None:
    from matplotlib.patches import Wedge

    half_width = math.degrees(angular_width) / 2.0
    centre = math.degrees(angle)
    axis.add_patch(Wedge(
        (0.0, 0.0), inner + height, centre - half_width, centre + half_width,
        width=height, facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, zorder=zorder,
    ))


def _draw_tapered_chord(
    axis: Any, start: tuple[float, float], end: tuple[float, float],
    color: str, pattern_config: dict[str, Any],
) -> None:
    """Draw one opaque cubic chord, thick at nodes and fine in the centre."""
    import numpy as np
    from matplotlib.collections import LineCollection

    count = int(pattern_config["edge_curve_segments"])
    pull = float(pattern_config["edge_inward_pull"])
    p0 = np.asarray(start, dtype=float)
    p3 = np.asarray(end, dtype=float)
    p1 = p0 * pull
    p2 = p3 * pull
    t = np.linspace(0.0, 1.0, count + 1)
    points = (
        ((1 - t) ** 3)[:, None] * p0
        + (3 * (1 - t) ** 2 * t)[:, None] * p1
        + (3 * (1 - t) * t ** 2)[:, None] * p2
        + (t ** 3)[:, None] * p3
    )
    progress = (t[:-1] + t[1:]) / 2.0
    endpoint = float(pattern_config["edge_linewidth"])
    middle = float(pattern_config["edge_midpoint_linewidth"])
    widths = middle + (endpoint - middle) * abs(2 * progress - 1) ** 1.35
    segments = np.stack((points[:-1], points[1:]), axis=1)
    axis.add_collection(LineCollection(
        segments, colors=[color], linewidths=widths,
        alpha=float(pattern_config["edge_alpha"]), capstyle="round",
        joinstyle="round", zorder=1,
    ))


def _display_edges(
    rows: Sequence[dict[str, Any]], edges: Sequence[dict[str, Any]],
    mode: str, angle_by_gene: dict[tuple[str, str], float],
) -> list[dict[str, Any]]:
    if mode == "all_pairs":
        return list(edges)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["hd_type"], row["cluster_label"])].append(row)
    displayed: list[dict[str, Any]] = []
    for (hd_type, cluster), members in sorted(grouped.items()):
        members = sorted(
            members,
            key=lambda row: (
                -angle_by_gene[(row["assigned_allele"], row["numbered_hd_gene"])],
                natural_key(row["assigned_allele"]),
                natural_key(row["numbered_hd_gene"]),
            ),
        )
        for left, right in zip(members, members[1:]):
            if left["assigned_allele"] == right["assigned_allele"]:
                continue
            displayed.append({
                "hd_type": hd_type,
                "cluster_label": cluster,
                "allele_a": left["assigned_allele"],
                "gene_a": left["numbered_hd_gene"],
                "allele_b": right["assigned_allele"],
                "gene_b": right["numbered_hd_gene"],
            })
    return displayed


def render_cluster_sharing_circle(
    pattern_rows: Sequence[dict[str, Any]], edge_rows: Sequence[dict[str, Any]],
    output_dir: Path, formats: Sequence[str], config: dict[str, Any],
) -> None:
    """Render a single-track chord diagram with exhaustive auditable links."""
    if not config["pattern_plot"]["enabled"]:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plot_config = config["pattern_plot"]
    for sublocus in plot_config["subloci"]:
        if sublocus not in config["inputs"]["subloci"]:
            continue
        rows = [row for row in pattern_rows if row["sublocus"] == sublocus]
        edges = [row for row in edge_rows if row["sublocus"] == sublocus]
        alleles = _circular_allele_order(rows)
        rows_by_allele: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            rows_by_allele[row["assigned_allele"]].append(row)
        connectivity: dict[tuple[str, str], int] = defaultdict(int)
        for row in edges:
            connectivity[(row["allele_a"], row["gene_a"])] += 1
            connectivity[(row["allele_b"], row["gene_b"])] += 1

        size = min(25.0, max(14.0, 9.0 + 0.31 * len(alleles)))
        figure, axis = plt.subplots(figsize=(size, size), constrained_layout=True)
        axis.set_aspect("equal")
        axis.axis("off")
        if not alleles:
            axis.text(.5, .5, "No assigned allele patterns", ha="center", va="center",
                      transform=axis.transAxes, color="#6B7280")
        sector = 2.0 * math.pi / max(1, len(alleles))
        usable_sector = sector * (1.0 - float(plot_config["allele_sector_gap"]))
        node_inner = float(plot_config["gene_track_inner_radius"])
        node_height = float(plot_config["gene_track_height"])
        node_outer = node_inner + node_height
        connectivity_base = node_outer + 0.018
        max_connectivity_height = float(plot_config["connectivity_bar_max_height"])
        max_connectivity = max(connectivity.values(), default=1)
        angle_by_gene: dict[tuple[str, str], float] = {}

        for allele_index, allele in enumerate(alleles):
            centre = math.pi / 2.0 - allele_index * sector
            genes = sorted(rows_by_allele[allele], key=lambda row: (
                row["hd_type"], int(row["gene_slot"]), natural_key(row["cluster_label"])
            ))
            slot_width = usable_sector / max(1, len(genes))
            for gene_index, row in enumerate(genes):
                angle = centre + usable_sector / 2.0 - slot_width * (gene_index + .5)
                key = (allele, row["numbered_hd_gene"])
                angle_by_gene[key] = angle
                _annular_wedge(
                    axis, angle, slot_width * .88, node_inner, node_height,
                    HD_COLORS[row["hd_type"]],
                )
                degree = connectivity.get(key, 0)
                bar_height = max_connectivity_height * degree / max_connectivity
                if bar_height > 0:
                    _annular_wedge(
                        axis, angle, slot_width * .72, connectivity_base, bar_height,
                        "#374151", edgecolor="#111827", linewidth=.40, zorder=3,
                    )
                if plot_config["show_cluster_ids"] and slot_width >= .014:
                    compact = row["cluster_label"].split("H", 1)[-1]
                    axis.text(
                        (node_inner + node_height * .52) * math.cos(angle),
                        (node_inner + node_height * .52) * math.sin(angle),
                        compact, color="white", fontsize=max(3.0, 5.0-len(alleles)/35),
                        ha="center", va="center", fontweight="bold",
                        rotation=_upright_tangential_rotation(angle),
                        rotation_mode="anchor", zorder=5,
                    )

            label_radius = connectivity_base + max_connectivity_height + .075
            axis.text(
                label_radius * math.cos(centre), label_radius * math.sin(centre),
                _short_allele_label(allele), ha="center", va="center",
                rotation=_upright_tangential_rotation(centre), rotation_mode="anchor",
                fontsize=max(5.0, 8.2-len(alleles)/22), fontweight="bold",
                color="#111827", zorder=6,
            )

        displayed = _display_edges(rows, edges, plot_config["edge_mode"], angle_by_gene)
        drawn = 0
        for row in displayed:
            start_angle = angle_by_gene.get((row["allele_a"], row["gene_a"]))
            end_angle = angle_by_gene.get((row["allele_b"], row["gene_b"]))
            if start_angle is None or end_angle is None:
                continue
            start = (node_inner * math.cos(start_angle), node_inner * math.sin(start_angle))
            end = (node_inner * math.cos(end_angle), node_inner * math.sin(end_angle))
            _draw_tapered_chord(
                axis, start, end, EDGE_COLORS[row["hd_type"]], plot_config
            )
            drawn += 1

        limit = connectivity_base + max_connectivity_height + .26
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        title_locus = "A beta" if sublocus == "mat_Ab" else "A alpha"
        axis.set_title(
            f"{title_locus} allele gene-pattern sharing\n"
            f"n={len(alleles)} allele patterns; true pairwise edges n={len(edges)}; "
            f"displayed chords n={drawn} (reduction {len(edges)-drawn})",
            fontsize=14, fontweight="bold", pad=18,
        )
        axis.legend(handles=[
            Patch(facecolor=HD_COLORS["HD1"], edgecolor="#111827", label="HD1 gene node"),
            Patch(facecolor=HD_COLORS["HD2"], edgecolor="#111827", label="HD2 gene node"),
            Patch(facecolor="#374151", edgecolor="#111827",
                  label="Gene connectivity (incident chords; outer bar height)"),
            Line2D([0], [0], color=EDGE_COLORS["HD1"], linewidth=2.2,
                   label="Shared HD1 cluster"),
            Line2D([0], [0], color=EDGE_COLORS["HD2"], linewidth=2.2,
                   label="Shared HD2 cluster"),
        ], loc="lower center", bbox_to_anchor=(.5, -.035), ncol=3, frameon=False)
        for extension in formats:
            path = output_path(
                output_dir,
                f"{sublocus.replace('_', '')}_cluster_sharing_circle.{extension}",
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(figure)
