"""Research diagnostic plots comparing AUGUSTUS and Miniprot structures."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class PlotContext:
    """Identity and genomic interval shown in one neighborhood plot."""

    sample: str
    locus: str
    contig: str
    interval_start: int
    interval_end: int
    orientation: str = "genomic"
    neighborhood_id: str = ""

    def __post_init__(self) -> None:
        if self.interval_start < 0 or self.interval_end <= self.interval_start:
            raise ValueError("Plot interval must be a nonempty half-open interval")
        if self.orientation not in {"genomic", "forward", "reverse"}:
            raise ValueError("Plot orientation must be genomic, forward, or reverse")


@dataclass(frozen=True)
class TrackFeature:
    """One gene or alignment with zero-based half-open exon/CDS blocks."""

    label: str
    strand: str
    blocks: tuple[tuple[int, int], ...]
    highlighted: bool = False
    identifier: str = ""
    hd_type: str = ""
    identity: float | None = None
    query_coverage: float | None = None
    candidate_spans: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.strand not in {"+", "-"}:
            raise ValueError("Track feature strand must be '+' or '-'")
        if not self.blocks:
            raise ValueError("Track feature requires at least one block")
        previous_end: int | None = None
        for start, end in sorted(self.blocks):
            if start < 0 or end <= start:
                raise ValueError("Track blocks must be valid half-open intervals")
            if previous_end is not None and start < previous_end:
                raise ValueError("Track blocks must not overlap")
            previous_end = end
        for name, value in (
            ("identity", self.identity),
            ("query_coverage", self.query_coverage),
        ):
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"Track feature {name} must be in [0, 1]")
        for start, end in self.candidate_spans:
            if start < 0 or end <= start:
                raise ValueError("Candidate spans must be valid half-open intervals")


def _visible_features(
    features: Iterable[TrackFeature], start: int, end: int
) -> list[TrackFeature]:
    """Retain features with at least one block overlapping the interval."""

    return [
        feature
        for feature in features
        if any(block_start < end and block_end > start
               for block_start, block_end in feature.blocks)
    ]


def _draw_feature(ax, feature: TrackFeature, y: float, color: str) -> None:
    """Draw directional exon arrows and intron connectors."""

    from matplotlib.patches import Polygon

    blocks = tuple(sorted(feature.blocks))
    height = 0.34
    for left, right in zip(blocks, blocks[1:]):
        ax.plot(
            (left[1], right[0]), (y, y), color=color, linewidth=1.2,
            zorder=1,
        )
    for start, end in blocks:
        width = min((end - start) * .4, 150)
        if feature.strand == "+":
            points = [(start, y-height/2), (end-width, y-height/2),
                      (end, y), (end-width, y+height/2), (start, y+height/2)]
        else:
            points = [(end, y-height/2), (start+width, y-height/2),
                      (start, y), (start+width, y+height/2), (end, y+height/2)]
        ax.add_patch(Polygon(points, closed=True, facecolor=color,
                             edgecolor="#333333", linewidth=.65, zorder=3))


def pack_features(features, margin):
    """Pack nonoverlapping genes/repeats on shared tracks, keeping labels apart."""
    ends, placed = [], []
    for feature in sorted(features, key=lambda f: (f.blocks[0][0], f.identifier)):
        start, end = min(a for a, _ in feature.blocks), max(b for _, b in feature.blocks)
        row = next((i for i, previous in enumerate(ends) if previous + margin < start), len(ends))
        if row == len(ends):
            ends.append(end)
        else:
            ends[row] = end
        placed.append((feature, row))
    return placed, max(1, len(ends))


def _label_position(context: PlotContext, feature: TrackFeature) -> int:
    """Anchor labels at the visual left edge in either coordinate orientation."""
    if context.orientation == "reverse":
        return min(context.interval_end, max(end for _, end in feature.blocks))
    return max(context.interval_start, min(start for start, _ in feature.blocks))


def plot_diagnostic(
    context: PlotContext,
    augustus_genes: Sequence[TrackFeature],
    miniprot_alignments: Sequence[TrackFeature],
    output_path: Path,
    repeats: Sequence[TrackFeature] = (),
    flank_context: Sequence[TrackFeature] = (),
) -> Path:
    """Write an atomic PNG with AUGUSTUS above separate Miniprot rows."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    genes = _visible_features(
        augustus_genes, context.interval_start, context.interval_end
    )
    alignments = _visible_features(
        miniprot_alignments, context.interval_start, context.interval_end
    )
    span = context.interval_end - context.interval_start
    packed_genes, gene_rows = pack_features(genes, span * .015)
    visible_repeats = _visible_features(repeats, context.interval_start, context.interval_end)
    packed_repeats, repeat_rows = pack_features(visible_repeats, span * .06)
    visible_flanks = _visible_features(
        flank_context, context.interval_start, context.interval_end
    )
    packed_flanks, flank_rows = pack_features(visible_flanks, span * .015)
    flank_rows = flank_rows if visible_flanks else 0
    row_count = gene_rows + len(alignments) + repeat_rows + flank_rows + 3
    figure_height = max(3.2, 1.35 + 0.62 * row_count)
    figure, axis = plt.subplots(figsize=(12.5, figure_height))

    candidate_color = "#ee338f"
    neighbor_color = "#c592b2"
    candidate_span_color = "#009e73"
    unknown_alignment_color = "#7f7f7f"
    hd_colors = {"HD1": "#e69f00", "HD2": "#56b4e9"}
    y = float(row_count)
    if genes:
        axis.axhspan(y - gene_rows + .5, y + .5, color=neighbor_color, alpha=.08)
        for gene, row in packed_genes:
            color = candidate_color if gene.highlighted else neighbor_color
            gene_y = y - row
            _draw_feature(axis, gene, gene_y, color)
            for span_index, (span_start, span_end) in enumerate(
                sorted(gene.candidate_spans)
            ):
                guide_y = gene_y + .245 + .075 * span_index
                axis.plot(
                    (span_start, span_end), (guide_y, guide_y),
                    color=candidate_span_color, linewidth=2.4,
                    solid_capstyle="round", zorder=5,
                )
                axis.vlines(
                    (span_start, span_end), guide_y - .045, guide_y + .045,
                    color=candidate_span_color, linewidth=.8, zorder=5,
                )
            axis.text(
                _label_position(context, gene),
                gene_y + .31 + .075 * len(gene.candidate_spans),
                gene.label, ha="left", va="bottom", fontsize=7, clip_on=True,
            )
        y -= gene_rows + 1
    else:
        axis.text(
            context.interval_start, y, "No AUGUSTUS prediction", ha="right",
            va="center", fontsize=8, color="#666666", clip_on=False,
        )
        y -= 1.0
    divider_y = y + 0.45
    axis.axhline(divider_y, color="#D0D0D0", linewidth=0.8, zorder=0)
    for alignment in alignments:
        _draw_feature(
            axis, alignment, y,
            hd_colors.get(alignment.hd_type, unknown_alignment_color),
        )
        axis.text(
            _label_position(context, alignment), y+.25,
            alignment.label, ha="left", va="bottom", fontsize=7, clip_on=True,
        )
        metrics = []
        if alignment.identity is not None:
            metrics.append(f"identity {alignment.identity:.1%}")
        if alignment.query_coverage is not None:
            metrics.append(f"coverage {alignment.query_coverage:.1%}")
        if metrics:
            midpoint = sum((start + end) / 2 for start, end in alignment.blocks) / len(
                alignment.blocks
            )
            axis.text(
                midpoint, y-.255, "  ·  ".join(metrics),
                ha="center", va="top", fontsize=6.4, color="#333333",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .78,
                      "pad": .6},
                clip_on=True, zorder=6,
            )
        y -= 1.0
    if not alignments:
        axis.text(
            context.interval_start, y, "No selected Miniprot alignment",
            ha="right", va="center", fontsize=8, color="#666666",
            clip_on=False,
        )
    y -= .5
    if visible_flanks:
        axis.axhline(y + .3, color="#D0D0D0", linewidth=.8)
        for flank, row in packed_flanks:
            _draw_feature(axis, flank, y - row, "#8E63CE")
            axis.text(
                _label_position(context, flank), y - row + .23,
                flank.label, fontsize=6.2, color="#4C2C78", clip_on=True,
            )
        y -= flank_rows + .5
    axis.axhline(y+.3, color="#D0D0D0", linewidth=.8)
    for repeat, row in packed_repeats:
        _draw_feature(axis, repeat, y-row, "#40c4c4")
        axis.text(_label_position(context, repeat), y-row+.23,
                  repeat.label, fontsize=6, clip_on=True)

    if context.orientation == "reverse":
        axis.set_xlim(context.interval_end, context.interval_start)
    else:
        axis.set_xlim(context.interval_start, context.interval_end)
    axis.set_ylim(-.5, row_count + 1)
    axis.set_yticks([])
    axis.set_xlabel("Genomic coordinate (bp; zero-based plot axis)")
    neighborhood = (
        f" | neighborhood={context.neighborhood_id}"
        if context.neighborhood_id else ""
    )
    figure.suptitle(
        f"{context.sample} | {context.locus} | {context.contig} | "
        f"{context.interval_start + 1}-{context.interval_end} | "
        f"orientation={context.orientation}{neighborhood}",
        fontsize=10, y=.99,
    )
    axis.grid(axis="x", color="#ECECEC", linewidth=0.65)
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.legend(
        handles=(
            Patch(facecolor=neighbor_color, edgecolor="black",
                  label="AUGUSTUS predicted gene"),
            Patch(facecolor=candidate_color, edgecolor="black",
                  label="Candidate MAT gene"),
            Line2D((0,), (0,), color=candidate_span_color, linewidth=2.4,
                   label="Candidate evidence span"),
            Patch(facecolor=hd_colors["HD1"], label="HD1 reference (Miniprot)"),
            Patch(facecolor=hd_colors["HD2"], label="HD2 reference (Miniprot)"),
            Patch(facecolor="#8E63CE", label="Rank-1 flank context evidence"),
            Patch(facecolor="#40c4c4", label="RepeatMasker annotations (all classes)"),
        ),
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False, fontsize=8,
    )
    figure.tight_layout(rect=(0, 0, 1, .95))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.tmp.png")
    try:
        figure.savefig(temporary, format="png", dpi=160, bbox_inches="tight")
        os.replace(temporary, output_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return output_path


__all__ = ["PlotContext", "TrackFeature", "plot_diagnostic"]
