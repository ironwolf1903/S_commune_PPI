"""Matplotlib plots for homeodomain architecture and QC distributions."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from .config import PlotConfig
from .hd_types import (
    get_hd_type_palette,
    infer_hd_type as _shared_infer_hd_type,
    sorted_hd_labels as _shared_sorted_hd_labels,
)

EVALUE_ZERO_PSEUDOCOUNT = sys.float_info.min

_LABEL_PATTERN = re.compile(
    r"^((?:Aa|Ab)\d+HD\d+(?:\.\d+)?(?:_Var\d+)?(?:_C\d+)?)",
    re.IGNORECASE,
)


def shorten_protein_label(protein_id: str, max_length: int = 45) -> str:
    """Return a compact plotting label without changing the underlying protein id."""

    protein_id = str(protein_id)
    match = _LABEL_PATTERN.search(protein_id)
    if match:
        return match.group(1)
    if len(protein_id) <= max_length:
        return protein_id
    if max_length <= 3:
        return protein_id[:max_length]
    return f"{protein_id[: max_length - 3]}..."


def create_plots(summary_df, plot_config: PlotConfig, plots_dir: Path, domain_hits_df=None) -> list[Path]:
    """Create all enabled plots and return written file paths."""

    if not plot_config.enabled:
        return []

    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written.extend(_plot_architectures(plt, summary_df, plot_config, plots_dir))
    written.extend(_plot_statistics_summaries(plt, summary_df, plot_config, plots_dir, domain_hits_df))
    return written


def _plot_architectures(plt, summary_df, plot_config: PlotConfig, plots_dir: Path) -> list[Path]:
    hd_df = summary_df[summary_df["has_homeodomain"].fillna(False)].copy()
    if hd_df.empty:
        return []

    if plot_config.split_by_hd_type:
        hd_df["hd_type"] = hd_df.apply(lambda row: _infer_hd_type(row, plot_config.hd_type_patterns), axis=1)
        groups = [(label, group) for label, group in hd_df.groupby("hd_type", sort=True)]
    else:
        groups = [("all", hd_df)]

    written: list[Path] = []
    for group_name, group_df in groups:
        group_df = group_df.sort_values(["input_name", "protein_id"]).reset_index(drop=True)
        for batch_number, start in enumerate(range(0, len(group_df), plot_config.batch_size), start=1):
            batch = group_df.iloc[start : start + plot_config.batch_size].copy()
            prefix = f"architecture_{_safe_filename(group_name)}_batch_{batch_number:03d}"
            written.extend(_plot_architecture_batch(plt, batch, plot_config, plots_dir, prefix))
    return written


def _plot_architecture_batch(plt, batch, plot_config: PlotConfig, plots_dir: Path, prefix: str) -> list[Path]:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    structured_color = plot_config.colors.get(
        "structured_region",
        plot_config.colors.get("protein_line", "#444444"),
    )
    disorder_color = plot_config.colors.get("disorder_region", "#E15759")
    low_complexity_color = plot_config.colors.get("low_complexity_region", "#59A14F")
    attention_color = plot_config.colors.get(
        "deeploc_attention_region",
        plot_config.colors.get("nls_region", "#F2CF5B"),
    )
    monopartite_color = plot_config.colors.get("monopartite_nls", "#D55E00")
    bipartite_color = plot_config.colors.get("bipartite_nls", "#CC79A7")
    has_monopartite = False
    has_bipartite = False
    max_length = max(float(value) for value in batch["protein_length"].fillna(0))
    max_length = max(max_length, 1.0)
    height = max(3.2, 0.38 * len(batch) + 2.0)
    fig, ax = plt.subplots(figsize=(12, height))

    y_positions = list(range(len(batch), 0, -1))
    labels: list[str] = []
    legend_handles: list[object] = [Line2D([0], [0], color=structured_color, lw=4.0, label="Structured region")]
    seen_legend_labels = {"Structured region"}
    if _show_disorder(plot_config):
        legend_handles.append(Line2D([0], [0], color=disorder_color, lw=4.0, label="Disordered region"))
        seen_legend_labels.add("Disordered region")
    has_attention_regions = False
    has_low_complexity_regions = False

    for y, (_, row) in zip(y_positions, batch.iterrows()):
        protein_id = str(row.get("protein_id", ""))
        label = protein_id if plot_config.label_mode == "full" else shorten_protein_label(protein_id, plot_config.max_label_length)
        labels.append(label)
        protein_length = _to_float(row.get("protein_length")) or 0
        disorder_regions = _disorder_regions_from_row(row) if _show_disorder(plot_config) else []
        _draw_segmented_backbone(
            ax,
            y,
            protein_length,
            disorder_regions,
            structured_color,
            disorder_color,
            linewidth=4,
        )

        if _show_low_complexity(plot_config):
            for start, end in _low_complexity_regions_from_row(row):
                has_low_complexity_regions = True
                width = max(end - start + 1, 1)
                ax.add_patch(
                    plt.Rectangle(
                        (start, y - 0.26),
                        width,
                        0.08,
                        color=low_complexity_color,
                        alpha=0.95,
                        zorder=4,
                    )
                )

        hd_start = _to_float(row.get("selected_hd_start"))
        hd_end = _to_float(row.get("selected_hd_end"))
        if hd_start is not None and hd_end is not None:
            domain_color = str(row.get("domain_color") or "#4C78A8")
            width = max(hd_end - hd_start + 1, 1)
            rect = plt.Rectangle((hd_start, y - 0.16), width, 0.32, color=domain_color, alpha=0.95, zorder=3)
            ax.add_patch(rect)
            hmm_label = _hmm_legend_label(row)
            if hmm_label not in seen_legend_labels:
                legend_handles.append(Patch(facecolor=domain_color, edgecolor=domain_color, label=hmm_label))
                seen_legend_labels.add(hmm_label)
            if plot_config.show.get("boundaries", True):
                ax.text(hd_start, y + 0.22, f"{int(hd_start)}", fontsize=7, ha="center", va="bottom")
                ax.text(hd_end, y + 0.22, f"{int(hd_end)}", fontsize=7, ha="center", va="bottom")
            label_text = _evalue_label(row.get("domain_ievalue")) if plot_config.show.get("evalue", True) else _bitscore_label(row.get("bitscore"))
            if label_text:
                _draw_domain_label(ax, label_text, hd_start, hd_end, y - 0.3, max_length)

        if _show_attention(plot_config):
            for start, end in _deeploc_regions_from_row(row):
                has_attention_regions = True
                width = max(end - start + 1, 1)
                ax.add_patch(
                    plt.Rectangle(
                        (start, y - 0.08),
                        width,
                        0.14,
                        color=attention_color,
                        alpha=0.88,
                        zorder=4,
                    )
                )

        if _show_classical_nls(plot_config):
            for start, end in _classical_nls_regions_from_row(row, "monopartite"):
                has_monopartite = True
                ax.add_patch(
                    plt.Rectangle(
                        (start, y - 0.05),
                        max(end - start + 1, 1),
                        0.20,
                        color=monopartite_color,
                        alpha=0.95,
                        zorder=5,
                    )
                )

            for start, end in _classical_nls_regions_from_row(row, "bipartite"):
                has_bipartite = True
                ax.add_patch(
                    plt.Rectangle(
                        (start, y - 0.05),
                        max(end - start + 1, 1),
                        0.20,
                        color=bipartite_color,
                        alpha=0.95,
                        zorder=5,
                    )
                )

    if has_low_complexity_regions and "Low-complexity region" not in seen_legend_labels:
        legend_handles.append(
            Patch(facecolor=low_complexity_color, edgecolor=low_complexity_color, label="Low-complexity region")
        )
        seen_legend_labels.add("Low-complexity region")
    if has_attention_regions and "DeepLoc attention region" not in seen_legend_labels:
        legend_handles.append(Patch(facecolor=attention_color, edgecolor=attention_color, label="DeepLoc attention region"))
    if has_monopartite and "Classical monopartite NLS, cNLS Mapper" not in seen_legend_labels:
        legend_handles.append(
            Patch(
                facecolor=monopartite_color,
                edgecolor=monopartite_color,
                label="Classical monopartite NLS, cNLS Mapper",
            )
        )
        seen_legend_labels.add("Classical monopartite NLS, cNLS Mapper")

    if has_bipartite and "Classical bipartite NLS, cNLS Mapper" not in seen_legend_labels:
        legend_handles.append(
            Patch(
                facecolor=bipartite_color,
                edgecolor=bipartite_color,
                label="Classical bipartite NLS, cNLS Mapper",
            )
        )
        seen_legend_labels.add("Classical bipartite NLS, cNLS Mapper")

    ax.set_xlim(0, max_length * 1.08)
    ax.set_ylim(0.3, len(batch) + 0.8)
    ax.set_xlabel("Amino acid coordinates")
    ax.set_ylabel("Protein IDs")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncols=min(4, len(legend_handles)),
        fontsize=8,
        frameon=True,
    )

    max_label_len = max((len(label) for label in labels), default=0)
    left_margin = min(0.48, max(0.18, 0.09 + 0.008 * max_label_len))
    fig.subplots_adjust(left=left_margin, right=0.97, top=0.88, bottom=0.08)

    written = _save_figure(fig, plots_dir / prefix, plot_config.formats, plot_config.dpi)
    plt.close(fig)
    return written


def _draw_segmented_backbone(
    ax,
    y: float,
    protein_length: float | int,
    disorder_regions: Iterable[tuple[int, int]],
    structured_color: str,
    disorder_color: str,
    linewidth: float = 4,
) -> None:
    length = _to_float(protein_length)
    if length is None or length <= 0:
        return
    length = int(length)
    clamped_regions = _clamp_and_merge_regions(disorder_regions, length)
    cursor = 1
    for start, end in clamped_regions:
        if cursor <= start - 1:
            ax.hlines(y, cursor, start - 1, color=structured_color, linewidth=linewidth, zorder=1)
        ax.hlines(y, start, end, color=disorder_color, linewidth=linewidth, zorder=2)
        cursor = end + 1
    if cursor <= length:
        ax.hlines(y, cursor, length, color=structured_color, linewidth=linewidth, zorder=1)


def _clamp_and_merge_regions(regions: Iterable[tuple[int, int]], protein_length: int) -> list[tuple[int, int]]:
    clamped: list[tuple[int, int]] = []
    for start, end in regions:
        start = max(1, min(int(start), protein_length))
        end = max(1, min(int(end), protein_length))
        if start > end:
            start, end = end, start
        if start <= end:
            clamped.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(clamped):
        if not merged or start > merged[-1][1] + 1:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged

def _draw_domain_label(ax, label: str, hd_start: float, hd_end: float, y: float, max_length: float) -> None:
    width = max(hd_end - hd_start + 1, 1)
    x = hd_start + width / 2
    if width >= max(18, max_length * 0.035):
        ax.text(x, y, label, fontsize=6, color="black", ha="center", va="center", zorder=5)
    else:
        ax.text(x, y + 0.28, label, fontsize=6, color="#222222", ha="center", va="bottom", zorder=5)


def _plot_statistics_summaries(plt, summary_df, plot_config: PlotConfig, plots_dir: Path, domain_hits_df=None) -> list[Path]:
    written: list[Path] = []
    if summary_df.empty:
        return written
    if domain_hits_df is None:
        domain_df = summary_df[summary_df["has_homeodomain"].fillna(False)].copy()
    else:
        domain_df = domain_hits_df.copy()
    written.extend(_plot_hmmer_evalue_statistics(plt, domain_df, plot_config, plots_dir))
    written.extend(_plot_hd_domain_statistics(plt, domain_df, plot_config, plots_dir))
    written.extend(_plot_nls_statistics_summary(plt, summary_df, plot_config, plots_dir))
    written.extend(_plot_disorder_statistics_summary(plt, summary_df, plot_config, plots_dir))
    return written


def _plot_hmmer_evalue_statistics(plt, domain_df, plot_config: PlotConfig, plots_dir: Path) -> list[Path]:
    typed_df = _with_hd_type(domain_df, plot_config)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    _draw_grouped_histogram(
        axes[0],
        typed_df,
        "full_sequence_evalue",
        xlabel="-log10(full-sequence E-value)",
        ylabel="Domain hit count",
        title="Full-sequence E-value distribution",
        transform=_neg_log10,
    )
    _draw_grouped_histogram(
        axes[1],
        typed_df,
        "domain_ievalue",
        xlabel="-log10(domain i-Evalue)",
        ylabel="Domain hit count",
        title="Domain i-Evalue distribution",
        transform=_neg_log10,
    )
    _draw_grouped_histogram(
        axes[2],
        typed_df,
        "domain_cevalue",
        xlabel="-log10(domain c-Evalue)",
        ylabel="Domain hit count",
        title="Domain c-Evalue distribution",
        transform=_neg_log10,
    )

    fig.suptitle("HMMER E-value Statistics", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    written = _save_figure(fig, plots_dir / "hmmer_evalue_statistics", plot_config.formats, plot_config.dpi)
    plt.close(fig)
    return written


def _plot_hd_domain_statistics(plt, domain_df, plot_config: PlotConfig, plots_dir: Path) -> list[Path]:
    typed_df = _with_hd_type(domain_df, plot_config)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.2))
    axes = axes.flatten()

    _draw_grouped_histogram(
        axes[0],
        typed_df,
        "homeodomain_length",
        xlabel="Homeodomain length (aa)",
        ylabel="Domain hit count",
        title="Homeodomain length distribution",
    )
    _draw_grouped_histogram(
        axes[1],
        typed_df,
        "n_terminal_length_before_hd",
        xlabel="N-terminal length before HD (aa)",
        ylabel="Domain hit count",
        title="N-terminal-before-HD length distribution",
    )
    _draw_grouped_histogram(
        axes[2],
        typed_df,
        "ali_length",
        xlabel="Alignment length (aa)",
        ylabel="Domain hit count",
        title="Alignment length distribution",
    )
    _draw_grouped_histogram(
        axes[3],
        typed_df,
        "env_length",
        xlabel="Envelope length (aa)",
        ylabel="Domain hit count",
        title="Envelope length distribution",
    )
    _draw_grouped_histogram(
        axes[4],
        typed_df,
        "env_minus_ali",
        xlabel="Envelope minus alignment length (aa)",
        ylabel="Domain hit count",
        title="Envelope minus alignment length",
    )
    _draw_grouped_histogram(
        axes[5],
        typed_df,
        "domain_bitscore",
        xlabel="Domain bit score",
        ylabel="Domain hit count",
        title="Domain bit-score distribution",
    )
    _draw_grouped_histogram(
        axes[6],
        typed_df,
        "full_sequence_bitscore",
        xlabel="Full-sequence bit score",
        ylabel="Domain hit count",
        title="Full-sequence bit-score distribution",
    )
    _draw_hd_detection_by_type(axes[7], typed_df)

    fig.suptitle("HD/domain Structural and Score Statistics", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    written = _save_figure(fig, plots_dir / "hd_domain_statistics", plot_config.formats, plot_config.dpi)
    written.extend(_save_figure(fig, plots_dir / "hd_statistics_summary", plot_config.formats, plot_config.dpi))
    plt.close(fig)
    return written


def _plot_nls_statistics_summary(plt, summary_df, plot_config: PlotConfig, plots_dir: Path) -> list[Path]:
    typed_df = _with_hd_type(summary_df, plot_config)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    _draw_histogram(
        axes[0],
        [_to_float(value) for value in typed_df.get("deeploc_nucleus_probability", []).dropna()],
        xlabel="DeepLoc nucleus probability",
        ylabel="Protein count",
        title="DeepLoc nucleus probability distribution",
        color="#4C78A8",
        value_range=(0, 1),
    )
    _draw_deeploc_probability_split(axes[1], typed_df)
    _draw_fraction_by_type(
        axes[2],
        typed_df,
        "is_nuclear",
        title="DeepLoc nuclear prediction by HD type",
        color="#4C78A8",
    )
    _draw_fraction_by_type(
        axes[3],
        typed_df,
        "has_classical_nls",
        title="Classical cNLS prediction by HD type",
        color="#D62728",
    )
    _draw_cnls_type_bars(axes[4], typed_df)
    axes[5].axis("off")

    fig.suptitle("NLS Statistics Summary", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    written = _save_figure(fig, plots_dir / "nls_statistics_summary", plot_config.formats, plot_config.dpi)
    plt.close(fig)
    return written



def _plot_disorder_statistics_summary(plt, summary_df, plot_config: PlotConfig, plots_dir: Path) -> list[Path]:
    typed_df = _with_hd_type(summary_df, plot_config)
    data = _mobidb_plot_frame(typed_df)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.4))
    axes = axes.flatten()

    if data.empty:
        _draw_no_mobidb_figure(axes)
    else:
        _draw_grouped_histogram(
            axes[0],
            data,
            "disorder_fraction",
            xlabel="Disorder fraction",
            ylabel="Protein count",
            title="Disorder fraction by HD type",
            value_range=(0, 1),
        )
        _draw_disorder_length_scatter(axes[1], data)
        _draw_grouped_boxplot(
            axes[2],
            data,
            "longest_disorder_region",
            ylabel="Longest disorder region (aa)",
            title="Longest disorder region by HD type",
        )
        _draw_idr_composition_stacked_bars(axes[3], data)
        _draw_grouped_histogram(
            axes[4],
            data,
            "low_complexity_fraction",
            xlabel="Low-complexity fraction",
            ylabel="Protein count",
            title="Low-complexity fraction by HD type",
            value_range=(0, 1),
        )
        _draw_hd1_hd2_donut_charts(
            axes[5],
            data,
            plot_config.colors.get("disorder_region", "#E15759"),
            plot_config.colors.get("structured_region", "#444444"),
        )

    fig.suptitle("MobiDB-lite Disorder Statistics Summary", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    written = _save_figure(fig, plots_dir / "disorder_statistics_summary", plot_config.formats, plot_config.dpi)
    plt.close(fig)
    return written


def _mobidb_plot_frame(typed_df):
    required = {"mobidb_status", "disorder_fraction", "hd_type"}
    if typed_df is None or getattr(typed_df, "empty", True) or not required.issubset(set(typed_df.columns)):
        return typed_df.iloc[0:0].copy() if typed_df is not None else typed_df
    data = typed_df.copy()
    statuses = data["mobidb_status"].map(lambda value: str(value).strip().lower())
    data = data[~statuses.isin({"", "nan", "none", "disabled", "missing", "missing_prediction"})].copy()
    numeric_columns = [
        "protein_length",
        "disorder_fraction",
        "structured_fraction",
        "low_complexity_fraction",
        "positive_polyelectrolyte_fraction",
        "extended_fraction",
        "longest_disorder_region",
        "n_terminal_disorder_fraction",
        "hd_region_disorder_fraction",
        "c_terminal_disorder_fraction",
        "total_disorder_residues",
        "n_terminal_idr_residues",
        "hd_overlapping_idr_residues",
        "internal_linker_idr_residues",
        "c_terminal_idr_residues",
        "n_terminal_idr_fraction",
        "hd_overlapping_idr_fraction",
        "internal_linker_idr_fraction",
        "c_terminal_idr_fraction",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = data[column].map(_to_float)
    return data[data["disorder_fraction"].notna()].copy()


def _draw_no_mobidb_figure(axes) -> None:
    for ax in axes:
        ax.axis("off")
    axes[0].axis("on")
    axes[0].set_title("MobiDB-lite disorder statistics")
    axes[0].text(
        0.5,
        0.5,
        "No MobiDB-lite data",
        transform=axes[0].transAxes,
        ha="center",
        va="center",
        color="#666666",
        fontsize=12,
    )
    _clean_axes(axes[0])


def _draw_grouped_boxplot(ax, typed_df, column: str, ylabel: str, title: str) -> None:
    if column not in typed_df.columns:
        _draw_no_data(ax, title)
        ax.set_ylabel(ylabel)
        return
    labels: list[str] = []
    values_by_label: list[list[float]] = []
    for label in _sorted_hd_labels(typed_df["hd_type"].dropna().unique()):
        values = _numeric_values(typed_df.loc[typed_df["hd_type"] == label, column])
        if not values:
            continue
        labels.append(label)
        values_by_label.append(values)
    if not values_by_label:
        _draw_no_data(ax, title)
        ax.set_ylabel(ylabel)
        return
    palette = get_hd_type_palette()
    boxes = ax.boxplot(values_by_label, labels=labels, patch_artist=True, showfliers=False)
    for patch, label in zip(boxes["boxes"], labels):
        patch.set_facecolor(palette.get(label, palette["Unknown/other"]))
        patch.set_alpha(0.78)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("HD type")
    _clean_axes(ax)


def _draw_disorder_length_scatter(ax, typed_df) -> None:
    required = {"protein_length", "disorder_fraction", "hd_type"}
    title = "Protein length vs disorder fraction"
    if typed_df is None or getattr(typed_df, "empty", True) or not required.issubset(set(typed_df.columns)):
        _draw_no_data(ax, title)
        ax.set_xlabel("Protein length (aa)")
        ax.set_ylabel("Disorder fraction")
        return

    palette = get_hd_type_palette()
    plotted = False
    for label in ("HD1", "HD2"):
        group = typed_df[typed_df["hd_type"] == label]
        pairs: list[tuple[float, float]] = []
        for _, row in group.iterrows():
            x = _to_float(row.get("protein_length"))
            y = _to_float(row.get("disorder_fraction"))
            if x is not None and y is not None and 0 <= y <= 1:
                pairs.append((float(x), float(y)))
        if not pairs:
            continue
        plotted = True
        xs = [x for x, _ in pairs]
        ys = [y for _, y in pairs]
        ax.scatter(
            xs,
            ys,
            s=28,
            alpha=0.62,
            color=palette.get(label, palette["Unknown/other"]),
            edgecolors="none",
            label=label,
        )
        _draw_regression_line(ax, xs, ys, palette.get(label, palette["Unknown/other"]))

    if not plotted:
        _draw_no_data(ax, title)
        ax.set_xlabel("Protein length (aa)")
        ax.set_ylabel("Disorder fraction")
        return

    ax.set_title(title)
    ax.set_xlabel("Protein length (aa)")
    ax.set_ylabel("Disorder fraction")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=True, fontsize=8)
    _clean_axes(ax)


def _draw_regression_line(ax, xs: list[float], ys: list[float], color: str) -> None:
    if len(xs) < 2 or len(set(xs)) < 2:
        return
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
    intercept = mean_y - slope * mean_x
    x_min = min(xs)
    x_max = max(xs)
    ax.plot(
        [x_min, x_max],
        [slope * x_min + intercept, slope * x_max + intercept],
        color=color,
        linewidth=1.4,
        alpha=0.9,
    )


def _draw_hd1_hd2_donut_charts(ax, typed_df, disorder_color: str, structured_color: str) -> None:
    from matplotlib.patches import Patch

    title = "Mean disorder vs structure"
    ax.axis("off")
    ax.set_title(title)
    donut_specs = [("HD1", [0.04, 0.14, 0.42, 0.72]), ("HD2", [0.54, 0.14, 0.42, 0.72])]
    has_data = False

    for label, bounds in donut_specs:
        group = typed_df[typed_df["hd_type"] == label]
        mean_disorder = _mean_numeric(group["disorder_fraction"]) if "disorder_fraction" in group.columns else None
        donut_ax = ax.inset_axes(bounds)
        donut_ax.axis("equal")
        if mean_disorder is None:
            donut_ax.text(0.5, 0.5, "No data", transform=donut_ax.transAxes, ha="center", va="center", color="#666666")
            donut_ax.set_title(label, fontsize=10)
            donut_ax.set_axis_off()
            continue
        has_data = True
        mean_disorder = max(0.0, min(float(mean_disorder), 1.0))
        mean_structure = 1.0 - mean_disorder
        donut_ax.pie(
            [mean_disorder, mean_structure],
            colors=[disorder_color, structured_color],
            startangle=90,
            counterclock=False,
            autopct=lambda pct: f"{pct:.0f}%",
            pctdistance=0.78,
            textprops={"fontsize": 8, "color": "white", "weight": "bold"},
            wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 1.0},
        )
        donut_ax.text(0, 0, label, ha="center", va="center", fontsize=10, fontweight="bold")
        donut_ax.set_title(f"{label} (n={len(group)})", fontsize=10)

    if not has_data:
        _draw_no_data(ax, title)
        return

    ax.legend(
        handles=[
            Patch(facecolor=disorder_color, edgecolor=disorder_color, label="Disorder"),
            Patch(facecolor=structured_color, edgecolor=structured_color, label="Structure"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncols=2,
        frameon=True,
        fontsize=8,
    )


def _draw_idr_composition_stacked_bars(ax, typed_df) -> None:
    count_columns = [
        "n_terminal_idr_residues",
        "hd_overlapping_idr_residues",
        "internal_linker_idr_residues",
        "c_terminal_idr_residues",
    ]
    title = "IDR residue composition"
    if typed_df is None or getattr(typed_df, "empty", True) or not set(count_columns).issubset(set(typed_df.columns)):
        _draw_no_data(ax, title)
        return

    labels: list[str] = []
    compositions_by_label: list[list[float]] = []
    raw_counts_by_label: list[list[float]] = []
    for label in _sorted_hd_labels(typed_df["hd_type"].dropna().unique()):
        group = typed_df[typed_df["hd_type"] == label]
        counts = [sum(_numeric_values(group[column])) for column in count_columns]
        total = sum(counts)
        if total <= 0:
            continue
        labels.append(label)
        raw_counts_by_label.append(counts)
        compositions_by_label.append([count / total * 100 for count in counts])

    if not labels:
        _draw_no_data(ax, title)
        return

    names = ["N-term IDR", "HD-overlap", "Internal/linker", "C-term IDR"]
    colors = ["#9C755F", "#4E79A7", "#76B7B2", "#B07AA1"]
    bottoms = [0.0 for _ in labels]
    x_positions = list(range(len(labels)))
    for idx, (name, color) in enumerate(zip(names, colors)):
        values = [composition[idx] for composition in compositions_by_label]
        bars = ax.bar(x_positions, values, bottom=bottoms, color=color, label=name)
        for bar, value, bottom, raw_counts in zip(bars, values, bottoms, raw_counts_by_label):
            if value >= 8:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom + value / 2,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Disorder residues (%)")
    ax.set_xlabel("HD type")
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    _clean_axes(ax)

def _labels_with_numeric_values(typed_df, columns: tuple[str, ...]) -> list[str]:
    labels: list[str] = []
    for label in _sorted_hd_labels(typed_df["hd_type"].dropna().unique()):
        group = typed_df[typed_df["hd_type"] == label]
        if any(_numeric_values(group[column]) for column in columns if column in group.columns):
            labels.append(label)
    return labels


def _numeric_values(values) -> list[float]:
    cleaned: list[float] = []
    for value in values:
        numeric = _to_float(value)
        if numeric is not None and not math.isnan(float(numeric)):
            cleaned.append(float(numeric))
    return cleaned


def _mean_numeric(values) -> float | None:
    cleaned = _numeric_values(values)
    if not cleaned:
        return None
    return sum(cleaned) / len(cleaned)

def _draw_histogram(ax, values: list[float | None], xlabel: str, ylabel: str, title: str, color: str, value_range=None) -> None:
    cleaned = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not cleaned:
        _draw_no_data(ax, title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return
    bins = min(30, max(5, int(math.sqrt(len(cleaned))) + 1))
    ax.hist(cleaned, bins=bins, range=value_range, color=color, edgecolor="white", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _clean_axes(ax)


def _draw_grouped_histogram(
    ax,
    typed_df,
    column: str,
    xlabel: str,
    ylabel: str,
    title: str,
    transform=None,
    value_range=None,
) -> None:
    if typed_df is None or getattr(typed_df, "empty", True) or column not in typed_df.columns:
        _draw_no_data(ax, title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return

    if "hd_type" not in typed_df.columns:
        typed_df = typed_df.copy()
        typed_df["hd_type"] = "Unknown/other"

    palette = get_hd_type_palette()
    values_by_label: list[list[float]] = []
    colors: list[str] = []
    labels: list[str] = []
    all_values: list[float] = []
    for label in _sorted_hd_labels(typed_df["hd_type"].dropna().unique()):
        group_values: list[float] = []
        for raw_value in typed_df.loc[typed_df["hd_type"] == label, column].dropna():
            value = _to_float(raw_value)
            if value is None:
                continue
            if transform is not None:
                value = transform(value)
            if value is None or math.isnan(float(value)):
                continue
            group_values.append(float(value))
        if not group_values:
            continue
        values_by_label.append(group_values)
        labels.append(label)
        colors.append(palette.get(label, palette["Unknown/other"]))
        all_values.extend(group_values)

    if not all_values:
        _draw_no_data(ax, title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return

    bins = min(30, max(5, int(math.sqrt(len(all_values))) + 1))
    ax.hist(
        values_by_label,
        bins=bins,
        range=value_range,
        color=colors,
        label=labels,
        alpha=0.74,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(labels) > 1:
        ax.legend(frameon=True, fontsize=8)
    _clean_axes(ax)


def _draw_hd_detection_by_type(ax, typed_df) -> None:
    if "hd_type" not in typed_df.columns:
        typed_df = typed_df.copy()
        typed_df["hd_type"] = "Unknown/other"
    labels = _sorted_hd_labels(typed_df["hd_type"].dropna().unique())
    counts: list[int] = []
    totals: list[int] = []
    percentages: list[float] = []
    has_detection_column = "has_homeodomain" in typed_df.columns
    for label in labels:
        group = typed_df[typed_df["hd_type"] == label]
        total = len(group)
        if has_detection_column:
            count = sum(_to_bool(value) is True for value in group["has_homeodomain"])
        else:
            count = total
        counts.append(count)
        totals.append(total)
        percentages.append((count / total * 100) if total else 0)

    title = "Homeodomain detection by HD type" if has_detection_column else "Domain hits by HD type"
    if not labels:
        _draw_no_data(ax, title)
        return
    palette = get_hd_type_palette()
    bars = ax.bar(labels, counts, color=[palette.get(label, palette["Unknown/other"]) for label in labels])
    ax.set_title(title)
    ax.set_ylabel("Proteins with Homeodomain" if has_detection_column else "Domain hit count")
    ax.set_xlabel("HD type")
    ymax = max(counts or [1])
    ax.set_ylim(0, ymax * 1.22 if ymax else 1)
    for bar, count, total, pct in zip(bars, counts, totals, percentages):
        label_text = f"{count}/{total}\n{pct:.0f}%" if has_detection_column else f"{count}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label_text, ha="center", va="bottom", fontsize=8)
    _clean_axes(ax)


def _draw_deeploc_probability_split(ax, typed_df) -> None:
    colors = {"HD1": "#4C78A8", "HD2": "#F28E2B"}
    plotted = False
    for label in ("HD1", "HD2"):
        values = [
            _to_float(value)
            for value in typed_df.loc[typed_df["hd_type"] == label, "deeploc_nucleus_probability"].dropna()
        ]
        values = [float(value) for value in values if value is not None and not math.isnan(float(value))]
        if not values:
            continue
        plotted = True
        bins = min(25, max(5, int(math.sqrt(len(values))) + 1))
        ax.hist(values, bins=bins, range=(0, 1), alpha=0.68, color=colors[label], edgecolor="white", label=label)
    if not plotted:
        _draw_no_data(ax, "DeepLoc nucleus probability by HD1/HD2")
        ax.set_xlabel("DeepLoc nucleus probability")
        ax.set_ylabel("Protein count")
        return
    ax.set_title("DeepLoc nucleus probability by HD1/HD2")
    ax.set_xlabel("DeepLoc nucleus probability")
    ax.set_ylabel("Protein count")
    ax.legend(frameon=True, fontsize=8)
    _clean_axes(ax)


def _draw_fraction_by_type(ax, typed_df, column: str, title: str, color: str) -> None:
    labels, fractions, numerators, denominators = _fraction_stats_by_type(typed_df, column)
    if not labels:
        _draw_no_data(ax, title)
        return
    bars = ax.bar(labels, fractions, color=color)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Proteins (%)")
    ax.set_xlabel("HD type")
    ax.set_title(title)
    for bar, numerator, denominator in zip(bars, numerators, denominators):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{numerator}/{denominator}", ha="center", va="bottom", fontsize=8)
    _clean_axes(ax)


def _draw_cnls_type_bars(ax, typed_df) -> None:
    labels = _labels_with_known_values(typed_df, "has_classical_nls")
    if not labels:
        _draw_no_data(ax, "Classical NLS type by HD type")
        return
    x_positions = list(range(len(labels)))
    width = 0.36
    mono_values: list[float] = []
    bi_values: list[float] = []
    mono_counts: list[int] = []
    bi_counts: list[int] = []
    denominators: list[int] = []
    for label in labels:
        group = typed_df[typed_df["hd_type"] == label]
        known = group[group["has_classical_nls"].map(_to_bool).notna()]
        denominator = len(known)
        denominators.append(denominator)
        mono = sum(_to_bool(value) is True for value in known.get("has_monopartite_nls", []))
        bi = sum(_to_bool(value) is True for value in known.get("has_bipartite_nls", []))
        mono_counts.append(mono)
        bi_counts.append(bi)
        mono_values.append((mono / denominator * 100) if denominator else 0)
        bi_values.append((bi / denominator * 100) if denominator else 0)

    ax.bar([x - width / 2 for x in x_positions], mono_values, width=width, color="#E15759", label="Monopartite NLS")
    ax.bar([x + width / 2 for x in x_positions], bi_values, width=width, color="#B07AA1", label="Bipartite NLS")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Proteins (%)")
    ax.set_xlabel("HD type")
    ax.set_title("Classical NLS type by HD type")
    ax.legend(frameon=True, fontsize=8)
    for x, mono, bi, denominator, mono_pct, bi_pct in zip(x_positions, mono_counts, bi_counts, denominators, mono_values, bi_values):
        ax.text(x - width / 2, mono_pct, f"{mono}/{denominator}", ha="center", va="bottom", fontsize=8)
        ax.text(x + width / 2, bi_pct, f"{bi}/{denominator}", ha="center", va="bottom", fontsize=8)
    _clean_axes(ax)


def _fraction_stats_by_type(typed_df, column: str) -> tuple[list[str], list[float], list[int], list[int]]:
    labels = _labels_with_known_values(typed_df, column)
    fractions: list[float] = []
    numerators: list[int] = []
    denominators: list[int] = []
    for label in labels:
        group = typed_df[typed_df["hd_type"] == label]
        values = [_to_bool(value) for value in group.get(column, [])]
        known_values = [value for value in values if value is not None]
        denominator = len(known_values)
        numerator = sum(value is True for value in known_values)
        denominators.append(denominator)
        numerators.append(numerator)
        fractions.append((numerator / denominator * 100) if denominator else 0)
    return labels, fractions, numerators, denominators


def _labels_with_known_values(typed_df, column: str) -> list[str]:
    if column not in typed_df.columns:
        return []
    labels: list[str] = []
    for label in _sorted_hd_labels(typed_df["hd_type"].dropna().unique()):
        group = typed_df[typed_df["hd_type"] == label]
        if any(_to_bool(value) is not None for value in group[column]):
            labels.append(label)
    return labels


def _with_hd_type(summary_df, plot_config: PlotConfig):
    typed_df = summary_df.copy()
    typed_df["hd_type"] = typed_df.apply(lambda row: _infer_hd_type(row, plot_config.hd_type_patterns), axis=1)
    return typed_df


def _save_figure(fig, output_prefix: Path, formats: tuple[str, ...], dpi: int) -> list[Path]:
    written: list[Path] = []
    for fmt in formats:
        output_path = output_prefix.with_suffix(f".{fmt}")
        kwargs = {"dpi": dpi} if fmt == "png" else {}
        fig.savefig(output_path, **kwargs)
        written.append(output_path)
    return written


def _infer_hd_type(row, patterns: dict[str, str]) -> str:
    return _shared_infer_hd_type(row, patterns)



def _disorder_regions_from_row(row) -> list[tuple[int, int]]:
    return _regions_from_json(row.get("disorder_regions_json"))


def _low_complexity_regions_from_row(row) -> list[tuple[int, int]]:
    return _regions_from_json(row.get("low_complexity_regions_json"))

def _deeploc_regions_from_row(row) -> list[tuple[int, int]]:
    raw_json = row.get("deeploc_attention_regions_json") or row.get("nls_regions_json")
    return _regions_from_json(raw_json)


def _classical_nls_regions_from_row(row, nls_type: str) -> list[tuple[int, int]]:
    if nls_type == "monopartite":
        raw_json = row.get("monopartite_nls_regions_json")
    elif nls_type == "bipartite":
        raw_json = row.get("bipartite_nls_regions_json")
    else:
        raw_json = row.get("classical_nls_regions_json")

    if not raw_json:
        return []

    try:
        parsed = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        return []

    regions: list[tuple[int, int]] = []

    for item in parsed:
        if isinstance(item, dict):
            start = _to_float(item.get("start"))
            end = _to_float(item.get("end"))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start = _to_float(item[0])
            end = _to_float(item[1])
        else:
            continue

        if start is not None and end is not None:
            regions.append((int(start), int(end)))

    return regions


def _regions_from_json(raw_json) -> list[tuple[int, int]]:
    if not raw_json or str(raw_json).lower() == "nan":
        return []
    try:
        parsed = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        return []
    regions: list[tuple[int, int]] = []
    for item in parsed:
        if isinstance(item, dict):
            start = _to_float(item.get("start"))
            end = _to_float(item.get("end"))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start = _to_float(item[0])
            end = _to_float(item[1])
        else:
            continue
        if start is not None and end is not None:
            regions.append((int(start), int(end)))
    return regions


def _show_disorder(plot_config: PlotConfig) -> bool:
    return plot_config.show.get("disorder_regions", True)


def _show_low_complexity(plot_config: PlotConfig) -> bool:
    return plot_config.show.get("low_complexity_regions", True)


def _show_attention(plot_config: PlotConfig) -> bool:
    return plot_config.show.get("deeploc_attention_regions", plot_config.show.get("nls_regions", True))


def _show_classical_nls(plot_config: PlotConfig) -> bool:
    return plot_config.show.get("classical_nls_regions", True)


def _hmm_legend_label(row) -> str:
    return "Homeodomain"


def _evalue_label(value: object) -> str:
    numeric = _to_float(value)
    if numeric is None:
        return ""
    return f"iE={numeric:.1e}"


def _bitscore_label(value: object) -> str:
    numeric = _to_float(value)
    if numeric is None:
        return ""
    return f"{numeric:.1f} bits"


def _neg_log10(value: object) -> float:
    numeric = _to_float(value)
    if numeric is None:
        return float("nan")
    if numeric <= 0:
        numeric = EVALUE_ZERO_PSEUDOCOUNT
    return -math.log10(numeric)


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if str(value).lower() == "nan" or str(value) == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool(value: object) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "<na>"}:
        return None
    if isinstance(value, bool):
        return value
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _sorted_hd_labels(labels) -> list[str]:
    return _shared_sorted_hd_labels(labels)


def _hd_label_sort_key(label: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"HD(\d+)", str(label), flags=re.IGNORECASE)
    if match:
        return (0, int(match.group(1)), str(label))
    if str(label).lower() == "unknown":
        return (2, 0, str(label))
    return (1, 0, str(label))


def _draw_no_data(ax, title: str) -> None:
    ax.set_title(title)
    ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", color="#666666")
    _clean_axes(ax)


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E0E0E0", linewidth=0.6, alpha=0.8)


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unnamed"
