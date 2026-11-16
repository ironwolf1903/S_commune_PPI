"""Optional headless batch architecture and aggregate QC plots."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

from .config import PlotConfig
from .hd_types import ANALYSIS_GROUPS


def shorten_protein_label(protein_id: str, max_length: int = 45) -> str:
    """Return a compact display label without changing the underlying identifier."""

    value = str(protein_id)
    if len(value) <= max_length:
        return value
    if max_length <= 3:
        return value[:max_length]
    return f"{value[: max_length - 3]}..."


def create_plots(
    summary_df,
    plot_config: PlotConfig,
    plots_dir: Path,
    domain_hits_df=None,
    nls_counts_df=None,
) -> list[Path]:
    """Create group-organized plots; importing matplotlib is skipped when disabled."""

    del domain_hits_df  # raw-hit data remain available as TSV for specialized plotting
    if not plot_config.enabled:
        return []

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    sequence_root = plots_dir / "sequences"
    aggregate_root = plots_dir / "aggregate"
    aggregate_root.mkdir(parents=True, exist_ok=True)
    for group in ANALYSIS_GROUPS:
        (sequence_root / group).mkdir(parents=True, exist_ok=True)

    written = _plot_sequence_batches(plt, summary_df, plot_config, sequence_root)
    written.extend(_plot_aggregate_distributions(plt, summary_df, plot_config, aggregate_root))
    if nls_counts_df is not None:
        written.extend(_plot_nls_counts(plt, nls_counts_df, plot_config, aggregate_root))
    return written


def _plot_sequence_batches(plt, frame, config: PlotConfig, root: Path) -> list[Path]:
    written: list[Path] = []
    for group in ANALYSIS_GROUPS:
        group_frame = frame[frame["analysis_group"] == group].copy()
        group_frame = group_frame.sort_values(["input_name", "protein_id"], kind="stable")
        for batch_number, start in enumerate(range(0, len(group_frame), config.batch_size), start=1):
            batch = group_frame.iloc[start : start + config.batch_size]
            prefix = root / group / f"sequence_batch_{batch_number:03d}"
            written.extend(_plot_sequence_batch(plt, batch, config, prefix, group))
    return written


def _plot_sequence_batch(plt, batch, config: PlotConfig, prefix: Path, group: str) -> list[Path]:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    protein_color = config.colors.get("protein_line", "#444444")
    disorder_color = config.colors.get("disorder_region", "#E15759")
    envelope_color = config.colors.get("homeodomain_envelope", "#9ECAE1")
    hd_color = config.colors.get("homeodomain", "#4C78A8")
    mono_color = config.colors.get("monopartite_nls", "#D55E00")
    bi_color = config.colors.get("bipartite_nls", "#CC79A7")
    clip_color = config.colors.get("clip_position", "#000000")

    max_length = max((_to_float(value) or 0 for value in batch["protein_length"]), default=1)
    max_length = max(1, max_length)
    fig_height = max(3.4, len(batch) * 0.55 + 1.8)
    fig, ax = plt.subplots(figsize=(17, fig_height))
    labels: list[str] = []

    for y, (_, row) in zip(range(len(batch), 0, -1), batch.iterrows()):
        protein_length = _to_float(row.get("protein_length")) or 0
        ax.hlines(y, 1, protein_length, color=protein_color, linewidth=4, zorder=1)
        if config.show.get("disorder_regions", True):
            for start, end in _regions_from_row(row, "disorder_regions", "disorder_regions_json"):
                ax.hlines(y, start, end, color=disorder_color, linewidth=5, zorder=2)

        hd_start = _to_float(row.get("selected_hd_start"))
        hd_end = _to_float(row.get("selected_hd_end"))
        env_start = _to_float(row.get("selected_env_from"))
        env_end = _to_float(row.get("selected_env_to"))
        if (
            env_start is not None
            and env_end is not None
            and config.show.get("homeodomain_envelope", True)
        ):
            ax.add_patch(
                plt.Rectangle(
                    (env_start, y - 0.22),
                    max(env_end - env_start + 1, 1),
                    0.44,
                    facecolor=envelope_color,
                    edgecolor=hd_color,
                    linewidth=0.7,
                    alpha=0.55,
                    zorder=2.5,
                )
            )
        if hd_start is not None and hd_end is not None:
            ax.add_patch(
                plt.Rectangle(
                    (hd_start, y - 0.16),
                    max(hd_end - hd_start + 1, 1),
                    0.32,
                    color=hd_color,
                    zorder=3,
                )
            )
            if config.show.get("boundaries", True):
                ax.text(hd_start, y + 0.20, f"{int(hd_start)}", fontsize=6, ha="center")
                ax.text(hd_end, y + 0.20, f"{int(hd_end)}", fontsize=6, ha="center")

        if config.show.get("classical_nls_regions", True):
            for start, end in _cnls_regions(row, "monopartite"):
                ax.add_patch(plt.Rectangle((start, y - 0.29), max(end - start + 1, 1), 0.10, color=mono_color, zorder=4))
            for start, end in _cnls_regions(row, "bipartite"):
                ax.add_patch(plt.Rectangle((start, y + 0.19), max(end - start + 1, 1), 0.10, color=bi_color, zorder=4))

        clip = _to_float(row.get("clip_position"))
        if clip is not None and config.show.get("clip_position", True):
            ax.vlines(clip, y - 0.34, y + 0.34, color=clip_color, linewidth=1.2, linestyles="dashed", zorder=5)

        ax.text(max_length * 1.03, y, _row_annotation(row), fontsize=7, ha="left", va="center")
        protein_id = str(row.get("protein_id", ""))
        labels.append(
            protein_id
            if config.label_mode == "full"
            else shorten_protein_label(protein_id, config.max_label_length)
        )

    ax.set_xlim(0, max_length * 1.72)
    ax.set_ylim(0.45, len(batch) + 0.65)
    ax.set_yticks(list(range(len(batch), 0, -1)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Amino acid coordinate")
    ax.set_title(f"{group} protein architectures")
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Line2D([0], [0], color=protein_color, lw=4, label="Protein"),
            Line2D([0], [0], color=disorder_color, lw=5, label="MobiDB-lite disorder"),
            Patch(facecolor=envelope_color, edgecolor=hd_color, alpha=0.55, label="Selected-profile envelope"),
            Patch(facecolor=hd_color, label="HD candidate alignment union"),
            Patch(facecolor=mono_color, label="cNLS monopartite"),
            Patch(facecolor=bi_color, label="cNLS bipartite"),
            Line2D([0], [0], color=clip_color, lw=1.2, ls="--", label="Construct end (last retained aa)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncols=7,
        fontsize=7,
    )
    fig.subplots_adjust(left=0.22, right=0.99, top=0.86, bottom=0.10)
    written = _save(fig, prefix, config)
    plt.close(fig)
    return written


def _row_annotation(row) -> str:
    hmm = str(row.get("selected_hmm") or "no HMM")
    start = _to_float(row.get("selected_hd_start"))
    end = _to_float(row.get("selected_hd_end"))
    length = _to_float(row.get("selected_hd_length"))
    if start is None or end is None or length is None:
        hd_text = "HD: not detected"
    else:
        envelope_start = _to_float(row.get("selected_env_from"))
        envelope_end = _to_float(row.get("selected_env_to"))
        envelope_text = (
            f"; env {int(envelope_start)}-{int(envelope_end)}"
            if envelope_start is not None and envelope_end is not None
            else ""
        )
        hd_text = f"HD candidate {int(start)}-{int(end)} ({int(length)} aa); representative profile {hmm}{envelope_text}"

    locations = str(row.get("deeploc_localizations") or "not run")
    has_nls = _to_bool(row.get("deeploc_has_nls_signal"))
    if has_nls is None:
        signal_text = "NLS not run"
    else:
        signal_text = "NLS" if has_nls else "no NLS signal"
    return f"{hd_text}   DeepLoc: {locations} | {signal_text}"


def _plot_aggregate_distributions(plt, frame, config: PlotConfig, root: Path) -> list[Path]:
    metrics = (
        ("protein_length", "Original protein length (aa)", "original_protein_length_distribution"),
        ("n_terminal_length_before_hd", "N-terminal length before selected HD (aa)", "n_terminal_before_hd_distribution"),
        ("selected_hd_length", "Selected HMM alignment / HD length (aa)", "selected_hd_length_distribution"),
        ("clipped_length", "Selected construct length (aa)", "selected_construct_length_distribution"),
        ("retained_fraction", "Retained fraction", "retained_fraction_distribution"),
    )
    written: list[Path] = []
    for column, xlabel, filename in metrics:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        values = []
        labels = []
        for group in ANALYSIS_GROUPS:
            group_values = [
                value
                for value in (_to_float(raw) for raw in frame.loc[frame["analysis_group"] == group, column])
                if value is not None
            ]
            if group_values:
                values.append(group_values)
                labels.append(group)
        if values:
            ax.boxplot(values, tick_labels=labels, showfliers=True)
            ax.set_ylabel(xlabel)
            ax.set_xlabel("Analysis group")
            ax.grid(axis="y", color="#E0E0E0", linewidth=0.6)
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(xlabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        written.extend(_save(fig, root / filename, config))
        plt.close(fig)
    return written


def _plot_nls_counts(plt, counts, config: PlotConfig, root: Path) -> list[Path]:
    written: list[Path] = []
    specifications = (
        ("deeploc", ("nls_predicted", "no_nls_predicted"), "deeploc_nls_counts", "DeepLoc sorting-signal predictions"),
        ("cnls_mapper", ("none", "monopartite_only", "bipartite_only", "both"), "cnls_mapper_counts", "cNLS Mapper categories"),
        (
            "disagreement",
            (
                "deeploc_yes_classical_yes",
                "deeploc_yes_classical_no",
                "deeploc_no_classical_yes",
                "deeploc_no_classical_no",
            ),
            "deeploc_cnls_disagreement_counts",
            "DeepLoc/cNLS descriptive disagreement",
        ),
    )
    for predictor, categories, filename, title in specifications:
        subset = counts[counts["predictor"] == predictor]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        bottoms = [0 for _ in ANALYSIS_GROUPS]
        for category in categories:
            values = []
            for group in ANALYSIS_GROUPS:
                match = subset[(subset["analysis_group"] == group) & (subset["category"] == category)]
                values.append(int(match["count"].iloc[0]) if len(match) else 0)
            ax.bar(ANALYSIS_GROUPS, values, bottom=bottoms, label=category.replace("_", " "))
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
        ax.set_ylabel("Protein count")
        ax.set_xlabel("Analysis group")
        ax.set_title(title)
        ax.legend(fontsize=7, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        written.extend(_save(fig, root / filename, config))
        plt.close(fig)
    return written


def _regions_from_row(row, text_column: str, json_column: str) -> list[tuple[int, int]]:
    raw_json = row.get(json_column)
    if raw_json and str(raw_json).lower() not in {"nan", "none"}:
        try:
            payload = json.loads(raw_json)
        except (TypeError, json.JSONDecodeError):
            payload = []
        parsed = _region_payload(payload)
        if parsed:
            return parsed
    return _parse_region_text(row.get(text_column))


def _cnls_regions(row, kind: str) -> list[tuple[int, int]]:
    canonical = row.get(f"cnls_{kind}_regions")
    if canonical:
        return _parse_region_text(canonical)
    return _regions_from_row(row, "", f"{kind}_nls_regions_json")


def _region_payload(payload: Iterable[object]) -> list[tuple[int, int]]:
    regions: list[tuple[int, int]] = []
    for item in payload:
        if isinstance(item, dict):
            start, end = _to_float(item.get("start")), _to_float(item.get("end"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            start, end = _to_float(item[0]), _to_float(item[1])
        else:
            continue
        if start is not None and end is not None:
            regions.append((int(start), int(end)))
    return regions


def _parse_region_text(value: object) -> list[tuple[int, int]]:
    if value is None:
        return []
    return [(int(start), int(end)) for start, end in re.findall(r"(\d+)\s*-\s*(\d+)", str(value))]


def _save(fig, prefix: Path, config: PlotConfig) -> list[Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for output_format in config.formats:
        path = prefix.with_suffix(f".{output_format}")
        fig.savefig(path, dpi=config.dpi if output_format == "png" else None)
        written.append(path)
    return written


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(numeric) else numeric


def _to_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None
