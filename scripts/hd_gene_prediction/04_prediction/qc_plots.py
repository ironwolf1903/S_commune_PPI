"""Publication-ready cohort QC tables and figures for Stage 04."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hd_gene_prediction.common.provenance import atomic_write_tsv

CLASS_ORDER = (
    "AaHD1", "AaHD2", "AaHD_unk",
    "AbHD1", "AbHD2", "AbHD_unk",
)
CLASS_COLORS = {
    "AaHD1": "#E69F00", "AaHD2": "#009E73",
    "AaHD_unk": "#999999", "AbHD1": "#CC79A7",
    "AbHD2": "#0072B2", "AbHD_unk": "#4D4D4D",
}
HINT_SUPPORT_BINS = tuple(range(0, 101, 10))
NTERM_MODELS = ("aa_hd1_nterm", "aa_hd2_nterm")
NTERM_LABELS = {
    "aa_hd1_nterm": "Z / HD1 N-terminal",
    "aa_hd2_nterm": "Y / HD2 N-terminal",
}
NTERM_COLORS = {"aa_hd1_nterm": "#D55E00", "aa_hd2_nterm": "#009E73"}
PREDICTION_QC_COLUMNS = (
    "sample", "locus", "candidate_id", "protein_id", "final_class",
    "hd_assignment", "validation_status", "included_in_final_results",
    "protein_length", "hint_support_percent", "supported_cds_exons",
    "total_cds_exons", "supported_cds_introns", "total_cds_introns",
    "full_hd1_bit_score", "full_hd1_evalue", "full_hd2_bit_score",
    "full_hd2_evalue", "homeodomain_start", "pre_homeodomain_length",
    "aa_hd1_nterm_bit_score", "aa_hd1_nterm_evalue",
    "aa_hd1_nterm_start", "aa_hd1_nterm_end", "aa_hd1_nterm_length",
    "aa_hd2_nterm_bit_score", "aa_hd2_nterm_evalue",
    "aa_hd2_nterm_start", "aa_hd2_nterm_end", "aa_hd2_nterm_length",
)


def _strongest_hit(hits: Iterable[Any]) -> Any | None:
    hits = list(hits)
    if not hits:
        return None
    return min(hits, key=lambda item: (
        item.independent_domain_evalue, -item.domain_score,
        -(item.alignment_end - item.alignment_start + 1), item.alignment_start,
    ))


def build_prediction_qc_rows(validated, predictions, hits) -> list[dict[str, Any]]:
    """Build one structural/HMM audit row per validated prediction."""
    prediction_by_id = {item.prediction_id: item for item in predictions}
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for hit in hits:
        grouped[(hit.protein_id, hit.model_key)].append(hit)
    rows = []
    for item in sorted(validated, key=lambda value: value.validation.protein_id):
        validation = item.validation
        prediction = prediction_by_id[item.prediction_id]
        row: dict[str, Any] = {
            "sample": validation.sample,
            "locus": validation.mat_sublocus,
            "candidate_id": validation.candidate_id,
            "protein_id": validation.protein_id,
            "final_class": validation.final_class,
            "hd_assignment": validation.hd_assignment,
            "validation_status": validation.validation_status,
            "included_in_final_results": str(item.included_in_final_results).lower(),
            "protein_length": prediction.protein_length,
            "hint_support_percent": "" if prediction.hint_support_percent is None else prediction.hint_support_percent,
            "supported_cds_exons": prediction.supported_cds_exons or 0,
            "total_cds_exons": prediction.total_cds_exons or 0,
            "supported_cds_introns": prediction.supported_cds_introns or 0,
            "total_cds_introns": prediction.total_cds_introns or 0,
            "full_hd1_bit_score": "" if validation.full_hd1_score is None else validation.full_hd1_score,
            "full_hd1_evalue": "" if validation.full_hd1_evalue is None else validation.full_hd1_evalue,
            "full_hd2_bit_score": "" if validation.full_hd2_score is None else validation.full_hd2_score,
            "full_hd2_evalue": "" if validation.full_hd2_evalue is None else validation.full_hd2_evalue,
            "homeodomain_start": "" if validation.homeodomain_start is None else validation.homeodomain_start,
            "pre_homeodomain_length": "" if validation.pre_hd_length is None else validation.pre_hd_length,
        }
        for model in NTERM_MODELS:
            hit = _strongest_hit(grouped.get((prediction.protein_id, model), ()))
            row[f"{model}_bit_score"] = "" if hit is None else hit.domain_score
            row[f"{model}_evalue"] = "" if hit is None else hit.independent_domain_evalue
            row[f"{model}_start"] = "" if hit is None else hit.alignment_start
            row[f"{model}_end"] = "" if hit is None else hit.alignment_end
            row[f"{model}_length"] = "" if hit is None else hit.alignment_end - hit.alignment_start + 1
        rows.append(row)
    return rows


def _number(row: Mapping[str, Any], key: str) -> float | None:
    value = row.get(key)
    return None if value in {None, ""} else float(value)


def _neglog(value: float) -> float:
    return min(300.0, -math.log10(max(value, 1e-300)))


def _bins(values) -> int:
    return min(35, max(6, int(math.sqrt(max(1, len(values)))) * 2))


def _histogram_bins(values):
    """Avoid sub-residue bars for tightly clustered integer measurements."""

    if not values:
        return 1
    low, high = min(values), max(values)
    integer_values = all(math.isclose(value, round(value)) for value in values)
    integer_span = int(round(high)) - int(round(low)) + 1
    if integer_values and integer_span <= 35:
        first = int(round(low)) - 0.5
        return tuple(first + index for index in range(integer_span + 1))
    return _bins(values)


def _full_hmm_plot_data(rows, *, evalues: bool):
    """Retain proteins with zero, one, or two reported full-HMM hits."""

    suffix = "evalue" if evalues else "bit_score"
    transform = _neglog if evalues else float
    raw: dict[str, list[tuple[float | None, float | None]]] = {}
    observed: list[float] = []
    for hd_class in CLASS_ORDER:
        pairs = [
            (_number(row, f"full_hd1_{suffix}"),
             _number(row, f"full_hd2_{suffix}"))
            for row in rows if row["final_class"] == hd_class
        ]
        raw[hd_class] = pairs
        observed.extend(
            transform(value) for pair in pairs for value in pair
            if value is not None
        )
    low, high = (min(observed), max(observed)) if observed else (0.0, 1.0)
    span = max(1.0, high - low)
    pad = max(1.0, span * 0.06)
    no_hit = low - pad
    plot_low, plot_high = no_hit - pad * 0.45, high + pad
    points: dict[str, list[tuple[float, float, str]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for hd_class, pairs in raw.items():
        class_points = []
        class_counts = {"both": 0, "hd1_only": 0, "hd2_only": 0, "neither": 0}
        for hd1, hd2 in pairs:
            status = (
                "both" if hd1 is not None and hd2 is not None
                else "hd1_only" if hd1 is not None
                else "hd2_only" if hd2 is not None
                else "neither"
            )
            class_counts[status] += 1
            class_points.append((
                no_hit if hd1 is None else transform(hd1),
                no_hit if hd2 is None else transform(hd2),
                status,
            ))
        points[hd_class] = class_points
        counts[hd_class] = class_counts
    return points, counts, no_hit, plot_low, plot_high


def _style(axis) -> None:
    axis.grid(axis="y", color="#E6E6E6", linewidth=.65, alpha=.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)


def _panels(plt, figsize=(14, 7), sharex=False, sharey=False):
    figure, axes = plt.subplots(2, 3, figsize=figsize, sharex=sharex, sharey=sharey)
    return figure, dict(zip(CLASS_ORDER, axes.flat))


def _save(plt, figure, directory: Path, stem: str) -> list[Path]:
    paths = []
    for suffix in (".png", ".pdf"):
        path = directory / f"{stem}{suffix}"
        temporary = directory / f".{stem}.tmp{suffix}"
        figure.savefig(temporary, dpi=300, bbox_inches="tight", facecolor="white")
        os.replace(temporary, path)
        paths.append(path)
    plt.close(figure)
    return paths


def _hist_panels(plt, rows, directory, *, key, stem, title, xlabel):
    figure, axes = _panels(plt, sharex=True)
    for hd_class, axis in axes.items():
        values = [_number(row, key) for row in rows if row["final_class"] == hd_class]
        values = [value for value in values if value is not None]
        if values:
            axis.hist(values, bins=_histogram_bins(values),
                      color=CLASS_COLORS[hd_class],
                      edgecolor=CLASS_COLORS[hd_class], linewidth=.7,
                      alpha=.88)
            median = sorted(values)[len(values) // 2]
            axis.axvline(median, color="#222222", linestyle="--", linewidth=1)
            axis.text(.98, .93, f"median={median:.0f}",
                      transform=axis.transAxes, ha="right", va="top", fontsize=8)
        axis.set_title(
            f"{hd_class} (n={len(values)})",
            color=CLASS_COLORS[hd_class], fontweight="bold",
        )
        axis.set(xlabel=xlabel, ylabel="Proteins")
        _style(axis)
    figure.suptitle(title, fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory, stem)


def _full_hmm_panels(plt, rows, directory, *, evalues: bool):
    figure, axes = _panels(plt, figsize=(14, 8), sharex=True, sharey=True)
    points, counts, no_hit, low, high = _full_hmm_plot_data(
        rows, evalues=evalues
    )
    markers = {
        "both": "o", "hd1_only": "v", "hd2_only": ">", "neither": "X",
    }
    for hd_class, axis in axes.items():
        class_points = points[hd_class]
        for status, marker in markers.items():
            selected = [(x, y) for x, y, category in class_points
                        if category == status]
            if selected:
                axis.scatter(
                    [x for x, _ in selected], [y for _, y in selected],
                    color=CLASS_COLORS[hd_class], marker=marker,
                    s=24 if status != "neither" else 34, alpha=.7,
                    edgecolor="white", linewidth=.3,
                )
        axis.plot((no_hit, high), (no_hit, high), "--",
                  color="#666666", linewidth=.8)
        axis.axvline(no_hit, color="#AAAAAA", linestyle=":", linewidth=.8)
        axis.axhline(no_hit, color="#AAAAAA", linestyle=":", linewidth=.8)
        axis.set_xlim(low, high); axis.set_ylim(low, high)
        class_counts = counts[hd_class]
        total = len(class_points)
        axis.set_title(
            f"{hd_class} (n={total})", color=CLASS_COLORS[hd_class],
            fontweight="bold",
        )
        axis.text(
            .98, .04,
            "both={both}  HD1-only={hd1_only}\n"
            "HD2-only={hd2_only}  neither={neither}".format(**class_counts),
            transform=axis.transAxes, ha="right", va="bottom", fontsize=6.7,
            color="#444444",
        )
        metric = "−log₁₀(E-value)" if evalues else "full-sequence bit score"
        axis.set(
            xlabel=f"HD1 {metric}", ylabel=f"HD2 {metric}\n"
            "Dotted lower boundary = no reported hit",
        )
        _style(axis)
    figure.suptitle(f"Full-protein HMM {'E-value strength' if evalues else 'bit scores'} by assigned class", fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory,
                 "full_hmm_evalues_by_hd_class" if evalues else "full_hmm_bit_scores_by_hd_class")


def _legacy_full_hmm(plt, rows, directory):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, evalues in zip(axes, (False, True)):
        points, _, no_hit, low, high = _full_hmm_plot_data(
            rows, evalues=evalues
        )
        for hd_class in CLASS_ORDER:
            class_points = points[hd_class]
            axis.scatter(
                [x for x, _, _ in class_points],
                [y for _, y, _ in class_points],
                color=CLASS_COLORS[hd_class], s=20, alpha=.65,
                edgecolor="white", linewidth=.25,
                label=f"{hd_class} (n={len(class_points)})",
            )
        axis.plot((no_hit, high), (no_hit, high), "--",
                  color="#666666", linewidth=.8)
        axis.axvline(no_hit, color="#AAAAAA", linestyle=":", linewidth=.8)
        axis.axhline(no_hit, color="#AAAAAA", linestyle=":", linewidth=.8)
        axis.set_xlim(low, high); axis.set_ylim(low, high)
    for axis, metric in zip(axes, ("full-sequence bit score", "−log₁₀(E-value)")):
        axis.set(xlabel=f"Full HD1 {metric}", ylabel=f"Full HD2 {metric}")
        _style(axis)
    axes[0].legend(fontsize=7, frameon=False)
    figure.suptitle("Full-protein HMMER evidence", fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory, "full_hd1_hd2_scores")


def _nterm_evidence(plt, rows, directory, thresholds):
    figure, axes = _panels(plt, figsize=(14, 8), sharex=True, sharey=True)
    for hd_class, axis in axes.items():
        for model in NTERM_MODELS:
            pairs = [(_number(row, f"{model}_evalue"), _number(row, f"{model}_bit_score"))
                     for row in rows if row["final_class"] == hd_class]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            axis.scatter([_neglog(a) for a, _ in pairs], [b for _, b in pairs],
                         color=NTERM_COLORS[model], s=19, alpha=.68,
                         edgecolor="white", linewidth=.25,
                         label=f"{NTERM_LABELS[model]} (n={len(pairs)})")
            if model in thresholds:
                axis.axhline(thresholds[model], color=NTERM_COLORS[model], linestyle=":", linewidth=.9)
        class_count = sum(row["final_class"] == hd_class for row in rows)
        axis.set_title(
            f"{hd_class} (n={class_count})",
            color=CLASS_COLORS[hd_class], fontweight="bold",
        )
        axis.set(xlabel="Independent-domain −log₁₀(E-value), capped at 300", ylabel="Domain bit score")
        axis.legend(fontsize=6.4, frameon=False); _style(axis)
    figure.suptitle("N-terminal HMM evidence across Aa and Ab predictions\nDotted lines are configured score thresholds; off-class scans are QC-only", fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory, "nterminal_hmm_evidence_by_hd_class")


def _nterm_lengths(plt, rows, directory):
    figure, axes = _panels(plt, figsize=(14, 8), sharex=True)
    for hd_class, axis in axes.items():
        for model in NTERM_MODELS:
            values = [_number(row, f"{model}_length") for row in rows if row["final_class"] == hd_class]
            values = [value for value in values if value is not None]
            if values:
                axis.hist(values, bins=_bins(values), color=NTERM_COLORS[model], alpha=.4,
                          edgecolor=NTERM_COLORS[model], linewidth=1)
            axis.plot(
                [], [], color=NTERM_COLORS[model], linewidth=5, alpha=.4,
                label=f"{NTERM_LABELS[model]} (n={len(values)})",
            )
        class_count = sum(row["final_class"] == hd_class for row in rows)
        axis.set_title(
            f"{hd_class} (n={class_count})",
            color=CLASS_COLORS[hd_class], fontweight="bold",
        )
        axis.set(xlabel="Strongest N-terminal HMM alignment length (aa)", ylabel="Proteins")
        handles, labels = axis.get_legend_handles_labels()
        axis.legend(handles, labels, fontsize=6.4, frameon=False)
        _style(axis)
    figure.suptitle("Predicted N-terminal domain lengths by HD class", fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory, "nterminal_domain_lengths_by_hd_class")


def _hint_support(plt, rows, directory):
    figure, axes = _panels(plt, sharex=True)
    for hd_class, axis in axes.items():
        values = [_number(row, "hint_support_percent") for row in rows if row["final_class"] == hd_class]
        values = [value for value in values if value is not None]
        if values:
            axis.hist(
                values, bins=HINT_SUPPORT_BINS,
                color=CLASS_COLORS[hd_class], edgecolor="white",
            )
        axis.text(.98, .93, f"n={len(values)}\nzero support={sum(v == 0 for v in values)}",
                  transform=axis.transAxes, ha="right", va="top", fontsize=8)
        axis.set_title(
            f"{hd_class} (n={len(values)})",
            color=CLASS_COLORS[hd_class], fontweight="bold",
        )
        axis.set(xlabel="Transcript supported by hints (%)", ylabel="Proteins", xlim=(-1, 101)); _style(axis)
    figure.suptitle("Protein-hint support of candidate-associated AUGUSTUS predictions", fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory, "augustus_hint_support_by_hd_class")


def _candidate_recovery(plt, rows, directory):
    if not rows:
        return []
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    loci = ("mat_Aa", "mat_Ab")
    statuses = (("prediction_with_protein_support", "Prediction + protein support", "#009E73"),
                ("prediction_without_protein_support", "Prediction, zero protein support", "#F0E442"),
                ("no_prediction", "No prediction", "#D55E00"))
    bottoms = [0, 0]
    for status, label, color in statuses:
        values = [sum(row["locus"] == locus and row["recovery_status"] == status for row in rows) for locus in loci]
        axes[0].bar(loci, values, bottom=bottoms, color=color, edgecolor="white", label=label)
        bottoms = [a+b for a, b in zip(bottoms, values)]
    locus_counts = [sum(row["locus"] == locus for row in rows) for locus in loci]
    axes[0].set(
        title=f"Run-wide candidate recovery (n={len(rows)})",
        ylabel="Selected candidates",
    )
    axes[0].set_xticks(
        range(len(loci)),
        [f"{locus}\n(n={count})" for locus, count in zip(loci, locus_counts)],
    )
    axes[0].legend(fontsize=7, frameon=False); _style(axes[0])
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["sample"], row["locus"])].append(row)
    sample_group_counts = []
    for index, locus in enumerate(loci):
        fractions = [sum(r["recovery_status"] != "no_prediction" for r in group)/len(group)
                     for (sample, item_locus), group in sorted(grouped.items()) if item_locus == locus]
        sample_group_counts.append(len(fractions))
        offsets = [((position % 9)-4)*.012 for position in range(len(fractions))]
        axes[1].scatter([index+offset for offset in offsets], fractions,
                        color="#E69F00" if locus == "mat_Aa" else "#CC79A7",
                        s=22, alpha=.68, edgecolor="white", linewidth=.3)
        if fractions:
            median = sorted(fractions)[len(fractions)//2]
            axes[1].hlines(median, index-.22, index+.22, color="#222222", linewidth=2)
    axes[1].set_xticks(
        (0, 1),
        [f"{locus}\n(n={count})" for locus, count in zip(loci, sample_group_counts)],
    )
    axes[1].set_ylim(-.03, 1.03)
    axes[1].set(
        title=("Recovery consistency across samples "
               f"(n={sum(sample_group_counts)} sample–locus groups)"),
        ylabel="Per-sample recovered fraction",
    )
    _style(axes[1])
    figure.suptitle("AUGUSTUS candidate recovery and protein-hint use", fontweight="bold")
    figure.tight_layout()
    return _save(plt, figure, directory, "candidate_prediction_recovery")


def plot_qc(validated, predictions, hits, directory: Path, *, model_thresholds=None, candidate_rows=()) -> list[Path]:
    """Write Stage-04 cohort metrics and matched PNG/PDF QC figures."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                                "axes.labelsize": 9, "figure.titlesize": 12,
                                "pdf.fonttype": 42, "ps.fonttype": 42})
    directory.mkdir(parents=True, exist_ok=True)
    rows = build_prediction_qc_rows(validated, predictions, hits)
    table = directory / "prediction_qc_metrics.tsv"
    atomic_write_tsv(table, PREDICTION_QC_COLUMNS, rows)
    paths = [table]
    paths += _hist_panels(plt, rows, directory, key="protein_length",
                          stem="protein_length_by_hd_class",
                          title="Predicted MAT protein lengths by HD class",
                          xlabel="Predicted protein length (aa)")
    paths += _full_hmm_panels(plt, rows, directory, evalues=False)
    paths += _full_hmm_panels(plt, rows, directory, evalues=True)
    paths += _legacy_full_hmm(plt, rows, directory)
    paths += _nterm_evidence(plt, rows, directory, model_thresholds or {})
    paths += _nterm_lengths(plt, rows, directory)
    paths += _hint_support(plt, rows, directory)
    paths += _hist_panels(plt, rows, directory, key="pre_homeodomain_length",
                          stem="pre_homeodomain_lengths",
                          title="Position of the supported homeodomain",
                          xlabel="Residues before supported homeodomain")
    paths += _candidate_recovery(plt, candidate_rows, directory)
    return paths


__all__ = ["PREDICTION_QC_COLUMNS", "build_prediction_qc_rows", "plot_qc"]
