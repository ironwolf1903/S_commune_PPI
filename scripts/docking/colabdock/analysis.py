"""Stage 04: label-aware descriptive analysis without classification."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from scripts.docking.common import atomic_text, number, read_tsv, write_json, write_tsv
from scripts.docking.hdockking.stages.labels import label_pairs
from .core import proteins, require_stage, run_stage


STYLES = {
    "explicit_inferred_positive": ("#167c3a", "D", "Explicit positive + rule-supported"),
    "explicit_positive": ("#239447", "o", "Explicit positive"),
    "inferred_positive": ("#239447", "x", "Rule-inferred positive"),
    "explicit_inferred_negative": ("#a82424", "D", "Explicit negative + rule-supported"),
    "explicit_negative": ("#cc3434", "o", "Explicit negative"),
    "inferred_negative": ("#cc3434", "x", "Rule-inferred negative"),
    "unknown": ("#8a8a8a", ".", "Unknown"),
}


def display_group(row):
    if row.get("label") in {"positive", "negative"}:
        if row.get("label_kind") == "explicit" and row.get("inferred_label") == row["label"]:
            return f"explicit_inferred_{row['label']}"
        prefix = "explicit" if row.get("label_kind") == "explicit" else "inferred"
        return f"{prefix}_{row['label']}"
    return "unknown"


def plot_runtime(settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts = []

    def save(fig, directory, name):
        for extension in settings["formats"]:
            path = directory / f"{name}.{extension}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=settings["dpi"], bbox_inches="tight")
            artifacts.append(path)
        plt.close(fig)

    return plt, save, artifacts


def finite(rows, key):
    return [number(row.get(key)) for row in rows if math.isfinite(number(row.get(key)))]


def labeled_scatter(plt, save, rows, xkey, ykey, xlabel, ylabel, title, directory, name):
    fig, axis = plt.subplots(figsize=(7, 5))
    present = False
    for group, (color, marker, label) in STYLES.items():
        points = [(number(row.get(xkey)), number(row.get(ykey))) for row in rows
                  if display_group(row) == group]
        points = [(x, y) for x, y in points if math.isfinite(x) and math.isfinite(y)]
        if points:
            axis.scatter(*zip(*points), color=color, marker=marker, alpha=.72, s=30,
                         label=f"{label} (n={len(points)})")
            present = True
    if present:
        axis.legend(fontsize=8)
    else:
        axis.text(.5, .5, "No finite measurements", transform=axis.transAxes, ha="center")
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    save(fig, directory, name)


def create_plots(config, out, rows, model_rows):
    settings = config["04_analysis"]
    enabled = settings["plots"]
    plt, save, artifacts = plot_runtime(settings)
    plot_root = out / "plots"
    table_root = out / "tables" / "plot_inputs"

    heatmaps = {
        "heatmap_delta_g": ("delta_g_median", "PRODIGY median ΔG (kcal/mol)"),
        "heatmap_pkd": ("pkd_median", "PRODIGY median pKd"),
        "heatmap_iptm": ("iptm_median", "Median ColabDock ipTM"),
    }
    requested = [(name, *heatmaps[name]) for name in heatmaps if enabled[name]]
    if requested:
        identifiers = sorted({row["protein_a"] for row in rows} | {row["protein_b"] for row in rows})
        positions = {protein: index for index, protein in enumerate(identifiers)}
        axis_path = table_root / "heatmap_axis.tsv"
        write_tsv(axis_path, [{"axis_index": index + 1, "protein_id": protein}
                              for index, protein in enumerate(identifiers)])
        artifacts.append(axis_path)
        for name, key, title in requested:
            matrix = np.full((len(identifiers), len(identifiers)), np.nan)
            for row in rows:
                value = number(row.get(key))
                i, j = positions[row["protein_a"]], positions[row["protein_b"]]
                matrix[i, j] = matrix[j, i] = value
            fig, axis = plt.subplots(figsize=(9, 8))
            image = axis.imshow(np.ma.masked_invalid(matrix), cmap="viridis")
            fig.colorbar(image, ax=axis, shrink=.75)
            labels = [str(index + 1) for index in range(len(identifiers))]
            axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
            axis.set_yticks(range(len(labels)), labels, fontsize=7)
            axis.set(title=title, xlabel="Protein index", ylabel="Protein index")
            save(fig, plot_root / "heatmaps", name)

    distributions = {
        "distribution_delta_g": ("delta_g_median", "Median PRODIGY ΔG (kcal/mol)"),
        "distribution_pkd": ("pkd_median", "Median PRODIGY pKd"),
        "distribution_iptm": ("iptm_median", "Median ColabDock ipTM"),
        "distribution_interface_plddt": ("interface_plddt_mean_median", "Median interface pLDDT"),
    }
    for name, (key, xlabel) in distributions.items():
        if not enabled[name]:
            continue
        fig, axis = plt.subplots(figsize=(8, 5))
        present = False
        for group, (color, _, label) in STYLES.items():
            values = finite([row for row in rows if display_group(row) == group], key)
            if values:
                linestyle = "--" if group.startswith("inferred") else "-"
                axis.hist(values, bins=settings["histogram_bins"], histtype="step",
                          color=color, linestyle=linestyle, linewidth=2,
                          label=f"{label} (n={len(values)})")
                present = True
        if present:
            axis.legend(fontsize=8)
        axis.set(xlabel=xlabel, ylabel="Unordered protein pairs", title=f"{xlabel} by interaction label")
        save(fig, plot_root / "distributions", name)

    scatter_specs = {
        "iptm_vs_delta_g": ("iptm_median", "delta_g_median", "Median ipTM", "Median ΔG (kcal/mol)"),
        "bsa_vs_delta_g": ("buried_surface_area_median", "delta_g_median", "Median buried surface area (Å²)", "Median ΔG (kcal/mol)"),
        "interface_plddt_vs_delta_g": ("interface_plddt_mean_median", "delta_g_median", "Median interface pLDDT", "Median ΔG (kcal/mol)"),
        "contacts_vs_delta_g": ("contact_count_median", "delta_g_median", "Median residue contacts", "Median ΔG (kcal/mol)"),
    }
    for name, (xkey, ykey, xlabel, ylabel) in scatter_specs.items():
        if enabled[name]:
            labeled_scatter(plt, save, rows, xkey, ykey, xlabel, ylabel,
                            f"{xlabel} and predicted affinity", plot_root / "metric_relationships", name)

    if enabled["restraint_error_vs_delta_g"]:
        labeled_scatter(plt, save, rows, "restraint_error_mean_median", "delta_g_median",
                        "Median restraint distance error (Å)", "Median ΔG (kcal/mol)",
                        "Restraint error and predicted affinity",
                        plot_root / "restraint_diagnostics", "restraint_error_vs_delta_g")
    if enabled["restraint_satisfaction_vs_delta_g"]:
        labeled_scatter(plt, save, rows, "restraint_satisfaction_fraction_median", "delta_g_median",
                        "Median native restraint-satisfaction fraction", "Median ΔG (kcal/mol)",
                        "Restraint satisfaction and predicted affinity",
                        plot_root / "restraint_diagnostics", "restraint_satisfaction_vs_delta_g")

    if enabled["top_model_variability"]:
        grouped = defaultdict(list)
        for model in model_rows:
            value = number(model.get("delta_g"))
            if math.isfinite(value):
                grouped[model["pair_id"]].append(value)
        selected = sorted(grouped)
        mapping = {row["pair_id"]: row for row in rows}
        index_path = table_root / "variability_pairs.tsv"
        write_tsv(index_path, [{"plot_index": index + 1, "pair_id": pair_id,
                                "protein_a": mapping[pair_id]["protein_a"],
                                "protein_b": mapping[pair_id]["protein_b"]}
                               for index, pair_id in enumerate(selected)],
                  ["plot_index", "pair_id", "protein_a", "protein_b"])
        artifacts.append(index_path)
        fig, axis = plt.subplots(figsize=(max(10, len(selected) * .16), 5))
        if selected:
            axis.boxplot([grouped[pair_id] for pair_id in selected], showfliers=False,
                         tick_labels=[str(index + 1) for index in range(len(selected))])
        axis.set(xlabel="Pair index", ylabel="PRODIGY ΔG (kcal/mol)",
                 title="Variation among the five ranked models")
        save(fig, plot_root / "model_variability", "top_model_variability")

    if enabled["pca"]:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        features = settings["pca_features"]
        usable = [row for row in rows if row.get("scoring_status") == "completed"]
        if len(usable) >= 3:
            matrix = np.asarray([[number(row.get(feature)) for feature in features] for row in usable])
            for column in range(matrix.shape[1]):
                values = matrix[:, column]
                finite_values = values[np.isfinite(values)]
                values[~np.isfinite(values)] = np.median(finite_values) if finite_values.size else 0.0
            coordinates = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(matrix))
            pca_rows = [{"pair_id": row["pair_id"], "protein_a": row["protein_a"],
                         "protein_b": row["protein_b"], "label": row["label"],
                         "label_kind": row["label_kind"], "display_group": display_group(row),
                         "PC1": point[0], "PC2": point[1]}
                        for row, point in zip(usable, coordinates)]
            path = table_root / "pca_coordinates.tsv"
            write_tsv(path, pca_rows)
            artifacts.append(path)
            fig, axis = plt.subplots(figsize=(7, 6))
            for group, (color, marker, label) in STYLES.items():
                points = [(row["PC1"], row["PC2"]) for row in pca_rows if row["display_group"] == group]
                if points:
                    axis.scatter(*zip(*points), color=color, marker=marker, alpha=.75,
                                 label=f"{label} (n={len(points)})")
            axis.legend(fontsize=8)
            axis.set(xlabel="PC1", ylabel="PC2", title="Unsupervised PCA of docking metrics")
            save(fig, plot_root / "pca", "metrics_pca")
    return artifacts


def group_summaries(rows, metrics):
    output = []
    for group in STYLES:
        selected = [row for row in rows if display_group(row) == group]
        for metric in metrics:
            values = finite(selected, metric)
            output.append({"display_group": group, "metric": metric, "n": len(values),
                           "mean": float(np.mean(values)) if values else "",
                           "median": float(np.median(values)) if values else "",
                           "standard_deviation": float(np.std(values)) if values else ""})
    return output


def run_analysis(config, force=False):
    require_stage(config, "03_scoring")
    score_dir = config.stage("03_scoring")
    pair_rows = read_tsv(score_dir / "pair_tables" / "pair_metrics.tsv", ["pair_id", "protein_a", "protein_b"])
    model_rows = read_tsv(score_dir / "model_tables" / "model_metrics.tsv")
    metadata = proteins(config)
    explicit = read_tsv(config.inputs["known_interactions"],
                        ["protein_a", "protein_b", "label", "source", "confidence"])
    settings = config["04_analysis"]
    if set(settings["rule_order"]) != set(settings["rules"]):
        raise ValueError("rule_order must contain every label rule exactly once")
    labels = {row["pair_id"]: row for row in label_pairs(metadata, pair_rows, explicit, settings)}
    inputs = [score_dir / "complete.json", config.inputs["proteins"], config.inputs["known_interactions"]]

    def work(out):
        merged = [{**row, **labels[row["pair_id"]], "display_group": display_group(labels[row["pair_id"]])}
                  for row in pair_rows]
        pair_path = out / "tables" / "pair_metrics.tsv"
        label_path = out / "tables" / "labels.tsv"
        counts_path = out / "tables" / "label_counts.tsv"
        summaries_path = out / "tables" / "group_summaries.tsv"
        write_tsv(pair_path, merged)
        write_tsv(label_path, list(labels.values()))
        counts = Counter(row["display_group"] for row in merged)
        write_tsv(counts_path, [{"display_group": group, "pair_count": counts.get(group, 0)}
                                for group in STYLES])
        metrics = ["delta_g_median", "pkd_median", "iptm_median", "interface_plddt_mean_median",
                   "contact_count_median", "buried_surface_area_median", "restraint_error_mean_median"]
        write_tsv(summaries_path, group_summaries(merged, metrics))
        artifacts = [pair_path, label_path, counts_path, summaries_path]
        artifacts.extend(create_plots(config, out, merged, model_rows))
        report = out / "reports" / "pilot_summary.md"
        explicit_positives = counts.get("explicit_positive", 0) + counts.get("explicit_inferred_positive", 0)
        explicit_negatives = counts.get("explicit_negative", 0) + counts.get("explicit_inferred_negative", 0)
        atomic_text(report, "# ColabDock A-alpha pilot\n\n"
                    f"- Proteins: {len(metadata)}\n"
                    f"- Unordered pairs: {len(merged)}\n"
                    f"- Successfully scored: {sum(row.get('scoring_status') == 'completed' for row in merged)}\n"
                    f"- Explicit positives: {explicit_positives}\n"
                    f"- Explicit positives also supported by a rule: {counts.get('explicit_inferred_positive', 0)}\n"
                    f"- Rule-inferred positives: {counts.get('inferred_positive', 0)}\n"
                    f"- Explicit negatives: {explicit_negatives}\n"
                    f"- Explicit negatives also supported by a rule: {counts.get('explicit_inferred_negative', 0)}\n"
                    f"- Rule-inferred negatives: {counts.get('inferred_negative', 0)}\n"
                    f"- Unknown pairs: {counts.get('unknown', 0)}\n\n"
                    "This stage is descriptive. It does not train a classifier or assign predicted labels.\n")
        summary_json = out / "reports" / "summary.json"
        write_json(summary_json, {"proteins": len(metadata), "pairs": len(merged),
                                  "label_counts": dict(counts), "classification_performed": False})
        return [*artifacts, report, summary_json]

    run_stage(config, "04_analysis", inputs, work, force=force)
