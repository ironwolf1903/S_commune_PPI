"""Label-aware descriptive figures for the three-stage HADDOCK pipeline."""
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from ..core.common import number, read_tsv, write_json, write_tsv


LABEL_STYLES = {
    "explicit_inferred_positive": {
        "color": "#146c43", "name": "Explicit positive + rule-supported", "marker": "D"},
    "explicit_positive": {
        "color": "#238b45", "name": "Explicit positive", "marker": "o"},
    "inferred_positive": {
        "color": "#74c476", "name": "Rule-inferred positive", "marker": "^"},
    "explicit_inferred_negative": {
        "color": "#99000d", "name": "Explicit negative + rule-supported", "marker": "D"},
    "explicit_negative": {
        "color": "#cb181d", "name": "Explicit negative", "marker": "o"},
    "inferred_negative": {
        "color": "#fb6a4a", "name": "Rule-inferred negative", "marker": "^"},
    "unknown": {"color": "#8c8c8c", "name": "Unknown", "marker": "s"},
}


def plot_label_group(row):
    """Return a display group without turning inferred rules into predictions."""
    label, kind = row.get("label"), row.get("label_kind")
    if label in {"positive", "negative"} and kind in {"explicit", "inferred_rule"}:
        if kind == "explicit" and row.get("inferred_label") == label:
            return f"explicit_inferred_{label}"
        return f"{'explicit' if kind == 'explicit' else 'inferred'}_{label}"
    return "unknown"


def _plot_runtime(out, settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts = []

    def save(fig, category, name):
        for extension in settings["formats"]:
            path = Path(out) / "plots" / category / f"{name}.{extension}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=settings["dpi"], bbox_inches="tight")
            artifacts.append(path)
        plt.close(fig)

    def blank(ax, text="No finite measurements available"):
        ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center", wrap=True)

    return plt, artifacts, save, blank


def _self_nonself(rows):
    selfs = {row["protein_a"]: number(row.get("delta_g_median")) for row in rows
             if row["protein_a"] == row["protein_b"]}
    differences = []
    for row in rows:
        if row["protein_a"] == row["protein_b"]:
            continue
        for side, other in [("a", "b"), ("b", "a")]:
            baseline = selfs.get(row["protein_" + side], float("nan"))
            delta_g = number(row.get("delta_g_median"))
            if math.isfinite(baseline) and math.isfinite(delta_g):
                differences.append({
                    "pair_id": row["pair_id"], "protein_a": row["protein_a"],
                    "protein_b": row["protein_b"], "focal_protein": row["protein_" + side],
                    "partner_protein": row["protein_" + other],
                    "nonself_minus_self_delta_g": delta_g - baseline,
                    "label": row["label"], "label_kind": row["label_kind"],
                    "plot_label_group": plot_label_group(row),
                })
    return differences


def run_docking_plots(config, out, rows):
    """Generate one nonduplicated, label-aware analysis suite."""
    settings = config["03_analysis"]
    enabled = settings["plots"]
    tables = Path(out) / "tables"
    plt, artifacts, save, blank = _plot_runtime(out, settings)

    def labeled_scatter(xkey, ykey, title, xlabel, ylabel, switch, category="relationships"):
        if not enabled[switch]:
            return
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        available = False
        for group, style in LABEL_STYLES.items():
            points = [(number(row.get(xkey)), number(row.get(ykey))) for row in rows
                      if plot_label_group(row) == group]
            points = [(x, y) for x, y in points if math.isfinite(x) and math.isfinite(y)]
            if points:
                ax.scatter(*zip(*points), c=style["color"], marker=style["marker"],
                           edgecolors="none" if style["marker"] != "s" else "white",
                           label=f"{style['name']} (n={len(points)})", s=34, alpha=.78)
                available = True
        if available:
            ax.legend(fontsize=7, frameon=False)
        else:
            blank(ax)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        save(fig, category, switch)

    def categorical_distribution(key, xlabel, switch):
        if not enabled[switch]:
            return
        groups = []
        for group, style in LABEL_STYLES.items():
            values = [number(row.get(key)) for row in rows if plot_label_group(row) == group]
            values = [value for value in values if math.isfinite(value)]
            if values:
                groups.append((group, style, values))
        fig, ax = plt.subplots(figsize=(max(8, 1.45 * len(groups)), 5.5))
        if groups:
            positions = list(range(1, len(groups) + 1))
            boxes = ax.boxplot([values for _, _, values in groups], positions=positions,
                               widths=.55, patch_artist=True, showfliers=False,
                               medianprops={"color": "black", "linewidth": 1.4})
            for box, (_, style, _) in zip(boxes["boxes"], groups):
                box.set(facecolor=style["color"], alpha=.42, edgecolor=style["color"])
            for position, (_, style, values) in zip(positions, groups):
                offsets = np.linspace(-.16, .16, len(values)) if len(values) > 1 else [0]
                ax.scatter(position + np.asarray(offsets), values, color=style["color"],
                           marker=style["marker"], s=24, alpha=.82, edgecolors="none")
            ax.set_xticks(positions,
                          [f"{style['name']}\n(n={len(values)})" for _, style, values in groups],
                          rotation=24, ha="right", fontsize=8)
        else:
            blank(ax)
        ax.set(ylabel=xlabel, xlabel="Evidence category",
               title=f"{xlabel} by explicit evidence and inferred biological rules")
        save(fig, "distributions", switch)

    heatmaps = {
        "heatmap_delta_g": ("delta_g_median", "PRODIGY ΔG, top-N median (kcal/mol)"),
        "heatmap_pkd": ("pkd_median", "PRODIGY pKd, top-N median"),
        "heatmap_haddock_score": ("haddock_score_best", "Best HADDOCK score"),
    }
    selected_heatmaps = [(switch, *value) for switch, value in heatmaps.items()
                         if enabled[switch]]
    if selected_heatmaps:
        ids = sorted({row["protein_a"] for row in rows} | {row["protein_b"] for row in rows})
        positions = {protein: index for index, protein in enumerate(ids)}
        axis_path = tables / "heatmap_axis.tsv"
        write_tsv(axis_path, [{"axis_index": index + 1, "protein_id": protein}
                              for index, protein in enumerate(ids)])
        artifacts.append(axis_path)
        for switch, key, title in selected_heatmaps:
            matrix = np.full((len(ids), len(ids)), np.nan)
            for row in rows:
                i, j = positions[row["protein_a"]], positions[row["protein_b"]]
                matrix[i, j] = matrix[j, i] = number(row.get(key))
            fig, ax = plt.subplots(figsize=(9, 8))
            image = ax.imshow(np.ma.masked_invalid(matrix),
                              cmap=plt.get_cmap("viridis").with_extremes(bad="#eeeeee"))
            fig.colorbar(image, ax=ax, shrink=.75)
            labels = [str(index + 1) for index in range(len(ids))]
            ax.set_xticks(range(len(ids)), labels, rotation=90, fontsize=7)
            ax.set_yticks(range(len(ids)), labels, fontsize=7)
            ax.set(title=title, xlabel="Protein index (tables/heatmap_axis.tsv)",
                   ylabel="Protein index")
            save(fig, "heatmaps", switch)

    categorical_distribution("delta_g_median", "PRODIGY ΔG (kcal/mol)", "distribution_delta_g")
    categorical_distribution("pkd_median", "PRODIGY pKd", "distribution_pkd")
    categorical_distribution("haddock_score_best", "Best HADDOCK score",
                             "distribution_haddock_score")

    labeled_scatter("haddock_score_best", "delta_g_median",
                    "Docking score and predicted affinity", "Best HADDOCK score",
                    "PRODIGY ΔG (kcal/mol)", "haddock_vs_delta_g")
    labeled_scatter("bsa_top_median", "delta_g_median",
                    "Buried surface area and predicted affinity", "Top-model median BSA (Å²)",
                    "PRODIGY ΔG (kcal/mol)", "bsa_vs_delta_g")
    labeled_scatter("air_violation_count_top_median", "delta_g_median",
                    "AIR geometry and predicted affinity",
                    "Median full-set AIR violations (all-atom r⁻⁶)",
                    "PRODIGY ΔG (kcal/mol)", "air_violations_vs_delta_g")
    labeled_scatter("best_cluster_size", "haddock_score_best",
                    "Cluster population and docking score", "Best cluster size",
                    "Best HADDOCK score", "cluster_size", "convergence")
    labeled_scatter("largest_cluster_fraction", "contact_jaccard_mean",
                    "Structural convergence across top models",
                    "Largest cluster / evaluated ensemble", "Mean pairwise contact Jaccard",
                    "cluster_convergence", "convergence")

    if enabled["label_counts"]:
        counts = [(group, style, sum(plot_label_group(row) == group for row in rows))
                  for group, style in LABEL_STYLES.items()]
        counts = [(group, style, count) for group, style, count in counts if count]
        fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(counts)), 5))
        if counts:
            ax.bar(range(len(counts)), [count for _, _, count in counts],
                   color=[style["color"] for _, style, _ in counts])
            ax.set_xticks(range(len(counts)), [style["name"] for _, style, _ in counts],
                          rotation=25, ha="right", fontsize=8)
        else:
            blank(ax)
        ax.set(ylabel="Unordered protein pairs", title="Interaction-label composition")
        save(fig, "distributions", "label_counts")

    if enabled["haddock_score_distributions"]:
        grouped = defaultdict(list)
        for model in read_tsv(config.stage("02_docking") / "models.tsv"):
            value = number(model.get("haddock_score"))
            if math.isfinite(value):
                grouped[model["pair_id"]].append(value)
        selected = sorted(grouped)[:settings["max_pairs_per_overview"]]
        metadata = {row["pair_id"]: row for row in rows}
        index_path = tables / "score_distribution_pairs.tsv"
        write_tsv(index_path, [{"plot_index": index + 1, "pair_id": pair_id,
                                "protein_a": metadata[pair_id]["protein_a"],
                                "protein_b": metadata[pair_id]["protein_b"],
                                "plot_label_group": plot_label_group(metadata[pair_id])}
                               for index, pair_id in enumerate(selected)],
                  ["plot_index", "pair_id", "protein_a", "protein_b", "plot_label_group"])
        artifacts.append(index_path)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        if selected:
            boxes = ax.boxplot([grouped[pair_id] for pair_id in selected],
                               tick_labels=[str(index + 1) for index in range(len(selected))],
                               showfliers=False, patch_artist=True)
            for box, pair_id in zip(boxes["boxes"], selected):
                box.set_facecolor(LABEL_STYLES[plot_label_group(metadata[pair_id])]["color"])
                box.set_alpha(.55)
        else:
            blank(ax)
        ax.set(title="HADDOCK score distributions", xlabel="Pair index (tables/score_distribution_pairs.tsv)",
               ylabel="HADDOCK score")
        save(fig, "distributions", "haddock_score_distributions")

    if enabled["contact_frequencies"]:
        contacts = defaultdict(list)
        for contact in read_tsv(config.stage("02_docking") / "contact_frequencies.tsv"):
            contacts[contact["pair_id"]].append(contact)
        metadata = {row["pair_id"]: row for row in rows}
        if contacts:
            for pair_id, values in sorted(contacts.items()):
                values = sorted(values, key=lambda row: (-float(row["frequency"]),
                                int(row["residue_a"]), int(row["residue_b"])))[:settings["contacts_per_pair"]]
                fig, ax = plt.subplots(figsize=(9, 4))
                color = LABEL_STYLES[plot_label_group(metadata[pair_id])]["color"]
                ax.bar(range(len(values)), [float(row["frequency"]) for row in values], color=color)
                ax.set_xticks(range(len(values)),
                              [f"A{row['residue_a']}:B{row['residue_b']}" for row in values],
                              rotation=90, fontsize=7)
                pair = metadata[pair_id]
                ax.set(title=f"{pair['protein_a']} × {pair['protein_b']}",
                       ylabel="Fraction of scored top models", ylim=(0, 1))
                save(fig, "contacts", pair_id)
        else:
            fig, ax = plt.subplots()
            blank(ax, "No inter-chain contacts available")
            save(fig, "contacts", "unavailable")

    if enabled["self_vs_nonself"]:
        differences = _self_nonself(rows)
        path = tables / "self_nonself_by_label.tsv"
        write_tsv(path, differences,
                  ["pair_id", "protein_a", "protein_b", "focal_protein", "partner_protein",
                   "nonself_minus_self_delta_g", "label", "label_kind", "plot_label_group"])
        artifacts.append(path)
        groups = []
        for group, style in LABEL_STYLES.items():
            values = [row["nonself_minus_self_delta_g"] for row in differences
                      if row["plot_label_group"] == group]
            if values:
                groups.append((style, values))
        fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.45), 5.5))
        if groups:
            boxes = ax.boxplot([values for _, values in groups], patch_artist=True, showfliers=False)
            for box, (style, _) in zip(boxes["boxes"], groups):
                box.set(facecolor=style["color"], alpha=.42, edgecolor=style["color"])
            for position, (style, values) in enumerate(groups, 1):
                offsets = np.linspace(-.16, .16, len(values)) if len(values) > 1 else [0]
                ax.scatter(position + np.asarray(offsets), values, c=style["color"],
                           marker=style["marker"], s=22, alpha=.8, edgecolors="none")
            ax.set_xticks(range(1, len(groups) + 1),
                          [f"{style['name']}\n(n={len(values)})" for style, values in groups],
                          rotation=24, ha="right", fontsize=8)
        else:
            blank(ax, "No matched self/nonself affinity measurements")
        ax.axhline(0, color="black", linewidth=1)
        ax.set(ylabel="ΔG(nonself) − ΔG(self); negative favors nonself",
               xlabel="Evidence category", title="Self versus nonself affinity")
        save(fig, "self_nonself", "self_vs_nonself")

    if enabled["pca"]:
        from sklearn.decomposition import PCA
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        features = settings["pca_features"]
        projected = [row for row in rows
                     if any(math.isfinite(number(row.get(feature))) for feature in features)]
        coordinates, summary = [], {"status": "insufficient_rows", "features": features}
        if len(projected) >= 2 and len(features) >= 2:
            matrix = np.asarray([[number(row.get(feature)) for feature in features]
                                 for row in projected], dtype=float)
            imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(matrix)
            scaled = StandardScaler().fit_transform(imputed)
            if float(np.var(scaled, axis=0).sum()) > np.finfo(float).eps:
                pca = PCA(n_components=2, random_state=settings["random_seed"])
                transformed = pca.fit_transform(scaled)
                for row, values in zip(projected, transformed):
                    coordinates.append({"pair_id": row["pair_id"], "protein_a": row["protein_a"],
                                        "protein_b": row["protein_b"], "pc1": values[0],
                                        "pc2": values[1], "plot_label_group": plot_label_group(row),
                                        "label": row["label"], "label_kind": row["label_kind"],
                                        "label_source": row["label_source"]})
                summary.update(status="computed", rows=len(coordinates),
                               explained_variance_ratio=[float(x) for x in pca.explained_variance_ratio_])
        coord_path, summary_path = tables / "pca_coordinates.tsv", tables / "pca_summary.json"
        write_tsv(coord_path, coordinates,
                  ["pair_id", "protein_a", "protein_b", "pc1", "pc2", "plot_label_group",
                   "label", "label_kind", "label_source"])
        write_json(summary_path, summary)
        artifacts += [coord_path, summary_path]
        fig, ax = plt.subplots(figsize=(8, 6))
        for group, style in LABEL_STYLES.items():
            points = [(float(row["pc1"]), float(row["pc2"])) for row in coordinates
                      if row["plot_label_group"] == group]
            if points:
                ax.scatter(*zip(*points), c=style["color"], marker=style["marker"], s=34,
                           alpha=.78, edgecolors="none", label=f"{style['name']} (n={len(points)})")
        if coordinates:
            variance = summary["explained_variance_ratio"]
            ax.set(xlabel=f"PC1 ({variance[0] * 100:.1f}% variance)",
                   ylabel=f"PC2 ({variance[1] * 100:.1f}% variance)")
            ax.legend(fontsize=7, frameon=False)
        else:
            blank(ax, "PCA requires at least two measured pairs with variable metrics")
            ax.set(xlabel="PC1", ylabel="PC2")
        ax.set_title("Exploratory PCA of docking and affinity metrics")
        save(fig, "relationships", "pca_features")

    return artifacts
