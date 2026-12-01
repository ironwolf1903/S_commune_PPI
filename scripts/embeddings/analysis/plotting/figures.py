"""Shared 2D/3D protein panels for every embedding representation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.artist import Artist
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox, IdentityTransform
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from scripts.embeddings.analysis.plotting.plotting import _category_colors
from scripts.embeddings.analysis.shared.common import write_tsv, write_json


class ReferenceOverlay(Artist):
    """Place reference labels in screen space on every draw, including savefig.

    Projection coordinates never change. Only label offsets move, deterministically,
    to avoid other labels, protein markers and the legend at the final DPI/camera.
    """

    def __init__(self, coordinates, references, labels, colors, dimensions, config):
        super().__init__()
        self.coordinates = np.array(coordinates, copy=True)
        self.references = np.asarray(references)
        self.labels = labels
        self.colors = colors
        self.dimensions = dimensions
        self.config = config
        self.set_zorder(1_000_000)
        self.set_in_layout(False)
        self.label_boxes = []
        self.projected_references = np.empty((0, 2))

    def draw(self, renderer):
        if not self.get_visible():
            return
        axis = self.axes
        coordinates = self.coordinates
        if self.dimensions == 3:
            x, y, _ = proj3d.proj_transform(*coordinates.T, axis.get_proj())
            coordinates = np.column_stack((x, y))
        points = axis.transData.transform(coordinates)
        self.projected_references = points[self.references].copy()
        scale = renderer.points_to_pixels(1)
        font_size = self.config.get("reference_font_size", 9)
        font = FontProperties(family=self.config.get("font_family", "DejaVu Sans"), size=font_size, weight="medium")
        bounds = axis.get_window_extent(renderer).padded(-4 * scale)
        legend = axis.get_legend()
        legend_box = legend.get_window_extent(renderer) if legend and legend.get_visible() else None
        self.label_boxes = []
        annotations = []
        # Render diamonds above the depth-sorted cloud, preserving their colours.
        for index, point, color in zip(self.references, self.projected_references, self.colors):
            marker = Line2D([point[0]], [point[1]], linestyle="none", marker="D",
                            markersize=8, markerfacecolor=color, alpha=1,
                            markeredgecolor="black" if self.config["point_outlines"] else "none",
                            markeredgewidth=0.6, transform=IdentityTransform())
            marker.set_figure(self.figure)
            marker.draw(renderer)
            if not self.config["reference_labels"]:
                continue
            label = self.labels[index]
            if not label:
                continue
            width, height, _ = renderer.get_text_width_height_descent(label, font, ismath=False)
            height = max(height, renderer.points_to_pixels(font_size))
            candidates = []
            for radius in (12, 20, 30, 44, 60, 80):
                for angle in (45, 135, -45, -135, 0, 90, 180, -90):
                    offset = radius * scale * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                    center = point + offset
                    box = Bbox.from_bounds(center[0] - width / 2, center[1] - height / 2,
                                           width, height).padded(3 * scale)
                    outside = not (bounds.contains(*box.p0) and bounds.contains(*box.p1))
                    overlaps = sum(box.overlaps(other) for other in self.label_boxes)
                    obscured = np.count_nonzero((points[:, 0] >= box.x0 - 3 * scale) &
                                               (points[:, 0] <= box.x1 + 3 * scale) &
                                               (points[:, 1] >= box.y0 - 3 * scale) &
                                               (points[:, 1] <= box.y1 + 3 * scale))
                    score = (outside * 1e8 + overlaps * 1e6 +
                             bool(legend_box and box.overlaps(legend_box)) * 1e5 + obscured * 1e3 + radius)
                    candidates.append((score, offset / scale, box, radius))
            _, offset, box, radius = min(candidates, key=lambda entry: entry[0])
            self.label_boxes.append(box)
            annotation = Annotation(label, xy=point, xycoords=IdentityTransform(),
                                    xytext=offset, textcoords="offset points", ha="center", va="center",
                                    fontproperties=font, color="#161616", annotation_clip=False,
                                    arrowprops=dict(arrowstyle="-", color="#555555", lw=0.55,
                                                    shrinkA=3, shrinkB=5) if radius >= 20 else None)
            annotation.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])
            annotation.set_figure(self.figure)
            annotation.axes = axis
            annotations.append(annotation)
        for annotation in annotations:
            annotation.draw(renderer)
        self.stale = False


def panel_grid(count, dimensions=2):
    if dimensions not in (2, 3):
        raise ValueError("Protein visualization dimensions must be 2 or 3")
    if count < 1 or count > 4:
        raise ValueError("Protein visualization panels require one to four items")
    shape = (1, 1) if count == 1 else (1, 2) if count == 2 else (2, 2)
    figsize = (9, 8) if count == 1 else (17, 7.5) if count == 2 else (17, 14)
    figure, axes = plt.subplots(*shape, figsize=figsize,
                               subplot_kw={"projection": "3d"} if dimensions == 3 else {}, layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for axis in axes[count:]:
        axis.set_visible(False)
    return figure, axes


def save_projection(table_directory, array_directory, metadata_directory,
                    metadata, coordinates, details):
    """Save one display projection without mixing file formats."""
    for directory in (table_directory, array_directory, metadata_directory):
        directory.mkdir(parents=True, exist_ok=True)
    table = metadata[["protein_id", "dataset_name", "biological_class", "is_reference", "reference_label"]].copy()
    for i in range(coordinates.shape[1]):
        table[f"axis_{i + 1}"] = coordinates[:, i]
    write_tsv(table, table_directory / "coordinates.tsv")
    np.save(array_directory / "coordinates.npy", coordinates)
    write_json(details, metadata_directory / "projection.json")


def projection_variance_details(method, estimator=None):
    """Only PCA has axis-wise explained variance; nonlinear axes do not."""
    if method != "pca":
        return {"explained_variance_ratio": None, "explained_variance_total": None,
                "variance_note": f"Explained variance is not defined for {method.upper()}"}
    ratios = np.asarray(estimator.explained_variance_ratio_, dtype=float)
    valid = bool(np.isfinite(ratios).all())
    return {"explained_variance_ratio": ratios.tolist() if valid else None,
            "explained_variance_total": float(ratios.sum()) if valid else None,
            "variance_note": "Fraction of total input variance in the PCA fitting population"
                             if valid else "Explained variance unavailable (degenerate PCA fit)"}


def projection_axis_annotations(details, dimensions):
    method = details["method"]
    ratios = details.get("explained_variance_ratio")
    if method == "pca" and ratios is not None:
        if len(ratios) < dimensions:
            raise ValueError("PCA variance metadata does not cover the displayed axes")
        return ([f"PC{i + 1} ({100 * ratios[i]:.1f}% variance)" for i in range(dimensions)],
                f"Computed PCs: {100 * sum(ratios[:dimensions]):.1f}% of total variance")
    prefix = "PC" if method == "pca" else {"tsne": "t-SNE", "umap": "UMAP"}.get(method, method.upper())
    note = details.get("variance_note", "Explained variance unavailable")
    return [f"{prefix}{i + 1}" for i in range(dimensions)], note


def cluster_distance_heatmap_table(centroid_distances_path, coordinates_path,
                                   coordinate_ids_path, assignments_path,
                                   table_output_directory,
                                   metadata_output_directory):
    """Derive a display table without altering the true centroid-distance matrix.

    Both statistics use the full saved Euclidean coordinate space. In particular,
    do not mix pooled cosine distances with Euclidean centroid gaps.
    """
    table_output_directory = Path(table_output_directory)
    metadata_output_directory = Path(metadata_output_directory)
    table_output_directory.mkdir(parents=True, exist_ok=True)
    metadata_output_directory.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(centroid_distances_path, sep="\t", index_col=0)
    if not table.empty:
        coordinates = np.load(coordinates_path)
        ids = pd.read_csv(coordinate_ids_path, sep="\t", usecols=["protein_id"]).protein_id
        assignments = pd.read_csv(assignments_path, sep="\t").set_index("protein_id")
        if len(ids) != len(coordinates) or ids.duplicated().any() or assignments.index.duplicated().any():
            raise ValueError("Heatmap coordinate IDs are inconsistent")
        labels = pd.to_numeric(assignments.loc[ids, "cluster_label"], errors="raise").to_numpy()
        if not np.isfinite(coordinates).all():
            raise ValueError("Heatmap coordinates must be finite")
        rows = []
        for index, label in enumerate(table.index):
            members = coordinates[labels == int(label)]
            count = len(members)
            if not count:
                raise ValueError(f"Centroid cluster {label} has no coordinate members")
            mean = float(pdist(members, metric="euclidean").mean()) if count > 1 else np.nan
            table.iloc[index, index] = mean
            rows.append(dict(cluster_label=int(label), proteins=count, pairs=count * (count - 1) // 2,
                             mean_pairwise_euclidean_distance=mean))
    else:
        rows = []
    columns = ["cluster_label", "proteins", "pairs", "mean_pairwise_euclidean_distance"]
    write_tsv(pd.DataFrame(rows, columns=columns), table_output_directory / "within_cluster_distances.tsv")
    write_tsv(table.reset_index(), table_output_directory / "cluster_distance_heatmap.tsv")
    write_json({"diagonal": "mean Euclidean distance over distinct unordered within-cluster protein pairs",
                "off_diagonal": "Euclidean distance between cluster centroids",
                "geometry": "all saved coordinate dimensions; not the 2D/3D visualization",
                "singleton_diagonal": "undefined (NaN)", "noise": "excluded",
                "note": "Display summary only, not a distance matrix for clustering. Original centroid_distances.tsv is unchanged."},
               metadata_output_directory / "cluster_distance_heatmap.json")
    return table


def centroid_heatmap(axis, table, colorbar_label, triangle="full"):
    """Render within-cluster means on the diagonal and centroid gaps elsewhere."""
    if table.empty:
        axis.text(0.5, 0.5, "No non-noise clusters", ha="center", transform=axis.transAxes)
        return None
    values = table.to_numpy(float)
    symmetric = np.allclose(values, values.T, equal_nan=True)
    mask = np.triu(np.ones(values.shape, dtype=bool), 1) if triangle == "lower" and symmetric else np.zeros(values.shape, bool)
    image = axis.imshow(np.ma.array(values, mask=mask), cmap="viridis", interpolation="nearest")
    axis.figure.colorbar(image, ax=axis, shrink=0.75, label=colorbar_label)
    axis.set_xticks(range(len(table.columns)), [f"C{int(x) + 1}" for x in table.columns], rotation=90, fontsize=7)
    axis.set_yticks(range(len(table.index)), [f"C{int(x) + 1}" for x in table.index], fontsize=7)
    axis.set_xlabel("Diagonal: mean within-cluster pair distance\nOff-diagonal: centroid distance\nNA = singleton: no within-cluster pair exists", fontsize=7)
    inter = values[np.triu_indices(len(values), 1)]
    finite = inter[np.isfinite(inter)]
    mean = f"{finite.mean():.3g}" if len(finite) else "NA"
    axis.text(.5, 1.02, f"Mean inter-centroid distance: {mean} (n={len(finite)} unordered cluster pairs)",
              transform=axis.transAxes, ha="center", fontsize=8)
    font_size = max(4, min(9, 100 / max(values.shape)))
    for (row, column), value in np.ndenumerate(values):
        if mask[row, column]:
            continue
        if np.isfinite(value):
            # Avoid presenting small but nonzero distances as zero.
            label = f"{value:.2g}" if 0 < abs(value) < 0.005 else f"{value:.2f}"
            rgb = np.asarray(image.cmap(image.norm(value))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
            color = "black" if luminance > 0.179 else "white"
        else:
            label, color = "NA", "black"
        axis.text(column, row, label, ha="center", va="center", color=color, fontsize=font_size,
                  fontweight="bold" if row == column else "normal")
    return image


def scatter_groups(axis, view, categories, colors, labels, config, coloring):
    """Shared marker conventions across combined panels and per-HD PCA views."""
    labels = np.asarray(labels)
    for category in sorted(set(categories)):
        category_mask = categories == category
        # Noise also remains identifiable on biological-colouring plots.
        for noise in (False, True):
            mask = category_mask & ((labels == -1) if noise else (labels != -1))
            if not mask.any():
                continue
            cross = noise and config.get("distinct_noise_marker", True)
            axis.scatter(*view[mask].T, s=48 if cross else 29, alpha=.9,
                         marker="X" if cross else "o", color="#303030" if cross else colors[category],
                         edgecolors="black" if config["point_outlines"] else "none", linewidths=.5,
                         label=f"{category}{' · noise' if noise and category != 'Noise' else ''} (n={mask.sum()})")
    if coloring == "clusters" and config.get("show_centroids", True):
        for number, label in enumerate(sorted(set(labels) - {-1})):
            center = view[labels == label].mean(axis=0)
            color = colors.get(f"C{label + 1}", "white")
            axis.scatter(*center, marker="*", s=190, c=[color], edgecolors="black", linewidths=1.1,
                         zorder=100, label="Display-space cluster centers" if number == 0 else None)
            text = axis.text(*center, f"  C{label + 1}", fontsize=8, color="black", fontweight="bold", zorder=101)
            text.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])


def render_panels(items, directory, metadata_directory, config, title, dimensions):
    plt.rcParams["font.family"] = config.get("font_family", "DejaVu Sans")
    directory.mkdir(parents=True, exist_ok=True)
    metadata_directory.mkdir(parents=True, exist_ok=True)
    if config.get("show_centroids", True):
        for item in items:
            labels = np.asarray(item["labels"])
            rows = []
            for label in sorted(set(labels) - {-1}):
                mask = labels == label
                rows.append({"cluster": f"C{label + 1}", "proteins": int(mask.sum()),
                    **{f"axis_{i + 1}": value for i, value in enumerate(item["view"][mask].mean(axis=0))}})
            write_tsv(pd.DataFrame(rows, columns=["cluster", "proteins", *[f"axis_{i+1}" for i in range(dimensions)]]),
                      item["projection_table_directory"] / "display_centroids.tsv")
    biological_colors = _category_colors(["Aa HD1", "Aa HD2", "Ab HD1", "Ab HD2"])
    for coloring in ("biological", "clusters"):
        overview_dimensions = min(dimensions, 3)
        figure, axes = panel_grid(len(items), overview_dimensions)
        for number, item in enumerate(items):
            axis, metadata = axes[number], item["metadata"]
            if item["view"].shape[1] != dimensions:
                raise ValueError("Projection shape disagrees with configured visualization dimensions")
            view = item["view"][:, :overview_dimensions]
            categories = metadata.biological_class.to_numpy() if coloring == "biological" else np.array(["Noise" if x == -1 else f"C{x + 1}" for x in item["labels"]])
            colors = biological_colors.copy() if coloring == "biological" else _category_colors(categories)
            colors["Noise"] = "#303030"
            scatter_groups(axis, view, categories, colors, item["labels"], config, coloring)
            references = metadata.is_reference.astype(str).str.lower().eq("true").to_numpy()
            indices = np.flatnonzero(references)
            axis.add_artist(ReferenceOverlay(view, indices, metadata.reference_label.astype(str).tolist(),
                                             [colors[categories[index]] for index in indices], overview_dimensions, config))
            setters = [axis.set_xlabel, axis.set_ylabel] + ([axis.set_zlabel] if overview_dimensions == 3 else [])
            for setter, label in zip(setters, item["axis_labels"]):
                setter(label, fontsize=9)
            if overview_dimensions == 3:
                axis.view_init(elev=config.get("elevation", 25), azim=config.get("azimuth", -60))
            panel_title = f"{'abcd'[number]}) {item['name']} · n={len(view)}, excluded={item.get('excluded', 0)}"
            if item.get("projection_note"):
                panel_title += "\n" + item["projection_note"]
            if dimensions > 3:
                panel_title += f"\nOverview shows axes 1–3 of {dimensions}; see consecutive-axis panels"
            axis.set_title(panel_title, loc="left", fontweight="bold")
            axis.legend(fontsize=8, frameon=True, facecolor="white", framealpha=.85,
                        ncol=2 if len(set(categories)) > 8 else 1, loc="upper left")
        figure.suptitle(f"{title} — {coloring}; diamonds = references\nIndependent HD-class axes; visualization does not determine clustering", fontsize=13)
        figure.savefig(directory / f"{coloring}.png", dpi=config["dpi"], bbox_inches="tight", facecolor="white")
        plt.close(figure)
    write_json({"dimensions": dimensions, "overview_dimensions": min(dimensions, 3),
                "shards": [x["name"] for x in items], "settings": config},
               metadata_directory / "plot_config.json")


def render_consecutive_panels(items, directory, metadata_directory, config, title):
    """Adjacent-axis panels (1-2, 2-3, ...) from one saved projection fit."""
    pair_directory = Path(directory) / "per_hd_type"
    pair_metadata_directory = Path(metadata_directory) / "per_hd_type"
    plt.rcParams["font.family"] = config.get("font_family", "DejaVu Sans")
    pair_directory.mkdir(parents=True, exist_ok=True)
    pair_metadata_directory.mkdir(parents=True, exist_ok=True)
    biological_colors = _category_colors(["Aa HD1", "Aa HD2", "Ab HD1", "Ab HD2"])
    files = []
    dimensions = items[0]["view"].shape[1]
    axis_pairs = [(i, i + 1) for i in range(dimensions - 1)]
    for item in items:
        view = np.asarray(item["view"])
        if view.ndim != 2 or view.shape[1] < 3:
            raise ValueError("Consecutive views require at least three saved coordinates")
        if view.shape[1] != dimensions:
            raise ValueError("All shards must have the same display dimensions")
        metadata = item["metadata"]
        for coloring in ("biological", "clusters"):
            categories = (
                metadata.biological_class.to_numpy()
                if coloring == "biological"
                else np.array(["Noise" if x == -1 else f"C{x + 1}" for x in item["labels"]])
            )
            colors = biological_colors.copy() if coloring == "biological" else _category_colors(categories)
            colors["Noise"] = "#303030"
            columns = min(2, len(axis_pairs))
            rows = (len(axis_pairs) + columns - 1) // columns
            figure, axes = plt.subplots(rows, columns, figsize=(17, 7 * rows), layout="constrained", squeeze=False)
            axes = axes.ravel()
            for axis in axes[len(axis_pairs):]:
                axis.set_visible(False)
            references = metadata.is_reference.astype(str).str.lower().eq("true").to_numpy()
            reference_indices = np.flatnonzero(references)
            for panel, (x_axis, y_axis) in enumerate(axis_pairs):
                axis = axes[panel]
                pair_view = view[:, [x_axis, y_axis]]
                scatter_groups(axis, pair_view, categories, colors, item["labels"], config, coloring)
                axis.add_artist(ReferenceOverlay(
                    pair_view, reference_indices, metadata.reference_label.astype(str).tolist(),
                    [colors[categories[index]] for index in reference_indices], 2, config,
                ))
                axis.set_xlabel(item["axis_labels"][x_axis], fontsize=10)
                axis.set_ylabel(item["axis_labels"][y_axis], fontsize=10)
                axis.set_title(
                    f"{panel + 1}) {item['axis_labels'][x_axis].split(' (')[0]} vs {item['axis_labels'][y_axis].split(' (')[0]}",
                    loc="left", fontweight="bold",
                )
                axis.legend(
                    fontsize=8, frameon=True, facecolor="white", framealpha=.85,
                    ncol=2 if len(set(categories)) > 8 else 1, loc="best",
                )
                axis.grid(alpha=0.2, linewidth=0.5)
            figure.suptitle(
                f"{title} — {item['name']} — {coloring}; diamonds = references\n"
                f"n={len(view)}, excluded={item.get('excluded', 0)} · adjacent axes from the same saved projection",
                fontsize=13,
            )
            output = pair_directory / f"{item['name']}_{coloring}.png"
            figure.savefig(output, dpi=config["dpi"], bbox_inches="tight", facecolor="white")
            plt.close(figure)
            files.append(str(output.name))
    write_json(
        {
            "layout": "one file per HD subtype and coloring, with consecutive-axis 2D panels",
            "axis_pairs": [[i + 1, j + 1] for i, j in axis_pairs],
            "coordinate_source": "the same saved projection fit used by the overview (first three axes)",
            "variance": "PCA labels show variance; PCoA labels show positive inertia; neither is defined for UMAP/t-SNE",
            "shards": [item["name"] for item in items],
            "files": files,
            "settings": config,
        },
        pair_metadata_directory / "plot_config.json",
    )


# Keep imports compatible with already-running workers that loaded the original
# name before a plotting-only update. New callers use the generic name.
