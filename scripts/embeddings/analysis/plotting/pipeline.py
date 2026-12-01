"""Pooled PCA/UMAP/t-SNE displays and cluster diagnostic figures."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.embeddings.analysis.shared.common import reduce_plotting_space, write_json
from scripts.embeddings.analysis.shared.layout import RunLayout
from scripts.embeddings.analysis.plotting.figures import (
    render_panels, render_consecutive_panels, save_projection, panel_grid,
    centroid_heatmap, cluster_distance_heatmap_table,
    projection_variance_details, projection_axis_annotations,
)


def plot_run(root, config, visualizations):
    import matplotlib.pyplot as plt
    layout = RunLayout(root)
    marker = layout.meta("clustering_complete.json")
    if not marker.is_file():
        raise ValueError("Clustering has not completed")
    names = json.loads(marker.read_text())["shards"]
    for projection_name, projection in visualizations.items():
        items = []
        for name in names:
            shard = ("shards", name)
            metadata = pd.read_csv(layout.table(*shard, "proteins.tsv"), sep="\t", keep_default_na=False)
            native = np.load(layout.array(*shard, "space", "pooled_vectors.npy"))
            reduced = reduce_plotting_space(native, np.ones(len(native), dtype=bool), projection)
            assignments = pd.read_csv(
                layout.table(*shard, "clustering", "cluster_assignments.tsv"),
                sep="\t", keep_default_na=False,
            ).set_index("protein_id")
            labels = assignments.loc[metadata.protein_id, "cluster_label"].astype(int).to_numpy()
            view = reduced.coordinates
            details = {**projection, **projection_variance_details(projection["method"], reduced.estimator)}
            save_projection(
                layout.table(*shard, "visualizations", projection_name),
                layout.array(*shard, "visualizations", projection_name),
                layout.meta(*shard, "visualizations", projection_name),
                metadata, view, details,
            )
            axis_labels, note = projection_axis_annotations(details, view.shape[1])
            items.append(dict(name=name, metadata=metadata, labels=labels, view=view,
                              axis_labels=axis_labels, projection_note=note,
                              projection_table_directory=layout.table(
                                  *shard, "visualizations", projection_name,
                              )))
        render_panels(
            items, layout.plot(projection_name), layout.meta("plots", projection_name),
            config, f"Pooled embeddings · {projection_name}", projection["dimensions"],
        )
        if projection["dimensions"] >= 3:
            render_consecutive_panels(
                items, layout.plot(projection_name), layout.meta("plots", projection_name), config,
                f"Pooled embeddings · {projection_name}",
            )
    qc = layout.plot("qc")
    qc.mkdir(parents=True, exist_ok=True)
    for kind in ("centroid_distances", "cluster_support"):
        figure, axes = panel_grid(len(names))
        for i, name in enumerate(names):
            axis = axes[i]
            table_directory = layout.table("shards", name, "clustering")
            metadata_directory = layout.meta("shards", name, "clustering")
            if kind == "centroid_distances":
                table = cluster_distance_heatmap_table(
                    table_directory / "centroid_distances.tsv",
                    layout.array("shards", name, "space", "coordinates.npy"),
                    layout.table("shards", name, "space", "coordinates.tsv"),
                    table_directory / "cluster_assignments.tsv",
                    table_directory,
                    metadata_directory,
                )
                centroid_heatmap(axis, table, "Coordinate-space Euclidean distance", config.get("heatmap_triangle", "lower"))
            else:
                table = pd.read_csv(table_directory / "cluster_summary.tsv", sep="\t")
                axis.bar(range(len(table)), table.proteins, color="#386cb0")
                axis.set(xlabel="Cluster (zero-based)", ylabel="Proteins")
            metrics = json.loads((metadata_directory / "metrics.json").read_text())
            axis.set_title(f"{'abcd'[i]}) {name} · n={metrics['proteins']} proteins; {metrics['clusters']} clusters", loc="left", pad=28)
        figure.savefig(qc / f"{kind}.png", dpi=config["dpi"], bbox_inches="tight")
        plt.close(figure)
    write_json({"status": "complete", "plots": sorted(str(p.relative_to(root)) for p in layout.plots.rglob("*.png"))},
               layout.meta("plotting_complete.json"))
