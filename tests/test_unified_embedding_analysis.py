"""Pooled schema, production settings and plotting regression coverage."""
from pathlib import Path
import json
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).parents[1]))
from scripts.embeddings.analysis.shared.config import load_config
from scripts.embeddings.analysis.orchestration.pipeline import run
from scripts.embeddings.analysis.shared.common import validate_plot_reduction, reduce_plotting_space
from scripts.embeddings.analysis.clustering.clustering import validate_algorithm


def unified_toy(tmp_path, dimensions=3, partition="per_hd_type"):
    ids = [f"Aax_HD1_pred_augustus_g{i}_p{i}_strainti1_F_SAMN1" for i in range(6)]
    ids += [f"Abx_HD2_pred_augustus_g{i}_p{i}_strainti1_F_SAMN2" for i in range(6)]
    directory = tmp_path / "embeddings"
    directory.mkdir()
    fasta = tmp_path / "proteins.faa"
    fasta.write_text("".join(f">{identifier}\nACDE\n" for identifier in ids))
    pd.DataFrame({"protein_id": ids, "sequence_length": 4}).to_csv(directory / "metadata.tsv", sep="\t", index=False)
    rng = np.random.default_rng(7)
    with h5py.File(directory / "per_protein_embeddings.h5", "w") as handle:
        handle.create_dataset("embeddings", data=rng.normal(size=(len(ids), 4)))
        handle.create_dataset("protein_ids", data=np.array(ids, dtype=object), dtype=h5py.string_dtype())
    generation_path = tmp_path / "generation.yaml"
    generation_path.write_text(yaml.safe_dump({"embedding": {
        "model": {"backend": "prott5", "cache_name": "prott5"},
        "inputs": {
            "toy": {"fasta": str(fasta), "output_dir": str(directory), "reference": True},
        },
    }}))
    raw = {"embedding_config": str(generation_path), "output_dir": str(tmp_path / "analysis"),
           "defaults": {"partition": partition, "hd_types": ["AaHD1", "AbHD2"],
                        "clustering": {"method": "hdbscan", "min_cluster_size": 2, "min_samples": 2}},
           "plots": {"dimensions": dimensions, "dpi": 35}, "execution": {"total_cpus": 1},
           "runs": {"pooled": {"space": {"method": "native"},
                               "visualizations": {"pca": {"method": "pca"}}}}}
    path = tmp_path / "analysis.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.mark.parametrize("dimensions,partition", [(3, "per_hd_type"), (2, "uniform")])
def test_pooled_end_to_end_without_residue_or_alignment_dependencies(tmp_path, dimensions, partition):
    config = load_config(unified_toy(tmp_path, dimensions, partition))
    run(config)
    root = Path(config["output_dir"]) / "pooled"
    assert (root / "metadata/clustering_complete.json").is_file()
    assert (root / "metadata/plotting_complete.json").is_file()
    assert list(root.rglob("*.png"))
    assert not list(root.rglob("*.pdf"))
    assert not list(root.rglob("alignment"))
    assert not list(root.rglob("pcoa"))
    provenance = json.loads((root / "metadata/provenance.json").read_text())
    assert "faiss" not in provenance
    assert "torch" not in provenance["packages"]
    for projection in root.glob("arrays/shards/*/visualizations/*/coordinates.npy"):
        assert np.load(projection).shape[1] == dimensions
    for assignments in root.glob("tables/shards/*/clustering/cluster_assignments.tsv"):
        table = pd.read_csv(assignments, sep="\t")
        assert set(table.instance) == {"ti1"}
        assert table.is_reference.all()
    from scripts.embeddings.analysis.clustering.pipeline import sha256
    assignment_path = next(root.glob("tables/shards/*/clustering/cluster_assignments.tsv"))
    before = sha256(assignment_path)
    run(config, "plot", ["pooled"])
    assert sha256(assignment_path) == before
    assert not list((root / "tables").rglob("*.json"))
    assert not list((root / "tables").rglob("*.npy"))
    assert not list((root / "arrays").rglob("*.tsv"))
    assert not list((root / "arrays").rglob("*.json"))
    assert not list((root / "metadata").rglob("*.tsv"))
    assert not list((root / "metadata").rglob("*.npy"))
    assert not list((root / "plots").rglob("*.tsv"))
    assert not list((root / "plots").rglob("*.json"))


@pytest.mark.parametrize("bad", ["residue_defaults", "representation", "alignment", "pcoa", "dimensions", "extra_key", "gpu_workers"])
def test_removed_and_invalid_settings_are_rejected(tmp_path, bad):
    path = unified_toy(tmp_path)
    raw = yaml.safe_load(path.read_text())
    if bad == "residue_defaults":
        raw["defaults"]["residue"] = {}
    elif bad == "representation":
        raw["runs"]["pooled"]["representation"] = "residue"
    elif bad == "alignment":
        raw["runs"]["pooled"]["alignment"] = {}
    elif bad == "pcoa":
        raw["runs"]["pooled"]["space"] = {"method": "pcoa"}
    elif bad == "dimensions":
        raw["plots"]["dimensions"] = 1
    elif bad == "gpu_workers":
        raw["execution"]["max_shard_workers"] = 1
    else:
        raw["runs"]["pooled"]["nonsense"] = True
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("backend", ["prott5", "esmc"])
def test_preserves_user_settings_and_separates_fit_from_display(monkeypatch, backend):
    from scripts.embeddings.analysis.shared import config as config_module
    original = config_module.load_yaml
    def selected_model(path):
        filename, root = original(path)
        if "embedding" in root:
            root["embedding"]["model"]["backend"] = backend
        return filename, root
    monkeypatch.setattr(config_module, "load_yaml", selected_model)
    config = load_config(Path(__file__).parents[1] / "configs/embeddings/analysis.yaml")
    assert set(config["runs"]) == {"pooled_native", "mixed_context_native"}
    pooled = config["runs"]["pooled_native"]
    assert pooled["clustering"]["algorithm"]["metric"] == ("euclidean" if backend == "prott5" else "cosine")
    assert pooled["clustering"]["algorithm"]["cluster_selection_epsilon"] == 0.0
    assert pooled["clustering"]["overrides"]["AaHD1"]["cluster_selection_epsilon"] == (0.375 if backend == "prott5" else 0)
    assert pooled["clustering"]["overrides"]["AaHD2"]["cluster_selection_epsilon"] == (0.325 if backend == "prott5" else 0)
    for name in ("AbHD1", "AbHD2"):
        assert pooled["clustering"]["overrides"][name]["max_cluster_diameter"] is None
        assert pooled["clustering"]["overrides"][name]["min_samples"] == 2
        assert pooled["clustering"]["overrides"][name]["cluster_selection_epsilon"] == (0.35 if backend == "prott5" else 0)
    assert pooled["hd_types"] == ["AaHD1", "AaHD2", "AbHD1", "AbHD2"]
    assert len(pooled["reference_datasets"]) == 2
    assert pooled["embedding_view"] == "pre_homeodomain"
    assert pooled["visualizations"]["pca"]["dimensions"] == 3
    assert pooled["visualizations"]["umap"]["dimensions"] == 2
    assert config["runs"]["mixed_context_native"]["embedding_view"] == {
        "AaHD1": "pre_homeodomain", "AaHD2": "pre_homeodomain",
        "AbHD1": "full_length", "AbHD2": "full_length",
    }


def test_tsne_three_dimensions_supported():
    values = np.random.default_rng(2).normal(size=(12, 5))
    config = validate_plot_reduction({"method": "tsne", "dimensions": 3, "perplexity": 3, "pre_pca_dimensions": None}, "projection")
    result = reduce_plotting_space(values, np.ones(len(values), dtype=bool), config)
    assert result.coordinates.shape == (12, 3)


def test_diameter_cap_preserves_density_noise_and_bounds_all_assigned_groups(tmp_path):
    from scripts.embeddings.analysis.clustering.clustering import fit_algorithm
    rng = np.random.default_rng(92)
    points = np.vstack((rng.normal([0, 0], .12, size=(25, 2)),
                        rng.normal([5, 5], .12, size=(25, 2)), [[20, -20]]))
    original = validate_algorithm({"method": "hdbscan", "min_cluster_size": 5, "min_samples": 3}, "algorithm")
    baseline = fit_algorithm(points, original, 1).labels
    bounded = fit_algorithm(points, {**original, "max_cluster_diameter": .15}, 1)
    assert np.array_equal(bounded.labels == -1, baseline == -1)
    assert np.array_equal(bounded.estimator.labels_, baseline)
    for label in set(bounded.labels) - {-1}:
        members = points[bounded.labels == label]
        assert len(members) == 1 or pdist(members).max() < .15 + 1e-10
    assert len(set(bounded.labels)) > len(set(baseline))


def test_symmetric_heatmap_masks_duplicate_half_and_excludes_diagonal_from_mean():
    import matplotlib.pyplot as plt
    from scripts.embeddings.analysis.plotting.figures import centroid_heatmap
    table = pd.DataFrame([[100, 2, 4], [2, 200, 6], [4, 6, 300]])
    fig, ax = plt.subplots()
    image = centroid_heatmap(ax, table, "Distance", "lower")
    assert image.get_array().mask.sum() == 3
    assert any("distance: 4 (n=3" in text.get_text() for text in ax.texts)
    assert len([text for text in ax.texts if text.get_transform() != ax.transAxes]) == 6
    plt.close(fig)


def test_perceptual_palette_reserves_noise_and_returns_rgba():
    from scripts.embeddings.analysis.plotting.plotting import _category_colors
    names = [f"C{i}" for i in range(1, 35)]
    colors = _category_colors(names + ["Noise"])
    assert len(set(colors.values())) == 35
    assert all(len(c) == 4 for c in colors.values())
    prefix = _category_colors(names[:10] + ["Noise"])
    assert all(prefix[name] == colors[name] for name in prefix)


def test_agglomerative_threshold_selects_count_from_data():
    from scripts.embeddings.analysis.clustering.clustering import fit_algorithm
    algorithm = validate_algorithm({"method": "agglomerative", "linkage": "complete",
                                    "distance_threshold": .2}, "algorithm")
    result = fit_algorithm(np.array([[0.], [.1], [5.], [5.1], [10.]]), algorithm)
    assert len(set(result.labels)) == 3
    assert not (result.labels == -1).any()
    with pytest.raises(ValueError):
        validate_algorithm({**algorithm, "n_clusters": 2}, "algorithm")


def test_pca_variance_annotations_use_total_input_variance():
    from sklearn.decomposition import PCA
    from scripts.embeddings.analysis.plotting.figures import projection_variance_details, projection_axis_annotations
    points = np.random.default_rng(5).normal(size=(30, 7))
    estimator = PCA(n_components=3, svd_solver="full").fit(points)
    details = {"method": "pca", **projection_variance_details("pca", estimator)}
    np.testing.assert_allclose(details["explained_variance_ratio"], estimator.explained_variance_ratio_)
    assert details["explained_variance_total"] < 1  # not normalized to just the displayed axes
    labels, note = projection_axis_annotations(details, 3)
    assert labels[0] == f"PC1 ({100 * estimator.explained_variance_ratio_[0]:.1f}% variance)"
    assert f"{100 * estimator.explained_variance_ratio_.sum():.1f}%" in note
    for method in ("umap", "tsne"):
        details = {"method": method, **projection_variance_details(method)}
        labels, note = projection_axis_annotations(details, 3)
        assert not any("%" in label for label in labels)
        assert details["explained_variance_ratio"] is None
        assert "not defined" in note


def test_pca_pair_panels_are_per_hd_type_and_reuse_axis_variance(tmp_path):
    from scripts.embeddings.analysis.plotting.figures import render_consecutive_panels

    metadata = pd.DataFrame({
        "protein_id": ["p1", "p2", "r1"],
        "biological_class": ["Aa HD1"] * 3,
        "is_reference": [False, False, True],
        "reference_label": ["", "", "Z1"],
    })
    item = {
        "name": "AaHD1",
        "metadata": metadata,
        "labels": np.array([0, 1, 0]),
        "view": np.array([[0.0, 0.1, 0.2], [1.0, 1.1, 1.2], [0.5, 0.6, 0.7]]),
        "axis_labels": ["PC1 (40.0% variance)", "PC2 (20.0% variance)",
                        "PC3 (10.0% variance)"],
        "excluded": 0,
    }
    config = {
        "point_outlines": True, "reference_labels": True,
        "reference_font_size": 8, "dpi": 50,
    }
    metadata_dir = tmp_path / "metadata"
    render_consecutive_panels([item], tmp_path, metadata_dir, config, "test PCA")
    pair_dir = tmp_path / "per_hd_type"
    assert (pair_dir / "AaHD1_biological.png").is_file()
    assert (pair_dir / "AaHD1_clusters.png").is_file()
    details = json.loads((metadata_dir / "per_hd_type/plot_config.json").read_text())
    assert details["axis_pairs"] == [[1, 2], [2, 3]]
    assert details["shards"] == ["AaHD1"]


def test_four_axes_use_consecutive_pairs_and_first_three_overview(tmp_path):
    from scripts.embeddings.analysis.plotting.figures import render_panels, render_consecutive_panels
    metadata = pd.DataFrame({"protein_id": ["p1", "p2", "p3"], "biological_class": ["Aa HD1"] * 3,
                             "is_reference": False, "reference_label": ""})
    table_dir = tmp_path / "tables"
    table_dir.mkdir()
    item = dict(name="AaHD1", metadata=metadata, labels=np.array([0, 0, -1]),
                view=np.arange(12).reshape(3, 4), axis_labels=[f"Axis {i}" for i in range(1, 5)],
                projection_table_directory=table_dir)
    config = dict(point_outlines=True, reference_labels=False, show_centroids=True, dpi=30)
    metadata_dir = tmp_path / "metadata"
    render_panels([item], tmp_path, metadata_dir, config, "4-axis test", 4)
    render_consecutive_panels([item], tmp_path, metadata_dir, config, "4-axis test")
    details = json.loads((metadata_dir / "per_hd_type/plot_config.json").read_text())
    assert details["axis_pairs"] == [[1, 2], [2, 3], [3, 4]]
    assert (tmp_path / "biological.png").exists()
    assert (table_dir / "display_centroids.tsv").exists()


@pytest.mark.parametrize("method", ["pca", "umap", "tsne"])
def test_projection_supports_four_dimensions(method):
    config = {"method": method, "dimensions": 4}
    if method == "umap":
        config.update(n_neighbors=3, random_state=42)
    if method == "tsne":
        config.update(perplexity=3, pre_pca_dimensions=None)
    config = validate_plot_reduction(config, "projection")
    values = np.random.default_rng(4).normal(size=(15, 6))
    result = reduce_plotting_space(values, np.ones(15, dtype=bool), config)
    assert result.coordinates.shape == (15, 4)
    if method == "tsne":
        assert result.estimator["tsne"].method == "exact"


def test_centroid_stars_are_cluster_only_and_singleton_heatmap_is_explicit():
    import matplotlib.pyplot as plt
    from scripts.embeddings.analysis.plotting.figures import scatter_groups, centroid_heatmap
    config = dict(point_outlines=True, show_centroids=True, distinct_noise_marker=True)
    view, labels = np.array([[0., 0.], [1., 1.]]), np.array([0, 0])
    fig, ax = plt.subplots()
    scatter_groups(ax, view, np.array(["Aa HD1"] * 2), {"Aa HD1": "blue"}, labels, config, "biological")
    assert not any("centers" in label for label in ax.get_legend_handles_labels()[1])
    plt.close(fig)
    fig, ax = plt.subplots()
    scatter_groups(ax, view, np.array(["C1"] * 2), {"C1": "blue"}, labels, config, "clusters")
    assert any("centers" in label for label in ax.get_legend_handles_labels()[1])
    plt.close(fig)
    fig, ax = plt.subplots()
    centroid_heatmap(ax, pd.DataFrame([[np.nan]], index=[0], columns=[0]), "Distance", "lower")
    assert any(text.get_text() == "NA" for text in ax.texts)
    assert "singleton" in ax.get_xlabel()
    plt.close(fig)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_reference_overlay_separates_labels_without_moving_points(tmp_path, dimensions):
    import matplotlib.pyplot as plt
    from scripts.embeddings.analysis.plotting.figures import ReferenceOverlay, panel_grid
    from mpl_toolkits.mplot3d import proj3d

    points = np.zeros((4, dimensions))
    original = points.copy()
    figure, axes = panel_grid(1, dimensions)
    axis = axes[0]
    axis.scatter(*points.T)
    overlay = ReferenceOverlay(points, np.arange(4), ["Y1", "Y2", "Y3", "Y4"],
                               ["red"] * 4, dimensions,
                               dict(reference_labels=True, point_outlines=True, reference_font_size=9))
    axis.add_artist(overlay)
    figure.canvas.draw()
    assert len(overlay.label_boxes) == 4
    assert not any(left.overlaps(right) for i, left in enumerate(overlay.label_boxes)
                   for right in overlay.label_boxes[i + 1:])
    np.testing.assert_array_equal(points, original)
    if dimensions == 3:
        axis.view_init(elev=40, azim=20)
    figure.savefig(tmp_path / "labels.png", dpi=150, bbox_inches="tight")
    figure.canvas.draw()
    projected = points
    if dimensions == 3:
        x, y, _ = proj3d.proj_transform(*points.T, axis.get_proj())
        projected = np.column_stack((x, y))
    np.testing.assert_allclose(overlay.projected_references, axis.transData.transform(projected))
    overlay.config["reference_labels"] = False
    figure.canvas.draw()
    assert overlay.label_boxes == []
    plt.close(figure)


def test_centroid_heatmap_labels_every_cell_without_rounding_small_values_to_zero():
    import matplotlib.pyplot as plt
    from scripts.embeddings.analysis.plotting.figures import centroid_heatmap
    table = pd.DataFrame([[0, 0.00012, 4.567], [0.00012, 0, 2.3], [4.567, 2.3, 0]],
                         index=[0, 2, 5], columns=["0", "2", "5"])
    original = table.copy()
    figure, axis = plt.subplots()
    centroid_heatmap(axis, table, "Distance")
    cells = [text for text in axis.texts if text.get_transform() != axis.transAxes]
    assert len(cells) == 9
    assert any("Mean inter-centroid" in text.get_text() for text in axis.texts)
    labels = {text.get_position(): text.get_text() for text in cells}
    assert labels[(0, 0)] == "0.00"
    assert labels[(1, 0)] == labels[(0, 1)] == "0.00012"
    assert labels[(2, 0)] == labels[(0, 2)] == "4.57"
    assert {text.get_color() for text in cells} == {"black", "white"}
    assert [text.get_text() for text in axis.get_xticklabels()] == ["C1", "C3", "C6"]
    pd.testing.assert_frame_equal(table, original)
    plt.close(figure)
    figure, axis = plt.subplots()
    assert centroid_heatmap(axis, pd.DataFrame(), "Distance") is None
    plt.close(figure)


def test_heatmap_diagonal_uses_full_geometry_and_preserves_centroid_matrix(tmp_path):
    from scripts.embeddings.analysis.plotting.figures import cluster_distance_heatmap_table
    table_directory = tmp_path / "tables/clustering"
    table_directory.mkdir(parents=True)
    array_directory = tmp_path / "arrays/space"
    array_directory.mkdir(parents=True)
    metadata_directory = tmp_path / "metadata/clustering"
    coordinates = np.array([[0, 0, 0, 0], [0, 0, 0, 4], [10, 0, 0, 0], [99, 99, 99, 99]])
    np.save(array_directory / "coordinates.npy", coordinates)
    coordinate_ids = tmp_path / "tables/space/coordinates.tsv"
    coordinate_ids.parent.mkdir(parents=True)
    pd.DataFrame({"protein_id": ["a", "b", "c", "noise"]}).to_csv(coordinate_ids, sep="\t", index=False)
    # Deliberately reorder assignments to test the ID-based join.
    pd.DataFrame({"protein_id": ["c", "noise", "b", "a"], "cluster_label": [1, -1, 0, 0]}).to_csv(
        table_directory / "cluster_assignments.tsv", sep="\t", index=False)
    original = pd.DataFrame([[0, np.sqrt(104)], [np.sqrt(104), 0]], index=pd.Index([0, 1], name="protein_id"), columns=["0", "1"])
    path = table_directory / "centroid_distances.tsv"
    original.to_csv(path, sep="\t")
    before = path.read_bytes()
    table = cluster_distance_heatmap_table(
        path, array_directory / "coordinates.npy", coordinate_ids,
        table_directory / "cluster_assignments.tsv", table_directory,
        metadata_directory,
    )
    assert table.iloc[0, 0] == pytest.approx(4)  # not mean radius 2, nor zero in first 3 axes
    assert np.isnan(table.iloc[1, 1])  # singleton: no pair exists
    assert table.iloc[0, 1] == table.iloc[1, 0] == pytest.approx(np.sqrt(104))
    assert path.read_bytes() == before
    summary = pd.read_csv(table_directory / "within_cluster_distances.tsv", sep="\t")
    assert summary.pairs.tolist() == [1, 0]
    assert summary.proteins.tolist() == [2, 1]
    assert (table_directory / "cluster_distance_heatmap.tsv").is_file()
    assert (metadata_directory / "cluster_distance_heatmap.json").is_file()
