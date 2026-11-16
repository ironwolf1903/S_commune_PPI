"""Unit and smoke tests for pooled-embedding clustering and visualization."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from scripts.embeddings.analysis.shared import common as common  # noqa: E402
from scripts.embeddings.analysis.clustering import clustering as cluster  # noqa: E402
from scripts.embeddings.analysis.plotting import plotting as plot  # noqa: E402


def write_dataset(path: Path, matrix: np.ndarray, ids: list[str], role: str = "target",
                  biological_class: str | None = "mat_Aa") -> common.InputDataset:
    """Create the exact pooled HDF5/metadata pair used by the generator."""
    path.mkdir(parents=True)
    h5_path, metadata_path = path / "per_protein_embeddings.h5", path / "metadata.tsv"
    strings = h5py.string_dtype("utf-8")
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("embeddings", data=np.asarray(matrix, dtype=np.float32))
        handle.create_dataset("protein_ids", data=np.asarray(ids, dtype=object), dtype=strings)
    pd.DataFrame(
        {
            "dataset_name": path.name,
            "protein_id": ids,
            "original_header": ids,
            "sequence_length": ["100"] * len(ids),
            "protein_index": [str(index) for index in range(len(ids))],
        }
    ).to_csv(metadata_path, sep="\t", index=False)
    return common.InputDataset(path.name, h5_path, metadata_path, role, biological_class)


def toy_data(tmp_path: Path) -> common.AnalysisData:
    first = np.asarray([[0, 0], [0.1, 0], [0, 0.1], [5, 5], [5.1, 5], [5, 5.1]])
    outgroup = np.asarray([[10, 0], [10.2, 0], [0, 10], [0, 10.2]])
    target_ids = [
        "Aax_HD1_pred_augustus_g1_p1_ScOne_F_GCA_1",
        "Aax_HD1_pred_augustus_g2_p2_ScTwo_R_GCA_2",
        "Aax_HD2_pred_augustus_g3_p3_ScThree_F_GCA_3",
        "Abx_HD1_pred_augustus_g4_p4_ScFour_R_GCA_4",
        "Abx_HD2_pred_augustus_g5_p5_ScFive_F_GCA_5",
        "Abx_HD2_pred_augustus_g6_p6_ScSix_R_GCA_6",
    ]
    out_ids = ["out_HD1_a", "out_HD1_b", "out_HD2_a", "out_HD2_b"]
    return common.load_analysis_data(
        (
            write_dataset(tmp_path / "targets", first, target_ids),
            write_dataset(tmp_path / "outgroups", outgroup, out_ids, "outgroup", "outgroup"),
        )
    )


def direct_metadata(ids: list[str], roles: list[str] | None = None) -> pd.DataFrame:
    roles = roles or ["target"] * len(ids)
    return pd.DataFrame(
        {
            "protein_id": ids,
            "dataset_name": ["toy"] * len(ids),
            "role": roles,
            "biological_class": [common.biological_label(item, role, "mat_Aa") for item, role in zip(ids, roles)],
            "hd_type": [common.parse_stage05_identifier(item).hd_type or "" for item in ids],
        }
    )


# ---------------------------------------------------------------------------
# Input / IO and label parsing


def test_load_one_embedding_dataset(tmp_path):
    dataset = write_dataset(tmp_path / "one", np.arange(12).reshape(3, 4), ["p1", "p2", "p3"])
    data = common.load_analysis_data((dataset,))
    assert data.embeddings.shape == (3, 4)
    assert data.metadata.protein_id.tolist() == ["p1", "p2", "p3"]


def test_load_several_datasets_and_retain_roles(tmp_path):
    target = write_dataset(tmp_path / "target", np.zeros((2, 3)), ["a", "b"])
    outgroup = write_dataset(tmp_path / "out", np.ones((1, 3)), ["o"], "outgroup", "outgroup")
    data = common.load_analysis_data((target, outgroup))
    assert data.embeddings.shape == (3, 3)
    assert data.metadata.dataset_name.tolist() == ["target", "target", "out"]
    assert data.metadata.role.tolist() == ["target", "target", "outgroup"]


def test_load_final_prediction_labels_from_fasta_header_attributes(tmp_path):
    dataset = write_dataset(
        tmp_path / "final_hd1",
        np.zeros((1, 3)),
        ["raw_augustus_protein_id"],
        biological_class="HD1",
    )
    table = pd.read_csv(dataset.metadata_tsv, sep="\t", dtype=str)
    table["original_header"] = [
        "raw_augustus_protein_id sample=SAMN123 locus=mat_Ab hd_type=HD1 strand=-"
    ]
    table.to_csv(dataset.metadata_tsv, sep="\t", index=False)

    data = common.load_analysis_data((dataset,))

    row = data.metadata.iloc[0]
    assert (row["locus"], row["hd_type"], row["sample"], row["strand"]) == (
        "Ab", "HD1", "SAMN123", "-",
    )
    assert row.biological_class == "Ab HD1"


def test_reject_inconsistent_embedding_dimensions(tmp_path):
    one = write_dataset(tmp_path / "one", np.zeros((2, 3)), ["a", "b"])
    two = write_dataset(tmp_path / "two", np.zeros((2, 4)), ["c", "d"])
    with pytest.raises(ValueError, match="Inconsistent embedding dimensions"):
        common.load_analysis_data((one, two))


def test_reject_hdf5_id_row_misalignment(tmp_path):
    dataset = write_dataset(tmp_path / "one", np.zeros((2, 3)), ["a", "b"])
    table = pd.read_csv(dataset.metadata_tsv, sep="\t")
    table["protein_id"] = ["b", "a"]
    table.to_csv(dataset.metadata_tsv, sep="\t", index=False)
    with pytest.raises(ValueError, match="exactly align"):
        common.load_analysis_data((dataset,))


@pytest.mark.parametrize(
    ("protein_id", "expected"),
    [
        ("Aax_HD1_pred_augustus_g1_p1_ScX_F_GCA_1", "Aa HD1"),
        ("Aax_HD2_pred_augustus_g1_p1_ScX_F_GCA_1", "Aa HD2"),
        ("Abx_HD1_pred_augustus_g1_p1_ScX_F_GCA_1", "Ab HD1"),
        ("Abx_HD2_pred_augustus_g1_p1_ScX_F_GCA_1", "Ab HD2"),
        ("Aa4_HD1_ref_ncbi_Z4_ScH4", "Aa HD1"),
        ("Ab6_HD2.2_ref_ncbi_V6_ScH4", "Ab HD2"),
        ("Ab6_HD2-2_pred_augustus_V6_ScH4", "Ab HD2"),
    ],
)
def test_target_biological_labels(protein_id, expected):
    assert common.biological_label(protein_id, "target") == expected


@pytest.mark.parametrize(
    ("protein_id", "expected"),
    [("Coprinus_alpha_HD1_reference", "Outgroup HD1"), ("unknown_reference", "Outgroup")],
)
def test_outgroup_labels_are_separate(protein_id, expected):
    assert common.biological_label(protein_id, "outgroup", "outgroup") == expected


def test_stage05_parser_preserves_id_and_fields():
    protein_id = "Abx_HD1_pred_augustus_g1832_p1832_ScJCM22674_R_GCA_001599475"
    parsed = common.parse_stage05_identifier(protein_id)
    assert parsed.protein_id == protein_id
    assert (parsed.locus, parsed.hd_type, parsed.strain, parsed.strand) == ("Ab", "HD1", "ScJCM22674", "R")
    assert parsed.sample == "GCA_001599475"


@pytest.mark.parametrize(
    ("protein_id", "strain", "sample", "instance", "strand"),
    [
        (
            "Aax_HD2_pred_augustus_g107_p107_ScX-69_S85ai1_R_GCA_019142975",
            "ScX-69_S85ai1", "GCA_019142975", "ai1", "R",
        ),
        (
            "Abx_HD1_pred_augustus_g7_p7_ScBN1601_28_A1ti2_F",
            "ScBN1601_28_A1ti2", "ScBN1601_28_A1", "ti2", "F",
        ),
    ],
)
def test_stage05_parser_preserves_underscored_strain_and_instance(
    protein_id, strain, sample, instance, strand,
):
    parsed = common.parse_stage05_identifier(protein_id)
    assert parsed.strain == strain
    assert parsed.sample == sample
    assert parsed.instance == instance
    assert parsed.strand == strand


@pytest.mark.parametrize(
    ("protein_id", "expected"),
    [
        ("Aa6_HD2_ref_uniprot_Y6_ScTattoneD_A0ACF2FGZ6", "Y6"),
        ("Ab1_HD1.1_ref_ncbi_Q1_Sc20R", "Q1"),
        ("Aa4_HD1_ref_ncbi_Z4_ScH4", "Z4"),
    ],
)
def test_reference_short_labels(protein_id, expected):
    assert common.reference_short_label(protein_id) == expected


# ---------------------------------------------------------------------------
# Reduction and strict configuration


def test_native_reduction_keeps_dimensions():
    matrix = np.arange(24, dtype=np.float32).reshape(6, 4)
    result = common.reduce_clustering_space(matrix, np.ones(6, dtype=bool), {"method": "none"})
    assert result.coordinates is matrix
    assert result.coordinates.shape == (6, 4)


def test_pca_reduction_requested_dimensions():
    pytest.importorskip("sklearn")
    matrix = np.random.default_rng(1).normal(size=(12, 8)).astype(np.float32)
    result = common.reduce_clustering_space(matrix, np.ones(12, dtype=bool), {"method": "pca", "dimensions": 3})
    assert result.coordinates.shape == (12, 3)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_umap_requested_dimensions(dimensions):
    pytest.importorskip("umap")
    matrix = np.random.default_rng(2).normal(size=(20, 8)).astype(np.float32)
    config = {"method": "umap", "dimensions": dimensions, "n_neighbors": 4, "min_dist": 0.1, "metric": "euclidean", "random_state": 7}
    result = common.reduce_clustering_space(matrix, np.ones(20, dtype=bool), config)
    assert result.coordinates.shape == (20, dimensions)


def test_tsne_requested_dimensions_and_pre_pca():
    pytest.importorskip("sklearn")
    matrix = np.random.default_rng(3).normal(size=(16, 10)).astype(np.float32)
    config = {"method": "tsne", "dimensions": 2, "include_outgroups_in_fit": True, "perplexity": 3.0, "random_state": 9, "pre_pca_dimensions": 4}
    result = common.reduce_plotting_space(matrix, np.ones(16, dtype=bool), config)
    assert result.coordinates.shape == (16, 2)
    assert result.estimator["pre_pca"].n_components == 4


def test_tsne_pre_pca_can_be_disabled():
    pytest.importorskip("sklearn")
    matrix = np.random.default_rng(4).normal(size=(12, 5)).astype(np.float32)
    config = {"method": "tsne", "dimensions": 2, "include_outgroups_in_fit": True, "perplexity": 3.0, "random_state": 9, "pre_pca_dimensions": None}
    result = common.reduce_plotting_space(matrix, np.ones(12, dtype=bool), config)
    assert result.estimator["pre_pca"] is None


def test_tsne_rejected_for_clustering():
    with pytest.raises(common.ConfigError, match="cannot be used"):
        common.validate_clustering_reduction({"method": "tsne", "dimensions": 2}, "run.reduction")


@pytest.mark.parametrize(
    "config",
    [
        {"method": "hdbscan", "min_cluster_size": 3, "eps": 0.2},
        {"method": "kmeans", "n_clusters": 2, "metric": "cosine"},
        {"method": "fuzzy_cmeans", "n_clusters": 2, "eps": 0.2},
    ],
)
def test_irrelevant_algorithm_keys_rejected(config):
    with pytest.raises(common.ConfigError, match="irrelevant"):
        cluster.validate_algorithm(config, "algorithm")


def test_invalid_metrics_and_ward_cosine_rejected():
    with pytest.raises(common.ConfigError, match="euclidean or cosine"):
        cluster.validate_algorithm({"method": "dbscan", "metric": "correlation"}, "algorithm")
    with pytest.raises(common.ConfigError, match="ward linkage"):
        cluster.validate_algorithm({"method": "agglomerative", "n_clusters": 2, "linkage": "ward", "metric": "cosine"}, "algorithm")


def test_irrelevant_plot_options_rejected():
    with pytest.raises(common.ConfigError, match="irrelevant"):
        common.validate_plot_reduction({"method": "pca", "dimensions": 2, "perplexity": 10}, "plot")
    with pytest.raises(common.ConfigError, match="cannot transform"):
        common.validate_plot_reduction({"method": "tsne", "dimensions": 2, "include_outgroups_in_fit": False}, "plot")


def test_duplicate_yaml_run_names_rejected(tmp_path):
    path = tmp_path / "duplicates.yaml"
    path.write_text("clustering_runs:\n  same: 1\n  same: 2\n", encoding="utf-8")
    with pytest.raises(common.ConfigError, match="Duplicate YAML key 'same'"):
        common.load_yaml(path)


def test_cpu_resolution_prefers_config_then_slurm_then_safe_default():
    assert common.resolve_analysis_cpus(3, {"SLURM_CPUS_PER_TASK": "8"}) == (3, "config")
    assert common.resolve_analysis_cpus(None, {"SLURM_CPUS_PER_TASK": "8"}) == (8, "SLURM_CPUS_PER_TASK")
    assert common.resolve_analysis_cpus(None, {}) == (1, "conservative_default")


# ---------------------------------------------------------------------------
# Clustering algorithms and target/outgroup behavior


@pytest.mark.parametrize(
    "algorithm",
    [
        {"method": "dbscan", "eps": 0.4, "min_samples": 2, "metric": "euclidean"},
        {"method": "optics", "min_samples": 2, "max_eps": None, "metric": "euclidean", "cluster_method": "xi", "xi": 0.05},
        {"method": "kmeans", "n_clusters": 2, "random_state": 4, "n_init": 10},
        {"method": "agglomerative", "n_clusters": 2, "linkage": "average", "metric": "euclidean"},
    ],
)
def test_hard_clustering_smoke(algorithm):
    pytest.importorskip("sklearn")
    points = np.asarray([[0, 0], [0.1, 0], [0, 0.1], [4, 4], [4.1, 4], [4, 4.1]])
    result = cluster.fit_algorithm(points, algorithm)
    assert result.labels.shape == (6,)
    assert result.memberships is None


def test_hdbscan_smoke():
    sklearn = pytest.importorskip("sklearn.cluster")
    if not hasattr(sklearn, "HDBSCAN"):
        pytest.skip("scikit-learn HDBSCAN unavailable")
    points = np.r_[np.random.default_rng(1).normal(0, 0.03, (8, 2)), np.random.default_rng(2).normal(3, 0.03, (8, 2))]
    algorithm = cluster.validate_algorithm({"method": "hdbscan", "min_cluster_size": 3}, "algorithm")
    result = cluster.fit_algorithm(points, algorithm)
    assert len(result.labels) == 16


def test_fuzzy_cmeans_smoke_and_coefficients_sum_to_one():
    pytest.importorskip("skfuzzy")
    points = np.asarray([[0, 0], [0.1, 0], [0, 0.1], [4, 4], [4.1, 4], [4, 4.1]])
    algorithm = cluster.validate_algorithm({"method": "fuzzy_cmeans", "n_clusters": 2, "seed": 2}, "algorithm")
    result = cluster.fit_algorithm(points, algorithm)
    assert result.memberships.shape == (6, 2)
    np.testing.assert_allclose(result.memberships.sum(axis=1), 1)


@pytest.mark.parametrize(("mode", "expected_fit", "outgroups_assigned"), [("reference_only", 6, False), ("include", 10, True)])
def test_outgroup_modes_fit_expected_population(tmp_path, monkeypatch, mode, expected_fit, outgroups_assigned):
    pytest.importorskip("sklearn")
    data = toy_data(tmp_path / "data")
    monkeypatch.setattr(cluster, "render_heatmap", lambda *args, **kwargs: None)
    config = cluster.ClusteringConfig(
        data.datasets, tmp_path / "output", (), ("png",), False,
        {"mode": "nearest_compatible"}, False, tmp_path / "config.yaml",
    )
    run = cluster.ClusteringRun(
        mode, {"method": "none"},
        {"method": "kmeans", "n_clusters": 2, "random_state": 3, "n_init": 10}, mode,
    )
    cluster.run_one(data, config, run)
    assignments = pd.read_csv(config.output_dir / mode / "cluster_assignments.tsv", sep="\t", keep_default_na=False)
    assert (assignments.cluster_label.astype(str) != "").sum() == expected_fit
    assert bool(((assignments.role == "outgroup") & (assignments.cluster_label.astype(str) != "")).any()) is outgroups_assigned
    raw = pd.read_csv(config.output_dir / mode / "centroid_distances_raw.tsv", sep="\t", index_col=0)
    assert "outgroup_HD1" in raw.index and "outgroup_HD2" in raw.index


# ---------------------------------------------------------------------------
# Centroids, medoids, matrices, outgroup normalization


def test_centroid_medoid_and_distance_summaries_are_correct():
    points = np.asarray([[0.0], [2.0], [5.0], [9.0]])
    ids = [f"Aax_HD1_pred_x_g{i}_p{i}_Sc{i}_F_s" for i in range(4)]
    metadata = direct_metadata(ids)
    result = cluster.AlgorithmResult(np.asarray([0, 0, 1, 1]), None, None)
    geometry = cluster.calculate_cluster_geometry(points, metadata, np.ones(4, dtype=bool), result, {"method": "kmeans"}, "euclidean")
    np.testing.assert_allclose(geometry.centroids[0], [1.0])
    assert geometry.representative_rows[0]["medoid_protein_id"] in ids[:2]
    assert geometry.representative_rows[0]["mean_distance_to_centroid"] == pytest.approx(1)
    assert geometry.representative_rows[1]["median_distance_to_centroid"] == pytest.approx(2)
    assert geometry.representative_rows[1]["max_distance_to_centroid"] == pytest.approx(2)


def test_medoid_is_an_actual_member_nearest_centroid():
    points = np.asarray([[0.0, 0.0], [1.0, 0.0], [9.0, 0.0]])
    ids = [f"Aax_HD1_pred_x_g{i}_p{i}_Sc{i}_F_s" for i in range(3)]
    metadata = direct_metadata(ids)
    result = cluster.AlgorithmResult(np.zeros(3, dtype=int), None, None)
    geometry = cluster.calculate_cluster_geometry(points, metadata, np.ones(3, dtype=bool), result, {"method": "kmeans"}, "euclidean")
    assert geometry.representative_rows[0]["medoid_protein_id"] == ids[1]


def test_fuzzy_centroid_uses_membership_power_formula():
    points = np.asarray([[0.0], [10.0]])
    ids = ["Aax_HD1_pred_x_g1_p1_Sc1_F_s", "Aax_HD2_pred_x_g2_p2_Sc2_F_s"]
    metadata = direct_metadata(ids)
    memberships = np.asarray([[0.8, 0.2], [0.4, 0.6]])
    result = cluster.AlgorithmResult(np.asarray([0, 1]), memberships, None)
    geometry = cluster.calculate_cluster_geometry(points, metadata, np.ones(2, dtype=bool), result, {"method": "fuzzy_cmeans", "fuzziness": 2.0}, "euclidean")
    expected = (0.8**2 * 0 + 0.4**2 * 10) / (0.8**2 + 0.4**2)
    assert geometry.centroids[0][0] == pytest.approx(expected)


def test_distance_matrix_off_diagonal_and_dispersion_diagonal():
    clusters = cluster.ClusterGeometry(
        [0, 1], {0: np.asarray([0.0]), 1: np.asarray([5.0])}, {0: 1.5, 1: 2.0}, [], [], {},
    )
    raw = cluster.raw_distance_matrix(clusters, cluster.ReferenceGeometry({}, {}, {}), "euclidean")
    assert raw.loc["cluster_0", "cluster_1"] == pytest.approx(5)
    assert raw.loc["cluster_0", "cluster_0"] == pytest.approx(1.5)
    assert raw.loc["cluster_1", "cluster_1"] == pytest.approx(2)


def test_singleton_cluster_diagonal_is_na():
    points = np.asarray([[0.0], [5.0], [6.0]])
    ids = [f"Aax_HD1_pred_x_g{i}_p{i}_Sc{i}_F_s" for i in range(3)]
    metadata = direct_metadata(ids)
    result = cluster.AlgorithmResult(np.asarray([0, 1, 1]), None, None)
    geometry = cluster.calculate_cluster_geometry(points, metadata, np.ones(3, dtype=bool), result, {"method": "kmeans"}, "euclidean")
    raw = cluster.raw_distance_matrix(geometry, cluster.ReferenceGeometry({}, {}, {}), "euclidean")
    assert np.isnan(raw.loc["cluster_0", "cluster_0"])


def test_outgroup_reference_rows_and_singleton_semantics():
    points = np.asarray([[0.0], [2.0], [10.0]])
    metadata = pd.DataFrame({"role": ["outgroup"] * 3, "biological_class": ["Outgroup HD1", "Outgroup HD1", "Outgroup HD2"]})
    refs = cluster.calculate_outgroup_references(points, metadata, "euclidean")
    assert refs.centroids["outgroup_HD1"][0] == pytest.approx(1)
    assert refs.dispersions["outgroup_HD1"] == pytest.approx(1)
    assert np.isnan(refs.dispersions["outgroup_HD2"])


def test_compatible_outgroup_normalization_is_deterministic():
    metadata = pd.DataFrame({"role": ["target", "target"], "hd_type": ["HD1", "HD2"]})
    geometry = cluster.ClusterGeometry(
        [0, 1], {0: np.asarray([0.0]), 1: np.asarray([10.0])}, {0: 1.0, 1: 1.0}, [], [],
        {0: np.asarray([1.0, 0.0]), 1: np.asarray([0.0, 1.0])},
    )
    refs = cluster.ReferenceGeometry(
        {"outgroup_HD1": np.asarray([-4.0]), "outgroup_HD2": np.asarray([16.0])},
        {"outgroup_HD1": 1.0, "outgroup_HD2": 1.0},
        {"outgroup_HD1": "HD1", "outgroup_HD2": "HD2"},
    )
    scale, selected = cluster.outgroup_reference_scale(geometry, refs, metadata, np.ones(2, dtype=bool), "euclidean", {"mode": "nearest_compatible"})
    assert scale == pytest.approx(5)
    assert selected == {"cluster_0": "outgroup_HD1", "cluster_1": "outgroup_HD2"}
    raw = cluster.raw_distance_matrix(geometry, refs, "euclidean")
    normalized = cluster.normalize_distance_matrix(raw, scale)
    assert normalized.loc["cluster_0", "cluster_1"] == pytest.approx(2)


def test_separation_dispersion_formula_and_na_safety():
    raw = pd.DataFrame([[2.0, 9.0, 4.0], [9.0, 4.0, 3.0], [4.0, 3.0, np.nan]], index=list("abc"), columns=list("abc"))
    ratio = cluster.separation_dispersion_matrix(raw)
    assert ratio.loc["a", "b"] == pytest.approx(9 / 3)
    assert np.isnan(ratio.loc["a", "c"])
    assert np.isnan(ratio.loc["a", "a"])


# ---------------------------------------------------------------------------
# Label permutation, plotting, heatmaps, and provenance


def test_label_permutation_preserves_counts_and_fixed_outgroups():
    labels = np.asarray(["Aa HD1", "Aa HD1", "Ab HD2", "Outgroup HD1"], dtype=object)
    target = np.asarray([True, True, True, False])
    shuffled = common.permute_target_labels(labels, target, np.random.default_rng(12))
    assert Counter(shuffled[target]) == Counter(labels[target])
    assert shuffled[~target].tolist() == labels[~target].tolist()


def test_seeded_label_permutation_is_reproducible_and_coordinates_unchanged():
    labels = np.asarray(["a", "b", "c", "out"], dtype=object)
    target = np.asarray([True, True, True, False])
    coordinates = np.arange(8).reshape(4, 2)
    before = coordinates.copy()
    first = common.permute_target_labels(labels, target, np.random.default_rng(4))
    second = common.permute_target_labels(labels, target, np.random.default_rng(4))
    assert first.tolist() == second.tolist()
    np.testing.assert_array_equal(coordinates, before)


def test_ari_nmi_baseline_observed_and_repeats_reproducible():
    metadata = pd.DataFrame({"role": ["target"] * 6 + ["outgroup"], "biological_class": ["a"] * 3 + ["b"] * 3 + ["Outgroup"]})
    assignments = pd.DataFrame({"cluster_label": ["0"] * 3 + ["1"] * 3 + [""], "is_noise": ["False"] * 7})
    baseline = {"method": "permute_labels", "repeats": 20, "seed": 7, "noise_policy": "exclude"}
    first = plot.label_alignment_baseline(metadata, assignments, baseline, "toy")
    second = plot.label_alignment_baseline(metadata, assignments, baseline, "toy")
    assert set(first.metric) == {"adjusted_rand_score", "normalized_mutual_information"}
    assert (first.observed_score == 1).all()
    pd.testing.assert_frame_equal(first, second)


def test_noise_policy_excludes_noise():
    metadata = pd.DataFrame({"role": ["target"] * 5, "biological_class": ["a", "a", "b", "b", "b"]})
    assignments = pd.DataFrame({"cluster_label": ["0", "0", "1", "1", "-1"], "is_noise": ["False"] * 4 + ["True"]})
    baseline = {"method": "permute_labels", "repeats": 4, "seed": 1, "noise_policy": "exclude"}
    result = plot.label_alignment_baseline(metadata, assignments, baseline, "toy")
    assert (result.n_target_proteins == 4).all()


@pytest.mark.parametrize("readonly", [False, True])
def test_certainty_values_are_owned_and_do_not_mutate_assignments(readonly):
    source = np.asarray([0.2, 0.4, np.nan], dtype=float)
    source.flags.writeable = not readonly
    certainty = pd.Series(source, copy=False)
    assignments = pd.DataFrame(
        {
            "membership_margin": certainty,
            "role": ["target", "outgroup", "target"],
        },
        copy=False,
    )
    before = assignments.copy(deep=True)
    if readonly:
        assert not assignments["membership_margin"].to_numpy(copy=False).flags.writeable

    values = plot._certainty_values(assignments)

    assert values is not None
    assert values.flags.writeable
    assert values.tolist() == pytest.approx([0.2, 1.0, 0.15])
    pd.testing.assert_frame_equal(assignments, before)


def test_biological_and_cluster_plots_generated(tmp_path):
    pytest.importorskip("matplotlib")
    coordinates = np.asarray([[0, 0], [1, 1], [2, 0]], dtype=float)
    roles = ["target", "target", "outgroup"]
    plot.render_projection(coordinates, ["Aa HD1", "Ab HD2", "Outgroup HD1"], roles, tmp_path / "biological_labels", ["png"], "bio", "PCA")
    plot.render_projection(coordinates, ["cluster 0", "cluster 1", "OUTGROUP"], roles, tmp_path / "clusters_toy", ["png"], "clusters", "PCA")
    assert (tmp_path / "biological_labels.png").is_file()
    assert (tmp_path / "clusters_toy.png").is_file()


def test_shuffled_and_3d_plot_generated(tmp_path):
    pytest.importorskip("matplotlib")
    coordinates = np.asarray([[0, 0, 1], [1, 1, 0], [2, 0, 2]], dtype=float)
    plot.render_projection(coordinates, ["Ab HD2", "Aa HD1", "Outgroup"], ["target", "target", "outgroup"], tmp_path / "shuffled_labels", ["png"], "shuffle", "UMAP")
    assert (tmp_path / "shuffled_labels.png").is_file()


@pytest.mark.parametrize("coordinates,text", [
    ((0.5, 0.5, 0.5), "cluster centroid 0"),
    ((1.0, 2.0, 3.0), "Outgroup HD1 reference"),
])
def test_3d_centroid_and_reference_annotations(coordinates, text):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure = plt.figure()
    axis = figure.add_subplot(111, projection="3d")
    assert plot.add_text(axis, coordinates, text).get_text() == text
    plt.close(figure)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_cluster_projection_with_many_labels_uses_dimension_aware_text(tmp_path, dimensions):
    pytest.importorskip("matplotlib")
    point_count = 32
    coordinates = np.arange(point_count * dimensions, dtype=float).reshape(point_count, dimensions)
    roles = ["target"] * (point_count - 1) + ["outgroup"]
    labels = [f"cluster {index}" for index in range(point_count - 1)] + ["OUTGROUP"]
    stem = tmp_path / f"clusters_{dimensions}d"
    plot.render_projection(coordinates, labels, roles, stem, ["png"], "clusters", "PCA")
    assert stem.with_suffix(".png").is_file()


@pytest.mark.parametrize("method", ["pca", "umap"])
def test_pca3_and_umap3_plot_smoke(tmp_path, method):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    if method == "umap":
        pytest.importorskip("umap")
    rng = np.random.default_rng(12)
    embeddings = rng.normal(size=(12, 5))
    target_mask = np.asarray([True] * 10 + [False] * 2)
    reduction = {"method": method, "dimensions": 3, "include_outgroups_in_fit": True}
    if method == "umap":
        reduction.update({
            "n_neighbors": 3, "min_dist": 0.1, "metric": "euclidean", "random_state": 42,
        })
    reduced = common.reduce_plotting_space(embeddings, target_mask, reduction)
    stem = tmp_path / f"{method}3"
    plot.render_projection(
        reduced.coordinates,
        ["target"] * 10 + ["Outgroup HD1", "Outgroup HD2"],
        ["target"] * 10 + ["outgroup"] * 2,
        stem, ["png"], f"{method.upper()}3 smoke", method.upper(),
    )
    assert reduced.coordinates.shape == (12, 3)
    assert stem.with_suffix(".png").is_file()


@pytest.mark.parametrize("method", ["pca", "umap", "tsne"])
def test_cluster_certainty_plot_completes_for_each_reduction(tmp_path, method):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    if method == "umap":
        pytest.importorskip("umap")
    data = toy_data(tmp_path / "data")
    assignments = data.metadata[["protein_id", "dataset_name", "role"]].copy()
    assignments["cluster_label"] = ["0"] * 3 + ["1"] * 3 + [""] * 4
    assignments["is_noise"] = False
    margins = np.linspace(0.1, 0.9, len(assignments))
    margins.flags.writeable = False
    assignments["membership_margin"] = pd.Series(margins, copy=False)
    reduction = {"method": method, "dimensions": 2, "include_outgroups_in_fit": True}
    if method == "umap":
        reduction.update({
            "n_neighbors": 3, "min_dist": 0.1, "metric": "euclidean", "random_state": 42,
        })
    elif method == "tsne":
        reduction.update({"perplexity": 3.0, "pre_pca_dimensions": None, "random_state": 42})
    config = plot.PlottingConfig(
        data.datasets, tmp_path / "plots", (), (), None, ("png",),
        False, tmp_path / "plotting.yaml",
    )

    plot.run_one(data, config, plot.PlotRun(method, reduction), {"toy": assignments})

    assert (config.output_dir / method / "clusters_toy_certainty.png").is_file()


def test_heatmap_generation(tmp_path):
    pytest.importorskip("matplotlib")
    frame = pd.DataFrame([[1.0, 3.0], [3.0, np.nan]], index=["c1", "c2"], columns=["c1", "c2"])
    cluster.render_heatmap(frame, tmp_path / "heatmap", ["png"], True, "test")
    assert (tmp_path / "heatmap.png").is_file()


def test_membership_outputs_have_all_certainty_fields():
    metadata = direct_metadata(["Aax_HD1_pred_x_g1_p1_Sc1_F_s", "Aax_HD2_pred_x_g2_p2_Sc2_F_s"])
    memberships = np.asarray([[0.8, 0.2], [0.3, 0.7]])
    result = cluster.AlgorithmResult(np.asarray([0, 1]), memberships, None)
    table = cluster.membership_table(metadata, np.ones(2, dtype=bool), result)
    required = {"membership_cluster_0", "membership_cluster_1", "assigned_cluster", "max_membership", "second_membership", "membership_margin"}
    assert required <= set(table)
    assert table.membership_margin.tolist() == pytest.approx([0.6, 0.4])


def test_all_stochastic_settings_written_to_provenance(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    data = toy_data(tmp_path / "data")
    monkeypatch.setattr(cluster, "render_heatmap", lambda *args, **kwargs: None)
    config = cluster.ClusteringConfig(data.datasets, tmp_path / "out", (), ("png",), False, {"mode": "nearest_compatible"}, False, tmp_path / "c.yaml")
    run = cluster.ClusteringRun("seeded", {"method": "none"}, {"method": "kmeans", "n_clusters": 2, "random_state": 23, "n_init": 10}, "reference_only")
    cluster.run_one(data, config, run)
    provenance = json.loads((tmp_path / "out/seeded/run_config.json").read_text())
    assert provenance["random_seeds"] == {"algorithm.random_state": 23}
    assert provenance["outgroup_mode"] == "reference_only"
    assert provenance["heatmaps"]["raw_diagonal"].startswith("mean member")


def test_plot_run_outputs_and_baseline_seed_provenance(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    data = toy_data(tmp_path / "data")
    assignments = data.metadata[["protein_id", "dataset_name", "role"]].copy()
    assignments["cluster_label"] = ["0", "0", "0", "1", "1", "1", "", "", "", ""]
    assignments["is_noise"] = False
    baseline = {"method": "permute_labels", "repeats": 4, "seed": 17, "noise_policy": "exclude"}
    config = plot.PlottingConfig(
        data.datasets, tmp_path / "plots", (), (), baseline, ("png",),
        False, tmp_path / "plotting.yaml",
    )
    run = plot.PlotRun(
        "pca2", {"method": "pca", "dimensions": 2, "include_outgroups_in_fit": True},
    )
    plot.run_one(data, config, run, {"toy": assignments})
    directory = config.output_dir / run.name
    for filename in (
        "coordinates.tsv", "biological_labels.png", "shuffled_labels.png",
        "clusters_toy.png", "label_alignment_baseline.tsv", "run_config.json",
    ):
        assert (directory / filename).is_file()
    provenance = json.loads((directory / "run_config.json").read_text())
    assert provenance["random_seeds"] == {"baseline.seed": 17}
    assert provenance["baseline"]["coordinates_held_fixed"] is True


@pytest.mark.parametrize(
    ("relative_path", "module", "config_name"),
    [
        (
            "scripts/embeddings/analysis/clustering/run_clustering.sh",
            "scripts.embeddings.analysis.orchestration.pipeline",
            "analysis.yaml",
        ),
        (
            "scripts/embeddings/analysis/plotting/run_plotting.sh",
            "scripts.embeddings.analysis.orchestration.pipeline",
            "analysis.yaml",
        ),
    ],
)
def test_analysis_slurm_wrappers_are_cpu_only_and_use_yaml(relative_path, module, config_name):
    text = (ROOT / relative_path).read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    cpu_line = next(line for line in text.splitlines() if line.startswith("#SBATCH --cpus-per-task="))
    memory_line = next(line for line in text.splitlines() if line.startswith("#SBATCH --mem="))
    # Four CPUs is intentional for this small (sub-1,000 protein) analysis:
    # it shortens queue time without restricting the clustering or plotters to one
    # thread, and still keeps the wrapper CPU-only.
    assert int(cpu_line.rsplit("=", 1)[1]) >= 4
    assert int(memory_line.rsplit("=", 1)[1].removesuffix("G")) >= 16
    assert any(line.startswith("#SBATCH --time=") for line in text.splitlines())
    assert "#SBATCH --mail-type=NONE" in text
    assert "--gres" not in text and "--gpus" not in text
    # Compatibility launchers delegate to the canonical wrapper; its settings
    # and CLI must be tested there rather than requiring duplicate boilerplate.
    assert 'exec bash "${ANALYSIS_DIR}/orchestration/run_analysis.sh"' in text
    canonical = (ROOT / "scripts/embeddings/analysis/orchestration/run_analysis.sh").read_text()
    assert 'conda activate "${EMBEDDINGS_ANALYSIS_ENV:?}"' in canonical
    assert f"python -m {module}" in canonical
    assert f"configs/embeddings/{config_name}" in canonical
    assert "SLURM_CPUS_PER_TASK" in canonical


def test_analysis_common_has_no_slurm_wrapper():
    analysis_dir = ROOT / "scripts/embeddings/analysis"
    wrapper_names = {path.name for path in analysis_dir.rglob("*.sh")}
    assert wrapper_names == {"run_clustering.sh", "run_plotting.sh", "run_analysis.sh"}
    assert not list(analysis_dir.glob("*.sh"))
    assert not list(analysis_dir.glob("*.py"))
    assert {p.name for p in analysis_dir.iterdir() if p.is_file()} == {"README.md"}
