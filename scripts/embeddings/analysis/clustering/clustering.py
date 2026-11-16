#!/usr/bin/env python3
"""YAML-driven clustering and quantitative embedding-space diagnostics.

Outgroups default to ``reference_only``: reductions and clustering estimators
are fitted only on targets, while transformed outgroups remain available for
reference centroids and plots.  ``outgroup_mode: include`` is an explicit
exploratory alternative.

All centroids, medoids, raw distances, normalizations, and dispersion ratios
are computed in the run's clustering space (native/PCA/UMAP), never in an
unrelated two-dimensional visualization.  In a raw distance heatmap the
off-diagonal is centroid-to-centroid distance, while the diagonal is mean
member-to-own-centroid distance.  Singleton diagonals are NA.

Outgroup-normalized distances are embedding-space reference scales, not
evolutionary distances.  Clusters are neutral embedding clusters; this module
does not assign alleles or ancestry.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from scripts.embeddings.analysis.shared.common import (
    AnalysisData,
    ConfigError,
    InputDataset,
    base_provenance,
    coordinate_table,
    finite_number,
    load_analysis_data,
    load_input_datasets,
    load_yaml,
    mapping,
    positive_int,
    reduce_clustering_space,
    resolve_analysis_cpus,
    resolve_path,
    strict_keys,
    validate_clustering_reduction,
    validate_metric,
    validate_run_name,
    write_json,
    write_tsv,
)


LOGGER = logging.getLogger("embedding_clustering")


@dataclass(frozen=True)
class ClusteringRun:
    """One named reduction-plus-algorithm analysis."""

    name: str
    reduction: dict[str, Any]
    algorithm: dict[str, Any]
    outgroup_mode: str
    selection: dict[str, Any] = field(
        default_factory=lambda: {"hd_types": None, "biological_classes": None}
    )


@dataclass(frozen=True)
class ClusteringConfig:
    """Complete validated clustering execution configuration."""

    datasets: tuple[InputDataset, ...]
    output_dir: Path
    runs: tuple[ClusteringRun, ...]
    heatmap_formats: tuple[str, ...]
    heatmap_annotate: bool
    normalization: dict[str, Any]
    overwrite: bool
    config_path: Path
    n_jobs: int = 1
    cpu_source: str = "conservative_default"


@dataclass
class AlgorithmResult:
    """Fit-population assignments and optional fuzzy memberships."""

    labels: np.ndarray
    memberships: np.ndarray | None
    estimator: Any


@dataclass
class ClusterGeometry:
    """Cluster representatives and member-to-center summaries."""

    labels: list[int]
    centroids: dict[int, np.ndarray]
    dispersions: dict[int, float]
    representative_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    cluster_weights: dict[int, np.ndarray]


@dataclass
class ReferenceGeometry:
    """Outgroup reference centers in the same clustering space."""

    centroids: dict[str, np.ndarray]
    dispersions: dict[str, float]
    hd_types: dict[str, str | None]


def _optional_seed(value: Any, location: str) -> int | None:
    if value is None:
        return None
    return positive_int(value, location, 0)


def validate_algorithm(raw: Any, location: str) -> dict[str, Any]:
    """Validate only parameters meaningful for the selected algorithm."""
    config = mapping(raw, location)
    method = config.get("method")
    if method == "hdbscan":
        strict_keys(
            config,
            {
                "method", "min_cluster_size", "min_samples", "metric",
                "cluster_selection_epsilon", "cluster_selection_method",
                "max_cluster_diameter",
            },
            location,
        )
        min_samples = config.get("min_samples")
        if min_samples is not None:
            min_samples = positive_int(min_samples, f"{location}.min_samples")
        selection = config.get("cluster_selection_method", "eom")
        if selection not in {"eom", "leaf"}:
            raise ConfigError(f"{location}.cluster_selection_method must be eom or leaf")
        return {
            "method": method,
            "min_cluster_size": positive_int(config.get("min_cluster_size", 5), f"{location}.min_cluster_size", 2),
            "min_samples": min_samples,
            "metric": validate_metric(config.get("metric", "euclidean"), f"{location}.metric"),
            "cluster_selection_epsilon": finite_number(
                config.get("cluster_selection_epsilon", 0.0),
                f"{location}.cluster_selection_epsilon", 0,
            ),
            "cluster_selection_method": selection,
            "max_cluster_diameter": (finite_number(config["max_cluster_diameter"],
                f"{location}.max_cluster_diameter", 0, True)
                if config.get("max_cluster_diameter") is not None else None),
        }
    if method == "dbscan":
        strict_keys(config, {"method", "eps", "min_samples", "metric"}, location)
        return {
            "method": method,
            "eps": finite_number(config.get("eps", 0.5), f"{location}.eps", 0, True),
            "min_samples": positive_int(config.get("min_samples", 5), f"{location}.min_samples"),
            "metric": validate_metric(config.get("metric", "euclidean"), f"{location}.metric"),
        }
    if method == "optics":
        base_keys = {"method", "min_samples", "max_eps", "metric", "cluster_method"}
        cluster_method = config.get("cluster_method", "xi")
        if cluster_method not in {"xi", "dbscan"}:
            raise ConfigError(f"{location}.cluster_method must be xi or dbscan")
        allowed = base_keys | ({"xi"} if cluster_method == "xi" else {"eps"})
        strict_keys(config, allowed, location)
        max_eps = config.get("max_eps")
        if max_eps is not None:
            max_eps = finite_number(max_eps, f"{location}.max_eps", 0, True)
        result = {
            "method": method,
            "min_samples": positive_int(config.get("min_samples", 5), f"{location}.min_samples"),
            "max_eps": max_eps,
            "metric": validate_metric(config.get("metric", "euclidean"), f"{location}.metric"),
            "cluster_method": cluster_method,
        }
        if cluster_method == "xi":
            xi = finite_number(config.get("xi", 0.05), f"{location}.xi", 0, True)
            if xi >= 1:
                raise ConfigError(f"{location}.xi must be < 1")
            result["xi"] = xi
        else:
            result["eps"] = finite_number(config.get("eps", 0.5), f"{location}.eps", 0, True)
            if max_eps is not None and result["eps"] > max_eps:
                raise ConfigError(f"{location}.eps cannot exceed max_eps")
        return result
    if method == "kmeans":
        strict_keys(config, {"method", "n_clusters", "random_state", "n_init"}, location)
        n_init = config.get("n_init", 10)
        if n_init != "auto":
            n_init = positive_int(n_init, f"{location}.n_init")
        return {
            "method": method,
            "n_clusters": positive_int(config.get("n_clusters"), f"{location}.n_clusters", 2),
            "random_state": _optional_seed(config.get("random_state", 42), f"{location}.random_state"),
            "n_init": n_init,
        }
    if method == "agglomerative":
        strict_keys(config, {"method", "n_clusters", "distance_threshold", "linkage", "metric"}, location)
        linkage = config.get("linkage", "ward")
        if linkage not in {"ward", "complete", "average", "single"}:
            raise ConfigError(f"{location}.linkage must be ward, complete, average, or single")
        metric = validate_metric(config.get("metric", "euclidean"), f"{location}.metric")
        if linkage == "ward" and metric != "euclidean":
            raise ConfigError(f"{location}: ward linkage supports only euclidean metric")
        threshold = config.get("distance_threshold")
        count = config.get("n_clusters")
        if (threshold is None) == (count is None):
            raise ConfigError(f"{location}: select exactly one of n_clusters or distance_threshold")
        if threshold is not None:
            threshold = finite_number(threshold, f"{location}.distance_threshold", 0, True)
        return {
            "method": method,
            "n_clusters": positive_int(count, f"{location}.n_clusters", 2) if count is not None else None,
            "distance_threshold": threshold,
            "linkage": linkage,
            "metric": metric,
        }
    if method == "fuzzy_cmeans":
        strict_keys(
            config,
            {"method", "n_clusters", "fuzziness", "tolerance", "max_iter", "seed"},
            location,
        )
        fuzziness = finite_number(config.get("fuzziness", 2.0), f"{location}.fuzziness", 1, True)
        return {
            "method": method,
            "n_clusters": positive_int(config.get("n_clusters"), f"{location}.n_clusters", 2),
            "fuzziness": fuzziness,
            "tolerance": finite_number(config.get("tolerance", 0.005), f"{location}.tolerance", 0, True),
            "max_iter": positive_int(config.get("max_iter", 1000), f"{location}.max_iter"),
            "seed": _optional_seed(config.get("seed", 42), f"{location}.seed"),
        }
    raise ConfigError(
        f"{location}.method must be hdbscan, dbscan, optics, "
        "fuzzy_cmeans, kmeans, or agglomerative"
    )


def _validate_selection(raw: Any, location: str) -> dict[str, Any]:
    if raw is None:
        return {"hd_types": None, "biological_classes": None}
    config = mapping(raw, location)
    strict_keys(config, {"hd_types", "biological_classes"}, location)

    def values(key: str, allowed: set[str] | None = None) -> list[str] | None:
        value = config.get(key)
        if value is None:
            return None
        if not isinstance(value, list) or not value:
            raise ConfigError(f"{location}.{key} must be null or a non-empty list")
        if any(not isinstance(item, str) or not item for item in value):
            raise ConfigError(f"{location}.{key} entries must be non-empty strings")
        if len(set(value)) != len(value):
            raise ConfigError(f"{location}.{key} contains duplicates")
        if allowed is not None and not set(value) <= allowed:
            raise ConfigError(f"{location}.{key} supports only: {', '.join(sorted(allowed))}")
        return value

    return {
        "hd_types": values("hd_types", {"HD1", "HD2"}),
        "biological_classes": values("biological_classes"),
    }


def _validate_formats(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("heatmaps.formats must be a non-empty list")
    if any(item not in {"png", "pdf", "svg"} for item in raw):
        raise ConfigError("heatmaps.formats supports png, pdf, and svg")
    if len(set(raw)) != len(raw):
        raise ConfigError("heatmaps.formats contains duplicates")
    return tuple(raw)


def _validate_normalization(raw: Any) -> dict[str, Any]:
    config = mapping(raw, "outgroup_normalization")
    mode = config.get("mode", "nearest_compatible")
    if mode == "nearest_compatible":
        strict_keys(config, {"mode"}, "outgroup_normalization")
        return {"mode": mode}
    if mode == "reference_group":
        strict_keys(config, {"mode", "reference_group"}, "outgroup_normalization")
        group = config.get("reference_group")
        if not isinstance(group, str) or not group:
            raise ConfigError("outgroup_normalization.reference_group must be non-empty")
        return {"mode": mode, "reference_group": group}
    raise ConfigError("outgroup_normalization.mode must be nearest_compatible or reference_group")


def load_config(path: Path) -> ClusteringConfig:
    """Load and strictly validate all named clustering runs."""
    config_path, root = load_yaml(path)
    strict_keys(
        root,
        {
            "inputs", "inputs_file", "output_dir", "clustering_runs",
            "heatmaps", "outgroup_normalization", "overwrite", "execution",
        },
        "config",
    )
    datasets = load_input_datasets(root, config_path)
    output_dir = resolve_path(root.get("output_dir"), config_path, "output_dir")
    raw_runs = mapping(root.get("clustering_runs"), "clustering_runs")
    if not raw_runs:
        raise ConfigError("clustering_runs must be non-empty")
    runs: list[ClusteringRun] = []
    for name, raw in raw_runs.items():
        validate_run_name(name, "clustering run name")
        item = mapping(raw, f"clustering_runs.{name}")
        strict_keys(
            item,
            {"reduction", "algorithm", "outgroup_mode", "selection"},
            f"clustering_runs.{name}",
        )
        if "reduction" not in item or "algorithm" not in item:
            raise ConfigError(f"clustering_runs.{name} requires reduction and algorithm")
        mode = item.get("outgroup_mode", "reference_only")
        if mode not in {"reference_only", "include"}:
            raise ConfigError(f"clustering_runs.{name}.outgroup_mode must be reference_only or include")
        runs.append(
            ClusteringRun(
                name,
                validate_clustering_reduction(item["reduction"], f"clustering_runs.{name}.reduction"),
                validate_algorithm(item["algorithm"], f"clustering_runs.{name}.algorithm"),
                mode,
                _validate_selection(item.get("selection"), f"clustering_runs.{name}.selection"),
            )
        )
    heatmaps = mapping(root.get("heatmaps", {}), "heatmaps")
    strict_keys(heatmaps, {"formats", "annotate"}, "heatmaps")
    annotate = heatmaps.get("annotate", True)
    if not isinstance(annotate, bool):
        raise ConfigError("heatmaps.annotate must be boolean")
    overwrite = root.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ConfigError("overwrite must be boolean")
    execution = mapping(root.get("execution", {}), "execution")
    strict_keys(execution, {"total_cpus"}, "execution")
    n_jobs, cpu_source = resolve_analysis_cpus(execution.get("total_cpus"))
    return ClusteringConfig(
        datasets, output_dir, tuple(runs),
        _validate_formats(heatmaps.get("formats", ["png", "pdf"])), annotate,
        _validate_normalization(root.get("outgroup_normalization", {"mode": "nearest_compatible"})),
        overwrite, config_path, n_jobs, cpu_source,
    )


def distance_metric(algorithm: Mapping[str, Any]) -> str:
    """Return the metric used for run diagnostics."""
    return str(algorithm.get("metric", "euclidean"))


def fit_algorithm(coordinates: np.ndarray, algorithm: Mapping[str, Any],
                  n_jobs: int = 1) -> AlgorithmResult:
    """Fit one mature clustering implementation on the supplied population."""
    method = algorithm["method"]
    if method == "hdbscan":
        try:
            from sklearn.cluster import HDBSCAN
        except ImportError as exc:
            raise ImportError("HDBSCAN requires scikit-learn >= 1.3") from exc
        estimator = HDBSCAN(
            min_cluster_size=algorithm["min_cluster_size"],
            min_samples=algorithm["min_samples"], metric=algorithm["metric"],
            cluster_selection_epsilon=algorithm["cluster_selection_epsilon"],
            cluster_selection_method=algorithm["cluster_selection_method"],
            n_jobs=n_jobs,
        )
        labels = estimator.fit_predict(coordinates)
        cap = algorithm.get("max_cluster_diameter")
        if cap is not None:
            from sklearn.cluster import AgglomerativeClustering
            # Split assigned density groups only. Never absorb or relabel noise,
            # and never merge independently discovered density groups.
            bounded = np.full(len(labels), -1, dtype=int)
            next_label = 0
            for label in sorted(set(labels) - {-1}):
                indices = np.flatnonzero(labels == label)
                values = coordinates[np.ix_(indices, indices)] if algorithm["metric"] == "precomputed" else coordinates[indices]
                split = (AgglomerativeClustering(n_clusters=None, distance_threshold=cap,
                         linkage="complete", metric=algorithm["metric"]).fit_predict(values)
                         if len(indices) > 1 else np.zeros(1, dtype=int))
                for sublabel in sorted(set(split)):
                    bounded[indices[split == sublabel]] = next_label
                    next_label += 1
            labels = bounded
        return AlgorithmResult(np.asarray(labels, dtype=int), None, estimator)
    if method == "dbscan":
        from sklearn.cluster import DBSCAN
        estimator = DBSCAN(
            eps=algorithm["eps"], min_samples=algorithm["min_samples"],
            metric=algorithm["metric"], n_jobs=n_jobs,
        )
    elif method == "optics":
        from sklearn.cluster import OPTICS
        kwargs = {
            "min_samples": algorithm["min_samples"],
            "max_eps": np.inf if algorithm["max_eps"] is None else algorithm["max_eps"],
            "metric": algorithm["metric"], "cluster_method": algorithm["cluster_method"],
            "n_jobs": n_jobs,
        }
        if algorithm["cluster_method"] == "xi":
            kwargs["xi"] = algorithm["xi"]
        else:
            kwargs["eps"] = algorithm["eps"]
        estimator = OPTICS(**kwargs)
    elif method == "kmeans":
        from sklearn.cluster import KMeans
        estimator = KMeans(
            n_clusters=algorithm["n_clusters"], random_state=algorithm["random_state"],
            n_init=algorithm["n_init"],
        )
    elif method == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering
        estimator = AgglomerativeClustering(
            n_clusters=algorithm["n_clusters"], linkage=algorithm["linkage"],
            distance_threshold=algorithm.get("distance_threshold"),
            metric=algorithm["metric"],
        )
    elif method == "fuzzy_cmeans":
        try:
            from skfuzzy.cluster import cmeans
        except ImportError as exc:
            raise ImportError("Fuzzy c-means requires the 'scikit-fuzzy' package") from exc
        centers, memberships, _, _, _, _, _ = cmeans(
            coordinates.T, c=algorithm["n_clusters"], m=algorithm["fuzziness"],
            error=algorithm["tolerance"], maxiter=algorithm["max_iter"],
            seed=algorithm["seed"],
        )
        labels = np.argmax(memberships, axis=0).astype(int)
        estimator = {"centers": centers, "memberships": memberships}
        return AlgorithmResult(labels, np.asarray(memberships.T), estimator)
    else:
        raise AssertionError(method)
    labels = estimator.fit_predict(coordinates)
    return AlgorithmResult(np.asarray(labels, dtype=int), None, estimator)


def point_to_centroid_distances(points: np.ndarray, centroid: np.ndarray,
                                metric: str) -> np.ndarray:
    """Distance of each row to one centroid under the run metric."""
    from sklearn.metrics import pairwise_distances
    return pairwise_distances(points, centroid.reshape(1, -1), metric=metric).ravel()


def _weighted_summary(values: np.ndarray, weights: np.ndarray | None) -> tuple[float, float, float]:
    if weights is None:
        return float(np.mean(values)), float(np.median(values)), float(np.max(values))
    total = float(weights.sum())
    if total <= 0:
        return math.nan, math.nan, math.nan
    mean = float(np.average(values, weights=weights))
    order = np.argsort(values)
    sorted_values, sorted_weights = values[order], weights[order]
    median = float(sorted_values[np.searchsorted(np.cumsum(sorted_weights), total / 2, side="left")])
    return mean, median, float(np.max(values[weights > 0]))


def _class_composition(metadata: pd.DataFrame, mask: np.ndarray) -> tuple[str, str, float]:
    counts = Counter(metadata.loc[mask, "biological_class"].astype(str))
    if not counts:
        return "{}", "", math.nan
    dominant, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    return json.dumps(dict(sorted(counts.items())), sort_keys=True), dominant, count / sum(counts.values())


def calculate_cluster_geometry(coordinates: np.ndarray, metadata: pd.DataFrame,
                               fit_mask: np.ndarray, result: AlgorithmResult,
                               algorithm: Mapping[str, Any], metric: str) -> ClusterGeometry:
    """Calculate arithmetic or fuzzy-weighted centers and actual medoids.

    Fuzzy center ``k`` is ``sum(u_ik**m * x_i) / sum(u_ik**m)``.  Its distance
    summaries use the same ``u_ik**m`` weights.
    """
    fit_indices = np.flatnonzero(fit_mask)
    fit_coordinates = coordinates[fit_mask]
    target_mask = metadata["role"].to_numpy() == "target"
    fuzzy = result.memberships is not None
    if fuzzy:
        candidate_labels = list(range(result.memberships.shape[1]))
    else:
        candidate_labels = sorted(int(value) for value in set(result.labels) if value != -1)

    labels: list[int] = []
    centroids: dict[int, np.ndarray] = {}
    dispersions: dict[int, float] = {}
    representative_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    cluster_weights: dict[int, np.ndarray] = {}
    for label in candidate_labels:
        hard_fit_mask = result.labels == label
        global_hard_mask = np.zeros(len(metadata), dtype=bool)
        global_hard_mask[fit_indices[hard_fit_mask]] = True
        # Do not promote a cluster containing only included outgroups into a
        # target embedding cluster.
        if not np.any(global_hard_mask & target_mask):
            continue
        if fuzzy:
            weights = np.power(result.memberships[:, label], algorithm["fuzziness"])
            centroid = np.average(fit_coordinates, axis=0, weights=weights)
            candidates = np.flatnonzero(hard_fit_mask)
            if not len(candidates):
                candidates = np.array([int(np.argmax(result.memberships[:, label]))])
            all_distances = point_to_centroid_distances(fit_coordinates, centroid, metric)
            mean, median, maximum = _weighted_summary(all_distances, weights)
            medoid_fit_index = int(candidates[np.argmin(all_distances[candidates])])
            dispersion = mean if len(fit_coordinates) > 1 else math.nan
            cluster_weights[label] = weights
        else:
            member_points = fit_coordinates[hard_fit_mask]
            centroid = member_points.mean(axis=0)
            distances = point_to_centroid_distances(member_points, centroid, metric)
            mean, median, maximum = _weighted_summary(distances, None)
            local_medoid = int(np.argmin(distances))
            medoid_fit_index = int(np.flatnonzero(hard_fit_mask)[local_medoid])
            dispersion = mean if len(member_points) > 1 else math.nan
            cluster_weights[label] = hard_fit_mask.astype(float)
        medoid_global = fit_indices[medoid_fit_index]
        counts, dominant, fraction = _class_composition(metadata, global_hard_mask)
        row = {
            "cluster_label": label,
            "n_members": int(hard_fit_mask.sum()),
            "medoid_protein_id": metadata.iloc[medoid_global]["protein_id"],
            "mean_distance_to_centroid": mean,
            "median_distance_to_centroid": median,
            "max_distance_to_centroid": maximum,
        }
        summary = {
            **row,
            "biological_class_counts": counts,
            "dominant_biological_class": dominant,
            "dominant_class_fraction": fraction,
        }
        if fuzzy:
            assigned_memberships = result.memberships[hard_fit_mask, label]
            summary["mean_max_membership"] = (
                float(np.mean(np.max(result.memberships[hard_fit_mask], axis=1)))
                if hard_fit_mask.any() else math.nan
            )
            summary["mean_assigned_membership"] = (
                float(np.mean(assigned_memberships)) if len(assigned_memberships) else math.nan
            )
        labels.append(label)
        centroids[label] = np.asarray(centroid)
        dispersions[label] = dispersion
        representative_rows.append(row)
        summary_rows.append(summary)
    return ClusterGeometry(
        labels, centroids, dispersions, representative_rows, summary_rows, cluster_weights,
    )


def _reference_name(biological_class: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "_", biological_class).strip("_") or "outgroup"
    if base.lower().startswith("outgroup"):
        base = "outgroup" + base[len("outgroup"):]
    else:
        base = f"outgroup_{base}"
    candidate, suffix = base, 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def calculate_outgroup_references(coordinates: np.ndarray,
                                  metadata: pd.DataFrame, metric: str) -> ReferenceGeometry:
    """Group outgroups by default biological label and calculate references."""
    outgroups = metadata["role"].to_numpy() == "outgroup"
    centroids: dict[str, np.ndarray] = {}
    dispersions: dict[str, float] = {}
    hd_types: dict[str, str | None] = {}
    used: set[str] = set()
    for biological_class in sorted(metadata.loc[outgroups, "biological_class"].unique()):
        mask = outgroups & (metadata["biological_class"].to_numpy() == biological_class)
        points = coordinates[mask]
        name = _reference_name(str(biological_class), used)
        centroid = points.mean(axis=0)
        centroids[name] = centroid
        if len(points) > 1:
            dispersions[name] = float(np.mean(point_to_centroid_distances(points, centroid, metric)))
        else:
            dispersions[name] = math.nan
        match = re.search(r"HD[12]", str(biological_class))
        hd_types[name] = match.group(0) if match else None
    return ReferenceGeometry(centroids, dispersions, hd_types)


def _pair_distance(first: np.ndarray, second: np.ndarray, metric: str) -> float:
    from sklearn.metrics import pairwise_distances
    return float(pairwise_distances(first.reshape(1, -1), second.reshape(1, -1), metric=metric)[0, 0])


def raw_distance_matrix(clusters: ClusterGeometry, references: ReferenceGeometry,
                        metric: str) -> pd.DataFrame:
    """Build centroid distances with dispersion—not zero—on the diagonal."""
    names = [f"cluster_{label}" for label in clusters.labels] + list(references.centroids)
    centers = [clusters.centroids[label] for label in clusters.labels] + list(references.centroids.values())
    dispersions = [clusters.dispersions[label] for label in clusters.labels] + list(references.dispersions.values())
    values = np.empty((len(names), len(names)), dtype=float)
    for row in range(len(names)):
        for column in range(len(names)):
            values[row, column] = (
                dispersions[row] if row == column
                else _pair_distance(centers[row], centers[column], metric)
            )
    frame = pd.DataFrame(values, index=names, columns=names)
    frame.index.name = "group"
    return frame


def _dominant_cluster_hd(metadata: pd.DataFrame, fit_mask: np.ndarray,
                         weights: np.ndarray) -> str | None:
    fit_hd = metadata.loc[fit_mask, "hd_type"].astype(str).to_numpy()
    target = metadata.loc[fit_mask, "role"].to_numpy() == "target"
    scores = {
        hd: float(weights[(fit_hd == hd) & target].sum())
        for hd in ("HD1", "HD2")
    }
    best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[0]
    return best[0] if best[1] > 0 else None


def outgroup_reference_scale(clusters: ClusterGeometry, references: ReferenceGeometry,
                             metadata: pd.DataFrame, fit_mask: np.ndarray,
                             metric: str, normalization: Mapping[str, Any]) -> tuple[float | None, dict[str, str]]:
    """Return median cluster-to-selected-outgroup distance and selections."""
    if not references.centroids:
        return None, {}
    selected: dict[str, str] = {}
    distances: list[float] = []
    for label in clusters.labels:
        if normalization["mode"] == "reference_group":
            candidates = [normalization["reference_group"]]
            if candidates[0] not in references.centroids:
                available = ", ".join(references.centroids)
                raise ConfigError(
                    f"Configured outgroup reference {candidates[0]!r} not found; available: {available}"
                )
        else:
            hd_type = _dominant_cluster_hd(metadata, fit_mask, clusters.cluster_weights[label])
            compatible = [
                name for name, reference_hd in references.hd_types.items()
                if hd_type is not None and reference_hd == hd_type
            ]
            candidates = compatible or list(references.centroids)
        choices = sorted(
            (
                _pair_distance(clusters.centroids[label], references.centroids[name], metric),
                name,
            )
            for name in candidates
        )
        distance, reference = choices[0]
        selected[f"cluster_{label}"] = reference
        distances.append(distance)
    if not distances:
        return None, selected
    scale = float(np.median(distances))
    return (scale if math.isfinite(scale) and scale > 0 else None), selected


def normalize_distance_matrix(raw: pd.DataFrame, scale: float | None) -> pd.DataFrame:
    """Divide raw embedding-space distances by a robust outgroup scale."""
    result = raw.copy()
    result.iloc[:, :] = np.nan if scale is None else raw.to_numpy(dtype=float) / scale
    return result


def separation_dispersion_matrix(raw: pd.DataFrame) -> pd.DataFrame:
    """Calculate separation / mean(within-cluster dispersions)."""
    values = raw.to_numpy(dtype=float)
    dispersions = np.diag(values).copy()
    result = np.full(values.shape, np.nan, dtype=float)
    for row in range(len(values)):
        for column in range(len(values)):
            if row == column:
                continue
            denominator = (dispersions[row] + dispersions[column]) / 2
            if math.isfinite(denominator) and denominator > 0:
                result[row, column] = values[row, column] / denominator
    frame = pd.DataFrame(result, index=raw.index, columns=raw.columns)
    frame.index.name = raw.index.name
    return frame


def add_reference_distances_to_summary(summary: pd.DataFrame, clusters: ClusterGeometry,
                                       references: ReferenceGeometry, metric: str) -> pd.DataFrame:
    """Append manageable cluster-to-each-reference distance columns."""
    result = summary.copy()
    if "cluster_label" not in result:
        result["cluster_label"] = pd.Series(dtype=int)
    for name, center in references.centroids.items():
        lookup = {
            label: _pair_distance(clusters.centroids[label], center, metric)
            for label in clusters.labels
        }
        result[f"distance_to_{name}"] = result["cluster_label"].map(lookup)
    return result


def membership_table(metadata: pd.DataFrame, fit_mask: np.ndarray,
                     result: AlgorithmResult) -> pd.DataFrame:
    """Serialize all fuzzy coefficients and certainty summaries."""
    if result.memberships is None:
        raise ValueError("No fuzzy memberships are available")
    columns = [
        item for item in (
            "protein_id", "dataset_name", "role", "biological_class", "hd_type",
            "locus", "strain", "sample", "instance", "is_reference",
            "reference_label",
        ) if item in metadata
    ]
    table = metadata.loc[fit_mask, columns].reset_index(drop=True).copy()
    for label in range(result.memberships.shape[1]):
        table[f"membership_cluster_{label}"] = result.memberships[:, label]
    ordered = np.sort(result.memberships, axis=1)
    table["assigned_cluster"] = result.labels
    table["max_membership"] = ordered[:, -1]
    table["second_membership"] = ordered[:, -2]
    table["membership_margin"] = ordered[:, -1] - ordered[:, -2]
    return table


def assignment_table(metadata: pd.DataFrame, fit_mask: np.ndarray,
                     result: AlgorithmResult) -> pd.DataFrame:
    """Create full input assignments without fake reference-only labels."""
    columns = [
        item for item in (
            "protein_id", "dataset_name", "role", "biological_class", "hd_type",
            "locus", "strain", "sample", "instance", "is_reference",
            "reference_label",
        ) if item in metadata
    ]
    table = metadata[columns].copy()
    # Empty cells make reference-only status machine-readable without assigning
    # a normal cluster or relying on a parser-specific NA token.
    table["cluster_label"] = ""
    table.loc[fit_mask, "cluster_label"] = result.labels.astype(str)
    table["is_noise"] = False
    fit_indices = np.flatnonzero(fit_mask)
    table.loc[fit_indices[result.labels == -1], "is_noise"] = True
    if result.memberships is not None:
        ordered = np.sort(result.memberships, axis=1)
        table["assigned_cluster"] = ""
        table.loc[fit_mask, "assigned_cluster"] = result.labels.astype(str)
        for name, values in {
            "max_membership": ordered[:, -1],
            "second_membership": ordered[:, -2],
            "membership_margin": ordered[:, -1] - ordered[:, -2],
        }.items():
            table[name] = np.nan
            table.loc[fit_mask, name] = values
    return table


def render_heatmap(matrix: pd.DataFrame, stem: Path, formats: Sequence[str],
                   annotate: bool, title: str) -> None:
    """Render a dependency-light heatmap, suppressing dense annotations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = len(matrix)
    width = max(5.5, min(18, 0.7 * size + 3))
    figure, axis = plt.subplots(figsize=(width, width))
    values = matrix.to_numpy(dtype=float)
    if size == 0:
        axis.text(
            0.5, 0.5, "No non-noise target clusters or references",
            ha="center", va="center",
        )
        axis.set_axis_off()
        axis.set_title(title)
        figure.tight_layout()
        for extension in formats:
            figure.savefig(stem.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
        plt.close(figure)
        return
    masked = np.ma.masked_invalid(values)
    image = axis.imshow(masked, cmap="viridis", aspect="auto")
    axis.set_xticks(range(size), labels=matrix.columns, rotation=45, ha="right")
    axis.set_yticks(range(size), labels=matrix.index)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, shrink=0.8)
    if annotate and size <= 20:
        threshold = np.nanmedian(values) if np.isfinite(values).any() else 0
        for row in range(size):
            for column in range(size):
                value = values[row, column]
                label = "NA" if not math.isfinite(value) else f"{value:.2g}"
                color = "white" if math.isfinite(value) and value > threshold else "black"
                axis.text(column, row, label, ha="center", va="center", fontsize=7, color=color)
    figure.tight_layout()
    for extension in formats:
        figure.savefig(stem.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def _prepare_run_directory(config: ClusteringConfig, name: str) -> Path:
    directory = config.output_dir / name
    if directory.exists() and any(directory.iterdir()) and not config.overwrite:
        raise FileExistsError(f"Clustering output exists: {directory}; set overwrite: true")
    if directory.exists() and config.overwrite:
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _selection_mask(metadata: pd.DataFrame, selection: Mapping[str, Any]) -> np.ndarray:
    mask = np.ones(len(metadata), dtype=bool)
    if selection["hd_types"] is not None:
        mask &= metadata["hd_type"].isin(selection["hd_types"]).to_numpy()
    if selection["biological_classes"] is not None:
        mask &= metadata["biological_class"].isin(selection["biological_classes"]).to_numpy()
    return mask


def run_one(data: AnalysisData, config: ClusteringConfig, run: ClusteringRun) -> None:
    """Execute one independent clustering run and all quantitative diagnostics."""
    directory = _prepare_run_directory(config, run.name)
    role_mask = (
        np.ones(len(data.metadata), dtype=bool)
        if run.outgroup_mode == "include" else data.target_mask
    )
    fit_mask = role_mask & _selection_mask(data.metadata, run.selection)
    if fit_mask.sum() < 2:
        raise ValueError(
            f"Clustering run {run.name} selected fewer than two proteins: {int(fit_mask.sum())}"
        )
    reduced = reduce_clustering_space(data.embeddings, fit_mask, run.reduction)
    algorithm_result = fit_algorithm(
        reduced.coordinates[fit_mask], run.algorithm, config.n_jobs,
    )
    metric = distance_metric(run.algorithm)
    assignments = assignment_table(data.metadata, fit_mask, algorithm_result)
    write_tsv(assignments, directory / "cluster_assignments.tsv")
    membership_path = directory / "membership_probabilities.tsv"
    if algorithm_result.memberships is not None:
        write_tsv(
            membership_table(data.metadata, fit_mask, algorithm_result),
            membership_path,
        )
    elif membership_path.exists() and config.overwrite:
        membership_path.unlink()
    reduction_path = directory / "reduction_coordinates.tsv"
    if run.reduction["method"] != "none":
        write_tsv(
            coordinate_table(data.metadata, reduced.coordinates),
            reduction_path,
        )
    elif reduction_path.exists() and config.overwrite:
        reduction_path.unlink()

    clusters = calculate_cluster_geometry(
        reduced.coordinates, data.metadata, fit_mask, algorithm_result, run.algorithm, metric,
    )
    references = calculate_outgroup_references(reduced.coordinates, data.metadata, metric)
    representative_columns = [
        "cluster_label", "n_members", "medoid_protein_id",
        "mean_distance_to_centroid", "median_distance_to_centroid",
        "max_distance_to_centroid",
    ]
    summary_columns = representative_columns + [
        "biological_class_counts", "dominant_biological_class",
        "dominant_class_fraction",
    ]
    if algorithm_result.memberships is not None:
        summary_columns += ["mean_max_membership", "mean_assigned_membership"]
    representatives = pd.DataFrame(
        clusters.representative_rows, columns=representative_columns,
    )
    summary = add_reference_distances_to_summary(
        pd.DataFrame(clusters.summary_rows, columns=summary_columns),
        clusters, references, metric,
    )
    write_tsv(representatives, directory / "cluster_representatives.tsv")
    write_tsv(summary, directory / "cluster_summary.tsv")

    raw = raw_distance_matrix(clusters, references, metric)
    scale, selected_references = outgroup_reference_scale(
        clusters, references, data.metadata, fit_mask, metric, config.normalization,
    )
    normalized = normalize_distance_matrix(raw, scale)
    separation = separation_dispersion_matrix(raw)
    matrices: dict[str, tuple[pd.DataFrame, str]] = {
        "centroid_distances_raw": (
            raw,
            "Embedding-space distances (diagonal = mean member-to-centroid dispersion)",
        ),
        "separation_dispersion": (
            separation,
            "Centroid separation / mean within-group dispersion",
        ),
    }
    if scale is not None:
        matrices["centroid_distances_outgroup_normalized"] = (
            normalized,
            "Outgroup-referenced embedding-space distances",
        )
    for stem, (matrix, title) in matrices.items():
        write_tsv(matrix, directory / f"{stem}.tsv", index=True)
        render_heatmap(
            matrix, directory / stem, config.heatmap_formats,
            config.heatmap_annotate, title,
        )

    provenance = {
        **base_provenance(data),
        "run_name": run.name,
        "outgroup_mode": run.outgroup_mode,
        "selection": run.selection,
        "intended_outgroup_mode": "reference_only",
        "clustering_fit_count": int(fit_mask.sum()),
        "clustering_space_dimension": int(reduced.coordinates.shape[1]),
        "reduction": run.reduction,
        "algorithm": run.algorithm,
        "distance_metric": metric,
        "execution": {"n_jobs": config.n_jobs, "cpu_source": config.cpu_source},
        "random_seeds": {
            **(
                {"reduction.random_state": run.reduction["random_state"]}
                if "random_state" in run.reduction else {}
            ),
            **{
                f"algorithm.{key}": value
                for key, value in run.algorithm.items()
                if key in {"random_state", "seed"}
            },
        },
        "heatmaps": {
            "formats": list(config.heatmap_formats),
            "annotate_requested": config.heatmap_annotate,
            "annotation_auto_limit_groups": 20,
            "raw_diagonal": "mean member-to-own-centroid distance; NA for singleton",
            "raw_off_diagonal": "distance between arithmetic or fuzzy-weighted centroids",
        },
        "fuzzy_centroid_formula": (
            "sum(u_ik ** fuzziness * x_i) / sum(u_ik ** fuzziness)"
            if algorithm_result.memberships is not None else None
        ),
        "outgroup_normalization": {
            **config.normalization,
            "reference_distance": scale,
            "aggregation": "median of target-cluster-to-selected-reference distances",
            "compatibility_rule": (
                "select nearest reference matching the cluster's dominant target HD type; "
                "hard counts or fuzzy u**fuzziness weights; fall back to nearest reference"
            ),
            "selected_references": selected_references,
            "interpretation": "embedding-space reference scale; not an evolutionary distance",
        },
        "separation_dispersion": (
            "distance(centroid_i, centroid_j) / ((dispersion_i + dispersion_j) / 2); "
            "NA for zero/non-estimable denominators"
        ),
    }
    write_json(provenance, directory / "run_config.json")
    LOGGER.info("Completed clustering run %s in %s", run.name, directory)


def run(config: ClusteringConfig) -> None:
    """Load pooled embeddings once and execute every named clustering run."""
    data = load_analysis_data(config.datasets)
    if not data.target_mask.any():
        raise ValueError("At least one target protein is required")
    for item in config.runs:
        run_one(data, config, item)


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cluster pooled protein embeddings from a strict YAML configuration."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from scripts.embeddings.analysis.shared.config import load_config as load_unified
        from scripts.embeddings.analysis.orchestration.pipeline import run as run_unified
        run_unified(load_unified(parse_cli(argv).config), stage="cluster")
    except Exception:
        LOGGER.exception("Embedding clustering failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
