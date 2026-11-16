#!/usr/bin/env python3
"""YAML-driven PCA, UMAP, and t-SNE visualization of protein embeddings.

Visualization projections are separate executable concerns from clustering
preprocessing.  They include targets and outgroups in the fitted projection by
default and initially color points by interpretation-only biological labels.

The baseline permutes biological labels among targets while leaving the exact
coordinates and all outgroup labels fixed.  ARI/NMI comparisons are label-
association null comparisons, not biological validation.  No plot or score
assigns alleles, ancestry, or evolutionary meaning.
"""

from __future__ import annotations

import argparse
import logging
import shutil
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
    load_analysis_data,
    load_input_datasets,
    load_yaml,
    mapping,
    permute_target_labels,
    positive_int,
    reduce_plotting_space,
    resolve_path,
    strict_keys,
    validate_plot_reduction,
    validate_run_name,
    write_json,
    write_tsv,
)

LOGGER = logging.getLogger("embedding_plotting")


@dataclass(frozen=True)
class ClusterResultConfig:
    """One clustering run directory available for cluster-colored views."""

    name: str
    run_dir: Path


@dataclass(frozen=True)
class PlotRun:
    """One named low-dimensional visualization projection."""

    name: str
    reduction: dict[str, Any]


@dataclass(frozen=True)
class PlottingConfig:
    """Complete validated plotting execution configuration."""

    datasets: tuple[InputDataset, ...]
    output_dir: Path
    runs: tuple[PlotRun, ...]
    clustering_results: tuple[ClusterResultConfig, ...]
    baseline: dict[str, Any] | None
    formats: tuple[str, ...]
    overwrite: bool
    config_path: Path
    reference_labels: dict[str, Any] = field(
        default_factory=lambda: {"enabled": False, "font_size": 7.0, "max_characters": 8}
    )
    point_outlines: bool = True


def _validate_formats(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("formats must be a non-empty list")
    if any(item not in {"png", "pdf", "svg"} for item in raw):
        raise ConfigError("formats supports png, pdf, and svg")
    if len(set(raw)) != len(raw):
        raise ConfigError("formats contains duplicates")
    return tuple(raw)


def _validate_baseline(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    config = mapping(raw, "baseline")
    strict_keys(config, {"repeats", "seed", "noise_policy"}, "baseline")
    seed = positive_int(config.get("seed", 42), "baseline.seed", 0)
    noise_policy = config.get("noise_policy", "exclude")
    if noise_policy not in {"exclude", "as_cluster"}:
        raise ConfigError("baseline.noise_policy must be exclude or as_cluster")
    return {
        "method": "permute_labels",
        "repeats": positive_int(config.get("repeats", 100), "baseline.repeats"),
        "seed": seed,
        "noise_policy": noise_policy,
    }


def _validate_reference_labels(raw: Any) -> dict[str, Any]:
    config = mapping(raw or {}, "reference_labels")
    strict_keys(config, {"enabled", "font_size", "max_characters"}, "reference_labels")
    enabled = config.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError("reference_labels.enabled must be boolean")
    font_size = config.get("font_size", 7.0)
    if isinstance(font_size, bool) or not isinstance(font_size, (int, float)) or font_size <= 0:
        raise ConfigError("reference_labels.font_size must be positive")
    return {
        "enabled": enabled,
        "font_size": float(font_size),
        "max_characters": positive_int(
            config.get("max_characters", 8), "reference_labels.max_characters",
        ),
    }



def load_config(path: Path) -> PlottingConfig:
    """Load and strictly validate all named visualization projections."""
    config_path, root = load_yaml(path)
    strict_keys(
        root,
        {
            "inputs", "inputs_file", "output_dir", "plot_reductions",
            "clustering_results", "baseline", "formats", "overwrite",
            "reference_labels", "point_outlines",
        },
        "config",
    )
    datasets = load_input_datasets(root, config_path)
    output_dir = resolve_path(root.get("output_dir"), config_path, "output_dir")
    raw_runs = mapping(root.get("plot_reductions"), "plot_reductions")
    if not raw_runs:
        raise ConfigError("plot_reductions must be non-empty")
    runs: list[PlotRun] = []
    for name, raw in raw_runs.items():
        validate_run_name(name, "plot reduction name")
        runs.append(PlotRun(name, validate_plot_reduction(raw, f"plot_reductions.{name}")))

    raw_results = mapping(root.get("clustering_results", {}), "clustering_results")
    clustering_results: list[ClusterResultConfig] = []
    for name, raw in raw_results.items():
        validate_run_name(name, "clustering result name")
        item = mapping(raw, f"clustering_results.{name}")
        strict_keys(item, {"run_dir"}, f"clustering_results.{name}")
        run_dir = resolve_path(item.get("run_dir"), config_path, f"clustering_results.{name}.run_dir")
        assignments = run_dir / "cluster_assignments.tsv"
        provenance = run_dir / "run_config.json"
        if not assignments.is_file() or not provenance.is_file():
            raise FileNotFoundError(
                f"Clustering run {name} requires cluster_assignments.tsv and run_config.json in {run_dir}"
            )
        clustering_results.append(ClusterResultConfig(name, run_dir))
    overwrite = root.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ConfigError("overwrite must be boolean")
    if not isinstance(root.get("point_outlines", True), bool):
        raise ConfigError("point_outlines must be boolean")
    return PlottingConfig(
        datasets, output_dir, tuple(runs), tuple(clustering_results),
        _validate_baseline(root.get("baseline")),
        _validate_formats(root.get("formats", ["png"])),
        overwrite, config_path,
        _validate_reference_labels(root.get("reference_labels")),
        root.get("point_outlines", True),
    )


def load_cluster_assignments(data: AnalysisData,
                             result: ClusterResultConfig) -> pd.DataFrame:
    """Align a clustering run to analysis rows by dataset and exact protein ID."""
    path = result.run_dir / "cluster_assignments.tsv"
    assignments = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"protein_id", "dataset_name", "role", "cluster_label", "is_noise"}
    missing = required - set(assignments)
    if missing:
        raise ValueError(f"{path} lacks columns: {', '.join(sorted(missing))}")
    keys = ["dataset_name", "protein_id"]
    if assignments.duplicated(keys).any():
        raise ValueError(f"Duplicate dataset/protein keys in {path}")
    expected = data.metadata[keys].copy()
    aligned = expected.merge(assignments, on=keys, how="left", validate="one_to_one", indicator=True)
    if (aligned["_merge"] != "both").any() or len(assignments) != len(expected):
        raise ValueError(f"Clustering assignments do not exactly cover configured analysis inputs: {path}")
    return aligned.drop(columns="_merge")


def display_cluster_labels(assignments: pd.DataFrame) -> np.ndarray:
    """Map reference-only outgroups and target noise to explicit plot classes."""
    labels: list[str] = []
    for row in assignments.itertuples(index=False):
        if row.role == "outgroup" and not row.cluster_label:
            labels.append("OUTGROUP")
        elif str(row.is_noise).lower() in {"true", "1"} or row.cluster_label == "-1":
            labels.append("noise")
        elif not row.cluster_label:
            labels.append("unassigned")
        else:
            labels.append(f"cluster {row.cluster_label}")
    return np.asarray(labels, dtype=object)


def _category_colors(categories: Sequence[str]) -> dict[str, Any]:
    """Deterministic farthest-point colours in OKLab; reserve grey for noise.

    Unlike sampling tab20/gist_ncar, adjacent labels do not receive near-identical
    light/dark variants. The prefix is stable when additional clusters appear.
    """
    import re
    from matplotlib.colors import hsv_to_rgb, to_rgb, to_rgba
    unique = sorted(set(map(str, categories)),
                    key=lambda x: (int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else -1, x))
    fixed = {"Aa HD1": "#0072B2", "Aa HD2": "#CC79A7", "Ab HD1": "#009E73", "Ab HD2": "#D55E00",
             "Noise": "#303030", "noise": "#303030", "OUTGROUP": "#777777", "unassigned": "#777777"}
    names = [x for x in unique if x not in fixed]
    hsv = np.array([(h, s, v) for h in np.arange(0, 1, 1 / 180)
                    for s in (.55, .75, .95) for v in (.60, .78, .95)])
    candidates = hsv_to_rgb(hsv)
    def oklab(rgb):
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        lms = linear @ np.array([[.41222147, .21190350, .08830246],
                                 [.53633254, .68069955, .28171884],
                                 [.05144599, .10739696, .62997870]])
        return np.cbrt(lms) @ np.array([[.21045426, 1.97799850, .02590404],
                                       [.79361779, -2.42859221, .78277177],
                                       [-.00407205, .45059371, -.80867577]])
    perceptual = oklab(candidates)
    anchors = oklab(np.array([to_rgb(x) for x in ("white", "black", "#303030")]))
    separation = np.min(((perceptual[:, None] - anchors) ** 2).sum(axis=2), axis=1)
    result = {name: to_rgba(fixed[name]) for name in unique if name in fixed}
    for name in names:
        index = int(np.argmax(separation))
        result[name] = (*candidates[index], 1.)
        separation = np.minimum(separation, ((perceptual - perceptual[index]) ** 2).sum(axis=1))
        separation[index] = -1
    return result


def add_text(axis: Any, coordinates: Sequence[float], text: str, **kwargs: Any) -> Any:
    """Add text using the dimensionality encoded by its coordinates.

    Keeping this dispatch independent of the Matplotlib axis class makes it
    usable for projected centroids, references, and other annotations without
    allowing their 2D and 3D call signatures to diverge.
    """
    if len(coordinates) == 3:
        return axis.text(coordinates[0], coordinates[1], coordinates[2], text, **kwargs)
    if len(coordinates) == 2:
        return axis.text(coordinates[0], coordinates[1], text, **kwargs)
    raise ValueError("Text coordinates must have exactly two or three dimensions")


def render_projection(coordinates: np.ndarray, categories: Sequence[str],
                      roles: Sequence[str], stem: Path, formats: Sequence[str],
                      title: str, axis_prefix: str, certainty: np.ndarray | None = None,
                      point_labels: Sequence[str] | None = None,
                      label_style: Mapping[str, Any] | None = None,
                      point_outlines: bool = True) -> None:
    """Render deterministic 2D/3D categorical views with marked outgroups."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    categories_array = np.asarray(categories, dtype=object)
    roles_array = np.asarray(roles, dtype=object)
    colors = _category_colors(categories_array)
    figure = plt.figure(figsize=(8.2, 6.8))
    axis = figure.add_subplot(111, projection="3d" if coordinates.shape[1] == 3 else None)
    for category in sorted(colors):
        category_mask = categories_array == category
        for role, marker in (("target", "o"), ("outgroup", "X")):
            mask = category_mask & (roles_array == role)
            if not mask.any():
                continue
            kwargs: dict[str, Any] = {
                "label": (
                    category
                    if role == "target" or category.startswith("Outgroup") or category == "OUTGROUP"
                    else f"{category} (outgroup)"
                ),
                "marker": marker, "edgecolors": "black" if point_outlines else "none",
                "linewidths": 0.5, "s": 54 if role == "outgroup" else 36,
            }
            if certainty is None:
                kwargs["color"] = colors[category]
                kwargs["alpha"] = 0.9
            else:
                values = np.clip(np.asarray(certainty)[mask].astype(float), 0.08, 1.0)
                rgba = np.tile(np.asarray(colors[category]), (mask.sum(), 1))
                rgba[:, 3] = values
                kwargs["c"] = rgba
                kwargs["s"] = (32 + 44 * values) if role == "target" else 54
            if coordinates.shape[1] == 3:
                axis.scatter(
                    coordinates[mask, 0], coordinates[mask, 1], coordinates[mask, 2], **kwargs
                )
            else:
                axis.scatter(coordinates[mask, 0], coordinates[mask, 1], **kwargs)
    if point_labels is not None:
        annotation_style = label_style or {}
        font_size = float(annotation_style.get("font_size", 7.0))
        for index, raw_label in enumerate(point_labels):
            label = str(raw_label)
            if not label:
                continue
            if coordinates.shape[1] == 3:
                add_text(
                    axis, coordinates[index], label, fontsize=font_size, color="#202020",
                    ha="left", va="bottom", zorder=5,
                )
            else:
                offset = (3 + (index % 3) * 2, 3 + ((index // 3) % 3) * 2)
                axis.annotate(
                    label, coordinates[index, :2], xytext=offset,
                    textcoords="offset points", fontsize=font_size, color="#202020",
                    ha="left", va="bottom", zorder=5,
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.55},
                )
    axis.set_xlabel(f"{axis_prefix} 1")
    axis.set_ylabel(f"{axis_prefix} 2")
    if coordinates.shape[1] == 3:
        axis.set_zlabel(f"{axis_prefix} 3")
    axis.set_title(title)
    handles, labels = axis.get_legend_handles_labels()
    unique_legend: dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        if label and label not in unique_legend:
            unique_legend[label] = handle
    if 0 < len(unique_legend) <= 30:
        axis.legend(
            unique_legend.values(), unique_legend.keys(),
            bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False,
        )
    elif unique_legend:
        annotation_coordinates = (
            (1.01, 0.99, 0.0) if coordinates.shape[1] == 3 else (1.01, 0.99)
        )
        add_text(
            axis, annotation_coordinates,
            f"{len(unique_legend)} categories; see TSV assignments",
            transform=axis.transAxes, ha="left", va="top", fontsize=8,
        )
    figure.tight_layout()
    for extension in formats:
        figure.savefig(stem.with_suffix(f".{extension}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def label_alignment_baseline(metadata: pd.DataFrame, assignments: pd.DataFrame,
                             baseline: Mapping[str, Any], run_name: str) -> pd.DataFrame:
    """Compare target cluster labels to known labels and shuffled-label nulls.

    Noise is excluded by default; ``as_cluster`` treats ``-1`` as one ordinary
    target cluster.  Outgroups are always excluded.
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    target = metadata["role"].to_numpy() == "target"
    cluster = assignments["cluster_label"].astype(str).to_numpy()
    noise = (
        assignments["is_noise"].astype(str).str.lower().isin({"true", "1"}).to_numpy()
        | (cluster == "-1")
    )
    valid = target & (cluster != "")
    if baseline["noise_policy"] == "exclude":
        valid &= ~noise
    labels = metadata["biological_class"].astype(str).to_numpy()[valid]
    clusters = cluster[valid]
    if len(labels) < 2:
        raise ValueError(f"Not enough assigned target proteins for baseline: {run_name}")
    scorers = {
        "adjusted_rand_score": adjusted_rand_score,
        "normalized_mutual_information": normalized_mutual_info_score,
    }
    rng = np.random.default_rng(baseline["seed"])
    shuffled_labels = [rng.permutation(labels) for _ in range(baseline["repeats"])]
    rows: list[dict[str, Any]] = []
    for metric, scorer in scorers.items():
        observed = float(scorer(labels, clusters))
        shuffled = np.asarray([scorer(item, clusters) for item in shuffled_labels], dtype=float)
        rows.append(
            {
                "clustering_run": run_name,
                "metric": metric,
                "noise_policy": baseline["noise_policy"],
                "n_target_proteins": len(labels),
                "observed_score": observed,
                "shuffled_mean": float(np.mean(shuffled)),
                "shuffled_std": float(np.std(shuffled, ddof=0)),
                "empirical_p_value": float((1 + np.sum(shuffled >= observed)) / (len(shuffled) + 1)),
                "repeats": baseline["repeats"],
                "seed": baseline["seed"],
            }
        )
    return pd.DataFrame(rows)


def _certainty_values(assignments: pd.DataFrame) -> np.ndarray | None:
    """Return fuzzy margin when present, then maximum membership as fallback."""
    for column in ("membership_margin", "max_membership"):
        if column in assignments:
            values = pd.to_numeric(assignments[column], errors="coerce").to_numpy(
                dtype=float, copy=True,
            )
            outgroups = assignments["role"].to_numpy() == "outgroup"
            values[outgroups] = 1.0
            if np.isfinite(values).any():
                return np.nan_to_num(values, nan=0.15)
    return None


def _prepare_projection_directory(config: PlottingConfig, name: str) -> Path:
    directory = config.output_dir / name
    if directory.exists() and any(directory.iterdir()) and not config.overwrite:
        raise FileExistsError(f"Plot output exists: {directory}; set overwrite: true")
    if directory.exists() and config.overwrite:
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def run_one(data: AnalysisData, config: PlottingConfig, run: PlotRun,
            assignments_by_run: Mapping[str, pd.DataFrame]) -> None:
    """Create one projection and its biological, baseline, and cluster views."""
    directory = _prepare_projection_directory(config, run.name)
    reduced = reduce_plotting_space(data.embeddings, data.target_mask, run.reduction)
    write_tsv(coordinate_table(data.metadata, reduced.coordinates), directory / "coordinates.tsv")
    method_label = run.reduction["method"].upper()
    roles = data.metadata["role"].to_numpy()
    biological = data.metadata["biological_class"].astype(str).to_numpy()
    reference_labels = np.repeat("", len(data.metadata)).astype(object)
    if config.reference_labels["enabled"] and "reference_label" in data.metadata:
        reference_labels = data.metadata["reference_label"].astype(str).str.slice(
            0, config.reference_labels["max_characters"],
        ).to_numpy()
    render_projection(
        reduced.coordinates, biological, roles,
        directory / "biological_labels", config.formats,
        f"{run.name}: biological classes", method_label,
        point_labels=reference_labels, label_style=config.reference_labels, point_outlines=config.point_outlines,
    )

    shuffled_for_plot: np.ndarray | None = None
    baseline_frames: list[pd.DataFrame] = []
    if config.baseline is not None:
        shuffled_for_plot = permute_target_labels(
            biological, data.target_mask, np.random.default_rng(config.baseline["seed"]),
        )
        # The same coordinate ndarray is passed unchanged: only labels differ.
        render_projection(
            reduced.coordinates, shuffled_for_plot, roles,
            directory / "shuffled_labels", config.formats,
            f"{run.name}: representative target-label permutation", method_label,
            point_labels=reference_labels, label_style=config.reference_labels, point_outlines=config.point_outlines,
        )

    for cluster_name, assignments in assignments_by_run.items():
        display = display_cluster_labels(assignments)
        render_projection(
            reduced.coordinates, display, roles,
            directory / f"clusters_{cluster_name}", config.formats,
            f"{run.name}: {cluster_name} assignments", method_label,
            point_labels=reference_labels, label_style=config.reference_labels, point_outlines=config.point_outlines,
        )
        certainty = _certainty_values(assignments)
        if certainty is not None:
            render_projection(
                reduced.coordinates, display, roles,
                directory / f"clusters_{cluster_name}_certainty", config.formats,
                f"{run.name}: {cluster_name} membership certainty", method_label,
                certainty=certainty, point_labels=reference_labels,
                label_style=config.reference_labels, point_outlines=config.point_outlines,
            )
        if config.baseline is not None:
            baseline_frames.append(
                label_alignment_baseline(data.metadata, assignments, config.baseline, cluster_name)
            )
    if baseline_frames:
        write_tsv(
            pd.concat(baseline_frames, ignore_index=True),
            directory / "label_alignment_baseline.tsv",
        )

    provenance = {
        **base_provenance(data),
        "projection_name": run.name,
        "reduction": run.reduction,
        "projection_fit_count": (
            len(data.metadata)
            if run.reduction["include_outgroups_in_fit"] else int(data.target_mask.sum())
        ),
        "outgroups_in_projection_fit": run.reduction["include_outgroups_in_fit"],
        "random_seeds": {
            "reduction.random_state": run.reduction["random_state"]
        } if "random_state" in run.reduction else {},
        "formats": list(config.formats),
        "clustering_results": {
            item.name: str(item.run_dir) for item in config.clustering_results
        },
        "reference_labels": config.reference_labels,
        "point_outlines": config.point_outlines,
        "baseline": (
            {
                **config.baseline,
                "coordinates_held_fixed": True,
                "target_class_counts_preserved": True,
                "outgroup_labels_fixed": True,
                "interpretation": "label-association null comparison; not biological validation",
            }
            if config.baseline is not None else None
        ),
    }
    if config.baseline is not None:
        provenance["random_seeds"]["baseline.seed"] = config.baseline["seed"]
    write_json(provenance, directory / "run_config.json")
    LOGGER.info("Completed plotting projection %s in %s", run.name, directory)


def run(config: PlottingConfig) -> None:
    """Load pooled embeddings once and execute every independent projection."""
    data = load_analysis_data(config.datasets)
    assignments = {
        item.name: load_cluster_assignments(data, item)
        for item in config.clustering_results
    }
    for item in config.runs:
        run_one(data, config, item, assignments)


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot pooled protein embeddings from a strict YAML configuration."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from scripts.embeddings.analysis.shared.config import load_config as load_unified
        from scripts.embeddings.analysis.orchestration.pipeline import run as run_unified
        run_unified(load_unified(parse_cli(argv).config), stage="plot")
    except Exception:
        LOGGER.exception("Embedding plotting failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
