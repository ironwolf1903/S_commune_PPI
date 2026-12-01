"""Strict YAML configuration for CPU-only pooled embedding analysis."""
from copy import deepcopy
from pathlib import Path

from scripts.embeddings.analysis.shared.common import (
    ConfigError, finite_number, load_yaml, mapping, positive_int,
    resolve_analysis_cpus, resolve_path, strict_keys, validate_run_name,
    validate_clustering_reduction, validate_plot_reduction,
)
from scripts.embeddings.analysis.clustering.clustering import validate_algorithm

CLASSES = ("AaHD1", "AaHD2", "AbHD1", "AbHD2")


def merge(base, override):
    """Recursive mapping merge; switching an algorithm replaces old options."""
    if "method" in override and "method" in base and override["method"] != base["method"]:
        return deepcopy(override)
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def validate_plots(raw):
    values = mapping(raw, "plots")
    defaults = dict(point_outlines=True, reference_labels=True, dpi=220,
                    dimensions=2, elevation=25, azimuth=-60, reference_font_size=9,
                    distinct_noise_marker=True, show_centroids=True,
                    heatmap_triangle="lower", font_family="DejaVu Sans")
    strict_keys(values, set(defaults), "plots")
    values = {**defaults, **values}
    for key in ("point_outlines", "reference_labels", "distinct_noise_marker", "show_centroids"):
        if not isinstance(values[key], bool):
            raise ConfigError(f"plots.{key} must be boolean")
    if values["heatmap_triangle"] not in {"lower", "full"}:
        raise ConfigError("plots.heatmap_triangle must be lower or full")
    from matplotlib.font_manager import FontProperties, findfont
    if not isinstance(values["font_family"], str) or not values["font_family"]:
        raise ConfigError("plots.font_family must name an installed font family")
    try:
        findfont(FontProperties(family=values["font_family"]), fallback_to_default=False)
    except ValueError as error:
        raise ConfigError(f"Unavailable plots.font_family: {values['font_family']}") from error
    values["dpi"] = positive_int(values["dpi"], "plots.dpi")
    values["dimensions"] = positive_int(values["dimensions"], "plots.dimensions", 2)
    for key in ("elevation", "azimuth"):
        values[key] = finite_number(values[key], f"plots.{key}")
    values["reference_font_size"] = finite_number(values["reference_font_size"], "plots.reference_font_size", 0, True)
    return values


def validate_execution(raw):
    values = mapping(raw, "execution")
    strict_keys(values, {"total_cpus", "existing_output"}, "execution")
    existing = values.get("existing_output", "error")
    if existing not in {"error", "archive"}:
        raise ConfigError("execution.existing_output must be error or archive")
    cpus, source = resolve_analysis_cpus(values.get("total_cpus"))
    return {"total_cpus": cpus, "cpu_source": source, "existing_output": existing}


def load_config(path: Path) -> dict:
    path, root = load_yaml(path)
    strict_keys(root, {"embedding_config", "output_dir", "defaults", "plots", "execution", "runs", "model_overrides"}, "analysis")
    generation_path = resolve_path(root.get("embedding_config"), path, "embedding_config")
    _, generation = load_yaml(generation_path)
    backend = generation.get("embedding", {}).get("model", {}).get("backend", "prott5")
    cache_name = generation.get("embedding", {}).get("model", {}).get("cache_name", backend)
    model_overrides = mapping(root.pop("model_overrides", {}), "model_overrides")
    strict_keys(model_overrides, {"prott5", "esmc"}, "model_overrides")
    selected = mapping(model_overrides.get(backend, {}), f"model_overrides.{backend}")
    strict_keys(selected, {"output_dir", "defaults", "plots", "runs"}, "model override")
    root = merge(root, selected)
    root["output_dir"] = (root["output_dir"].replace("{backend}", backend)
                          .replace("{cache_name}", cache_name))
    inputs = mapping(generation.get("embedding", {}).get("inputs"), "embedding.inputs")
    if not inputs:
        raise ConfigError("embedding.inputs must not be empty")
    refs = []
    for name, item in inputs.items():
        item = mapping(item, f"embedding.inputs.{name}")
        strict_keys(item, {"fasta", "output_dir", "reference"}, f"embedding.inputs.{name}")
        if not isinstance(item.get("reference", False), bool):
            raise ConfigError(f"embedding.inputs.{name}.reference must be boolean")
        if item.get("reference", False):
            refs.append(name)
    output = resolve_path(root.get("output_dir"), path, "output_dir")
    defaults = mapping(root.get("defaults", {}), "defaults")
    strict_keys(defaults, {"partition", "hd_types", "clustering", "embedding_view"}, "defaults")
    plots = validate_plots(root.get("plots", {}))
    execution = validate_execution(root.get("execution", {}))
    raw_runs = mapping(root.get("runs"), "runs")
    if not raw_runs:
        raise ConfigError("runs must contain at least one named run")
    runs = {}
    for name, raw in raw_runs.items():
        validate_run_name(name, "run name")
        if name == "archive":
            raise ConfigError("archive is reserved for previous outputs")
        raw = mapping(raw, f"runs.{name}")
        strict_keys(raw, {"enabled", "partition", "hd_types", "space", "clustering",
                          "overrides", "visualizations", "baseline", "embedding_view"}, f"runs.{name}")
        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigError(f"runs.{name}.enabled must be boolean")
        partition = raw.get("partition", defaults.get("partition", "per_hd_type"))
        if partition not in {"per_hd_type", "uniform"}:
            raise ConfigError("partition must be per_hd_type or uniform")
        classes = raw.get("hd_types", defaults.get("hd_types", list(CLASSES)))
        if not isinstance(classes, list) or not classes or any(x not in CLASSES for x in classes) or len(set(classes)) != len(classes):
            raise ConfigError(f"hd_types must select unique entries from {CLASSES}")
        classes = [x for x in CLASSES if x in classes]
        view = raw.get("embedding_view", defaults.get("embedding_view", "full_length"))
        if isinstance(view, dict):
            strict_keys(view, set(classes), f"runs.{name}.embedding_view")
            missing_views = [hd_type for hd_type in classes if hd_type not in view]
            if missing_views:
                raise ConfigError(
                    f"runs.{name}.embedding_view must define every selected HD type; "
                    f"missing: {', '.join(missing_views)}"
                )
            invalid_views = {
                hd_type: selected_view for hd_type, selected_view in view.items()
                if selected_view not in {"full_length", "pre_homeodomain"}
            }
            if invalid_views:
                raise ConfigError(
                    "embedding_view values must be full_length or pre_homeodomain: "
                    f"{invalid_views}"
                )
            if partition == "uniform" and len(set(view.values())) > 1:
                raise ConfigError(
                    "Mixed per-HD embedding views require partition: per_hd_type; "
                    "their vector distributions must not be clustered together"
                )
            view = {hd_type: view[hd_type] for hd_type in classes}
        elif view not in {"full_length", "pre_homeodomain"}:
            raise ConfigError(
                "embedding_view must be full_length, pre_homeodomain, or a complete per-HD mapping"
            )
        space = mapping(raw.get("space"), f"runs.{name}.space")
        if space.get("method") == "native":
            strict_keys(space, {"method"}, f"runs.{name}.space")
            reduction = {"method": "none"}
        else:
            reduction = validate_clustering_reduction(space, f"runs.{name}.space")
        algorithm = merge(mapping(defaults.get("clustering", {}), "defaults.clustering"),
                          mapping(raw.get("clustering", {}), f"runs.{name}.clustering"))
        resolved_algorithm = validate_algorithm(algorithm, f"runs.{name}.clustering")
        overrides = mapping(raw.get("overrides", {}), f"runs.{name}.overrides")
        strict_keys(overrides, set(CLASSES), f"runs.{name}.overrides")
        if overrides and partition == "uniform":
            raise ConfigError("Per-HD overrides cannot be used with uniform partitioning")
        resolved_overrides = {
            key: validate_algorithm(merge(algorithm, mapping(value, f"runs.{name}.overrides.{key}")), f"runs.{name}.overrides.{key}")
            for key, value in overrides.items()
        }
        visualizations = mapping(raw.get("visualizations", {"pca": {"method": "pca"}}), f"runs.{name}.visualizations")
        if not visualizations:
            raise ConfigError("Each run requires at least one visualization")
        projections = {}
        for label, value in visualizations.items():
            validate_run_name(label, "visualization name")
            projection = {"dimensions": plots["dimensions"], **mapping(value, f"visualizations.{label}")}
            if "include_outgroups_in_fit" in projection:
                raise ConfigError("All configured proteins participate; include_outgroups_in_fit is not an option here")
            projections[label] = validate_plot_reduction(projection, f"visualizations.{label}")
        baseline = None
        if "baseline" in raw:
            from scripts.embeddings.analysis.plotting.plotting import _validate_baseline
            baseline = _validate_baseline(raw["baseline"])
        runs[name] = {
            "config_path": str(path), "name": name, "enabled": enabled,
            "embedding_config": str(generation_path), "reference_datasets": refs,
            "output_dir": str(output / name), "embedding_view": view,
            "partition": partition, "hd_types": classes, "space": deepcopy(space),
            "clustering": {"algorithm": resolved_algorithm, "overrides": resolved_overrides},
            "plots": deepcopy(plots), "execution": deepcopy(execution),
            "reduction": reduction, "visualizations": projections, "baseline": baseline,
        }
    return {"config_path": str(path), "embedding_config": str(generation_path), "output_dir": str(output), "runs": runs}
