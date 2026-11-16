"""Shared data, configuration, and reduction helpers for pooled analyses.

The analysis stages consume only pooled ``per_protein_embeddings.h5`` files.
They preserve protein identifiers exactly, combine any number of configured
datasets, and retain source metadata.  Target and outgroup roles are explicit:
outgroups are reference points, never a species-name special case.

Clustering and plotting intentionally call different reduction functions.
Consequently, a two-dimensional plotting projection can never accidentally
become the quantitative clustering space.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import yaml


class ConfigError(ValueError):
    """Report a strict YAML schema or algorithm-compatibility error."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses silently overwritten mapping keys."""


def _construct_unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode,
                              deep: bool = False) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ConfigError(
                f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping,
)


@dataclass(frozen=True)
class InputDataset:
    """One configured pooled-embedding dataset."""

    name: str
    embedding_h5: Path
    metadata_tsv: Path
    role: str
    configured_biological_class: str | None = None
    sequence_fasta: Path | None = None
    is_reference: bool = False


@dataclass(frozen=True)
class Stage05Identifier:
    """Fields recoverable from a final or curated mating-HD protein ID."""

    protein_id: str
    locus: str | None
    hd_type: str | None
    source: str | None = None
    gene: str | None = None
    protein: str | None = None
    strain: str | None = None
    strand: str | None = None
    sample: str | None = None
    instance: str | None = None


@dataclass
class AnalysisData:
    """A row-aligned pooled embedding matrix and combined metadata table."""

    embeddings: np.ndarray
    metadata: pd.DataFrame
    datasets: tuple[InputDataset, ...]

    @property
    def embedding_dimension(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def target_mask(self) -> np.ndarray:
        return self.metadata["role"].to_numpy() == "target"

    @property
    def outgroup_mask(self) -> np.ndarray:
        return self.metadata["role"].to_numpy() == "outgroup"


@dataclass
class ReductionResult:
    """Coordinates plus the fitted estimator and resolved parameters."""

    coordinates: np.ndarray
    estimator: Any
    parameters: dict[str, Any]


def mapping(value: Any, location: str) -> dict[str, Any]:
    """Require a YAML mapping and return it."""
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a mapping")
    return value


def strict_keys(value: Mapping[str, Any], allowed: set[str], location: str) -> None:
    """Reject every key that is irrelevant at *location*."""
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"{location}: unknown or irrelevant keys: {', '.join(unknown)}")


def positive_int(value: Any, location: str, minimum: int = 1) -> int:
    """Validate a non-boolean integer lower bound."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{location} must be an integer >= {minimum}")
    return value


def resolve_analysis_cpus(configured: Any,
                          environ: Mapping[str, str] | None = None) -> tuple[int, str]:
    """Resolve a bounded CPU budget using the repository's Slurm convention."""
    environment = os.environ if environ is None else environ
    if configured is not None:
        return positive_int(configured, "execution.total_cpus"), "config"
    slurm_value = environment.get("SLURM_CPUS_PER_TASK")
    if slurm_value is not None:
        try:
            cpus = int(slurm_value)
        except ValueError as exc:
            raise ConfigError("SLURM_CPUS_PER_TASK must be an integer") from exc
        if cpus < 1:
            raise ConfigError("SLURM_CPUS_PER_TASK must be >= 1")
        return cpus, "SLURM_CPUS_PER_TASK"
    # A single worker is a safe local fallback: BLAS may still parallelize its
    # own kernels, while neighbor estimators cannot oversubscribe an unknown
    # scheduler allocation.
    return 1, "conservative_default"


def finite_number(value: Any, location: str, minimum: float | None = None,
                  strict_minimum: bool = False) -> float:
    """Validate a finite numeric YAML value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{location} must be a finite number")
    result = float(value)
    if minimum is not None:
        invalid = result <= minimum if strict_minimum else result < minimum
        if invalid:
            operator = ">" if strict_minimum else ">="
            raise ConfigError(f"{location} must be {operator} {minimum}")
    return result


def resolve_path(value: Any, config_path: Path, location: str) -> Path:
    """Resolve an environment-expanded path relative to its YAML file."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location} must be a non-empty path string")
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def load_yaml(path: Path) -> tuple[Path, dict[str, Any]]:
    """Load a YAML mapping with a contextual parser error."""
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        payload = yaml.load(
            config_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader,
        )
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    payload = mapping(payload, "config")
    if "embedding" in payload:
        from scripts.embeddings.generation.configuration import resolve_generation
        payload = resolve_generation(payload)
    return config_path, payload


def validate_run_name(value: Any, location: str) -> str:
    """Validate a name that becomes one directory or filename component."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location} must be a non-empty string")
    if value in {".", ".."} or Path(value).name != value or "/" in value or "\\" in value:
        raise ConfigError(f"{location} must be a single safe path component")
    return value


def load_input_datasets(root: Mapping[str, Any], config_path: Path) -> tuple[InputDataset, ...]:
    """Load inline ``inputs`` or a shared ``inputs_file`` (exactly one).

    Factoring inputs into one small YAML file lets separate clustering and
    plotting configurations share paths and roles without duplicating them.
    """
    has_inline, has_file = "inputs" in root, "inputs_file" in root
    if has_inline == has_file:
        raise ConfigError("config requires exactly one of inputs or inputs_file")
    if has_file:
        inputs_path = resolve_path(root["inputs_file"], config_path, "inputs_file")
        inputs_path, inputs_root = load_yaml(inputs_path)
        strict_keys(inputs_root, {"inputs"}, "shared inputs config")
        raw_inputs = mapping(inputs_root.get("inputs"), "inputs")
        base_path = inputs_path
    else:
        raw_inputs = mapping(root.get("inputs"), "inputs")
        base_path = config_path
    if not raw_inputs:
        raise ConfigError("inputs must be a non-empty mapping")

    datasets: list[InputDataset] = []
    for name, raw in raw_inputs.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("input dataset names must be non-empty strings")
        item = mapping(raw, f"inputs.{name}")
        strict_keys(
            item,
            {
                "embedding_h5", "metadata_tsv", "sequence_fasta", "role",
                "biological_class", "reference",
            },
            f"inputs.{name}",
        )
        missing = {"embedding_h5", "metadata_tsv", "role"} - set(item)
        if missing:
            raise ConfigError(f"inputs.{name} requires: {', '.join(sorted(missing))}")
        role = item["role"]
        if role not in {"target", "outgroup"}:
            raise ConfigError(f"inputs.{name}.role must be target or outgroup")
        configured_class = item.get("biological_class")
        if configured_class is not None and (
            not isinstance(configured_class, str) or not configured_class.strip()
        ):
            raise ConfigError(f"inputs.{name}.biological_class must be a non-empty string or null")
        embedding_h5 = resolve_path(item["embedding_h5"], base_path, f"inputs.{name}.embedding_h5")
        metadata_tsv = resolve_path(item["metadata_tsv"], base_path, f"inputs.{name}.metadata_tsv")
        sequence_fasta = None
        if item.get("sequence_fasta") is not None:
            sequence_fasta = resolve_path(
                item["sequence_fasta"], base_path, f"inputs.{name}.sequence_fasta",
            )
            if not sequence_fasta.is_file():
                raise FileNotFoundError(f"Sequence FASTA does not exist: {sequence_fasta}")
        is_reference = item.get("reference", False)
        if not isinstance(is_reference, bool):
            raise ConfigError(f"inputs.{name}.reference must be boolean")
        if not embedding_h5.is_file():
            raise FileNotFoundError(f"Embedding HDF5 does not exist: {embedding_h5}")
        if not metadata_tsv.is_file():
            raise FileNotFoundError(f"Metadata TSV does not exist: {metadata_tsv}")
        datasets.append(
            InputDataset(
                name, embedding_h5, metadata_tsv, role, configured_class,
                sequence_fasta, is_reference,
            )
        )
    return tuple(datasets)


_HD_RE = re.compile(r"(?:^|_)(HD[12])(?=$|[._-])")
_INSTANCE_RE = re.compile(r"(ti\d+|ai\d+)$")
_UNIQUE_HASH_SUFFIX_RE = re.compile(r"__hash_[0-9a-f]{16,64}$", re.IGNORECASE)


def strip_unique_hash_suffix(protein_id: str) -> str:
    """Remove only the terminal utility hash used as a unique record key."""
    return _UNIQUE_HASH_SUFFIX_RE.sub("", protein_id)


def parse_stage05_identifier(protein_id: str) -> Stage05Identifier:
    """Parse label-relevant fields without changing the protein identifier.

    Final predictions use ``Aax/Abx_HD1/HD2_pred_...``.  Curated identifiers
    such as ``Aa4_HD1_...``, ``Ab6_HD2.2_...`` and ``Ab6_HD2-2_...`` are also recognized for
    locus and HD class; no unsupported field is guessed.
    """
    if not isinstance(protein_id, str) or not protein_id:
        raise ValueError("protein_id must be a non-empty string")
    parsed_id = strip_unique_hash_suffix(protein_id)
    first = parsed_id.split("_", 1)[0]
    if first == "Aax" or re.fullmatch(r"Aa[^_]*", first):
        locus = "Aa"
    elif first == "Abx" or re.fullmatch(r"Ab[^_]*", first):
        locus = "Ab"
    else:
        locus = None
    match = _HD_RE.search(parsed_id)
    hd_type = match.group(1) if match else None

    fields: dict[str, str | None] = {
        "source": None, "gene": None, "protein": None, "strain": None,
        "strand": None, "sample": None, "instance": None,
    }
    parts = parsed_id.split("_")
    if (
        len(parts) >= 8 and parts[0] in {"Aax", "Abx"}
        and parts[1] in {"HD1", "HD2"} and parts[2] == "pred"
    ):
        # Strain tokens may contain underscores, and Stage 05 appends tiN/aiN
        # directly to the complete strain. Locate the rightmost strand token
        # rather than assuming the strain occupies exactly one component.
        strand_positions = [
            index for index, token in enumerate(parts[6:], start=6)
            if token in {"F", "R"}
        ]
        strand_index = strand_positions[-1] if strand_positions else -1
        strain = "_".join(parts[6:strand_index]) if strand_index >= 7 else None
        sample = "_".join(parts[strand_index + 1:]) or None if strand_index >= 7 else None
        instance_match = _INSTANCE_RE.search(strain or "")
        instance = instance_match.group(1) if instance_match else None
        if sample is None and strain:
            sample = _INSTANCE_RE.sub("", strain)
        fields.update(
            source=parts[3], gene=parts[4], protein=parts[5],
            strain=strain, strand=parts[strand_index] if strand_index >= 7 else None,
            sample=sample, instance=instance,
        )
    return Stage05Identifier(protein_id, locus, hd_type, **fields)


def _configured_locus(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = re.sub(r"[^a-z0-9]", "", value.lower())
    if normalized in {"aa", "aax", "mataa", "alpha", "matalpha"}:
        return "Aa"
    if normalized in {"ab", "abx", "matab", "beta", "matbeta"}:
        return "Ab"
    return None


def parse_fasta_header_attributes(original_header: str) -> dict[str, str]:
    """Extract whitespace-delimited key=value fields from a FASTA header."""
    attributes: dict[str, str] = {}
    for token in str(original_header).split()[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key and value:
            attributes[key] = value
    return attributes


def reference_short_label(protein_id: str) -> str:
    """Return compact curated protein names such as Y6, Z4, Q1, or V6."""
    for token in str(protein_id).split("_"):
        if re.fullmatch(r"[A-Z][0-9]+", token):
            return token
    return str(protein_id).split("_", 1)[0]


def biological_label(protein_id: str, role: str,
                     configured_class: str | None = None,
                     locus: str | None = None,
                     hd_type: str | None = None) -> str:
    """Return the default interpretation-only biological plot label."""
    parsed = parse_stage05_identifier(protein_id)
    resolved_locus = parsed.locus or _configured_locus(locus) or _configured_locus(configured_class)
    resolved_hd_type = parsed.hd_type or (hd_type if hd_type in {"HD1", "HD2"} else None)
    if role == "outgroup":
        if resolved_hd_type:
            return f"Outgroup {resolved_hd_type}"
        if configured_class and configured_class.lower() == "outgroup":
            return "Outgroup"
        if configured_class and configured_class.lower().startswith("outgroup"):
            return configured_class
        return "Outgroup"
    if resolved_locus and resolved_hd_type:
        return f"{resolved_locus} {resolved_hd_type}"
    return configured_class or "Target"


def _decode_ids(values: np.ndarray) -> list[str]:
    return [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in values]


def load_analysis_data(datasets: Sequence[InputDataset]) -> AnalysisData:
    """Load, validate, and concatenate pooled datasets in configured order."""
    if not datasets:
        raise ValueError("At least one input dataset is required")
    matrices: list[np.ndarray] = []
    tables: list[pd.DataFrame] = []
    dimension: int | None = None
    for dataset in datasets:
        with h5py.File(dataset.embedding_h5, "r") as handle:
            if "embeddings" not in handle or "protein_ids" not in handle:
                raise ValueError(
                    f"{dataset.embedding_h5} must contain embeddings and protein_ids"
                )
            embedding_node, id_node = handle["embeddings"], handle["protein_ids"]
            if embedding_node.ndim != 2:
                raise ValueError(f"embeddings must be N x D in {dataset.embedding_h5}")
            if id_node.ndim != 1 or len(id_node) != embedding_node.shape[0]:
                raise ValueError(f"protein_ids must align with embeddings in {dataset.embedding_h5}")
            matrix = np.asarray(embedding_node[:], dtype=np.float32)
            ids = _decode_ids(id_node[:])
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite embedding values in {dataset.embedding_h5}")
        if dimension is None:
            dimension = int(matrix.shape[1])
        elif matrix.shape[1] != dimension:
            raise ValueError(
                f"Inconsistent embedding dimensions: {dataset.name} has {matrix.shape[1]}, expected {dimension}"
            )
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate protein_ids within dataset {dataset.name}")

        table = pd.read_csv(
            dataset.metadata_tsv, sep="\t", dtype=str, keep_default_na=False,
            quoting=csv.QUOTE_MINIMAL,
        )
        if "protein_id" not in table:
            raise ValueError(f"metadata TSV lacks protein_id: {dataset.metadata_tsv}")
        metadata_ids = table["protein_id"].tolist()
        if metadata_ids != ids:
            raise ValueError(
                f"metadata protein_id rows do not exactly align with HDF5 protein_ids: {dataset.name}"
            )
        if "dataset_name" in table:
            table = table.rename(columns={"dataset_name": "source_dataset_name"})
        for reserved in ("role", "biological_class", "configured_biological_class"):
            if reserved in table:
                table = table.rename(columns={reserved: f"source_{reserved}"})
        table.insert(0, "dataset_name", dataset.name)
        table["role"] = dataset.role
        table["is_reference"] = dataset.is_reference
        table["reference_label"] = [
            reference_short_label(item) if dataset.is_reference else ""
            for item in ids
        ]
        table["configured_biological_class"] = dataset.configured_biological_class or ""
        parsed = [parse_stage05_identifier(item) for item in ids]
        original_headers = (
            table["original_header"].astype(str).tolist()
            if "original_header" in table
            else ids
        )
        header_attributes = [parse_fasta_header_attributes(item) for item in original_headers]
        loci = [
            item.locus or _configured_locus(attributes.get("locus")) or ""
            for item, attributes in zip(parsed, header_attributes)
        ]
        hd_types = [
            item.hd_type
            or (attributes.get("hd_type") if attributes.get("hd_type") in {"HD1", "HD2"} else "")
            for item, attributes in zip(parsed, header_attributes)
        ]
        table["locus"] = loci
        table["hd_type"] = hd_types
        table["strain"] = [item.strain or "" for item in parsed]
        table["strand"] = [
            item.strand or attributes.get("strand", "")
            for item, attributes in zip(parsed, header_attributes)
        ]
        table["sample"] = [
            item.sample or attributes.get("sample", "")
            for item, attributes in zip(parsed, header_attributes)
        ]
        table["instance"] = [item.instance or "" for item in parsed]
        table["biological_class"] = [
            biological_label(
                protein_id,
                dataset.role,
                dataset.configured_biological_class,
                locus=locus,
                hd_type=hd_type,
            )
            for protein_id, locus, hd_type in zip(ids, loci, hd_types)
        ]
        matrices.append(matrix)
        tables.append(table)
    return AnalysisData(
        np.concatenate(matrices, axis=0),
        pd.concat(tables, axis=0, ignore_index=True, sort=False).fillna(""),
        tuple(datasets),
    )


def validate_metric(metric: Any, location: str) -> str:
    """Validate the currently promised distance metrics."""
    if metric not in {"euclidean", "cosine"}:
        raise ConfigError(f"{location} must be euclidean or cosine")
    return str(metric)


def validate_clustering_reduction(raw: Any, location: str) -> dict[str, Any]:
    """Validate native, PCA, or UMAP clustering preprocessing."""
    config = mapping(raw, location)
    method = config.get("method")
    if method == "none":
        strict_keys(config, {"method"}, location)
        return {"method": "none"}
    if method == "pca":
        strict_keys(config, {"method", "dimensions"}, location)
        dimensions = positive_int(config.get("dimensions"), f"{location}.dimensions")
        return {"method": "pca", "dimensions": dimensions}
    if method == "umap":
        strict_keys(
            config,
            {"method", "dimensions", "n_neighbors", "min_dist", "metric", "random_state"},
            location,
        )
        result = {
            "method": "umap",
            "dimensions": positive_int(config.get("dimensions"), f"{location}.dimensions"),
            "n_neighbors": positive_int(config.get("n_neighbors", 15), f"{location}.n_neighbors", 2),
            "min_dist": finite_number(config.get("min_dist", 0.1), f"{location}.min_dist", 0),
            "metric": validate_metric(config.get("metric", "euclidean"), f"{location}.metric"),
            "random_state": config.get("random_state", 42),
        }
        if result["random_state"] is not None:
            positive_int(result["random_state"], f"{location}.random_state", 0)
        return result
    if method == "tsne":
        raise ConfigError(f"{location}: t-SNE cannot be used as clustering preprocessing")
    raise ConfigError(f"{location}.method must be none, pca, or umap")


def validate_plot_reduction(raw: Any, location: str) -> dict[str, Any]:
    """Strictly validate a PCA, UMAP, or t-SNE visualization projection."""
    config = mapping(raw, location)
    method = config.get("method")
    common = {"method", "dimensions", "include_outgroups_in_fit"}
    include = config.get("include_outgroups_in_fit", True)
    if not isinstance(include, bool):
        raise ConfigError(f"{location}.include_outgroups_in_fit must be boolean")
    dimensions = positive_int(config.get("dimensions"), f"{location}.dimensions")
    if method == "pca":
        strict_keys(config, common, location)
        if dimensions < 2:
            raise ConfigError(f"{location}.dimensions must be >=2 for plotting PCA")
        return {"method": method, "dimensions": dimensions, "include_outgroups_in_fit": include}
    if method == "umap":
        strict_keys(
            config,
            common | {"n_neighbors", "min_dist", "metric", "random_state"},
            location,
        )
        if dimensions < 2:
            raise ConfigError(f"{location}.dimensions must be >=2 for plotting UMAP")
        seed = config.get("random_state", 42)
        if seed is not None:
            positive_int(seed, f"{location}.random_state", 0)
        return {
            "method": method, "dimensions": dimensions,
            "include_outgroups_in_fit": include,
            "n_neighbors": positive_int(config.get("n_neighbors", 15), f"{location}.n_neighbors", 2),
            "min_dist": finite_number(config.get("min_dist", 0.1), f"{location}.min_dist", 0),
            "metric": validate_metric(config.get("metric", "euclidean"), f"{location}.metric"),
            "random_state": seed,
        }
    if method == "tsne":
        strict_keys(config, common | {"perplexity", "random_state", "pre_pca_dimensions"}, location)
        if dimensions < 2:
            raise ConfigError(f"{location}.dimensions must be >=2 for t-SNE")
        if include is False:
            raise ConfigError(
                f"{location}: t-SNE cannot transform held-out outgroups; include_outgroups_in_fit must be true"
            )
        pre_pca = config.get("pre_pca_dimensions", 50)
        if pre_pca is not None:
            pre_pca = positive_int(pre_pca, f"{location}.pre_pca_dimensions")
        seed = config.get("random_state", 42)
        if seed is not None:
            positive_int(seed, f"{location}.random_state", 0)
        return {
            "method": method, "dimensions": dimensions,
            "include_outgroups_in_fit": include,
            "perplexity": finite_number(config.get("perplexity", 30), f"{location}.perplexity", 0, True),
            "random_state": seed, "pre_pca_dimensions": pre_pca,
        }
    raise ConfigError(f"{location}.method must be pca, umap, or tsne")


def _validate_reduction_size(dimensions: int, fit: np.ndarray, method: str) -> None:
    maximum = min(fit.shape)
    if dimensions > maximum:
        raise ValueError(
            f"{method} dimensions={dimensions} exceeds min(fit samples, embedding dimensions)={maximum}"
        )


def reduce_clustering_space(embeddings: np.ndarray, fit_mask: np.ndarray,
                            config: Mapping[str, Any]) -> ReductionResult:
    """Fit clustering preprocessing on the clustering population only."""
    method = config["method"]
    if not fit_mask.any():
        raise ValueError("Clustering population is empty")
    if method == "none":
        return ReductionResult(embeddings, None, {"method": "none", "dimensions": embeddings.shape[1]})
    fit = embeddings[fit_mask]
    dimensions = int(config["dimensions"])
    _validate_reduction_size(dimensions, fit, method)
    if method == "pca":
        from sklearn.decomposition import PCA
        estimator = PCA(n_components=dimensions, svd_solver="full")
    elif method == "umap":
        try:
            from umap import UMAP
        except ImportError as exc:
            raise ImportError("UMAP reductions require the 'umap-learn' package") from exc
        if config["n_neighbors"] >= fit.shape[0]:
            raise ValueError("UMAP n_neighbors must be smaller than the clustering fit population")
        estimator = UMAP(
            n_components=dimensions, n_neighbors=config["n_neighbors"],
            min_dist=config["min_dist"], metric=config["metric"],
            random_state=config["random_state"],
        )
    else:  # protected by validation
        raise AssertionError(method)
    estimator.fit(fit)
    coordinates = np.asarray(estimator.transform(embeddings), dtype=np.float32)
    return ReductionResult(coordinates, estimator, dict(config))


def reduce_plotting_space(embeddings: np.ndarray, target_mask: np.ndarray,
                          config: Mapping[str, Any]) -> ReductionResult:
    """Create a visualization projection independently of clustering space."""
    method = config["method"]
    include = bool(config["include_outgroups_in_fit"])
    fit_mask = np.ones(len(embeddings), dtype=bool) if include else target_mask
    if not fit_mask.any():
        raise ValueError("Projection fit population is empty")
    fit = embeddings[fit_mask]
    dimensions = int(config["dimensions"])
    if method in {"pca", "umap"}:
        _validate_reduction_size(dimensions, fit, method)
    if method == "pca":
        from sklearn.decomposition import PCA
        estimator = PCA(n_components=dimensions, svd_solver="full").fit(fit)
        coordinates = estimator.transform(embeddings)
    elif method == "umap":
        try:
            from umap import UMAP
        except ImportError as exc:
            raise ImportError("UMAP reductions require the 'umap-learn' package") from exc
        if config["n_neighbors"] >= fit.shape[0]:
            raise ValueError("UMAP n_neighbors must be smaller than the projection fit population")
        estimator = UMAP(
            n_components=dimensions, n_neighbors=config["n_neighbors"],
            min_dist=config["min_dist"], metric=config["metric"],
            random_state=config["random_state"],
        ).fit(fit)
        coordinates = estimator.transform(embeddings)
    elif method == "tsne":
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        if config["perplexity"] >= fit.shape[0]:
            raise ValueError("t-SNE perplexity must be smaller than the projection fit population")
        pre_pca = config["pre_pca_dimensions"]
        source = embeddings
        pca = None
        if pre_pca is not None and pre_pca < embeddings.shape[1]:
            _validate_reduction_size(pre_pca, embeddings, "t-SNE pre-PCA")
            pca = PCA(n_components=pre_pca, svd_solver="full")
            source = pca.fit_transform(embeddings)
        estimator = TSNE(
            n_components=dimensions, perplexity=config["perplexity"],
            method="exact" if dimensions > 3 else "barnes_hut",
            random_state=config["random_state"], init="pca", learning_rate="auto",
        )
        coordinates = estimator.fit_transform(source)
        estimator = {"pre_pca": pca, "tsne": estimator}
    else:  # protected by validation
        raise AssertionError(method)
    return ReductionResult(np.asarray(coordinates, dtype=np.float32), estimator, dict(config))


def coordinate_table(metadata: pd.DataFrame, coordinates: np.ndarray) -> pd.DataFrame:
    """Return identity/role/label columns plus numbered coordinates."""
    columns = ["protein_id", "dataset_name", "role", "biological_class"]
    result = metadata[columns].copy()
    for index in range(coordinates.shape[1]):
        result[f"coordinate_{index + 1}"] = coordinates[:, index]
    return result


def write_tsv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Write a deterministic tab-separated result, rendering missing values as NA."""
    frame.to_csv(path, sep="\t", index=index, na_rep="NA", lineterminator="\n")


def library_versions() -> dict[str, str | None]:
    """Capture versions needed to reproduce CPU analyses."""
    packages = {
        "numpy": "numpy", "pandas": "pandas", "h5py": "h5py",
        "pyyaml": "PyYAML", "scikit_learn": "scikit-learn",
        "umap_learn": "umap-learn", "scikit_fuzzy": "scikit-fuzzy",
        "matplotlib": "matplotlib",
    }
    result: dict[str, str | None] = {}
    for label, distribution in packages.items():
        try:
            result[label] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            result[label] = None
    return result


def provenance_inputs(data: AnalysisData) -> list[dict[str, Any]]:
    """Serialize configured input sources and observed row counts."""
    counts = data.metadata.groupby("dataset_name", sort=False).size().to_dict()
    return [
        {
            **asdict(item),
            "embedding_h5": str(item.embedding_h5),
            "metadata_tsv": str(item.metadata_tsv),
            "sequence_fasta": str(item.sequence_fasta) if item.sequence_fasta else None,
            "n_proteins": int(counts[item.name]),
        }
        for item in data.datasets
    ]


def write_json(payload: Mapping[str, Any], path: Path) -> None:
    """Write stable, machine-readable JSON provenance."""
    def default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=default) + "\n",
        encoding="utf-8",
    )


def base_provenance(data: AnalysisData) -> dict[str, Any]:
    """Return common immutable provenance fields."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_dimension": data.embedding_dimension,
        "n_proteins": len(data.metadata),
        "n_targets": int(data.target_mask.sum()),
        "n_outgroups": int(data.outgroup_mask.sum()),
        "inputs": provenance_inputs(data),
        "library_versions": library_versions(),
    }


def permute_target_labels(labels: Sequence[str], target_mask: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
    """Permute target labels only, preserving counts and fixed outgroups."""
    result = np.asarray(labels, dtype=object).copy()
    result[target_mask] = rng.permutation(result[target_mask])
    return result
