"""Pooled-vector clustering and deterministic full-space diagnostics."""
import hashlib
import importlib.metadata
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import pairwise_distances, silhouette_score, calinski_harabasz_score, davies_bouldin_score

from scripts.embeddings.analysis.shared.common import (
    load_yaml, resolve_path, parse_stage05_identifier, reference_short_label,
    reduce_clustering_space, write_json, write_tsv,
)
from scripts.embeddings.analysis.shared.config import CLASSES
from scripts.embeddings.analysis.shared.layout import RunLayout
from scripts.embeddings.analysis.clustering.clustering import fit_algorithm
from scripts.embeddings.analysis.plotting.plotting import label_alignment_baseline

LOGGER = logging.getLogger(__name__)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fasta(path):
    records = {}
    identifier, chunks = None, []
    with Path(path).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    records[identifier] = "".join(chunks).upper()
                identifier = line[1:].split()[0]
                if identifier in records:
                    raise ValueError(f"Duplicate FASTA identifier: {identifier}")
                chunks = []
            elif identifier is None:
                raise ValueError(f"Sequence before FASTA header: {path}")
            else:
                chunks.append(line)
    if identifier is not None:
        records[identifier] = "".join(chunks).upper()
    if not records or any(not value for value in records.values()):
        raise ValueError(f"Empty FASTA sequence or file: {path}")
    return records


def load_inputs(config: dict):
    generation_path, root = load_yaml(Path(config["embedding_config"]))
    datasets = root["embedding"]["inputs"]
    unknown = set(config["reference_datasets"]) - set(datasets)
    if unknown:
        raise ValueError(f"Unknown reference datasets: {sorted(unknown)}")
    configured_view = config.get("embedding_view", "full_length")
    if isinstance(configured_view, dict):
        view_by_class = configured_view
    else:
        view_by_class = {hd_class: configured_view for hd_class in config["hd_types"]}
    requested_views = sorted(set(view_by_class.values()))
    tables, sequences, provenance = [], {}, []
    for name, item in datasets.items():
        source_fasta = resolve_path(item["fasta"], generation_path, f"{name}.fasta")
        source_directory = resolve_path(item["output_dir"], generation_path, f"{name}.output_dir")
        for view in requested_views:
            fasta, directory = source_fasta, source_directory
            slice_provenance = None
            if view == "pre_homeodomain":
                if not root["embedding"].get("slicing"):
                    raise ValueError("pre_homeodomain view requires embedding.slicing in generation YAML")
                directory = directory / "slices" / view
                fasta = directory / "sequences.faa"
                provenance_path = directory / "slicing_provenance.json"
                slice_provenance = json.loads(provenance_path.read_text())
                if slice_provenance.get("view") != view or slice_provenance.get("embedding_context") != "full_length":
                    raise ValueError(f"Invalid slice provenance: {provenance_path}")
                if slice_provenance.get("source_fasta_sha256") != sha256(source_fasta):
                    raise ValueError(f"Full-length FASTA changed after slice generation: {source_fasta}")
            metadata_path = directory / "metadata.tsv"
            records = read_fasta(fasta)
            table = pd.read_csv(metadata_path, sep="\t", dtype=str, keep_default_na=False)
            embedding_path = directory / "per_protein_embeddings.h5"
            required = {"protein_id", "sequence_length"}
            if not required <= set(table) or not embedding_path.is_file():
                raise ValueError(f"{name}: pooled embeddings and their metadata are required")
            if table.protein_id.duplicated().any() or set(table.protein_id) != set(records):
                raise ValueError(f"{name}: metadata and FASTA identifiers disagree")
            for row in table.itertuples(index=False):
                if int(row.sequence_length) != len(records[row.protein_id]):
                    raise ValueError(f"Length mismatch: {row.protein_id}")
            parsed = [parse_stage05_identifier(x) for x in table.protein_id]
            for field in ("locus", "hd_type", "strain", "sample", "instance", "strand"):
                table[field] = [getattr(x, field) or "" for x in parsed]
            table["biological_class"] = table.locus + " " + table.hd_type
            table["hd_class"] = table.locus + table.hd_type
            if not table.hd_class.isin(CLASSES).all():
                raise ValueError(f"Unrecognized HD class in {name}; fix identifier annotation explicitly")
            selected = table.hd_class.map(view_by_class).eq(view)
            table = table.loc[selected].copy()
            if table.empty:
                continue
            selected_records = {protein_id: records[protein_id] for protein_id in table.protein_id}
            if set(sequences) & set(selected_records):
                raise ValueError("Duplicate protein IDs across datasets or views; cannot unambiguously join pooled embeddings")
            sequences.update(selected_records)
            table["dataset_name"] = name
            table["embedding_h5"] = str(embedding_path)
            table["embedding_view"] = view
            if slice_provenance:
                table["embedding_context"] = "full_length"
            table["role"] = "target"
            table["is_reference"] = name in config["reference_datasets"]
            table["reference_label"] = [
                reference_short_label(x) if name in config["reference_datasets"] else ""
                for x in table.protein_id
            ]
            tables.append(table)
            provenance.append({"dataset": name, "fasta": str(fasta), "fasta_sha256": sha256(fasta),
                               "metadata": str(metadata_path), "metadata_sha256": sha256(metadata_path),
                               "embedding_h5": str(embedding_path), "embedding_sha256": sha256(embedding_path),
                               "proteins": len(table), "is_reference": name in config["reference_datasets"],
                               "embedding_view": view, "slicing": slice_provenance})
    if not tables:
        raise ValueError("No proteins matched the configured HD classes and embedding views")
    metadata = pd.concat(tables, ignore_index=True).sort_values("protein_id", kind="stable").reset_index(drop=True)
    return metadata, sequences, provenance

def save_matrix(matrix, ids, path):
    write_tsv(pd.DataFrame(matrix, index=pd.Index(ids, name="protein_id"), columns=ids).reset_index(), path)


def cluster_coordinates(coordinates, distances, metadata, algorithm, cpus,
                        table_directory, array_directory, metadata_directory,
                        geometry_name="pooled_native"):
    """Fit pooled coordinates and report diagnostics in their full saved space."""
    result = fit_algorithm(coordinates, algorithm, cpus)
    old_labels = sorted(set(result.labels) - {-1}, key=lambda label: min(metadata.loc[result.labels == label, "protein_id"]))
    mapping = {old: new for new, old in enumerate(old_labels)}
    labels = np.array([mapping.get(x, -1) for x in result.labels])
    assignments = metadata.copy()
    assignments["cluster_label"] = labels
    if algorithm["method"] == "hdbscan":
        density = np.asarray(result.estimator.labels_)
        density_order = sorted(set(density) - {-1}, key=lambda c: min(metadata.loc[density == c, "protein_id"]))
        density_map = {old: new for new, old in enumerate(density_order)}
        assignments["original_density_cluster_label"] = [density_map.get(c, -1) for c in density]
    assignments["is_noise"] = labels == -1
    assignments["status"] = np.where(labels == -1, "noise", "clustered")
    sizes = {label: int((labels == label).sum()) for label in set(labels) - {-1}}
    assignments["cluster_size"] = [sizes.get(label, 0) for label in labels]
    assignments["is_singleton"] = [sizes.get(label, 0) == 1 for label in labels]
    assignments["low_support_cluster"] = [0 < sizes.get(label, 0) < 5 for label in labels]
    assignments["exclusion_reason"] = ""
    if result.memberships is not None:
        # Keep soft components even when none of their members wins argmax.
        # Dropping such columns would silently destroy probability normalization.
        soft_order = old_labels + sorted(set(range(result.memberships.shape[1])) - set(old_labels),
                                        key=lambda label: metadata.iloc[np.argmax(result.memberships[:, label])].protein_id)
        membership = pd.DataFrame(result.memberships[:, soft_order], columns=[f"cluster_{i}" for i in range(len(soft_order))])
        membership.insert(0, "protein_id", metadata.protein_id.to_numpy())
        write_tsv(membership, table_directory / "memberships.tsv")
    centers, summaries = [], []
    for label in sorted(set(labels) - {-1}):
        mask = labels == label
        rows = np.flatnonzero(mask)
        center = coordinates[mask].mean(axis=0)
        centers.append(center)
        intra = distances[np.ix_(rows, rows)]
        medoid = rows[np.argmin(intra.mean(axis=1))]
        summaries.append({"cluster_label": label, "proteins": int(mask.sum()),
                          "references": int(metadata.loc[mask, "is_reference"].sum()),
                          "mean_distance_to_centroid": float(np.linalg.norm(coordinates[mask] - center, axis=1).mean()),
                          "mean_pair_distance": float(intra[np.triu_indices(len(rows), 1)].mean()) if len(rows) > 1 else None,
                          "maximum_pair_distance": float(intra.max()),
                          "is_singleton": len(rows) == 1,
                          "medoid_protein_id": metadata.iloc[medoid].protein_id})
    write_tsv(pd.DataFrame(summaries, columns=["cluster_label", "proteins", "references", "mean_distance_to_centroid", "mean_pair_distance", "maximum_pair_distance", "is_singleton", "medoid_protein_id"]), table_directory / "cluster_summary.tsv")
    centroids = np.array(centers).reshape(len(centers), coordinates.shape[1])
    array_directory.mkdir(parents=True, exist_ok=True)
    np.save(array_directory / "centroids.npy", centroids)
    centroid_distances = squareform(pdist(centroids)) if len(centers) else np.empty((0, 0))
    save_matrix(centroid_distances, [str(x) for x in range(len(centers))], table_directory / "centroid_distances.tsv")
    metrics = {"proteins": len(labels), "clusters": len(centers), "noise": int((labels == -1).sum()),
               "singleton_clusters": sum(size == 1 for size in sizes.values()),
               "low_support_clusters_under_5": sum(size < 5 for size in sizes.values()),
               "mean_inter_centroid_distance": float(centroid_distances[np.triu_indices(len(centers), 1)].mean()) if len(centers) > 1 else None,
               "diameter_cap": algorithm.get("max_cluster_diameter"),
               "compactness_note": "Optional complete-linkage split within density clusters; original noise preserved. Small subgroups are flagged, not evidence of validated alleles.",
               "clustering_input": "coordinates", "diagnostic_geometry": geometry_name,
               "silhouette_original_distance": None, "silhouette_coordinates": None,
               "calinski_harabasz": None, "davies_bouldin": None,
               "metric_note": f"Noise excluded. Centroids/CH/DB use Euclidean {geometry_name} geometry."}
    mask = labels >= 0
    if 1 < len(centers) < mask.sum():
        metrics.update(silhouette_original_distance=float(silhouette_score(distances[np.ix_(mask, mask)], labels[mask], metric="precomputed")),
                       silhouette_coordinates=float(silhouette_score(coordinates[mask], labels[mask])),
                       calinski_harabasz=float(calinski_harabasz_score(coordinates[mask], labels[mask])),
                       davies_bouldin=float(davies_bouldin_score(coordinates[mask], labels[mask])))
    write_json(metrics, metadata_directory / "metrics.json")
    return assignments

def load_pooled(metadata):
    vectors = {}
    dimensions = set()
    for path, table in metadata.groupby("embedding_h5", sort=True):
        with h5py.File(path, "r") as handle:
            if "embeddings" not in handle or "protein_ids" not in handle:
                raise ValueError(f"Pooled embeddings required: {path}")
            array = np.asarray(handle["embeddings"], dtype=np.float32)
            ids = [x.decode() if isinstance(x, bytes) else str(x) for x in handle["protein_ids"][:]]
        if array.ndim != 2 or len(ids) != len(array) or len(set(ids)) != len(ids) or not np.isfinite(array).all():
            raise ValueError(f"Invalid pooled embedding matrix: {path}")
        if not set(table.protein_id) <= set(ids):
            raise ValueError(f"Pooled embedding IDs do not cover metadata in {path}")
        dimensions.add(array.shape[1])
        vectors.update(zip(ids, array))
    if len(dimensions) != 1:
        raise ValueError("Cannot combine different pooled embedding dimensions")
    return np.stack([vectors[key] for key in metadata.protein_id])


def run_shard(metadata, sequences, config, name, layout):
    table_directory = layout.table("shards", name)
    array_directory = layout.array("shards", name)
    metadata_directory = layout.meta("shards", name)
    for base in (table_directory, array_directory, metadata_directory):
        for folder in ("space", "distances", "clustering"):
            (base / folder).mkdir(parents=True, exist_ok=True)
    metadata = metadata.reset_index(drop=True)
    if len(metadata) < 2:
        raise ValueError(f"{name}: at least two proteins are required")
    write_tsv(metadata, table_directory / "proteins.tsv")
    native = load_pooled(metadata)
    np.save(array_directory / "space" / "pooled_vectors.npy", native)
    reduction = reduce_clustering_space(native, np.ones(len(native), dtype=bool), config["reduction"])
    coordinates = reduction.coordinates
    np.save(array_directory / "space" / "coordinates.npy", coordinates)
    frame = pd.DataFrame(coordinates, columns=[f"coordinate_{i + 1}" for i in range(coordinates.shape[1])])
    frame.insert(0, "protein_id", metadata.protein_id.to_numpy())
    write_tsv(frame, table_directory / "space" / "coordinates.tsv")
    write_json(reduction.parameters, metadata_directory / "space" / "reduction.json")
    algorithm = config["clustering"]["overrides"].get(name, config["clustering"]["algorithm"])
    distances = pairwise_distances(coordinates, metric=algorithm.get("metric", "euclidean"))
    distances = np.maximum(0, (distances + distances.T) / 2)
    np.fill_diagonal(distances, 0)
    np.savez_compressed(array_directory / "distances" / "matrices.npz", protein_ids=metadata.protein_id.to_numpy(str), distance=distances)
    save_matrix(distances, metadata.protein_id.tolist(), table_directory / "distances" / "distance.tsv")
    assignments = cluster_coordinates(coordinates, distances, metadata, algorithm, config["execution"]["total_cpus"],
                                      table_directory / "clustering", array_directory / "clustering",
                                      metadata_directory / "clustering",
                                      geometry_name=f"pooled_{config['space']['method']}")
    write_tsv(assignments, table_directory / "clustering" / "cluster_assignments.tsv")
    write_json(algorithm, metadata_directory / "clustering" / "algorithm.json")
    if config.get("baseline"):
        # Existing null-model logic; labels only, never changes coordinates or fit.
        assignments["is_clustering_fit"] = True
        if metadata.biological_class.nunique() < 2 or (assignments.cluster_label >= 0).sum() < 2:
            write_json({"status": "not_informative", "reason": "A label-permutation baseline requires multiple biological classes and assigned proteins",
                        "settings": config["baseline"]}, metadata_directory / "clustering" / "baseline_status.json")
        else:
            baseline = label_alignment_baseline(metadata, assignments, config["baseline"], name)
            write_tsv(baseline, table_directory / "clustering" / "label_alignment_baseline.tsv")
    return {"name": name, "proteins": len(metadata), "retained": len(metadata), "excluded": 0,
            "clustering_dimensions": coordinates.shape[1], "representation": "pooled"}



def run(config, stage="all"):
    root = Path(config["output_dir"])
    layout = RunLayout(root)
    if stage in {"cluster", "all"}:
        metadata, sequences, sources = load_inputs(config)
        protected_paths = [Path(config["config_path"]), Path(config["embedding_config"])]
        protected_paths += [Path(source[key]) for source in sources for key in ("fasta", "metadata", "embedding_h5")]
        if any(root == path or root in path.parents for path in protected_paths):
            raise ValueError("output_dir must not contain input files or configuration; refusing unsafe replacement")
        metadata = metadata.loc[metadata.hd_class.isin(config["hd_types"])].reset_index(drop=True)
        if root.exists() and any(root.iterdir()):
            if config["execution"]["existing_output"] == "error":
                raise FileExistsError(f"Output exists: {root}; choose execution.existing_output: archive to replace safely")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive = root.parent / "archive" / f"{root.name}_{stamp}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root), str(archive))
            LOGGER.info("Previous analysis preserved at %s", archive)
        root.mkdir(parents=True, exist_ok=True)
        layout.create()
        write_json(config, layout.meta("resolved_config.json"))
        analysis_dir = Path(__file__).resolve().parents[1]
        write_json({"sources": sources, "config_sha256": sha256(Path(config["config_path"])),
                    "generation_config_sha256": sha256(Path(config["embedding_config"])),
                    "packages": {name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn", "pandas", "h5py", "matplotlib"]},
                    "code_sha256": {str(p.relative_to(analysis_dir)): sha256(p) for p in sorted(analysis_dir.rglob("*.py"))}},
                   layout.meta("provenance.json"))
        shards = [("uniform", metadata)] if config["partition"] == "uniform" else [(name, metadata.loc[metadata.hd_class == name]) for name in config["hd_types"]]
        summaries = [run_shard(frame, sequences, config, name, layout) for name, frame in shards]
        write_tsv(pd.DataFrame(summaries), layout.table("summary.tsv"))
        write_json({"status": "complete", "shards": [name for name, _ in shards]},
                   layout.meta("clustering_complete.json"))
    if stage in {"plot", "all"}:
        from scripts.embeddings.analysis.plotting.pipeline import plot_run
        plot_run(root, config["plots"], config["visualizations"])
