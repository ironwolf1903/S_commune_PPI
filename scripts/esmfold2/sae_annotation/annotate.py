"""Stage 04: chunked CPU SAE inference and explicitly exploratory annotations."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..common import (digest, file_sha, load_config, load_manifest, lock, save_json,
                      write_tsv, target_directory, selected_path)
from ..prediction.capture import atomic_npz, cache_directory, valid_capture
from ..prediction.predict import run_root
from ..structures import read_structure
from .assets import validate


def feature_dictionary(config):
    import pandas as pd
    path = Path(config["directory"]) / "annotations/uniref90_feature_table.parquet"
    frame = pd.read_parquet(path)
    if len(frame) != 16384 or set(frame.feature_id) != set(range(16384)):
        raise ValueError("Feature dictionary does not match the 16384-feature SAE")
    frame = frame.sort_values("feature_id")
    required = ["summary", "category", "activation_pattern", "threshold",
                "uniref90_idf", "uniref90_max_activation"]
    if not set(required) <= set(frame.columns):
        raise ValueError("Feature dictionary schema changed")
    idf = frame.uniref90_idf.to_numpy(dtype=np.float32)
    maximum = frame.uniref90_max_activation.to_numpy(dtype=np.float32)
    if not np.isfinite(idf).all() or (idf < 0).any() or not np.isfinite(maximum).all() or (maximum <= 0).any():
        raise ValueError("Invalid published normalization statistics")
    return frame.to_dict("records"), idf, maximum


def encode_residues(layer, states, idf, maximum, batch_size):
    """Retain raw TopK outputs, published normalization, and reconstruction error."""
    import torch
    indices, raw, errors = [], [], []
    with torch.inference_mode():
        for start in range(0, len(states), batch_size):
            output = layer(torch.from_numpy(states[start:start + batch_size]).float())
            values, ids = torch.topk(output.feature_magnitudes, k=64, dim=-1, sorted=True)
            indices.append(ids.cpu().numpy().astype(np.int32))
            raw.append(values.cpu().numpy().astype(np.float32))
            errors.append(output.reconstruction_loss.cpu().numpy().astype(np.float32))
    ids, values = np.concatenate(indices), np.concatenate(raw)
    normalized = values / maximum[ids] * idf[ids]
    if not np.isfinite(values).all() or not np.isfinite(normalized).all() or (values < 0).any():
        raise ValueError("Invalid SAE activations")
    return {"feature_ids": ids, "raw": values, "normalized": normalized,
            "reconstruction_mse": np.concatenate(errors)}


def feature_statistics(arrays):
    ids, raw, norm = arrays["feature_ids"], arrays["raw"], arrays["normalized"]
    peaks, sums, counts = np.zeros(16384), np.zeros(16384), np.zeros(16384, dtype=int)
    np.maximum.at(peaks, ids.ravel(), norm.ravel())
    np.add.at(sums, ids.ravel(), norm.ravel())
    np.add.at(counts, ids[raw > 0], 1)
    return peaks, sums / len(ids), counts


def load_annotation_manifest(manifest_path, config_path=None):
    # Only this postprocessing command can read a legacy code snapshot. Its
    # manifest digest remains verified; this never authorizes old-code folding.
    manifest = load_manifest(manifest_path, verify_code=False)
    if config_path:
        manifest["config"]["sae"] = load_config(config_path, manifest["config"].get("run", {}).get("name"))["sae"]
    if not manifest["config"].get("sae", {}).get("enabled", False):
        raise ValueError("SAE is disabled or absent; supply --config with sae.enabled: true")
    return manifest


def annotate(manifest_path, config_path=None):
    import torch
    from esm.models.esmc import EsmcSaeModel
    from .plots import plot_catalogue, plot_protein
    manifest = load_annotation_manifest(manifest_path, config_path)
    config = manifest["config"]
    settings = config["sae"]
    assets = validate(settings)
    dictionary, idf, maximum = feature_dictionary(settings)
    torch.set_num_threads(max(1, int(__import__("os").getenv("SLURM_CPUS_PER_TASK", "2"))))
    model = EsmcSaeModel.from_pretrained(Path(settings["directory"]) / "weights",
                                       local_files_only=True, device="cpu", dtype=torch.float32).eval()
    layer = model.layers["60"]
    root = run_root(manifest)
    output = root / "sae"
    rows, statuses, plot_records = [], [], []
    category_counts = Counter()
    category_pairs = Counter()
    overlap_histogram = Counter()
    total_residues = 0
    with lock(output / ".annotation.lock"):
        (output / "annotation_complete.json").unlink(missing_ok=True)
        for target in sorted(manifest["targets"], key=lambda t: t["protein_id"]):
            key = target["target_key"]
            status = {"protein_id": target["protein_id"], "target_key": key}
            if not valid_capture(root, target, config):
                statuses.append({**status, "state": "missing_or_invalid_embeddings"})
                continue
            directory = (target_directory(root, target) / "sae" if target.get("relative_directory")
                         else output / "proteins" / key)
            captured = cache_directory(root, target)
            signature = digest([assets, file_sha(captured / "layer60.npz"), "sae_annotation_v1"])
            provenance_path = directory / "provenance.json"
            cache = directory / "activations.npz"
            try:
                previous = json.loads(provenance_path.read_text())
                valid = previous["signature"] == signature and previous["sha256"] == file_sha(cache)
            except (OSError, ValueError, KeyError):
                valid = False
            if valid:
                with np.load(cache, allow_pickle=False) as saved:
                    arrays = {k: saved[k] for k in saved.files}
            else:
                with np.load(captured / "layer60.npz", allow_pickle=False) as saved:
                    states = saved["embeddings"]
                arrays = encode_residues(layer, states, idf, maximum, settings["residue_batch_size"])
                atomic_npz(cache, **arrays)
                save_json(provenance_path, {"signature": signature, "sha256": file_sha(cache),
                    "sequence_sha256": target["sequence_sha256"], "assets": assets,
                    "normalization": "raw / UniRef90 maximum * UniRef90 IDF",
                    "threshold_policy": "Published thresholds reported only: score-scale semantics not independently verified.",
                    "interpretation": "Exploratory model features, not confirmed biological annotations."})
            peaks, means, counts = feature_statistics(arrays)
            active = np.flatnonzero(counts)
            # Deterministic peak ranking, with feature ID resolving ties.
            top = sorted(active, key=lambda i: (-peaks[i], int(i)))[:settings["top_features"]]
            for i in active:
                meta = dictionary[i]
                rows.append({"protein_id": target["protein_id"], "hd_class": target["hd_class"],
                    "allele": target["allele"], "feature_id": int(i), "category": meta["category"],
                    "summary": meta["summary"], "activation_pattern": meta["activation_pattern"],
                    "peak_normalized_activation": float(peaks[i]),
                    "mean_normalized_activation_all_residues": float(means[i]),
                    "active_residues": int(counts[i]), "protein_length": target["length"],
                    "active_residue_fraction": float(counts[i] / target["length"]),
                    "published_threshold_reference_only": meta["threshold"]})
            dense_top = np.zeros((len(top), target["length"]), dtype=np.float32)
            for row, i in enumerate(top):
                dense_top[row] = np.where(arrays["feature_ids"] == i, arrays["normalized"], 0).sum(axis=1)
            selected = selected_path(root, target)
            plddt = None
            if selected.exists():
                seq, _, plddt = read_structure(selected.read_text())
                if seq != target["sequence"]:
                    raise ValueError("Selected structure does not match annotated sequence")
            # Annotated sequence positions, suitable for chain-A structure selection.
            write_tsv(directory / "top_feature_residues.tsv", (
                {"protein_id": target["protein_id"], "chain": "A", "sequence_position_1based": p + 1,
                 "amino_acid": target["sequence"][p], "feature_id": int(i),
                 "normalized_activation": float(dense_top[r, p]),
                 "plddt": "" if plddt is None else float(plddt[p])}
                for r, i in enumerate(top) for p in range(target["length"]) if dense_top[r, p] > 0
            ), ["protein_id", "chain", "sequence_position_1based", "amino_acid", "feature_id",
                "normalized_activation", "plddt"])
            plot_protein(output, target, top, dense_top, dictionary, plddt,
                         manifest.get("regions", []), settings)
            for p in range(target["length"]):
                categories = sorted({str(dictionary[i]["category"]) for r, i in enumerate(top)
                                     if dense_top[r, p] > 0})
                overlap_histogram[len(categories)] += 1
                category_counts.update(categories)
                for a in categories:
                    for b in categories:
                        category_pairs[a, b] += 1
            total_residues += target["length"]
            plot_records.append({"target": target, "peaks": peaks, "counts": counts})
            statuses.append({**status, "state": "annotated", "structure_available": plddt is not None})
        fields = ["protein_id", "hd_class", "allele", "feature_id", "category", "summary",
                  "activation_pattern", "peak_normalized_activation", "mean_normalized_activation_all_residues",
                  "active_residues", "protein_length", "active_residue_fraction", "published_threshold_reference_only"]
        write_tsv(output / "tables/features.tsv", rows, fields)
        write_tsv(output / "tables/protein_status.tsv", statuses,
                  ["protein_id", "target_key", "state", "structure_available"])
        write_tsv(output / "tables/category_overlap.tsv", (
            {"category_a": a, "category_b": b, "shared_residues": category_pairs[a, b],
             "jaccard": category_pairs[a, b] / (category_counts[a] + category_counts[b] - category_pairs[a, b])}
            for a in sorted(category_counts) for b in sorted(category_counts)
        ), ["category_a", "category_b", "shared_residues", "jaccard"])
        plot_catalogue(output, plot_records, dictionary, category_counts, category_pairs,
                       overlap_histogram, total_residues, settings)
        summary = {"expected_proteins": len(manifest["targets"]), "annotated_proteins": len(plot_records),
                   "unique_sequences": len({r["target"]["sequence_sha256"] for r in plot_records}),
                   "residue_instances": total_residues, "assets": assets,
                   "overlap_scope": "Top displayed features per protein, raw activation > 0; categories deduplicated per residue",
                   "threshold_policy": "Dictionary thresholds are reference-only; not used to call biological annotations",
                   "complete": len(plot_records) == len(manifest["targets"])}
        save_json(output / "summary.json", summary)
        if summary["complete"]:
            save_json(output / "annotation_complete.json", summary)
    return summary["complete"]
