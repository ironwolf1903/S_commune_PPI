#!/usr/bin/env python3
"""Build one full-length, cache-only vcMSA or MAFFT master alignment per HD class."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.tree.shared.common import (allocation_threads, load_config, output_root,
    read_fasta, read_tsv, selected_classes, sha256_file, write_fasta, write_json, write_tsv)
import h5py
import numpy as np


def read_alignment(path: Path) -> dict[str, str]:
    first = next((line.strip() for line in path.read_text().splitlines() if line.strip()), "")
    if first.startswith(">"):
        return read_fasta(path)
    rows = {}
    for line in path.read_text().splitlines():
        text = line.strip()
        if not text or text.upper().startswith(("CLUSTAL", "MUSCLE")) or line[:1].isspace() or text.startswith("#"):
            continue
        parts = text.split()
        if len(parts) < 2:
            continue
        identifier, sequence = parts[:2]
        rows[identifier] = rows.get(identifier, "") + sequence.upper()
    if not rows:
        raise ValueError(f"No FASTA/CLUSTAL records found: {path}")
    return rows


def validate_alignment(aligned: dict[str, str], original: dict[str, str]) -> np.ndarray:
    if set(aligned) != set(original):
        raise ValueError("Alignment must contain exactly all unique input leaves; no missing/added IDs")
    if len({len(row) for row in aligned.values()}) != 1:
        raise ValueError("Alignment rows differ in width")
    indices = []
    for identifier, sequence in original.items():
        row = aligned[identifier].replace(".", "-")
        if row.replace("-", "") != sequence:
            raise ValueError(f"Alignment changed amino acids for {identifier}")
        occupied = np.array([residue != "-" for residue in row])
        index = np.cumsum(occupied, dtype=np.int32) - 1
        index[~occupied] = -1
        indices.append(index)
    return np.asarray(indices, dtype=np.int32)


def load_residue_arrays(leaves: list[dict]) -> tuple[list[np.ndarray], dict]:
    """Exact original ID + amino-acid sequence + model + shape validation, no inference."""
    arrays, model, dimension = [], None, None
    for leaf in leaves:
        path = Path(leaf["residue_h5"])
        if not path.is_file():
            raise ValueError(f"Cached residue embeddings required for {leaf['leaf_id']}: {path}")
        with h5py.File(path, "r") as handle:
            key = leaf["residue_dataset"]
            if key not in handle:
                raise ValueError(f"Missing residue dataset {key} in {path}")
            node = handle[key]
            original = leaf["representative_original_id"]
            if node.attrs.get("protein_id") != original:
                raise ValueError(f"Embedding original-protein ID mismatch for {original}")
            if str(node.attrs.get("original_sequence", "")).upper() != leaf["sequence"]:
                raise ValueError(f"Embedding sequence differs from FASTA for {original}")
            values = np.asarray(node[:], dtype=np.float32)
            this_model = str(node.attrs.get("model_name", ""))
        if values.ndim != 2 or values.shape[0] != len(leaf["sequence"]) or values.shape[1] < 1:
            raise ValueError(f"Residue tensor shape mismatch for {original}: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite residue embeddings for {original}")
        if not this_model or (model is not None and (this_model != model or values.shape[1] != dimension)):
            raise ValueError("vcMSA must use the same embedding model and dimension for all proteins/outgroups")
        model, dimension = this_model, values.shape[1]
        arrays.append(values)
    return arrays, dict(model_name=model, dimension=dimension, special_tokens=False,
        padding="right-zero storage padding only, excluded using true sequence lengths")


def write_vcmsa_inputs(leaves: list[dict], arrays: list[np.ndarray], directory: Path) -> tuple[dict, Path, Path]:
    if len(leaves) != len(arrays) or not arrays:
        raise ValueError("vcMSA adapter requires one residue array per protein")
    dimension = arrays[0].shape[1]
    aliases = {f"P{i:06d}": leaf["leaf_id"] for i, leaf in enumerate(leaves)}
    padded = np.zeros((len(leaves), max(len(row["sequence"]) for row in leaves), dimension), dtype=np.float32)
    means = np.empty((len(leaves), dimension), dtype=np.float32)
    manifest = []
    for index, (leaf, values) in enumerate(zip(leaves, arrays)):
        if values.shape != (len(leaf["sequence"]), dimension):
            raise ValueError(f"vcMSA adapter tensor mismatch: {leaf['leaf_id']}")
        padded[index, :len(values)] = values
        means[index] = values.mean(axis=0, dtype=np.float32)
        manifest.append(dict(vcmsa_index=index, vcmsa_id=f"P{index:06d}", leaf_id=leaf["leaf_id"],
            original_protein_id=leaf["representative_original_id"], sequence_length=len(values),
            embedding_dimension=dimension, residue_h5=leaf["residue_h5"], residue_dataset=leaf["residue_dataset"]))
    fasta = directory / "vcmsa_input.faa"
    write_fasta(fasta, {alias: leaf["sequence"] for alias, leaf in zip(aliases, leaves)})
    embeddings = directory / "vcmsa_embeddings.pkl"
    with embeddings.open("wb") as handle:
        pickle.dump(dict(aa_embeddings=padded, sequence_embeddings=means), handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_tsv(directory / "vcmsa_embedding_manifest.tsv", manifest)
    return aliases, fasta, embeddings


def alignment_quality(aligned: dict[str, str]) -> list[dict]:
    letters = np.array([list(row.replace(".", "-")) for row in aligned.values()])
    canonical = np.isin(letters, list("ACDEFGHIKLMNPQRSTVWY"))
    occupied = letters != "-"
    counts = np.stack([(letters == residue).sum(axis=0) for residue in "ACDEFGHIKLMNPQRSTVWY"])
    probabilities = counts / np.maximum(counts.sum(axis=0), 1)
    entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-30))).sum(axis=0) / np.log(20)
    return [dict(column=index + 1, occupancy=float(occupied[:, index].mean()),
        canonical_occupancy=float(canonical[:, index].mean()),
        ambiguous_fraction=float((occupied[:, index] & ~canonical[:, index]).sum() / max(occupied[:, index].sum(), 1)),
        normalized_entropy=float(entropy[index])) for index in range(letters.shape[1])]


def run_shard(config: dict, hd_class: str) -> dict:
    root = output_root(config)
    source = root / "01_prepare" / "shards" / hd_class
    leaves = read_tsv(source / "leaves.tsv")
    sequences = read_fasta(source / "sequences.faa")
    if [leaf["leaf_id"] for leaf in leaves] != list(sequences):
        raise ValueError(f"Prepared leaves and FASTA order disagree: {hd_class}")
    directory = root / "02_alignment" / hd_class
    directory.mkdir(parents=True, exist_ok=True)
    alignment_config = config["alignment"]
    threads = allocation_threads(alignment_config["threads"])
    engine = alignment_config["engine"]
    model_info = None
    if len(leaves) == 1:
        aligned, command = sequences, []
    elif engine == "mafft":
        options = alignment_config["mafft"]
        command = [options["executable"], "--thread", str(threads), "--inputorder"]
        if options["strategy"] == "auto":
            command.append("--auto")
        else:
            command.extend(["--" + options["strategy"], "--maxiterate", "1000"])
        command.append(str(source / "sequences.faa"))
        with (directory / "mafft_raw.faa").open("w") as out, (directory / "mafft.log").open("w") as log:
            result = subprocess.run(command, stdout=out, stderr=log, check=False)
        if result.returncode:
            raise RuntimeError(f"MAFFT failed ({result.returncode}); see {directory / 'mafft.log'}")
        aligned = read_alignment(directory / "mafft_raw.faa")
    else:
        options = alignment_config["vcmsa"]
        arrays, model_info = load_residue_arrays(leaves)
        aliases, fasta, embeddings = write_vcmsa_inputs(leaves, arrays, directory)
        del arrays
        runner = Path(__file__).with_name("vcmsa_cached_runner.py")
        raw = directory / "vcmsa_raw.aln"
        entrypoint = shutil.which(options["executable"]) or options["executable"]
        command = [options["python"] or sys.executable, str(runner), "--vcmsa-entrypoint", entrypoint,
            "--threads", str(threads), "--seed", str(alignment_config["seed"]),
            "--in", str(fasta), "--emb", str(embeddings),
            "--outfile", str(raw), "--model", "cached-residue-embeddings", "--padding", "0",
            "--max_iterations", str(options["max_iterations"]),
            "--seqsimthresh", str(options["sequence_similarity_threshold"])]
        if options["cpu_only"]:
            command.append("--cpu_only")
        child_env = os.environ.copy()
        child_env["PYTHONHASHSEED"] = str(alignment_config["seed"])
        child_env["PYTHONNOUSERSITE"] = "1"
        with (directory / "vcmsa.log").open("w") as log:
            result = subprocess.run(command, cwd=directory, env=child_env, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f"vcMSA failed ({result.returncode}); see {directory / 'vcmsa.log'}")
        raw_records = read_alignment(raw)
        if set(raw_records) != set(aliases):
            raise ValueError("vcMSA dropped/changed input aliases")
        aligned = {leaf: raw_records[alias] for alias, leaf in aliases.items()}
    aligned = {identifier: aligned[identifier].replace(".", "-") for identifier in sequences}
    indices = validate_alignment(aligned, sequences)
    master = directory / "master.faa"
    write_fasta(master, aligned)
    np.save(directory / "residue_indices.npy", indices)
    quality = alignment_quality(aligned)
    write_tsv(directory / "site_quality.tsv", quality)
    summary = dict(status="completed", hd_class=hd_class, engine=engine,
        sequences=len(aligned), columns=indices.shape[1], region=config["preparation"]["region"],
        command=command, command_text=shlex.join(command), master_sha256=sha256_file(master),
        input_fasta_sha256=sha256_file(source / "sequences.faa"), cached_model=model_info,
        seed=alignment_config["seed"],
        determinism_note="Stable sorted unique input, seeded Python/NumPy/Torch/igraph; GPU reductions and library/hardware changes can still change numeric tie-breaking",
        qc_note="Occupancy/entropy are descriptive proxies, not calibrated homology confidence; master MSA is unfiltered")
    write_json(directory / "manifest.json", summary)
    return summary


def run(config: dict) -> list[dict]:
    return [run_shard(config, hd_class) for hd_class in selected_classes(config)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--hd-class", choices=("AaHD1", "AaHD2", "AbHD1", "AbHD2"))
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps(run_shard(config, args.hd_class) if args.hd_class else run(config), indent=2))
