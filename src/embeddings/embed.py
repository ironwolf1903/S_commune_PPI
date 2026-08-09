#!/usr/bin/env python3
"""YAML-driven protein embedding stage with independent dataset outputs.

Only the ``prott5`` backend is implemented.  The model and tokenizer are loaded
once, then every named ``embedding.inputs`` FASTA is processed independently.
Each output directory owns its pooled HDF5 matrix, optional residue HDF5 file,
metadata commit log, run provenance, and log.  Resume and overwrite therefore
operate independently per dataset.

ProtT5 preprocessing is unchanged: uppercase; replace U/Z/O/B with X; insert
spaces; add EOS; pad to the longest batch member; never truncate; discard EOS
and padding; and mean-pool only the L residue states.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
import yaml
from transformers import T5EncoderModel, T5Tokenizer

DEFAULT_MODEL = "Rostlab/prot_t5_xl_uniref50"
EMBEDDING_DIMENSION = 1024
RARE_AMINO_ACIDS = re.compile(r"[UZOB]")
LOGGER = logging.getLogger("embeddings")
OUTPUT_FILES = (
    "per_protein_embeddings.h5", "per_residue_embeddings.h5", "metadata.tsv",
    "run_config.json", "embedding.log",
)
METADATA_COLUMNS = (
    "dataset_name", "protein_id", "original_header", "sequence_length",
    "input_fasta", "residue_dataset", "protein_index",
)


class ConfigError(ValueError):
    """Indicate an invalid embedding YAML configuration."""


@dataclass(frozen=True)
class ProteinRecord:
    """A protein sequence and its unmodified FASTA header."""

    protein_id: str
    original_header: str
    sequence: str

    @property
    def sequence_length(self) -> int:
        return len(self.sequence)


@dataclass(frozen=True)
class DatasetConfig:
    """Resolved paths for one independently stored embedding dataset."""

    dataset_name: str
    fasta: Path
    output_dir: Path


@dataclass(frozen=True)
class RunConfig:
    """Fully validated configuration shared by all configured datasets."""

    backend: str
    model_name: str
    model_cache: Path | None
    batch_size: int
    max_batch_residues: int
    per_residue: bool
    datasets: tuple[DatasetConfig, ...]
    resume: bool
    overwrite: bool
    log_level: str


@dataclass(frozen=True)
class EmbeddingResult:
    """Float32 output for one protein; residues are optional."""

    record: ProteinRecord
    pooled: np.ndarray
    per_residue: np.ndarray | None


def _mapping(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a mapping")
    return value


def _keys(value: dict[str, Any], allowed: set[str], location: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"{location}: unknown keys: {', '.join(unknown)}")


def _resolve_path(value: Any, config_path: Path, location: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location} must be a non-empty path string")
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def load_config(path: Path) -> RunConfig:
    """Load and validate the complete YAML before any GPU/model operation."""
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        root = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    root = _mapping(root, "config")
    _keys(root, {"embedding", "execution", "logging"}, "config")
    embedding = _mapping(root.get("embedding"), "embedding")
    _keys(embedding, {"backend", "model", "batching", "outputs", "inputs"}, "embedding")

    backend = embedding.get("backend", "prott5")
    if backend != "prott5":
        raise ConfigError(f"unsupported embedding backend: {backend}")
    model = _mapping(embedding.get("model", {}), "embedding.model")
    _keys(model, {"name", "cache"}, "embedding.model")
    model_name = model.get("name", DEFAULT_MODEL)
    if not isinstance(model_name, str) or not model_name.strip():
        raise ConfigError("embedding.model.name must be non-empty")
    model_cache = None
    if model.get("cache") is not None:
        model_cache = _resolve_path(model["cache"], config_path, "embedding.model.cache")
        if model_cache.exists() and not model_cache.is_dir():
            raise ConfigError(f"embedding.model.cache is not a directory: {model_cache}")

    batching = _mapping(embedding.get("batching", {}), "embedding.batching")
    _keys(batching, {"batch_size", "max_batch_residues"}, "embedding.batching")
    batch_size = batching.get("batch_size", 4)
    max_residues = batching.get("max_batch_residues", 4000)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ConfigError("embedding.batching.batch_size must be at least 1")
    if isinstance(max_residues, bool) or not isinstance(max_residues, int) or max_residues < 1:
        raise ConfigError("embedding.batching.max_batch_residues must be at least 1")

    outputs = _mapping(embedding.get("outputs", {}), "embedding.outputs")
    _keys(outputs, {"per_protein", "per_residue"}, "embedding.outputs")
    if outputs.get("per_protein", True) is not True:
        raise ConfigError("embedding.outputs.per_protein must be true")
    per_residue = outputs.get("per_residue", True)
    if not isinstance(per_residue, bool):
        raise ConfigError("embedding.outputs.per_residue must be boolean")

    inputs = _mapping(embedding.get("inputs"), "embedding.inputs")
    if not inputs:
        raise ConfigError("embedding.inputs must be a non-empty mapping")
    datasets: list[DatasetConfig] = []
    output_paths: dict[Path, str] = {}
    for name, raw in inputs.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("embedding.inputs dataset names must be non-empty strings")
        item = _mapping(raw, f"embedding.inputs.{name}")
        _keys(item, {"fasta", "output_dir"}, f"embedding.inputs.{name}")
        if "fasta" not in item or "output_dir" not in item:
            raise ConfigError(f"embedding.inputs.{name} requires fasta and output_dir")
        fasta = _resolve_path(item["fasta"], config_path, f"embedding.inputs.{name}.fasta")
        output_dir = _resolve_path(item["output_dir"], config_path, f"embedding.inputs.{name}.output_dir")
        if not fasta.is_file():
            raise FileNotFoundError(f"Input FASTA does not exist: {fasta}")
        if output_dir in output_paths:
            raise ConfigError(
                f"duplicate output_dir for datasets {output_paths[output_dir]} and {name}: {output_dir}"
            )
        output_paths[output_dir] = name
        datasets.append(DatasetConfig(name, fasta, output_dir))

    execution = _mapping(root.get("execution", {}), "execution")
    _keys(execution, {"resume", "overwrite"}, "execution")
    resume, overwrite = execution.get("resume", False), execution.get("overwrite", False)
    if not isinstance(resume, bool) or not isinstance(overwrite, bool):
        raise ConfigError("execution.resume and execution.overwrite must be boolean")
    if resume and overwrite:
        raise ConfigError("execution.resume and execution.overwrite are mutually exclusive")
    logging_config = _mapping(root.get("logging", {}), "logging")
    _keys(logging_config, {"level"}, "logging")
    level = logging_config.get("level", "INFO")
    if not isinstance(level, str) or level.upper() not in logging._nameToLevel:
        raise ConfigError(f"invalid logging.level: {level}")
    return RunConfig(
        backend, model_name, model_cache, batch_size, max_residues,
        per_residue, tuple(datasets), resume, overwrite, level.upper(),
    )


def load_fasta(path: Path) -> list[ProteinRecord]:
    """Parse FASTA in order, using the first header token as protein ID."""
    records: list[ProteinRecord] = []
    seen: set[str] = set()
    header: str | None = None
    parts: list[str] = []

    def finish() -> None:
        if header is None:
            return
        protein_id = header.split(maxsplit=1)[0]
        sequence = "".join(parts)
        if protein_id in seen:
            raise ValueError(f"Duplicate FASTA protein ID: {protein_id}")
        if not sequence:
            raise ValueError(f"FASTA record has an empty sequence: {protein_id}")
        seen.add(protein_id)
        records.append(ProteinRecord(protein_id, header, sequence))

    with path.open(encoding="utf-8") as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                finish()
                header, parts = line[1:].strip(), []
                if not header:
                    raise ValueError(f"{path}:{number}: empty FASTA header")
            elif header is None:
                raise ValueError(f"{path}:{number}: sequence occurs before a header")
            else:
                parts.append("".join(line.split()))
    finish()
    if not records:
        raise ValueError(f"Input FASTA contains no protein records: {path}")
    return records


def preprocess_sequence(sequence: str) -> str:
    """Apply exact ProtT5 normalization and residue spacing."""
    return " ".join(RARE_AMINO_ACIDS.sub("X", sequence.upper()))


def create_batches(records: Sequence[ProteinRecord], batch_size: int,
                   max_batch_residues: int) -> Iterator[list[ProteinRecord]]:
    """Batch in input order without ever truncating an oversized protein."""
    batch: list[ProteinRecord] = []
    residues = 0
    for record in records:
        if batch and (len(batch) >= batch_size or residues + record.sequence_length > max_batch_residues):
            yield batch
            batch, residues = [], 0
        batch.append(record)
        residues += record.sequence_length
    if batch:
        yield batch


def require_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Run on a GPU node with a GPU allocation.")
    device = torch.device("cuda")
    LOGGER.info("GPU detected: %s; CUDA runtime=%s", torch.cuda.get_device_name(device), torch.version.cuda)
    return device


def load_tokenizer_and_model(config: RunConfig, device: torch.device) -> tuple[Any, Any]:
    """Load the configured ProtT5 tokenizer and encoder exactly once."""
    cache = str(config.model_cache) if config.model_cache else None
    LOGGER.info("Loading ProtT5 tokenizer and encoder once: %s", config.model_name)
    tokenizer = T5Tokenizer.from_pretrained(config.model_name, cache_dir=cache, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(config.model_name, cache_dir=cache)
    model.to(device)
    model.eval()
    LOGGER.info("ProtT5 model loaded on %s", device)
    return tokenizer, model


def embed_batch(records: Sequence[ProteinRecord], tokenizer: Any, model: Any,
                device: torch.device, keep_per_residue: bool = True) -> list[EmbeddingResult]:
    """Embed a batch without truncation and exclude EOS/padding from pooling."""
    if not records:
        raise ValueError("Cannot embed an empty batch")
    encoded = tokenizer.batch_encode_plus(
        [preprocess_sequence(record.sequence) for record in records],
        add_special_tokens=True, padding="longest", return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    if hidden.shape[-1] != EMBEDDING_DIMENSION:
        raise RuntimeError(f"Unexpected ProtT5 embedding width: {hidden.shape[-1]}")
    results: list[EmbeddingResult] = []
    for index, record in enumerate(records):
        active = int(attention_mask[index].sum().item())
        if active != record.sequence_length + 1:
            raise ValueError(f"Token count mismatch for {record.protein_id}: {active} active tokens for {record.sequence_length} residues")
        residue_tensor = hidden[index, :record.sequence_length]
        if tuple(residue_tensor.shape) != (record.sequence_length, EMBEDDING_DIMENSION):
            raise RuntimeError(f"Invalid residue embedding shape for {record.protein_id}: {tuple(residue_tensor.shape)}")
        if keep_per_residue:
            residues = residue_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
            pooled = residues.mean(axis=0, dtype=np.float32)
        else:
            # Pool on-device so pooled-only runs never materialize an L x 1024
            # CPU array merely to discard it.
            residues = None
            pooled = residue_tensor.mean(dim=0, dtype=torch.float32).detach().cpu().numpy().astype(np.float32, copy=False)
        results.append(EmbeddingResult(record, pooled, residues))
    return results


def residue_dataset_name(protein_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", protein_id).strip("_") or "protein"
    digest = hashlib.sha256(protein_id.encode()).hexdigest()[:12]
    return f"proteins/{safe}__{digest}"


def read_metadata(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != METADATA_COLUMNS:
            raise ValueError(f"Incompatible metadata header: {path}")
        rows = list(reader)
    for index, row in enumerate(rows):
        if int(row["protein_index"]) != index:
            raise ValueError(f"Non-contiguous protein_index in {path}")
    return rows


class EmbeddingStore:
    """Transactional per-dataset HDF5 store using metadata as commit log."""

    def __init__(self, dataset: DatasetConfig, model_name: str,
                 per_residue: bool, resume: bool) -> None:
        self.dataset, self.model_name, self.per_residue = dataset, model_name, per_residue
        self.metadata_path = dataset.output_dir / "metadata.tsv"
        self.protein_path = dataset.output_dir / "per_protein_embeddings.h5"
        self.residue_path = dataset.output_dir / "per_residue_embeddings.h5"
        expected = [self.metadata_path, self.protein_path]
        if per_residue:
            expected.append(self.residue_path)
        if any(path.exists() for path in expected) and not resume:
            raise FileExistsError(f"Embedding outputs already exist in {dataset.output_dir}; enable resume or overwrite")
        self.rows = read_metadata(self.metadata_path) if resume else []
        self.protein_file = h5py.File(self.protein_path, "a")
        self.residue_file = h5py.File(self.residue_path, "a") if per_residue else None
        self._repair()
        self.metadata_handle = self.metadata_path.open("a" if self.rows else "w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.metadata_handle, fieldnames=METADATA_COLUMNS, delimiter="\t", lineterminator="\n")
        if not self.rows:
            self.writer.writeheader()
            self.metadata_handle.flush()

    def _repair(self) -> None:
        strings = h5py.string_dtype(encoding="utf-8")
        if "embeddings" not in self.protein_file:
            self.protein_file.create_dataset("embeddings", shape=(0, EMBEDDING_DIMENSION), maxshape=(None, EMBEDDING_DIMENSION), dtype=np.float32, chunks=(1, EMBEDDING_DIMENSION))
        if "protein_ids" not in self.protein_file:
            self.protein_file.create_dataset("protein_ids", shape=(0,), maxshape=(None,), dtype=strings, chunks=True)
        embeddings, ids = self.protein_file["embeddings"], self.protein_file["protein_ids"]
        count = len(self.rows)
        if embeddings.shape[1:] != (EMBEDDING_DIMENSION,) or embeddings.shape[0] < count or ids.shape[0] < count:
            raise ValueError("Pooled HDF5 is inconsistent with metadata.tsv")
        embeddings.resize((count, EMBEDDING_DIMENSION)); ids.resize((count,))
        if self.residue_file is not None:
            group = self.residue_file.require_group("proteins")
            committed = {row["residue_dataset"] for row in self.rows}
            for name in list(group):
                if f"proteins/{name}" not in committed:
                    del group[name]
        for index, row in enumerate(self.rows):
            stored_id = ids[index].decode() if isinstance(ids[index], bytes) else ids[index]
            if stored_id != row["protein_id"] or row["dataset_name"] != self.dataset.dataset_name:
                raise ValueError("Stored IDs or dataset_name disagree with metadata.tsv")
            if bool(row["residue_dataset"]) != self.per_residue:
                raise ValueError(
                    "Cannot resume with a different per_residue setting"
                )
            if self.residue_file is not None:
                path = row["residue_dataset"]
                if not path or path not in self.residue_file:
                    raise ValueError(f"Missing committed residue dataset: {path}")
                expected = (int(row["sequence_length"]), EMBEDDING_DIMENSION)
                if self.residue_file[path].shape != expected:
                    raise ValueError(
                        f"Invalid shape for committed residue dataset: {path}"
                    )
        self.protein_file.flush()
        if self.residue_file is not None:
            self.residue_file.flush()

    @property
    def completed_ids(self) -> set[str]:
        return {row["protein_id"] for row in self.rows}

    def validate_resume(self, records: Sequence[ProteinRecord]) -> None:
        by_id = {record.protein_id: record for record in records}
        for row in self.rows:
            record = by_id.get(row["protein_id"])
            if record is None or row["original_header"] != record.original_header or row["sequence_length"] != str(record.sequence_length) or row["input_fasta"] != str(self.dataset.fasta):
                raise ValueError(f"Input changed for resumed protein {row['protein_id']}")
            if self.residue_file is not None:
                sequence = self.residue_file[row["residue_dataset"]].attrs.get("original_sequence")
                if sequence is not None and sequence != record.sequence:
                    raise ValueError(f"Input sequence changed for {record.protein_id}")

    def append(self, result: EmbeddingResult) -> None:
        record, index = result.record, len(self.rows)
        if record.protein_id in self.completed_ids or result.pooled.shape != (EMBEDDING_DIMENSION,):
            raise ValueError(f"Invalid or duplicate protein: {record.protein_id}")
        residue_path = ""
        if self.residue_file is not None:
            if result.per_residue is None or result.per_residue.shape != (record.sequence_length, EMBEDDING_DIMENSION):
                raise ValueError(f"Invalid per-residue shape for {record.protein_id}")
            residue_path = residue_dataset_name(record.protein_id)
            dataset = self.residue_file.create_dataset(residue_path, data=result.per_residue, dtype=np.float32, chunks=True)
            for key, value in {"protein_id": record.protein_id, "original_header": record.original_header, "original_sequence": record.sequence, "sequence_length": record.sequence_length, "model_name": self.model_name}.items():
                dataset.attrs[key] = value
        embeddings, ids = self.protein_file["embeddings"], self.protein_file["protein_ids"]
        embeddings.resize((index + 1, EMBEDDING_DIMENSION)); ids.resize((index + 1,))
        embeddings[index], ids[index] = result.pooled, record.protein_id
        self.protein_file.flush()
        if self.residue_file is not None:
            self.residue_file.flush()
        row = {"dataset_name": self.dataset.dataset_name, "protein_id": record.protein_id, "original_header": record.original_header, "sequence_length": record.sequence_length, "input_fasta": str(self.dataset.fasta), "residue_dataset": residue_path, "protein_index": index}
        self.writer.writerow(row); self.metadata_handle.flush()
        self.rows.append({key: str(value) for key, value in row.items()})

    def verify(self) -> None:
        if self.protein_file["embeddings"].shape != (len(self.rows), EMBEDDING_DIMENSION) or self.protein_file["protein_ids"].shape != (len(self.rows),):
            raise ValueError("Final pooled HDF5 is inconsistent")
        if self.residue_file is not None:
            for row in self.rows:
                if row["residue_dataset"] not in self.residue_file:
                    raise ValueError(
                        f"Unreadable residue dataset: {row['residue_dataset']}"
                    )

    def close(self) -> None:
        self.metadata_handle.close(); self.protein_file.close()
        if self.residue_file is not None:
            self.residue_file.close()

    def __enter__(self) -> "EmbeddingStore": return self
    def __exit__(self, *_: Any) -> None: self.close()


def prepare_outputs(config: RunConfig) -> None:
    """Create output directories and remove only stage-owned files."""
    if config.model_cache is not None:
        config.model_cache.mkdir(parents=True, exist_ok=True)
    input_fastas = {dataset.fasta for dataset in config.datasets}
    for dataset in config.datasets:
        for filename in OUTPUT_FILES:
            if dataset.output_dir / filename in input_fastas:
                raise ConfigError(
                    f"configured input FASTA collides with an embedding output: "
                    f"{dataset.output_dir / filename}"
                )
        dataset.output_dir.mkdir(parents=True, exist_ok=True)
        if config.overwrite:
            for filename in OUTPUT_FILES:
                path = dataset.output_dir / filename
                if path.is_file():
                    path.unlink()
        elif not config.resume:
            existing = [name for name in OUTPUT_FILES if (dataset.output_dir / name).exists()]
            if existing:
                raise FileExistsError(
                    f"Embedding outputs already exist in {dataset.output_dir}: "
                    f"{', '.join(existing)}; enable resume or overwrite"
                )


def configure_logging(config: RunConfig) -> None:
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    handlers += [logging.FileHandler(item.output_dir / "embedding.log", encoding="utf-8") for item in config.datasets]
    LOGGER.handlers.clear(); LOGGER.propagate = False; LOGGER.setLevel(config.log_level)
    for handler in handlers:
        handler.setFormatter(formatter); LOGGER.addHandler(handler)


def write_run_config(config: RunConfig, dataset: DatasetConfig, protein_count: int,
                     completed_count: int, device: torch.device, started: str,
                     elapsed: float | None, status: str) -> None:
    payload = {
        "dataset_name": dataset.dataset_name, "input_fasta": str(dataset.fasta),
        "output_dir": str(dataset.output_dir), "backend": config.backend,
        "model_name": config.model_name, "model_cache": str(config.model_cache) if config.model_cache else None,
        "embedding_dimension": EMBEDDING_DIMENSION, "batch_size": config.batch_size,
        "max_batch_residues": config.max_batch_residues, "per_protein": True,
        "per_residue": config.per_residue, "resume": config.resume, "overwrite": config.overwrite,
        "protein_count": protein_count, "completed_count": completed_count,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
        "started_utc": started, "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed, "status": status,
    }
    destination = dataset.output_dir / "run_config.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def process_dataset(config: RunConfig, dataset: DatasetConfig, records: Sequence[ProteinRecord],
                    tokenizer: Any, model: Any, device: torch.device) -> None:
    """Process one dataset without writing into any other dataset directory."""
    start, started = time.monotonic(), datetime.now(timezone.utc).isoformat()
    LOGGER.info("[%s] loaded %d proteins from %s", dataset.dataset_name, len(records), dataset.fasta)
    try:
        with EmbeddingStore(dataset, config.model_name, config.per_residue, config.resume) as store:
            store.validate_resume(records)
            pending = [record for record in records if record.protein_id not in store.completed_ids]
            write_run_config(config, dataset, len(records), len(store.rows), device, started, None, "running")
            for batch in create_batches(pending, config.batch_size, config.max_batch_residues):
                for result in embed_batch(batch, tokenizer, model, device, config.per_residue):
                    store.append(result)
                LOGGER.info("[%s] %d/%d proteins", dataset.dataset_name, len(store.rows), len(records))
            store.verify()
            write_run_config(config, dataset, len(records), len(store.rows), device, started, time.monotonic() - start, "complete")
    except Exception:
        # Existing committed metadata remains the authoritative resume point.
        completed = len(read_metadata(dataset.output_dir / "metadata.tsv"))
        write_run_config(
            config, dataset, len(records), completed, device, started,
            time.monotonic() - start, "failed",
        )
        LOGGER.exception("[%s] dataset failed", dataset.dataset_name)
        raise


def run(config: RunConfig) -> None:
    """Validate FASTAs, load ProtT5 once, and process datasets in YAML order."""
    # Parse every FASTA before allocating GPU/model memory.
    records = [(dataset, load_fasta(dataset.fasta)) for dataset in config.datasets]
    prepare_outputs(config)
    configure_logging(config)
    device = require_cuda_device()
    tokenizer, model = load_tokenizer_and_model(config, device)
    for dataset, dataset_records in records:
        process_dataset(config, dataset, dataset_records, tokenizer, model, device)


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate YAML-configured protein embeddings.")
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        config = load_config(parse_cli(argv).config)
        run(config)
    except Exception:
        logging.basicConfig(level=logging.ERROR, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        LOGGER.exception("Embedding stage failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
