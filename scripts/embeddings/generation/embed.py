#!/usr/bin/env python3
"""YAML-driven protein embedding stage with independent dataset outputs.

The ``prott5`` and ``esmc`` backends share one transactional output format.
The selected model and tokenizer are loaded once, then every named
``embedding.inputs`` FASTA is processed independently.
Each output directory owns its pooled HDF5 matrix, optional residue HDF5 file,
metadata commit log, run provenance, and log.  Resume and overwrite therefore
operate independently per dataset.

ProtT5 preprocessing is unchanged: uppercase; replace U/Z/O/B with X; insert
spaces; add EOS; pad to the longest batch member; never truncate; discard EOS
and padding; and mean-pool only the L residue states. ESM-C uses its native
CLS/residue/EOS tokens, discards both special tokens and padding, and saves a
configurable hidden layer (the final transformer layer, 80, by default).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
import yaml
from transformers import T5EncoderModel, T5Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.embeddings.generation.configuration import resolve_generation

DEFAULT_MODEL = "Rostlab/prot_t5_xl_uniref50"
DEFAULT_ESMC_MODEL = "biohub/ESMC-6B"
PROTT5_DIMENSION = 1024
ESMC_DIMENSION = 2560
# Keep the historical name for API compatibility with tests and callers that
# construct the ProtT5 store directly.
EMBEDDING_DIMENSION = PROTT5_DIMENSION
ESMC_MAX_RESIDUES = 2046  # 2048-token context minus <cls> and <eos>.
RARE_AMINO_ACIDS = re.compile(r"[UZOB]")
LOGGER = logging.getLogger("embeddings")
OUTPUT_FILES = (
    "per_protein_embeddings.h5", "per_residue_embeddings.h5", "metadata.tsv",
    "run_config.json", "embedding.log",
    "sequences.faa", "slice_manifest.tsv", "slice_exclusions.tsv", "slicing_provenance.json",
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
    reference: bool = False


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
    hd_annotation_dir: Path | None = None
    model_checkpoint: Path | None = None
    embedding_layer: int | None = None
    precision: str = "float32"
    attention: str = "default"
    embedding_dimension: int = EMBEDDING_DIMENSION

    @property
    def model_signature(self) -> str:
        """Identity that must remain constant within a resumable output."""
        layer = "final" if self.embedding_layer is None else str(self.embedding_layer)
        source = str(self.model_checkpoint) if self.model_checkpoint else self.model_name
        return (
            f"{self.backend}:{source}:layer={layer}:precision={self.precision}:"
            f"attention={self.attention}"
        )


@dataclass(frozen=True)
class EmbeddingResult:
    """Float32 output for one protein; residues are optional."""

    record: ProteinRecord
    pooled: np.ndarray
    per_residue: np.ndarray | None
    provenance: dict[str, Any] | None = None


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
    try:
        root = resolve_generation(root)
    except (ValueError, KeyError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    _keys(root, {"embedding", "execution", "logging"}, "config")
    embedding = _mapping(root.get("embedding"), "embedding")
    _keys(embedding, {"model", "batching", "outputs", "inputs", "slicing"}, "embedding")

    model = _mapping(embedding.get("model", {}), "embedding.model")
    _keys(
        model,
        {"backend", "name", "cache", "checkpoint", "layer", "precision", "attention", "cache_name"},
        "embedding.model",
    )
    backend = model.get("backend", "prott5")
    if not isinstance(backend, str) or backend.lower() not in {"prott5", "esmc"}:
        raise ConfigError("embedding.model.backend must be prott5 or esmc")
    backend = backend.lower()
    model_name = model.get(
        "name", DEFAULT_MODEL if backend == "prott5" else DEFAULT_ESMC_MODEL
    )
    if not isinstance(model_name, str) or not model_name.strip():
        raise ConfigError("embedding.model.name must be non-empty")
    model_cache = None
    if model.get("cache") is not None:
        model_cache = _resolve_path(model["cache"], config_path, "embedding.model.cache")
        if model_cache.exists() and not model_cache.is_dir():
            raise ConfigError(f"embedding.model.cache is not a directory: {model_cache}")
    model_checkpoint = None
    embedding_layer = None
    precision = "float32"
    attention = "default"
    embedding_dimension = PROTT5_DIMENSION
    if backend == "prott5":
        incompatible = sorted(set(model) & {"checkpoint", "layer", "precision", "attention"})
        if incompatible:
            raise ConfigError(
                "ProtT5 does not accept ESM-C model options: " + ", ".join(incompatible)
            )
    else:
        embedding_dimension = ESMC_DIMENSION
        embedding_layer = model.get("layer", 80)
        if (
            isinstance(embedding_layer, bool)
            or not isinstance(embedding_layer, int)
            or not 0 <= embedding_layer <= 80
        ):
            raise ConfigError("embedding.model.layer must be an integer from 0 to 80")
        precision = model.get("precision", "bfloat16")
        if precision not in {"bfloat16", "float32"}:
            raise ConfigError("embedding.model.precision must be bfloat16 or float32")
        attention = model.get("attention", "sdpa")
        if attention not in {"sdpa", "flash_attention_2"}:
            raise ConfigError(
                "embedding.model.attention must be sdpa or flash_attention_2"
            )
        if attention == "flash_attention_2" and precision != "bfloat16":
            raise ConfigError(
                "embedding.model.attention=flash_attention_2 requires bfloat16"
            )
        if model.get("checkpoint") is not None:
            model_checkpoint = _resolve_path(
                model["checkpoint"], config_path, "embedding.model.checkpoint"
            )
            if not model_checkpoint.is_dir():
                raise FileNotFoundError(
                    f"Local ESM-C checkpoint directory not found: {model_checkpoint}"
                )
            config_file = model_checkpoint / "config.json"
            if not config_file.is_file():
                raise FileNotFoundError(f"Local model config missing: {config_file}")
            if not any(
                (model_checkpoint / filename).is_file()
                for filename in ("model.safetensors", "model.safetensors.index.json")
            ):
                raise FileNotFoundError(
                    f"No safetensors checkpoint found in {model_checkpoint}"
                )

    batching = _mapping(embedding.get("batching", {}), "embedding.batching")
    _keys(batching, {"batch_size", "max_batch_residues"}, "embedding.batching")
    batch_size = batching.get("batch_size", 4)
    max_residues = batching.get("max_batch_residues", 4000)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ConfigError("embedding.batching.batch_size must be at least 1")
    if isinstance(max_residues, bool) or not isinstance(max_residues, int) or max_residues < 1:
        raise ConfigError("embedding.batching.max_batch_residues must be at least 1")

    outputs = _mapping(embedding.get("outputs", {}), "embedding.outputs")
    _keys(outputs, {"per_residue"}, "embedding.outputs")
    per_residue = outputs.get("per_residue", True)
    if not isinstance(per_residue, bool):
        raise ConfigError("embedding.outputs.per_residue must be boolean")
    annotation_dir = None
    if "slicing" in embedding:
        slicing = _mapping(embedding["slicing"], "embedding.slicing")
        _keys(slicing, {"hd_annotation_dir"}, "embedding.slicing")
        annotation_dir = _resolve_path(slicing.get("hd_annotation_dir"), config_path,
                                       "embedding.slicing.hd_annotation_dir")
        if not per_residue:
            raise ConfigError("Full-context slicing requires outputs.per_residue: true")
        for relative in ("summary/protein_annotations.tsv", "intermediate/combined_proteins.fasta"):
            if not (annotation_dir / relative).is_file():
                raise FileNotFoundError(f"Required HD annotation output missing: {annotation_dir / relative}")

    inputs = _mapping(embedding.get("inputs"), "embedding.inputs")
    if not inputs:
        raise ConfigError("embedding.inputs must be a non-empty mapping")
    datasets: list[DatasetConfig] = []
    output_paths: dict[Path, str] = {}
    for name, raw in inputs.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("embedding.inputs dataset names must be non-empty strings")
        item = _mapping(raw, f"embedding.inputs.{name}")
        _keys(item, {"fasta", "output_dir", "reference"}, f"embedding.inputs.{name}")
        reference = item.get("reference", False)
        if not isinstance(reference, bool):
            raise ConfigError(f"embedding.inputs.{name}.reference must be boolean")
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
        datasets.append(DatasetConfig(name, fasta, output_dir, reference))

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
        backend=backend,
        model_name=model_name,
        model_cache=model_cache,
        batch_size=batch_size,
        max_batch_residues=max_residues,
        per_residue=per_residue,
        datasets=tuple(datasets),
        resume=resume,
        overwrite=overwrite,
        log_level=level.upper(),
        hd_annotation_dir=annotation_dir,
        model_checkpoint=model_checkpoint,
        embedding_layer=embedding_layer,
        precision=precision,
        attention=attention,
        embedding_dimension=embedding_dimension,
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


def _esmc_dtype(config: RunConfig) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[config.precision]


def _validate_esmc_device(config: RunConfig, device: torch.device) -> None:
    """Reject accelerators that cannot safely hold the selected 6B runtime."""
    properties = torch.cuda.get_device_properties(device)
    memory_gib = properties.total_memory / 1024**3
    minimum_gib = 30 if config.precision == "bfloat16" else 48
    if memory_gib < minimum_gib:
        raise RuntimeError(
            f"ESM-C 6B {config.precision} requires at least {minimum_gib} GiB GPU "
            f"memory for this pipeline; {properties.name} exposes {memory_gib:.1f} GiB"
        )
    if config.precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            f"{properties.name} does not provide native bfloat16 support; use an "
            "A100/H100-class GPU for ESM-C 6B"
        )


def _load_frozen_esmc_from_esmfold2(
    checkpoint: Path,
    device: torch.device,
    dtype: torch.dtype,
    attention: str,
) -> Any:
    """Load only the frozen ESM-C backbone bundled in an ESMFold2 checkpoint.

    ESMFold2 stores the public ESM-C projection layout below ``esmc.*``.  This
    loader reads only those tensors, converts them to the installed encoder's
    native fused layout, and never constructs the folding trunk or heads.
    Casting each tensor while it is read also bounds host memory during the
    projection fusion step.
    """
    from accelerate import init_empty_weights
    from esm.models.esmc.checkpoint_layout import published_to_native
    from esm.models.esmc.config import EsmcConfig
    from esm.models.esmc.model import EsmcModel
    from safetensors import safe_open

    raw_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "esmfold2" or not isinstance(
        raw_config.get("esmc_config"), dict
    ):
        raise ValueError(
            f"Expected an ESMFold2 checkpoint with a bundled esmc_config: {checkpoint}"
        )
    esmc_config = EsmcConfig.from_dict(raw_config["esmc_config"])
    esmc_config.attn_implementation = attention
    if esmc_config.hidden_size != ESMC_DIMENSION or esmc_config.num_hidden_layers != 80:
        raise ValueError(
            "Bundled backbone is not ESM-C 6B: "
            f"hidden_size={esmc_config.hidden_size}, layers={esmc_config.num_hidden_layers}"
        )

    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            "Selective ESMFold2 reuse requires model.safetensors.index.json"
        )
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"Invalid safetensors index: {index_path}")
    esmc_keys = {key for key in weight_map if key.startswith("esmc.")}
    if not esmc_keys:
        raise ValueError(f"No esmc.* tensors found in {index_path}")

    LOGGER.info(
        "Reusing %d frozen ESM-C tensors from ESMFold2; folding modules are not loaded",
        len(esmc_keys),
    )
    published: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for key in sorted(esmc_keys):
        by_shard.setdefault(str(weight_map[key]), []).append(key)
    for shard, keys in sorted(by_shard.items()):
        shard_path = checkpoint / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint shard: {shard_path}")
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            missing = sorted(set(keys) - set(handle.keys()))
            if missing:
                raise ValueError(f"Safetensors index disagrees with {shard_path}: {missing[:5]}")
            for key in keys:
                # ``published_to_native`` expects a standalone ESM-C state
                # dictionary, not the host checkpoint's ``esmc.`` prefix.
                published[key.removeprefix("esmc.")] = handle.get_tensor(key).to(dtype=dtype)

    native = published_to_native(published)
    del published
    # The installed ESM-C implementation chooses CUDA-only fused modules when
    # it is constructed, not when it is moved later. ``init_empty_weights``
    # keeps this allocation-free while the CUDA default selects the requested
    # FlashAttention implementation.
    with torch.device(device):
        with init_empty_weights():
            model = EsmcModel(esmc_config)
    expected = set(model.state_dict())
    observed = set(native)
    if observed != expected:
        raise RuntimeError(
            "Incomplete ESM-C backbone conversion: "
            f"missing={sorted(expected - observed)[:10]}, "
            f"unexpected={sorted(observed - expected)[:10]}"
        )
    model.load_state_dict(native, strict=True, assign=True)
    del native
    model.to(device=device, dtype=dtype)
    model.eval()
    if attention == "flash_attention_2" and not model._use_flash_attn:
        raise RuntimeError(
            "flash_attention_2 was requested but the installed ESM runtime could not enable it"
        )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    LOGGER.info(
        "Loaded frozen ESM-C encoder only: %.3fB parameters, dtype=%s, attention=%s",
        parameters / 1e9,
        dtype,
        attention,
    )
    return model


def load_tokenizer_and_model(config: RunConfig, device: torch.device) -> tuple[Any, Any]:
    """Load the configured tokenizer and sequence encoder exactly once."""
    cache = str(config.model_cache) if config.model_cache else None
    if config.backend == "prott5":
        LOGGER.info("Loading ProtT5 tokenizer and encoder once: %s", config.model_name)
        tokenizer = T5Tokenizer.from_pretrained(
            config.model_name, cache_dir=cache, do_lower_case=False
        )
        model = T5EncoderModel.from_pretrained(config.model_name, cache_dir=cache)
        model.to(device)
        model.eval()
        LOGGER.info("ProtT5 model loaded on %s", device)
        return tokenizer, model

    _validate_esmc_device(config, device)
    from esm.models.esmc.model import EsmcModel
    from esm.models.esmc.tokenizer import EsmcTokenizer

    dtype = _esmc_dtype(config)
    if config.model_checkpoint is not None:
        checkpoint_config = json.loads(
            (config.model_checkpoint / "config.json").read_text(encoding="utf-8")
        )
        if checkpoint_config.get("model_type") == "esmfold2":
            model = _load_frozen_esmc_from_esmfold2(
                config.model_checkpoint, device, dtype, config.attention
            )
        elif checkpoint_config.get("model_type") == "esmc":
            model = EsmcModel.from_pretrained(
                config.model_checkpoint,
                device=device,
                dtype=dtype,
                attn_implementation=config.attention,
            )
        else:
            raise ValueError(
                f"Unsupported local model_type in {config.model_checkpoint / 'config.json'}"
            )
    else:
        LOGGER.info("Loading standalone ESM-C encoder once: %s", config.model_name)
        model = EsmcModel.from_pretrained(
            config.model_name,
            device=device,
            dtype=dtype,
            attn_implementation=config.attention,
            cache_dir=cache,
        )
    tokenizer = (
        EsmcTokenizer.from_pretrained(
            config.model_checkpoint, local_files_only=True
        )
        if config.model_checkpoint is not None
        else EsmcTokenizer.from_pretrained(config.model_name, cache_dir=cache)
    )
    return tokenizer, model


def _embed_prott5_batch(records: Sequence[ProteinRecord], tokenizer: Any, model: Any,
                        device: torch.device,
                        keep_per_residue: bool = True) -> list[EmbeddingResult]:
    """Embed a ProtT5 batch and exclude EOS/padding from pooling."""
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


def _embed_esmc_batch(
    records: Sequence[ProteinRecord],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    layer: int,
    keep_per_residue: bool = True,
) -> list[EmbeddingResult]:
    """Embed with ESM-C and exclude CLS, EOS, and padding from pooling."""
    if not records:
        raise ValueError("Cannot embed an empty batch")
    encoded = tokenizer(
        [record.sequence.upper() for record in records],
        add_special_tokens=True,
        padding=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            compute_sae=False,
        )
    states = output.hidden_states
    if states is None or len(states) != 81:
        raise RuntimeError("ESM-C 6B did not return its expected 81 representation levels")
    hidden = states[layer]
    if hidden.shape[-1] != ESMC_DIMENSION:
        raise RuntimeError(f"Unexpected ESM-C embedding width: {hidden.shape[-1]}")
    results: list[EmbeddingResult] = []
    for index, record in enumerate(records):
        active = int(attention_mask[index].sum().item())
        if active != record.sequence_length + 2:
            raise ValueError(
                f"Token count mismatch for {record.protein_id}: {active} active "
                f"tokens for {record.sequence_length} residues"
            )
        residue_tensor = hidden[index, 1:record.sequence_length + 1]
        if tuple(residue_tensor.shape) != (record.sequence_length, ESMC_DIMENSION):
            raise RuntimeError(
                f"Invalid residue embedding shape for {record.protein_id}: "
                f"{tuple(residue_tensor.shape)}"
            )
        if keep_per_residue:
            residues = residue_tensor.float().cpu().numpy().astype(np.float32, copy=False)
            pooled = residues.mean(axis=0, dtype=np.float32)
        else:
            residues = None
            pooled = (
                residue_tensor.mean(dim=0, dtype=torch.float32)
                .cpu().numpy().astype(np.float32, copy=False)
            )
        results.append(EmbeddingResult(record, pooled, residues))
    return results


def embed_batch(
    records: Sequence[ProteinRecord],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    keep_per_residue: bool = True,
    config: RunConfig | None = None,
) -> list[EmbeddingResult]:
    """Dispatch one batch while preserving the historical ProtT5 API."""
    if config is None or config.backend == "prott5":
        return _embed_prott5_batch(records, tokenizer, model, device, keep_per_residue)
    assert config.embedding_layer is not None
    return _embed_esmc_batch(
        records, tokenizer, model, device, config.embedding_layer, keep_per_residue
    )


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
                 per_residue: bool, resume: bool,
                 embedding_dimension: int = EMBEDDING_DIMENSION,
                 backend: str = "prott5", embedding_layer: int | None = None,
                 model_signature: str | None = None) -> None:
        self.dataset, self.model_name, self.per_residue = dataset, model_name, per_residue
        self.embedding_dimension = embedding_dimension
        self.backend = backend
        self.embedding_layer = embedding_layer
        self.model_signature = model_signature or (
            f"{backend}:{model_name}:layer="
            f"{'final' if embedding_layer is None else embedding_layer}"
        )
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
        self._validate_identity()
        self._repair()
        self.metadata_handle = self.metadata_path.open("a" if self.rows else "w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.metadata_handle, fieldnames=METADATA_COLUMNS, delimiter="\t", lineterminator="\n")
        if not self.rows:
            self.writer.writeheader()
            self.metadata_handle.flush()

    def _validate_identity(self) -> None:
        expected = {
            "model_name": self.model_name,
            "backend": self.backend,
            "embedding_dimension": self.embedding_dimension,
            "embedding_layer": -1 if self.embedding_layer is None else self.embedding_layer,
            "model_signature": self.model_signature,
        }
        for handle in (self.protein_file, self.residue_file):
            if handle is None:
                continue
            for key, value in expected.items():
                existing = handle.attrs.get(key)
                if isinstance(existing, bytes):
                    existing = existing.decode("utf-8")
                # Historical ProtT5 stores predate file-level provenance. Their
                # 1024-wide schema and residue model_name checks remain valid.
                if existing is None:
                    handle.attrs[key] = value
                elif existing != value:
                    raise ValueError(
                        f"Cannot resume {self.dataset.output_dir}: HDF5 {key}="
                        f"{existing!r}, requested {value!r}"
                    )

    def _repair(self) -> None:
        strings = h5py.string_dtype(encoding="utf-8")
        if "embeddings" not in self.protein_file:
            self.protein_file.create_dataset(
                "embeddings", shape=(0, self.embedding_dimension),
                maxshape=(None, self.embedding_dimension), dtype=np.float32,
                chunks=(1, self.embedding_dimension),
            )
        if "protein_ids" not in self.protein_file:
            self.protein_file.create_dataset("protein_ids", shape=(0,), maxshape=(None,), dtype=strings, chunks=True)
        embeddings, ids = self.protein_file["embeddings"], self.protein_file["protein_ids"]
        count = len(self.rows)
        if embeddings.shape[1:] != (self.embedding_dimension,) or embeddings.shape[0] < count or ids.shape[0] < count:
            raise ValueError("Pooled HDF5 is inconsistent with metadata.tsv")
        embeddings.resize((count, self.embedding_dimension)); ids.resize((count,))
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
                expected = (int(row["sequence_length"]), self.embedding_dimension)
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
        if record.protein_id in self.completed_ids or result.pooled.shape != (self.embedding_dimension,):
            raise ValueError(f"Invalid or duplicate protein: {record.protein_id}")
        residue_path = ""
        if self.residue_file is not None:
            if result.per_residue is None or result.per_residue.shape != (record.sequence_length, self.embedding_dimension):
                raise ValueError(f"Invalid per-residue shape for {record.protein_id}")
            residue_path = residue_dataset_name(record.protein_id)
            dataset = self.residue_file.create_dataset(residue_path, data=result.per_residue, dtype=np.float32, chunks=True)
            for key, value in {
                "protein_id": record.protein_id,
                "original_header": record.original_header,
                "original_sequence": record.sequence,
                "sequence_length": record.sequence_length,
                "model_name": self.model_name,
                "backend": self.backend,
                "embedding_layer": -1 if self.embedding_layer is None else self.embedding_layer,
                "embedding_dimension": self.embedding_dimension,
                "model_signature": self.model_signature,
            }.items():
                dataset.attrs[key] = value
            for key, value in (result.provenance or {"embedding_context": "full_length", "view": "full_length"}).items():
                dataset.attrs[key] = value
        embeddings, ids = self.protein_file["embeddings"], self.protein_file["protein_ids"]
        embeddings.resize((index + 1, self.embedding_dimension)); ids.resize((index + 1,))
        embeddings[index], ids[index] = result.pooled, record.protein_id
        self.protein_file.flush()
        if self.residue_file is not None:
            self.residue_file.flush()
        row = {"dataset_name": self.dataset.dataset_name, "protein_id": record.protein_id, "original_header": record.original_header, "sequence_length": record.sequence_length, "input_fasta": str(self.dataset.fasta), "residue_dataset": residue_path, "protein_index": index}
        self.writer.writerow(row); self.metadata_handle.flush()
        self.rows.append({key: str(value) for key, value in row.items()})

    def verify(self) -> None:
        if self.protein_file["embeddings"].shape != (len(self.rows), self.embedding_dimension) or self.protein_file["protein_ids"].shape != (len(self.rows),):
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
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    gpu_memory_gib = (
        round(torch.cuda.get_device_properties(device).total_memory / 1024**3, 3)
        if device.type == "cuda" else None
    )
    payload = {
        "dataset_name": dataset.dataset_name, "input_fasta": str(dataset.fasta),
        "output_dir": str(dataset.output_dir), "backend": config.backend,
        "model_name": config.model_name, "model_cache": str(config.model_cache) if config.model_cache else None,
        "model_checkpoint": str(config.model_checkpoint) if config.model_checkpoint else None,
        "model_signature": config.model_signature,
        "embedding_layer": config.embedding_layer,
        "precision": config.precision,
        "attention": config.attention,
        "embedding_dimension": config.embedding_dimension, "batch_size": config.batch_size,
        "max_batch_residues": config.max_batch_residues, "per_protein": True,
        "per_residue": config.per_residue, "resume": config.resume, "overwrite": config.overwrite,
        "embedding_context": "full_length", "view": "full_length",
        "hd_annotation_dir": str(config.hd_annotation_dir) if config.hd_annotation_dir else None,
        "protein_count": protein_count, "completed_count": completed_count,
        "device": str(device), "gpu_name": gpu_name,
        "gpu_memory_gib": gpu_memory_gib,
        "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
        "h5py_version": h5py.__version__,
        "esm_version": (
            importlib.metadata.version("esm") if config.backend == "esmc" else None
        ),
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
        with EmbeddingStore(
            dataset, config.model_name, config.per_residue, config.resume,
            config.embedding_dimension, config.backend, config.embedding_layer,
            config.model_signature,
        ) as store:
            store.validate_resume(records)
            pending = [record for record in records if record.protein_id not in store.completed_ids]
            write_run_config(config, dataset, len(records), len(store.rows), device, started, None, "running")
            for batch in create_batches(pending, config.batch_size, config.max_batch_residues):
                for result in embed_batch(
                    batch, tokenizer, model, device, config.per_residue, config
                ):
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_slice_plans(config: RunConfig, datasets) -> dict:
    """Validate annotation identity and boundaries before output mutation or inference.

    Annotation coordinates are 1-based inclusive. The earliest selected envelope
    start (or alignment start when unavailable) is excluded from the pre-HD view.
    Proteins with no HD or an empty N terminus remain in the full-length output
    and are explicitly reported as excluded from the pre-HD view.
    """
    directory = config.hd_annotation_dir
    source = directory / "summary/protein_annotations.tsv"
    annotated = {r.protein_id: r for r in load_fasta(directory / "intermediate/combined_proteins.fasta")}
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"protein_id", "protein_length", "has_homeodomain", "selected_hd_start", "selected_env_from"}
        if not required <= set(reader.fieldnames or []):
            raise ConfigError(f"HD annotation summary lacks required fields: {source}")
        annotations = {}
        for row in reader:
            if row["protein_id"] in annotations:
                raise ConfigError(f"Ambiguous annotation protein ID: {row['protein_id']}")
            annotations[row["protein_id"]] = row
    plans = {}
    for dataset, records in datasets:
        selected, excluded = [], []
        for record in records:
            identifier = record.protein_id
            row, original = annotations.get(identifier), annotated.get(identifier)
            if row is None or original is None:
                raise ConfigError(f"No HD annotation for {identifier}; annotate this full-length input first")
            if original.sequence.upper() != record.sequence.upper() or int(row["protein_length"]) != record.sequence_length:
                raise ConfigError(f"Stale HD annotation: full-length sequence mismatch for {identifier}")
            has_hd = row["has_homeodomain"].lower()
            if has_hd not in {"true", "false"}:
                raise ConfigError(f"Invalid has_homeodomain for {identifier}")
            if has_hd == "false":
                excluded.append({"protein_id": identifier, "reason": "no_homeodomain"})
                continue
            start = int(row["selected_hd_start"])
            envelope = row["selected_env_from"].strip()
            boundary = min(start, int(envelope)) if envelope else start
            if not 1 <= boundary <= start <= record.sequence_length:
                raise ConfigError(f"Invalid HD boundary for {identifier}: {boundary}, {start}")
            if boundary == 1:
                excluded.append({"protein_id": identifier, "reason": "empty_pre_homeodomain"})
                continue
            selected.append((record, boundary - 1, "selected_env_from" if envelope else "selected_hd_start"))
        if not selected:
            raise ConfigError(f"{dataset.dataset_name}: no nonempty pre-homeodomain slices")
        plans[dataset.dataset_name] = (selected, excluded)
    return plans


def write_sliced_dataset(config: RunConfig, source: DatasetConfig,
                         full_records: Sequence[ProteinRecord], plan) -> None:
    """Derive a standard embedding dataset from committed full-context residue rows."""
    selected, excluded = plan
    directory = source.output_dir / "slices" / "pre_homeodomain"
    sliced = DatasetConfig(source.dataset_name, directory / "sequences.faa", directory, source.reference)
    rows = read_metadata(source.output_dir / "metadata.tsv")
    by_id = {row["protein_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {r.protein_id for r in full_records}:
        raise ValueError(f"Full-length cache is incomplete or has different IDs: {source.output_dir}")
    summary = config.hd_annotation_dir / "summary/protein_annotations.tsv"
    provenance = {
        "view": "pre_homeodomain", "embedding_context": "full_length",
        "pooling": "mean of selected full-context residue vectors",
        "source_fasta": str(source.fasta), "source_fasta_sha256": file_sha256(source.fasta),
        "source_residue_h5": str(source.output_dir / "per_residue_embeddings.h5"),
        "source_metadata_sha256": file_sha256(source.output_dir / "metadata.tsv"),
        "annotation_tsv": str(summary), "annotation_sha256": file_sha256(summary),
        "backend": config.backend, "model_name": config.model_name,
        "model_checkpoint": str(config.model_checkpoint) if config.model_checkpoint else None,
        "model_signature": config.model_signature,
        "embedding_layer": config.embedding_layer,
        "embedding_dimension": config.embedding_dimension,
        "precision": config.precision, "attention": config.attention,
        "coordinate_convention": "1-based inclusive; slice = full_residues[0:end]",
        "boundaries": {record.protein_id: end for record, end, _ in selected},
    }
    provenance_path = directory / "slicing_provenance.json"
    if config.resume and any((directory / name).exists() for name in ("metadata.tsv", "per_protein_embeddings.h5")):
        if not provenance_path.is_file() or json.loads(provenance_path.read_text()) != provenance:
            raise ValueError(f"Cannot resume changed slice definition or source: {directory}")
    with h5py.File(source.output_dir / "per_residue_embeddings.h5", "r") as full:
        # Validate all source rows before replacing any derived output.
        for record in full_records:
            row = by_id[record.protein_id]
            key = row["residue_dataset"]
            if not key or key not in full:
                raise ValueError(f"Full-length residue cache missing: {record.protein_id}")
            node = full[key]
            if (node.shape != (record.sequence_length, config.embedding_dimension)
                    or node.attrs.get("original_sequence") != record.sequence
                    or node.attrs.get("protein_id") != record.protein_id
                    or node.attrs.get("model_name") != config.model_name
                    or node.attrs.get("backend", "prott5") != config.backend
                    or int(node.attrs.get("embedding_layer", -1))
                    != (-1 if config.embedding_layer is None else config.embedding_layer)
                    or node.attrs.get("view", "full_length") != "full_length"
                    or row["input_fasta"] != str(source.fasta)):
                raise ValueError(f"Invalid full-length residue cache for {record.protein_id}")
        prepare_outputs(replace(config, datasets=(replace(sliced, fasta=source.fasta),)))
        sliced.fasta.write_text("".join(
            f">{record.original_header}\n{record.sequence[:end]}\n" for record, end, _ in selected
        ), encoding="utf-8")
        provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        with EmbeddingStore(
            sliced, config.model_name, True, config.resume,
            config.embedding_dimension, config.backend, config.embedding_layer,
            config.model_signature,
        ) as store:
            slice_records = [replace(record, sequence=record.sequence[:end]) for record, end, _ in selected]
            store.validate_resume(slice_records)
            store.protein_file.attrs.update(view="pre_homeodomain", embedding_context="full_length")
            store.residue_file.attrs.update(view="pre_homeodomain", embedding_context="full_length")
            for record, end, boundary_source in selected:
                if record.protein_id in store.completed_ids:
                    continue
                values = np.asarray(full[by_id[record.protein_id]["residue_dataset"]][:end], dtype=np.float32)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite full-length embeddings for {record.protein_id}")
                store.append(EmbeddingResult(
                    replace(record, sequence=record.sequence[:end]), values.mean(axis=0, dtype=np.float32), values,
                    {"view": "pre_homeodomain", "embedding_context": "full_length",
                     "source_start": 1, "source_end": end, "source_sequence_length": record.sequence_length,
                     "source_sequence_sha256": hashlib.sha256(record.sequence.encode()).hexdigest(),
                     "boundary_source": boundary_source},
                ))
            store.verify()
        for filename, columns, values in (
            ("slice_manifest.tsv", ["protein_id", "start", "end", "source_length", "boundary_source"],
             [dict(protein_id=r.protein_id, start=1, end=end, source_length=r.sequence_length, boundary_source=field)
              for r, end, field in selected]),
            ("slice_exclusions.tsv", ["protein_id", "reason"], excluded),
        ):
            with (directory / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(values)
        (directory / "run_config.json").write_text(json.dumps({
            **provenance, "dataset_name": source.dataset_name, "status": "complete",
            "protein_count": len(selected), "excluded_count": len(excluded),
            "inference_performed": False, "per_residue": True, "per_protein": True,
        }, indent=2, sort_keys=True) + "\n")
    LOGGER.info("[%s] extracted %d pre-HD slices; %d excluded", source.dataset_name, len(selected), len(excluded))


def run(config: RunConfig, slices_only: bool = False) -> None:
    """Validate FASTAs, load the selected encoder once, and process in order."""
    # Parse every FASTA before allocating GPU/model memory.
    records = [(dataset, load_fasta(dataset.fasta)) for dataset in config.datasets]
    if config.backend == "esmc":
        too_long = [
            (record.protein_id, record.sequence_length)
            for _, dataset_records in records for record in dataset_records
            if record.sequence_length > ESMC_MAX_RESIDUES
        ]
        if too_long:
            raise ConfigError(
                f"ESM-C accepts at most {ESMC_MAX_RESIDUES} residues after reserving "
                f"CLS/EOS; overlength inputs: {too_long[:10]}"
            )
    plans = prepare_slice_plans(config, records) if config.hd_annotation_dir else {}
    if slices_only and not config.hd_annotation_dir:
        raise ConfigError("--slices-only requires embedding.slicing.hd_annotation_dir")
    if not slices_only:
        prepare_outputs(config)
        configure_logging(config)
        device = require_cuda_device()
        tokenizer, model = load_tokenizer_and_model(config, device)
    else:
        logging.basicConfig(level=config.log_level)
    for dataset, dataset_records in records:
        if not slices_only:
            process_dataset(config, dataset, dataset_records, tokenizer, model, device)
        if config.hd_annotation_dir:
            write_sliced_dataset(config, dataset, dataset_records, plans[dataset.dataset_name])


def select_datasets(config: RunConfig, names: Sequence[str] | None) -> RunConfig:
    """Restrict one invocation to named datasets without changing the shared YAML."""
    if not names:
        return config
    requested = list(dict.fromkeys(names))
    available = {dataset.dataset_name: dataset for dataset in config.datasets}
    unknown = sorted(set(requested) - set(available))
    if unknown:
        raise ConfigError(
            f"unknown dataset selection: {', '.join(unknown)}; "
            f"available: {', '.join(available)}"
        )
    return replace(config, datasets=tuple(available[name] for name in requested))


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate YAML-configured protein embeddings.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--slices-only", action="store_true",
                        help="Extract views from existing full-length residue caches on CPU; never load ProtT5.")
    parser.add_argument(
        "--dataset", action="append",
        help="Process only this named embedding input; repeat to select several.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = parse_cli(argv)
        config = select_datasets(load_config(arguments.config), arguments.dataset)
        run(config, slices_only=arguments.slices_only)
    except Exception:
        logging.basicConfig(level=logging.ERROR, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        LOGGER.exception("Embedding stage failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
