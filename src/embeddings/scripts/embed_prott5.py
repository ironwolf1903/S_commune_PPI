#!/usr/bin/env python3
"""Generate ProtT5 protein embeddings in resumable, consolidated HDF5 files.

The pipeline reads complete protein sequences from FASTA, applies the exact
preprocessing documented for ``Rostlab/prot_t5_xl_uniref50``, dynamically
batches proteins without truncation, and extracts encoder-only embeddings with
``T5EncoderModel``. It writes per-residue arrays and mean-pooled protein
embeddings to two HDF5 files, records provenance in a TSV file, and supports
repairing and resuming an interrupted run. The model is loaded exactly once in
its default precision and is evaluated on one CUDA GPU.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
from transformers import T5EncoderModel
from transformers import T5Tokenizer

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"
EMBEDDING_DIMENSION = 1024
RARE_AMINO_ACIDS = re.compile(r"[UZOB]")
LOGGER = logging.getLogger("prott5_embeddings")
METADATA_COLUMNS = (
    "protein_id",
    "original_header",
    "sequence_length",
    "input_fasta",
    "residue_dataset",
    "protein_index",
)


@dataclass(frozen=True)
class ProteinRecord:
    """A protein and its original FASTA metadata."""

    protein_id: str
    original_header: str
    sequence: str

    @property
    def sequence_length(self) -> int:
        """Return the number of residues in the protein.

        Returns
        -------
        int
            Protein sequence length.
        """
        return len(self.sequence)


@dataclass(frozen=True)
class PipelineArguments:
    """Validated command-line configuration for an embedding run."""

    input_fasta: Path
    output_dir: Path
    model_cache: Path | None
    batch_size: int
    max_batch_residues: int
    resume: bool
    overwrite: bool


@dataclass(frozen=True)
class EmbeddingResult:
    """Embeddings computed for one protein."""

    record: ProteinRecord
    per_residue: np.ndarray
    pooled: np.ndarray


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured parser for the embedding command.
    """
    parser = argparse.ArgumentParser(
        description="Generate ProtT5 per-residue and pooled protein embeddings."
    )
    parser.add_argument("--input-fasta", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batch-residues", type=int, default=4000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def parse_arguments(argv: Sequence[str] | None = None) -> PipelineArguments:
    """Parse and validate command-line arguments.

    Parameters
    ----------
    argv
        Optional argument sequence. The process arguments are used when absent.

    Returns
    -------
    PipelineArguments
        Validated and resolved pipeline arguments.

    Raises
    ------
    ValueError
        If batching values are invalid or conflicting run modes are requested.
    """
    namespace = build_argument_parser().parse_args(argv)
    if namespace.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if namespace.max_batch_residues < 1:
        raise ValueError("--max-batch-residues must be at least 1")
    if namespace.resume and namespace.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    return PipelineArguments(
        input_fasta=namespace.input_fasta.expanduser().resolve(),
        output_dir=namespace.output_dir.expanduser().resolve(),
        model_cache=(
            namespace.model_cache.expanduser().resolve()
            if namespace.model_cache
            else None
        ),
        batch_size=namespace.batch_size,
        max_batch_residues=namespace.max_batch_residues,
        resume=namespace.resume,
        overwrite=namespace.overwrite,
    )


def configure_logging(output_dir: Path) -> None:
    """Configure console and file logging.

    Parameters
    ----------
    output_dir
        Directory in which ``embedding.log`` will be written.

    Raises
    ------
    OSError
        If the output directory or log file cannot be created.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(output_dir / "embedding.log", encoding="utf-8"),
    ]
    for handler in handlers:
        handler.setFormatter(formatter)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    for handler in handlers:
        LOGGER.addHandler(handler)


def load_fasta(path: Path) -> list[ProteinRecord]:
    """Load and validate protein records from a FASTA file.

    Parameters
    ----------
    path
        Path to the input protein FASTA.

    Returns
    -------
    list[ProteinRecord]
        Proteins in input order with uppercase, whitespace-free sequences.

    Raises
    ------
    FileNotFoundError
        If the FASTA file does not exist.
    ValueError
        If the FASTA is malformed, empty, contains empty sequences, or repeats
        a protein ID.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Input FASTA does not exist: {path}")
    records: list[ProteinRecord] = []
    seen_ids: set[str] = set()
    header: str | None = None
    sequence_parts: list[str] = []

    def finish_record() -> None:
        """Finalize the record currently buffered by the FASTA parser."""
        if header is None:
            return
        protein_id = header.split(maxsplit=1)[0]
        sequence = "".join(sequence_parts)
        if not protein_id:
            raise ValueError("Encountered a FASTA record with an empty ID")
        if protein_id in seen_ids:
            raise ValueError(f"Duplicate FASTA protein ID: {protein_id}")
        if not sequence:
            raise ValueError(f"FASTA record has an empty sequence: {protein_id}")
        seen_ids.add(protein_id)
        records.append(ProteinRecord(protein_id, header, sequence))

    with path.open(encoding="utf-8") as fasta_handle:
        for line_number, raw_line in enumerate(fasta_handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                finish_record()
                header = line[1:].strip()
                sequence_parts = []
                if not header:
                    raise ValueError(
                        f"{path}:{line_number}: empty FASTA header"
                    )
            elif header is None:
                raise ValueError(
                    f"{path}:{line_number}: sequence occurs before a header"
                )
            else:
                sequence_parts.append("".join(line.split()))
    finish_record()
    if not records:
        raise ValueError(f"Input FASTA contains no protein records: {path}")
    return records


def preprocess_sequence(sequence: str) -> str:
    """Prepare a protein sequence for the ProtT5 tokenizer.

    Parameters
    ----------
    sequence
        Unspaced protein sequence.

    Returns
    -------
    str
        Uppercase residues separated by spaces, with U, Z, O, and B replaced
        by X.
    """
    normalized = RARE_AMINO_ACIDS.sub("X", sequence.upper())
    return " ".join(normalized)


def create_batches(
    records: Sequence[ProteinRecord],
    batch_size: int,
    max_batch_residues: int,
) -> Iterator[list[ProteinRecord]]:
    """Group proteins into ordered batches under two resource limits.

    Parameters
    ----------
    records
        Protein records in desired output order.
    batch_size
        Maximum number of proteins per batch.
    max_batch_residues
        Maximum sum of sequence lengths in a batch. A single longer protein is
        emitted alone because sequences must never be truncated.

    Yields
    ------
    list[ProteinRecord]
        The next nonempty batch.

    Raises
    ------
    ValueError
        If either batching limit is less than one.
    """
    if batch_size < 1 or max_batch_residues < 1:
        raise ValueError("Batch limits must both be at least 1")
    batch: list[ProteinRecord] = []
    residue_count = 0
    for record in records:
        exceeds_limit = (
            batch
            and (
                len(batch) >= batch_size
                or residue_count + record.sequence_length > max_batch_residues
            )
        )
        if exceeds_limit:
            yield batch
            batch = []
            residue_count = 0
        batch.append(record)
        residue_count += record.sequence_length
    if batch:
        yield batch


def require_cuda_device() -> torch.device:
    """Validate CUDA availability and select the allocated GPU.

    Returns
    -------
    torch.device
        The CUDA device used for model inference.

    Raises
    ------
    RuntimeError
        If PyTorch cannot access a CUDA GPU.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Run on a GPU node with a GPU allocation."
        )
    device = torch.device("cuda")
    LOGGER.info(
        "GPU detected: %s; CUDA runtime=%s",
        torch.cuda.get_device_name(device),
        torch.version.cuda,
    )
    return device


def load_tokenizer_and_model(
    model_cache: Path | None,
    device: torch.device,
) -> tuple[T5Tokenizer, T5EncoderModel]:
    """Load the exact ProtT5 tokenizer and encoder once.

    Parameters
    ----------
    model_cache
        Optional Hugging Face cache directory.
    device
        CUDA device receiving the model.

    Returns
    -------
    tuple[T5Tokenizer, T5EncoderModel]
        Loaded tokenizer and evaluation-mode encoder model.

    Raises
    ------
    OSError
        If model assets cannot be downloaded or read.
    RuntimeError
        If the model cannot be transferred to the GPU.
    """
    cache_value = str(model_cache) if model_cache is not None else None
    LOGGER.info("Loading tokenizer: %s", MODEL_NAME)
    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME,
        cache_dir=cache_value,
        do_lower_case=False,
    )
    LOGGER.info("Tokenizer loaded")
    LOGGER.info("Loading model: %s", MODEL_NAME)
    model = T5EncoderModel.from_pretrained(
        MODEL_NAME,
        cache_dir=cache_value,
    )
    model.to(device)
    model.eval()
    LOGGER.info("Model loaded in default precision on %s", device)
    return tokenizer, model


def embed_batch(
    records: Sequence[ProteinRecord],
    tokenizer: T5Tokenizer,
    model: T5EncoderModel,
    device: torch.device,
) -> list[EmbeddingResult]:
    """Extract per-residue and mean-pooled embeddings for one batch.

    Parameters
    ----------
    records
        Nonempty batch of protein records.
    tokenizer
        ProtT5 tokenizer.
    model
        Evaluation-mode ProtT5 encoder.
    device
        CUDA device used for inference.

    Returns
    -------
    list[EmbeddingResult]
        CPU float32 arrays in the same order as ``records``.

    Raises
    ------
    ValueError
        If the batch is empty or tokenized lengths do not match residues.
    RuntimeError
        If the model emits an unexpected embedding shape.
    """
    if not records:
        raise ValueError("Cannot embed an empty batch")
    prepared_sequences = [
        preprocess_sequence(record.sequence) for record in records
    ]
    # The model card uses batch encoding with special tokens and longest-batch
    # padding. No max_length or truncation option is supplied.
    tokenized = tokenizer.batch_encode_plus(
        prepared_sequences,
        add_special_tokens=True,
        padding="longest",
        return_tensors="pt",
    )
    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    hidden_state = output.last_hidden_state
    if hidden_state.shape[-1] != EMBEDDING_DIMENSION:
        raise RuntimeError(
            "Unexpected ProtT5 embedding width: "
            f"{hidden_state.shape[-1]} != {EMBEDDING_DIMENSION}"
        )
    results: list[EmbeddingResult] = []
    for row_index, record in enumerate(records):
        active_token_count = int(attention_mask[row_index].sum().item())
        # ProtT5 emits one token per spaced amino acid followed by EOS.
        if active_token_count != record.sequence_length + 1:
            raise ValueError(
                f"Token count mismatch for {record.protein_id}: "
                f"{active_token_count} active tokens for "
                f"{record.sequence_length} residues"
            )
        # Selecting exactly L leading states removes EOS and all batch padding.
        residue_tensor = hidden_state[
            row_index, : record.sequence_length
        ].detach().cpu()
        per_residue = residue_tensor.numpy().astype(np.float32, copy=False)
        pooled = per_residue.mean(axis=0, dtype=np.float32)
        if per_residue.shape != (
            record.sequence_length,
            EMBEDDING_DIMENSION,
        ):
            raise RuntimeError(
                f"Invalid residue embedding shape for {record.protein_id}: "
                f"{per_residue.shape}"
            )
        if pooled.shape != (EMBEDDING_DIMENSION,):
            raise RuntimeError(
                f"Invalid pooled shape for {record.protein_id}: {pooled.shape}"
            )
        results.append(EmbeddingResult(record, per_residue, pooled))
    return results


def residue_dataset_name(protein_id: str) -> str:
    """Create a stable, HDF5-safe dataset path for one protein.

    Parameters
    ----------
    protein_id
        Unique FASTA identifier.

    Returns
    -------
    str
        Dataset path below the ``proteins`` group.
    """
    safe_identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", protein_id).strip("_")
    safe_identifier = safe_identifier or "protein"
    digest = hashlib.sha256(protein_id.encode("utf-8")).hexdigest()[:12]
    return f"proteins/{safe_identifier}__{digest}"


def read_metadata(path: Path) -> list[dict[str, str]]:
    """Read previously committed metadata rows.

    Parameters
    ----------
    path
        Metadata TSV path.

    Returns
    -------
    list[dict[str, str]]
        Existing rows, or an empty list when the file is absent.

    Raises
    ------
    ValueError
        If the metadata header is incompatible or indices are discontinuous.
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as metadata_handle:
        reader = csv.DictReader(metadata_handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != METADATA_COLUMNS:
            raise ValueError(f"Incompatible metadata header: {path}")
        rows = list(reader)
    for expected_index, row in enumerate(rows):
        if int(row["protein_index"]) != expected_index:
            raise ValueError(
                f"Non-contiguous protein_index in {path}: expected "
                f"{expected_index}, found {row['protein_index']}"
            )
    return rows


class EmbeddingStore:
    """Transactional append interface for consolidated embedding outputs."""

    def __init__(
        self,
        output_dir: Path,
        input_fasta: Path,
        resume: bool,
    ) -> None:
        """Open output files and repair them to the committed metadata state.

        Parameters
        ----------
        output_dir
            Destination directory.
        input_fasta
            Resolved source FASTA path stored in metadata.
        resume
            Whether existing committed records may be reused.

        Raises
        ------
        FileExistsError
            If outputs exist but resume mode was not requested.
        ValueError
            If resumed outputs are inconsistent with their metadata.
        OSError
            If HDF5 or metadata files cannot be opened.
        """
        self.output_dir = output_dir
        self.input_fasta = input_fasta
        self.metadata_path = output_dir / "metadata.tsv"
        self.residue_path = output_dir / "per_residue_embeddings.h5"
        self.protein_path = output_dir / "per_protein_embeddings.h5"
        existing = any(
            path.exists()
            for path in (self.metadata_path, self.residue_path, self.protein_path)
        )
        if existing and not resume:
            raise FileExistsError(
                f"Embedding outputs already exist in {output_dir}; use "
                "--resume or --overwrite"
            )
        self.rows = read_metadata(self.metadata_path) if resume else []
        self.residue_file = h5py.File(self.residue_path, "a")
        self.protein_file = h5py.File(self.protein_path, "a")
        self._initialize_or_repair()
        metadata_mode = "a" if self.rows else "w"
        self.metadata_handle = self.metadata_path.open(
            metadata_mode, encoding="utf-8", newline=""
        )
        self.metadata_writer = csv.DictWriter(
            self.metadata_handle,
            fieldnames=METADATA_COLUMNS,
            delimiter="\t",
            lineterminator="\n",
        )
        if not self.rows:
            self.metadata_writer.writeheader()
            self.metadata_handle.flush()

    def _initialize_or_repair(self) -> None:
        """Initialize datasets and remove uncommitted data after interruption.

        Raises
        ------
        ValueError
            If committed datasets are missing or have incompatible shapes.
        """
        string_dtype = h5py.string_dtype(encoding="utf-8")
        if "embeddings" not in self.protein_file:
            self.protein_file.create_dataset(
                "embeddings",
                shape=(0, EMBEDDING_DIMENSION),
                maxshape=(None, EMBEDDING_DIMENSION),
                dtype=np.float32,
                chunks=(1, EMBEDDING_DIMENSION),
            )
        if "protein_ids" not in self.protein_file:
            self.protein_file.create_dataset(
                "protein_ids",
                shape=(0,),
                maxshape=(None,),
                dtype=string_dtype,
                chunks=True,
            )
        self.residue_file.require_group("proteins")
        embeddings = self.protein_file["embeddings"]
        protein_ids = self.protein_file["protein_ids"]
        if embeddings.shape[1:] != (EMBEDDING_DIMENSION,):
            raise ValueError("Existing pooled embedding matrix has wrong width")
        committed_count = len(self.rows)
        if embeddings.shape[0] < committed_count or protein_ids.shape[0] < (
            committed_count
        ):
            raise ValueError("Pooled HDF5 files are shorter than metadata.tsv")
        # Metadata is the commit log. Any HDF5 rows written after its last
        # flushed row belong to an interrupted append and are safely truncated.
        embeddings.resize((committed_count, EMBEDDING_DIMENSION))
        protein_ids.resize((committed_count,))
        committed_datasets = {row["residue_dataset"] for row in self.rows}
        proteins_group = self.residue_file["proteins"]
        for dataset_name in list(proteins_group):
            full_name = f"proteins/{dataset_name}"
            if full_name not in committed_datasets:
                del proteins_group[dataset_name]
        for index, row in enumerate(self.rows):
            dataset_name = row["residue_dataset"]
            if dataset_name not in self.residue_file:
                raise ValueError(f"Missing committed dataset: {dataset_name}")
            expected_shape = (
                int(row["sequence_length"]),
                EMBEDDING_DIMENSION,
            )
            if self.residue_file[dataset_name].shape != expected_shape:
                raise ValueError(
                    f"Invalid shape for committed dataset {dataset_name}"
                )
            stored_id = protein_ids[index]
            if isinstance(stored_id, bytes):
                stored_id = stored_id.decode("utf-8")
            if stored_id != row["protein_id"]:
                raise ValueError("protein_ids order disagrees with metadata.tsv")
        self.residue_file.flush()
        self.protein_file.flush()

    @property
    def completed_ids(self) -> set[str]:
        """Return protein IDs already committed to all outputs.

        Returns
        -------
        set[str]
            Completed protein identifiers.
        """
        return {row["protein_id"] for row in self.rows}

    def validate_resume_records(
        self,
        records_by_id: dict[str, ProteinRecord],
    ) -> None:
        """Confirm resumed metadata describes the current input FASTA.

        Parameters
        ----------
        records_by_id
            Current FASTA records indexed by unique protein ID.

        Raises
        ------
        ValueError
            If a committed protein is missing or its header or length changed.
        """
        for row in self.rows:
            record = records_by_id.get(row["protein_id"])
            if record is None:
                raise ValueError(
                    "Previously embedded protein is absent from input FASTA: "
                    f"{row['protein_id']}"
                )
            if (
                record.original_header != row["original_header"]
                or str(record.sequence_length) != row["sequence_length"]
                or str(self.input_fasta) != row["input_fasta"]
            ):
                raise ValueError(
                    f"Input metadata changed for resumed protein "
                    f"{record.protein_id}"
                )
            dataset = self.residue_file[row["residue_dataset"]]
            stored_sequence = dataset.attrs.get("original_sequence")
            if stored_sequence is not None and stored_sequence != record.sequence:
                raise ValueError(
                    f"Input sequence changed for resumed protein "
                    f"{record.protein_id}"
                )

    def append(self, result: EmbeddingResult) -> None:
        """Atomically commit one protein's two embeddings and metadata.

        Parameters
        ----------
        result
            Validated per-residue and pooled embeddings.

        Raises
        ------
        ValueError
            If the protein is already committed or shapes are invalid.
        OSError
            If an output cannot be extended or flushed.
        """
        record = result.record
        if record.protein_id in self.completed_ids:
            raise ValueError(f"Protein already committed: {record.protein_id}")
        expected_residue_shape = (
            record.sequence_length,
            EMBEDDING_DIMENSION,
        )
        if result.per_residue.shape != expected_residue_shape:
            raise ValueError(
                f"Invalid per-residue shape: {result.per_residue.shape}"
            )
        if result.pooled.shape != (EMBEDDING_DIMENSION,):
            raise ValueError(f"Invalid pooled shape: {result.pooled.shape}")
        protein_index = len(self.rows)
        dataset_name = residue_dataset_name(record.protein_id)
        if dataset_name in self.residue_file:
            del self.residue_file[dataset_name]
        dataset = self.residue_file.create_dataset(
            dataset_name,
            data=result.per_residue,
            dtype=np.float32,
            chunks=True,
        )
        dataset.attrs["protein_id"] = record.protein_id
        dataset.attrs["original_header"] = record.original_header
        dataset.attrs["original_sequence"] = record.sequence
        dataset.attrs["sequence_length"] = record.sequence_length
        dataset.attrs["model_name"] = MODEL_NAME
        embeddings = self.protein_file["embeddings"]
        protein_ids = self.protein_file["protein_ids"]
        embeddings.resize((protein_index + 1, EMBEDDING_DIMENSION))
        protein_ids.resize((protein_index + 1,))
        embeddings[protein_index] = result.pooled
        protein_ids[protein_index] = record.protein_id
        self.residue_file.flush()
        self.protein_file.flush()
        row = {
            "protein_id": record.protein_id,
            "original_header": record.original_header,
            "sequence_length": record.sequence_length,
            "input_fasta": str(self.input_fasta),
            "residue_dataset": dataset_name,
            "protein_index": protein_index,
        }
        self.metadata_writer.writerow(row)
        self.metadata_handle.flush()
        self.rows.append({key: str(value) for key, value in row.items()})

    def verify_readable(self) -> None:
        """Verify both HDF5 outputs can be reopened and have matching lengths.

        Raises
        ------
        OSError
            If either HDF5 file cannot be read.
        ValueError
            If the final matrix, ID vector, or residue datasets disagree.
        """
        self.residue_file.flush()
        self.protein_file.flush()
        with h5py.File(self.residue_path, "r") as residue_file, h5py.File(
            self.protein_path, "r"
        ) as protein_file:
            count = len(self.rows)
            if protein_file["embeddings"].shape != (
                count,
                EMBEDDING_DIMENSION,
            ):
                raise ValueError("Final pooled embedding matrix is inconsistent")
            if protein_file["protein_ids"].shape != (count,):
                raise ValueError("Final protein_ids vector is inconsistent")
            for row in self.rows:
                if row["residue_dataset"] not in residue_file:
                    raise ValueError(
                        f"Unreadable residue dataset: "
                        f"{row['residue_dataset']}"
                    )

    def close(self) -> None:
        """Flush and close all output handles.

        Raises
        ------
        OSError
            If an output cannot be flushed or closed.
        """
        self.metadata_handle.close()
        self.residue_file.close()
        self.protein_file.close()

    def __enter__(self) -> "EmbeddingStore":
        """Enter the output-store context.

        Returns
        -------
        EmbeddingStore
            This open store.
        """
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: Any,
    ) -> None:
        """Close output handles when leaving the context.

        Parameters
        ----------
        exception_type
            Active exception type, if any.
        exception
            Active exception instance, if any.
        traceback
            Active traceback, if any.
        """
        self.close()


def prepare_output_directory(arguments: PipelineArguments) -> None:
    """Prepare output paths while respecting overwrite semantics.

    Parameters
    ----------
    arguments
        Validated run configuration.

    Raises
    ------
    OSError
        If an existing output cannot be removed or the directory created.
    """
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    if arguments.overwrite:
        for filename in (
            "per_residue_embeddings.h5",
            "per_protein_embeddings.h5",
            "metadata.tsv",
            "run_config.json",
            "embedding.log",
        ):
            path = arguments.output_dir / filename
            if path.is_file():
                path.unlink()


def write_run_config(
    arguments: PipelineArguments,
    protein_count: int,
    completed_count: int,
    device: torch.device,
    elapsed_seconds: float | None = None,
) -> None:
    """Write machine-readable run configuration and completion information.

    Parameters
    ----------
    arguments
        Pipeline arguments.
    protein_count
        Total proteins in the input FASTA.
    completed_count
        Number durably written to the outputs.
    device
        CUDA device used for inference.
    elapsed_seconds
        Optional total runtime when the pipeline is complete.

    Raises
    ------
    OSError
        If the JSON file cannot be written.
    """
    payload = asdict(arguments)
    payload.update(
        {
            "input_fasta": str(arguments.input_fasta),
            "output_dir": str(arguments.output_dir),
            "model_cache": (
                str(arguments.model_cache) if arguments.model_cache else None
            ),
            "model_name": MODEL_NAME,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "protein_count": protein_count,
            "completed_count": completed_count,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed_seconds,
        }
    )
    destination = arguments.output_dir / "run_config.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def process_records(
    records: Sequence[ProteinRecord],
    tokenizer: T5Tokenizer,
    model: T5EncoderModel,
    device: torch.device,
    store: EmbeddingStore,
    batch_size: int,
    max_batch_residues: int,
    total_protein_count: int,
) -> None:
    """Embed and commit a sequence of proteins in dynamic batches.

    Parameters
    ----------
    records
        Pending proteins in FASTA order.
    tokenizer
        Loaded ProtT5 tokenizer.
    model
        Loaded ProtT5 encoder.
    device
        CUDA inference device.
    store
        Open consolidated embedding store.
    batch_size
        Maximum proteins per batch.
    max_batch_residues
        Maximum total residues per batch.
    total_protein_count
        Total proteins, including resumed proteins, for progress logging.
    """
    for batch in create_batches(records, batch_size, max_batch_residues):
        batch_start = time.monotonic()
        results = embed_batch(batch, tokenizer, model, device)
        for result in results:
            store.append(result)
        LOGGER.info(
            "Progress: %d/%d proteins; batch=%d residues=%d elapsed=%.1fs",
            len(store.rows),
            total_protein_count,
            len(batch),
            sum(record.sequence_length for record in batch),
            time.monotonic() - batch_start,
        )


def run_pipeline(arguments: PipelineArguments) -> None:
    """Execute the complete GPU embedding workflow.

    Parameters
    ----------
    arguments
        Validated command-line configuration.

    Raises
    ------
    FileNotFoundError
        If the input FASTA is missing.
    FileExistsError
        If outputs exist without resume or overwrite mode.
    RuntimeError
        If CUDA or model inference is unavailable.
    ValueError
        If input or existing output data are inconsistent.
    """
    prepare_output_directory(arguments)
    configure_logging(arguments.output_dir)
    start_time = time.monotonic()
    records = load_fasta(arguments.input_fasta)
    LOGGER.info("Loaded %d proteins from %s", len(records), arguments.input_fasta)
    LOGGER.info("Output directory: %s", arguments.output_dir)
    LOGGER.info("Model cache: %s", arguments.model_cache or "Hugging Face default")
    device = require_cuda_device()
    tokenizer, model = load_tokenizer_and_model(arguments.model_cache, device)
    records_by_id = {record.protein_id: record for record in records}
    with EmbeddingStore(
        arguments.output_dir,
        arguments.input_fasta,
        arguments.resume,
    ) as store:
        store.validate_resume_records(records_by_id)
        completed_ids = store.completed_ids
        pending = [
            record for record in records if record.protein_id not in completed_ids
        ]
        write_run_config(
            arguments, len(records), len(store.rows), device
        )
        if pending:
            # The first two pending proteins are a real-output smoke test. They
            # exercise tokenization, inference, shape checks, and HDF5 writing
            # before the remainder of a potentially large FASTA is attempted.
            smoke_records = pending[:2]
            LOGGER.info(
                "Running preflight smoke test on %d protein(s)",
                len(smoke_records),
            )
            smoke_results = embed_batch(
                smoke_records, tokenizer, model, device
            )
            for result in smoke_results:
                store.append(result)
                LOGGER.info(
                    "Smoke shape %s: residues=%s pooled=%s",
                    result.record.protein_id,
                    result.per_residue.shape,
                    result.pooled.shape,
                )
            store.verify_readable()
            LOGGER.info("Smoke test passed; HDF5 outputs are readable")
            process_records(
                pending[len(smoke_records) :],
                tokenizer,
                model,
                device,
                store,
                arguments.batch_size,
                arguments.max_batch_residues,
                len(records),
            )
        else:
            LOGGER.info("All proteins are already complete; nothing to embed")
        store.verify_readable()
        elapsed = time.monotonic() - start_time
        write_run_config(
            arguments, len(records), len(store.rows), device, elapsed
        )
    LOGGER.info("Completed %d proteins in %.1f seconds", len(records), elapsed)
    LOGGER.info(
        "Per-residue embeddings: %s",
        arguments.output_dir / "per_residue_embeddings.h5",
    )
    LOGGER.info(
        "Per-protein embeddings: %s",
        arguments.output_dir / "per_protein_embeddings.h5",
    )
    LOGGER.info("Metadata: %s", arguments.output_dir / "metadata.tsv")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line application.

    Parameters
    ----------
    argv
        Optional argument sequence for testing.

    Returns
    -------
    int
        Zero on success and one after a logged pipeline error.
    """
    try:
        arguments = parse_arguments(argv)
        run_pipeline(arguments)
    except Exception:
        logging.basicConfig(
            level=logging.ERROR,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        LOGGER.exception("ProtT5 embedding pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
