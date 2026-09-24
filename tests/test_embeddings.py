"""CPU-only behavioral tests for the YAML embedding stage."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import yaml

SCRIPT = Path(__file__).parents[1] / "scripts/embeddings/generation/embed.py"
SPEC = importlib.util.spec_from_file_location("embedding_stage", SCRIPT)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class FakeTokenizer:
    """Emit one token per spaced residue plus EOS and longest padding."""

    def batch_encode_plus(self, sequences, **kwargs):
        assert kwargs == {"add_special_tokens": True, "padding": "longest", "return_tensors": "pt"}
        lengths = [len(item.split()) + 1 for item in sequences]
        width = max(lengths)
        ids = torch.zeros((len(sequences), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, length in enumerate(lengths):
            ids[row, :length] = torch.arange(1, length + 1)
            mask[row, :length] = 1
        return {"input_ids": ids, "attention_mask": mask}


class FakeModel:
    def __call__(self, input_ids, attention_mask):
        rows, width = input_ids.shape
        hidden = torch.zeros((rows, width, STAGE.EMBEDDING_DIMENSION), dtype=torch.float32)
        for token in range(width):
            hidden[:, token, :] = token + 1
        return SimpleNamespace(last_hidden_state=hidden)


def fasta(path: Path, records=(('p1 full header', 'ACD'), ('p2', 'UZOB'))) -> Path:
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8")
    return path


def config_file(tmp_path: Path, inputs=None, **embedding_updates) -> Path:
    source = fasta(tmp_path / "input.faa")
    if inputs is None:
        inputs = {"one": {"fasta": str(source), "output_dir": str(tmp_path / "one")}}
    embedding = {
        "backend": "prott5", "model": {"name": STAGE.DEFAULT_MODEL},
        "batching": {"batch_size": 2, "max_batch_residues": 100},
        "outputs": {"per_protein": True, "per_residue": True}, "inputs": inputs,
    }
    embedding.update(embedding_updates)
    path = tmp_path / "embed.yaml"
    path.write_text(yaml.safe_dump({"embedding": embedding, "execution": {"resume": False, "overwrite": False}, "logging": {"level": "INFO"}}), encoding="utf-8")
    return path


def test_one_and_multiple_inputs_parse(tmp_path):
    assert len(STAGE.load_config(config_file(tmp_path)).datasets) == 1
    first = tmp_path / "input.faa"
    inputs = {"a": {"fasta": str(first), "output_dir": str(tmp_path / "a")}, "b": {"fasta": str(first), "output_dir": str(tmp_path / "b")}}
    assert [d.dataset_name for d in STAGE.load_config(config_file(tmp_path, inputs)).datasets] == ["a", "b"]


@pytest.mark.parametrize("inputs", [[], "input.faa", [{"fasta": "x"}]])
def test_inputs_must_be_mapping(tmp_path, inputs):
    with pytest.raises(STAGE.ConfigError, match="inputs.*mapping"):
        STAGE.load_config(config_file(tmp_path, inputs=inputs))


def test_each_input_must_be_mapping(tmp_path):
    with pytest.raises(STAGE.ConfigError, match="inputs.bad must be a mapping"):
        STAGE.load_config(config_file(tmp_path, {"bad": "value"}))


def test_missing_fasta_and_duplicate_output_rejected(tmp_path):
    missing = {"x": {"fasta": str(tmp_path / "missing"), "output_dir": str(tmp_path / "out")}}
    with pytest.raises(FileNotFoundError):
        STAGE.load_config(config_file(tmp_path, missing))
    source = tmp_path / "input.faa"
    duplicate = {name: {"fasta": str(source), "output_dir": str(tmp_path / "same")} for name in ("a", "b")}
    with pytest.raises(STAGE.ConfigError, match="duplicate output_dir"):
        STAGE.load_config(config_file(tmp_path, duplicate))


def test_unsupported_backend_rejected(tmp_path):
    with pytest.raises(STAGE.ConfigError, match="unsupported embedding backend: saprot"):
        STAGE.load_config(config_file(tmp_path, backend="saprot"))


def test_fasta_identity_header_and_preprocessing(tmp_path):
    source = fasta(tmp_path / "x.faa", (("identifier complete original header", "aUzOb"),))
    record = STAGE.load_fasta(source)[0]
    assert record.protein_id == "identifier"
    assert record.original_header == "identifier complete original header"
    assert record.sequence == "aUzOb"
    assert STAGE.preprocess_sequence(record.sequence) == "A X X X X"


def test_embedding_shapes_eos_exclusion_and_no_truncation():
    records = [STAGE.ProteinRecord("long", "long", "A" * 9)]
    result = STAGE.embed_batch(records, FakeTokenizer(), FakeModel(), torch.device("cpu"))[0]
    assert result.per_residue.shape == (9, 1024)
    assert result.pooled.shape == (1024,)
    assert np.all(result.pooled == 5)  # mean of residue states 1..9; EOS is 10


def test_store_order_and_optional_residues(tmp_path):
    source = fasta(tmp_path / "x.faa")
    records = STAGE.load_fasta(source)
    for enabled in (True, False):
        dataset = STAGE.DatasetConfig(f"set-{enabled}", source.resolve(), tmp_path / str(enabled))
        dataset.output_dir.mkdir()
        with STAGE.EmbeddingStore(dataset, STAGE.DEFAULT_MODEL, enabled, False) as store:
            for result in STAGE.embed_batch(records, FakeTokenizer(), FakeModel(), torch.device("cpu"), enabled):
                store.append(result)
            store.verify()
        with h5py.File(dataset.output_dir / "per_protein_embeddings.h5") as handle:
            ids = [item.decode() if isinstance(item, bytes) else item for item in handle["protein_ids"][:]]
            assert ids == ["p1", "p2"]
        rows = STAGE.read_metadata(dataset.output_dir / "metadata.tsv")
        assert [int(row["protein_index"]) for row in rows] == [0, 1]
        assert all(row["dataset_name"] == f"set-{enabled}" for row in rows)
        assert all(bool(row["residue_dataset"]) is enabled for row in rows)
        assert (dataset.output_dir / "per_residue_embeddings.h5").exists() is enabled


def test_resume_and_overwrite_are_independent(tmp_path):
    source = fasta(tmp_path / "x.faa")
    a = STAGE.DatasetConfig("a", source.resolve(), tmp_path / "a")
    b = STAGE.DatasetConfig("b", source.resolve(), tmp_path / "b")
    for item in (a, b): item.output_dir.mkdir()
    with STAGE.EmbeddingStore(a, STAGE.DEFAULT_MODEL, False, False) as store:
        store.append(STAGE.embed_batch([STAGE.load_fasta(source)[0]], FakeTokenizer(), FakeModel(), torch.device("cpu"), False)[0])
    with STAGE.EmbeddingStore(b, STAGE.DEFAULT_MODEL, False, False):
        pass
    resumed = STAGE.RunConfig("prott5", STAGE.DEFAULT_MODEL, None, 2, 100, False, (a, b), True, False, "INFO")
    STAGE.prepare_outputs(resumed)
    with STAGE.EmbeddingStore(a, STAGE.DEFAULT_MODEL, False, True) as store_a, STAGE.EmbeddingStore(b, STAGE.DEFAULT_MODEL, False, True) as store_b:
        assert len(store_a.rows) == 1 and len(store_b.rows) == 0
    unrelated = a.output_dir / "keep.txt"; unrelated.write_text("keep")
    overwrite = STAGE.RunConfig("prott5", STAGE.DEFAULT_MODEL, None, 2, 100, False, (a,), False, True, "INFO")
    STAGE.prepare_outputs(overwrite)
    assert unrelated.exists() and not (a.output_dir / "metadata.tsv").exists()


def test_run_loads_model_once_and_separates_datasets(tmp_path, monkeypatch):
    source = fasta(tmp_path / "x.faa")
    datasets = tuple(STAGE.DatasetConfig(name, source.resolve(), tmp_path / name) for name in ("a", "b"))
    config = STAGE.RunConfig("prott5", STAGE.DEFAULT_MODEL, None, 2, 100, False, datasets, False, False, "INFO")
    calls = []
    monkeypatch.setattr(STAGE, "require_cuda_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(STAGE, "load_tokenizer_and_model", lambda config, device: (calls.append(1) or FakeTokenizer(), FakeModel()))
    monkeypatch.setattr(STAGE.torch.cuda, "get_device_name", lambda device: "fake GPU")
    STAGE.run(config)
    assert calls == [1]
    for item in datasets:
        assert (item.output_dir / "per_protein_embeddings.h5").is_file()
        payload = json.loads((item.output_dir / "run_config.json").read_text())
        assert payload["dataset_name"] == item.dataset_name and payload["status"] == "complete"


def test_later_dataset_failure_does_not_corrupt_completed_output(tmp_path, monkeypatch):
    source = fasta(tmp_path / "x.faa")
    datasets = tuple(STAGE.DatasetConfig(name, source.resolve(), tmp_path / name) for name in ("complete", "fails"))
    config = STAGE.RunConfig("prott5", STAGE.DEFAULT_MODEL, None, 2, 100, False, datasets, False, False, "INFO")
    monkeypatch.setattr(STAGE, "require_cuda_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(STAGE, "load_tokenizer_and_model", lambda config, device: (FakeTokenizer(), FakeModel()))
    monkeypatch.setattr(STAGE.torch.cuda, "get_device_name", lambda device: "fake GPU")
    original = STAGE.process_dataset

    def fail_second(config, dataset, records, tokenizer, model, device):
        if dataset.dataset_name == "fails":
            raise RuntimeError("deliberate second-dataset failure")
        return original(config, dataset, records, tokenizer, model, device)

    monkeypatch.setattr(STAGE, "process_dataset", fail_second)
    with pytest.raises(RuntimeError, match="deliberate"):
        STAGE.run(config)
    rows = STAGE.read_metadata(datasets[0].output_dir / "metadata.tsv")
    assert len(rows) == 2
    assert json.loads((datasets[0].output_dir / "run_config.json").read_text())["status"] == "complete"
