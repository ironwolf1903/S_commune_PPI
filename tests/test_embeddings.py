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


def test_shared_model_selector_resolves_only_selected_options_and_cache_paths():
    from scripts.embeddings.generation.configuration import resolve_generation
    root = {"embedding": {
        "model": {"backend": "esmc", "options": {
            "prott5": {"name": "Rostlab/prot_t5_xl_uniref50"},
            "esmc": {"name": "biohub/ESMC-6B", "layer": 80, "cache_name": "esmc_layer80"},
        }},
        "inputs": {"sample": {"output_dir": "cache/{cache_name}/sample"}},
    }}
    resolved = resolve_generation(root)
    assert resolved["embedding"]["model"]["layer"] == 80
    assert resolved["embedding"]["inputs"]["sample"]["output_dir"] == "cache/esmc_layer80/sample"
    root["embedding"]["model"]["backend"] = "prott5"
    resolved = resolve_generation(root)
    assert "layer" not in resolved["embedding"]["model"]
    assert resolved["embedding"]["inputs"]["sample"]["output_dir"] == "cache/prott5/sample"
    assert root["embedding"]["inputs"]["sample"]["output_dir"] == "cache/{cache_name}/sample"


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


class FakeESMCTokenizer:
    """Emit CLS + one token per residue + EOS, with right padding."""

    def __call__(self, sequences, **kwargs):
        assert kwargs == {
            "add_special_tokens": True,
            "padding": True,
            "return_tensors": "pt",
        }
        lengths = [len(sequence) + 2 for sequence in sequences]
        width = max(lengths)
        ids = torch.zeros((len(sequences), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, length in enumerate(lengths):
            ids[row, :length] = torch.arange(length)
            mask[row, :length] = 1
        return {"input_ids": ids, "attention_mask": mask}


class FakeESMCModel:
    def __call__(self, input_ids, attention_mask, **kwargs):
        assert kwargs == {"output_hidden_states": True, "compute_sae": False}
        rows, width = input_ids.shape
        token_values = torch.arange(width, dtype=torch.float32)[None, :, None]
        token_values = token_values.expand(rows, width, STAGE.ESMC_DIMENSION)
        return SimpleNamespace(hidden_states=tuple(token_values + layer for layer in range(81)))


class FakeEsmcTokenizer:
    """Emit CLS, one token per residue, EOS, and right padding."""

    def __call__(self, sequences, **kwargs):
        assert kwargs == {
            "add_special_tokens": True, "padding": True, "return_tensors": "pt"
        }
        lengths = [len(sequence) + 2 for sequence in sequences]
        width = max(lengths)
        ids = torch.ones((len(sequences), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, length in enumerate(lengths):
            ids[row, :length] = torch.arange(length)
            mask[row, :length] = 1
        return {"input_ids": ids, "attention_mask": mask}


class FakeEsmcModel:
    def __call__(self, input_ids, attention_mask, **kwargs):
        assert kwargs == {"output_hidden_states": True, "compute_sae": False}
        rows, width = input_ids.shape
        states = torch.empty(
            (81, rows, width, STAGE.ESMC_DIMENSION), dtype=torch.float32
        )
        for layer in range(81):
            for token in range(width):
                states[layer, :, token, :] = layer * 100 + token
        return SimpleNamespace(hidden_states=states)


def fasta(path: Path, records=(('p1 full header', 'ACD'), ('p2', 'UZOB'))) -> Path:
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8")
    return path


def config_file(tmp_path: Path, inputs=None, **embedding_updates) -> Path:
    source = fasta(tmp_path / "input.faa")
    if inputs is None:
        inputs = {"one": {"fasta": str(source), "output_dir": str(tmp_path / "one")}}
    embedding = {
        "model": {"name": STAGE.DEFAULT_MODEL},
        "batching": {"batch_size": 2, "max_batch_residues": 100},
        "outputs": {"per_residue": True}, "inputs": inputs,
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


def test_dataset_selection_is_scoped_and_ordered(tmp_path):
    source = tmp_path / "input.faa"
    inputs = {name: {"fasta": str(source), "output_dir": str(tmp_path / name)} for name in ("a", "b")}
    config = STAGE.load_config(config_file(tmp_path, inputs))
    selected = STAGE.select_datasets(config, ["b", "b"])
    assert [dataset.dataset_name for dataset in selected.datasets] == ["b"]
    assert [dataset.dataset_name for dataset in config.datasets] == ["a", "b"]
    with pytest.raises(STAGE.ConfigError, match="unknown dataset selection"):
        STAGE.select_datasets(config, ["missing"])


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


def test_removed_backend_selector_rejected(tmp_path):
    with pytest.raises(STAGE.ConfigError, match="backend"):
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


def test_esmc_layer_selection_special_token_exclusion_and_dynamic_store(tmp_path):
    records = [STAGE.ProteinRecord("esmc", "esmc", "ACD")]
    config = STAGE.RunConfig(
        "esmc", STAGE.DEFAULT_ESMC_MODEL, None, 1, 100, True, (),
        False, False, "INFO", embedding_layer=60,
        precision="bfloat16", attention="flash_attention_2",
        embedding_dimension=STAGE.ESMC_DIMENSION,
    )
    result = STAGE.embed_batch(
        records, FakeEsmcTokenizer(), FakeEsmcModel(), torch.device("cpu"),
        True, config,
    )[0]
    assert result.per_residue.shape == (3, 2560)
    assert result.pooled.shape == (2560,)
    # Layer 60, residue token positions 1..3; CLS (0) and EOS (4) are excluded.
    assert np.all(result.pooled == 6002)

    source = fasta(tmp_path / "esmc.faa", (("esmc", "ACD"),))
    dataset = STAGE.DatasetConfig("esmc", source.resolve(), tmp_path / "out")
    dataset.output_dir.mkdir()
    with STAGE.EmbeddingStore(
        dataset, config.model_name, True, False, config.embedding_dimension,
        config.backend, config.embedding_layer, config.model_signature,
    ) as store:
        store.append(result)
        store.verify()
    with h5py.File(dataset.output_dir / "per_protein_embeddings.h5") as handle:
        assert handle["embeddings"].shape == (1, 2560)
        assert handle.attrs["backend"] == "esmc"
        assert handle.attrs["embedding_layer"] == 60


def test_esmc_config_uses_local_checkpoint_and_rejects_unsafe_flash_dtype(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors.index.json").write_text("{}")
    model = {
        "backend": "esmc", "name": STAGE.DEFAULT_ESMC_MODEL,
        "checkpoint": str(checkpoint), "layer": 60,
        "precision": "bfloat16", "attention": "flash_attention_2",
    }
    config = STAGE.load_config(config_file(tmp_path, model=model))
    assert config.backend == "esmc"
    assert config.embedding_dimension == 2560
    assert config.model_checkpoint == checkpoint.resolve()
    assert config.embedding_layer == 60
    model["precision"] = "float32"
    with pytest.raises(STAGE.ConfigError, match="requires bfloat16"):
        STAGE.load_config(config_file(tmp_path, model=model))


def test_esmc_layer_and_special_tokens_are_excluded():
    records = [STAGE.ProteinRecord("p", "p", "ACD")]
    result = STAGE._embed_esmc_batch(
        records, FakeESMCTokenizer(), FakeESMCModel(), torch.device("cpu"), 60
    )[0]
    assert result.per_residue.shape == (3, STAGE.ESMC_DIMENSION)
    assert result.pooled.shape == (STAGE.ESMC_DIMENSION,)
    # Residues occupy token positions 1, 2, 3. CLS=0 and EOS=4 are excluded.
    assert np.all(result.pooled == 62)


def test_esmc_config_and_dynamic_store_width(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type":"esmfold2","esmc_config":{}}')
    (checkpoint / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    path = config_file(
        tmp_path,
        model={
            "backend": "esmc", "name": STAGE.DEFAULT_ESMC_MODEL,
            "checkpoint": str(checkpoint), "layer": 60,
            "precision": "bfloat16", "attention": "sdpa",
        },
    )
    config = STAGE.load_config(path)
    assert config.backend == "esmc"
    assert config.embedding_dimension == STAGE.ESMC_DIMENSION
    assert config.embedding_layer == 60
    dataset = config.datasets[0]
    dataset.output_dir.mkdir()
    record = STAGE.load_fasta(dataset.fasta)[0]
    result = STAGE.EmbeddingResult(
        record,
        np.zeros(STAGE.ESMC_DIMENSION, dtype=np.float32),
        np.zeros((record.sequence_length, STAGE.ESMC_DIMENSION), dtype=np.float32),
    )
    with STAGE.EmbeddingStore(
        dataset, config.model_name, True, False, config.embedding_dimension,
        config.backend, config.embedding_layer, config.model_signature,
    ) as store:
        store.append(result)
        store.verify()
    with h5py.File(dataset.output_dir / "per_protein_embeddings.h5") as handle:
        assert handle["embeddings"].shape == (1, STAGE.ESMC_DIMENSION)
        assert handle.attrs["backend"] == "esmc"
        assert handle.attrs["embedding_layer"] == 60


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


def slicing_config(tmp_path, records=None):
    import csv
    if records is None:
        records = (("Aax_HD1_pred_augustus_g1_p1_strain_F_SAMN1", "ACDEFG"),)
    source = fasta(tmp_path / "input.faa", records)
    annotation = tmp_path / "annotation"
    (annotation / "summary").mkdir(parents=True)
    (annotation / "intermediate").mkdir()
    fasta(annotation / "intermediate/combined_proteins.fasta", records)
    with (annotation / "summary/protein_annotations.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["protein_id", "protein_length", "has_homeodomain", "selected_hd_start", "selected_env_from"], delimiter="\t")
        writer.writeheader()
        for identifier, sequence in records:
            writer.writerow(dict(protein_id=identifier, protein_length=len(sequence), has_homeodomain=True,
                                 selected_hd_start=5, selected_env_from=4))
    path = config_file(tmp_path, {"one": {"fasta": str(source), "output_dir": str(tmp_path / "one")}},
                       slicing={"hd_annotation_dir": str(annotation)})
    # config_file's default FASTA helper rewrites input.faa; restore this fixture.
    fasta(source, records)
    return path


def test_full_context_slice_pool_and_cpu_cache_reuse(tmp_path, monkeypatch):
    path = slicing_config(tmp_path)
    config = STAGE.load_config(path)
    calls = []

    class ContextModel(FakeModel):
        def __call__(self, input_ids, attention_mask):
            calls.append(1)
            result = super().__call__(input_ids, attention_mask)
            # All residue states depend on the full protein's token count.
            result.last_hidden_state += attention_mask.sum(dim=1)[:, None, None]
            return result

    monkeypatch.setattr(STAGE, "require_cuda_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(STAGE, "load_tokenizer_and_model", lambda *_: (FakeTokenizer(), ContextModel()))
    monkeypatch.setattr(STAGE.torch.cuda, "get_device_name", lambda *_: "fake GPU")
    STAGE.run(config)
    root = config.datasets[0].output_dir
    sliced = root / "slices/pre_homeodomain"
    full_rows, sliced_rows = [STAGE.read_metadata(d / "metadata.tsv") for d in (root, sliced)]
    with h5py.File(root / "per_residue_embeddings.h5") as full, h5py.File(sliced / "per_residue_embeddings.h5") as short, h5py.File(sliced / "per_protein_embeddings.h5") as pooled:
        values = full[full_rows[0]["residue_dataset"]][:]
        extracted = short[sliced_rows[0]["residue_dataset"]]
        assert np.array_equal(extracted[:], values[:3])
        assert np.all(pooled["embeddings"][0] == 9)  # full context (7 tokens) + mean(1,2,3)
        assert extracted.attrs["source_end"] == 3
        assert extracted.attrs["embedding_context"] == "full_length"
    assert len(calls) == 1
    before = STAGE.file_sha256(root / "per_residue_embeddings.h5")
    monkeypatch.setattr(STAGE, "load_tokenizer_and_model", lambda *_: pytest.fail("CPU slice reuse loaded model"))
    STAGE.run(STAGE.replace(config, overwrite=True), slices_only=True)
    assert STAGE.file_sha256(root / "per_residue_embeddings.h5") == before
    STAGE.run(STAGE.replace(config, resume=True), slices_only=True)
    assert len(STAGE.read_metadata(sliced / "metadata.tsv")) == 1
    # CPU analysis selects pooled means from the full-context extracted view.
    from scripts.embeddings.analysis.clustering.pipeline import load_inputs
    from scripts.embeddings.analysis.clustering.pipeline import load_pooled
    for representation in ("pooled",):
        metadata, sequences, provenance = load_inputs({"embedding_config": str(path), "reference_datasets": [],
                                                      "representation": representation, "embedding_view": "pre_homeodomain"})
        assert list(sequences.values()) == ["ACD"]
        assert metadata.sequence_length.tolist() == ["3"]
        assert provenance[0]["slicing"]["embedding_context"] == "full_length"
        if representation == "pooled":
            assert np.all(load_pooled(metadata) == 9)
    fasta(config.datasets[0].fasta, ((full_rows[0]["protein_id"], "AAAAAA"),))
    with pytest.raises(ValueError, match="FASTA changed after slice generation"):
        load_inputs({"embedding_config": str(path), "reference_datasets": [],
                     "representation": "pooled", "embedding_view": "pre_homeodomain"})


def test_pre_hd_envelope_fallback_and_invalid_coordinates(tmp_path):
    config = STAGE.load_config(slicing_config(tmp_path))
    summary = config.hd_annotation_dir / "summary/protein_annotations.tsv"
    text = summary.read_text()
    summary.write_text(text.replace("\t5\t4", "\t5\t"))
    plans = STAGE.prepare_slice_plans(config, [(d, STAGE.load_fasta(d.fasta)) for d in config.datasets])
    assert plans["one"][0][0][1:] == (4, "selected_hd_start")
    summary.write_text(text.replace("\t5\t4", "\t5\t0"))
    with pytest.raises(STAGE.ConfigError, match="Invalid HD boundary"):
        STAGE.prepare_slice_plans(config, [(d, STAGE.load_fasta(d.fasta)) for d in config.datasets])


def test_slice_validation_rejects_stale_annotations_before_outputs(tmp_path):
    path = slicing_config(tmp_path)
    config = STAGE.load_config(path)
    fasta(config.datasets[0].fasta, (("Aax_HD1_pred_augustus_g1_p1_strain_F_SAMN1", "AAAAAA"),))
    with pytest.raises(STAGE.ConfigError, match="Stale HD annotation"):
        STAGE.run(config)
    assert not config.datasets[0].output_dir.exists()


def test_slice_resume_rejects_changed_boundaries(tmp_path, monkeypatch):
    config = STAGE.load_config(slicing_config(tmp_path))
    monkeypatch.setattr(STAGE, "require_cuda_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(STAGE, "load_tokenizer_and_model", lambda *_: (FakeTokenizer(), FakeModel()))
    monkeypatch.setattr(STAGE.torch.cuda, "get_device_name", lambda *_: "fake GPU")
    STAGE.run(config)
    summary = config.hd_annotation_dir / "summary/protein_annotations.tsv"
    summary.write_text(summary.read_text().replace("\t5\t4", "\t5\t3"))
    with pytest.raises(ValueError, match="Cannot resume changed slice"):
        STAGE.run(STAGE.replace(config, resume=True), slices_only=True)


def test_missing_hd_and_empty_prefix_are_explicit_exclusions(tmp_path):
    config = STAGE.load_config(slicing_config(tmp_path, (("good", "ACDEFG"), ("noHD", "ACDEFG"), ("empty", "ACDEFG"))))
    summary = config.hd_annotation_dir / "summary/protein_annotations.tsv"
    text = summary.read_text().replace("noHD\t6\tTrue\t5\t4", "noHD\t6\tFalse\t\t")
    summary.write_text(text.replace("empty\t6\tTrue\t5\t4", "empty\t6\tTrue\t1\t1"))
    plans = STAGE.prepare_slice_plans(config, [(d, STAGE.load_fasta(d.fasta)) for d in config.datasets])
    selected, excluded = plans["one"]
    assert len(selected) == 1
    assert excluded == [{"protein_id": "noHD", "reason": "no_homeodomain"},
                        {"protein_id": "empty", "reason": "empty_pre_homeodomain"}]
