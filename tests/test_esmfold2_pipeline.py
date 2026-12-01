"""CPU contract tests. Fake folds are test fixtures, never scientific outputs."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import yaml

PIPELINE = Path(__file__).resolve().parents[1] / "scripts/esmfold2"
sys.path.insert(0, str(PIPELINE.parent))
from esmfold2.common import DEFAULT_CONFIG, load_config, load_manifest, parse_id, read_tsv
from esmfold2.preparation.prepare import prepare
from esmfold2.prediction.predict import predict, run_root
from esmfold2.quality_control.qc import collect, compare_reference
from esmfold2.pipeline import submission_commands, submit
from esmfold2.structures import confidence_metrics, matched_slice, read_structure, superposed_rmsd


def cif(sequence, confidence=85, sequences=None):
    from Bio.PDB import Atom, Chain, Model, Residue, Structure, MMCIFIO
    from Bio.SeqUtils import seq3
    structure = Structure.Structure("test")
    model = Model.Model(0)
    structure.add(model)
    for index, seq in enumerate(sequences or [sequence]):
        chain = Chain.Chain(chr(65 + index))
        model.add(chain)
        for i, aa in enumerate(seq):
            residue = Residue.Residue((" ", i + 1, " "), seq3(aa).upper(), "")
            residue.add(Atom.Atom("CA", np.array([i * 3.8, index * 10., 0.]), confidence, 1., " ", " CA ", i + 1, "C"))
            chain.add(residue)
    output = io.StringIO()
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(output)
    return output.getvalue()


@pytest.fixture
def config_file(tmp_path):
    config = load_config(DEFAULT_CONFIG, "Aa_monomer")
    config.pop("run")
    config.pop("visualization", None)
    config["inputs"].pop("allele_directory")
    config["execution"]["targets_per_task"] = 4
    config["execution"]["reuse_from"] = []
    config["execution"].pop("auto_resources", None)
    fasta = tmp_path / "predicted.faa"
    fasta.write_text(">Aa6_HD1_pred_g1_Strain_ai1\nACDEFG\n"
                     ">Aa6_HD2_pred_g2_Strain_ti2\nACDEFGH\n"
                     ">Aax_HD1_pred_unassigned\nACDE\n"
                     ">Ab3_HD1_pred_beta\nACDE\n")
    reference = tmp_path / "reference.faa"
    reference.write_text(">Aa6_HD1_ref_uniprot_Z6_Strain_Q1\nACDEFG\n")
    config["inputs"]["fastas"] = [{"path": str(fasta), "source": "predicted"},
                                  {"path": str(reference), "source": "reference"}]
    config["inputs"]["require_assigned_predictions"] = True
    config["output"]["directory"] = str(tmp_path / "output")
    config["model"]["seeds"] = [1, 2, 3, 4, 5]
    config["model"]["esmc_transformer_engine"] = None
    config["qc"]["af3"]["enabled"] = False
    config["qc"]["dpi"] = 40
    config["sae"]["enabled"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_ids_preserve_strain_instances():
    value = "Aa6_HD2_pred_augustus_g1_p2_ScFoo_ai1_ti2_GCA_123"
    result = parse_id(value, "predicted")
    assert result["protein_id"] == value
    assert result["allele"] == "Aa6"
    assert result["hd_class"] == "AaHD2"
    assert not result["af3_reference"]
    assert not parse_id("Aax_HD1_pred_foo", "predicted")["assigned"]
    assert parse_id("AbNOVEL002_HD2_pred_foo", "predicted")["assigned"]
    assert not parse_id("Aa6+7_HD1_pred_foo", "predicted")["assigned"]
    assert parse_id("Aa6_HD1_cand_manual_foo", "reference")["af3_reference"]


def test_prepare_deterministic_and_filtered(config_file):
    first, second = prepare(config_file), prepare(config_file)
    assert first == second
    manifest = load_manifest(first)
    assert len(manifest["targets"]) == 3
    assert {t["source"] for t in manifest["targets"]} == {"predicted", "reference"}
    assert {t["reason"] for t in manifest["excluded"]} == {
        "unassigned_or_ambiguous_allele", "sublocus_not_selected"}
    assert json.loads((first.parent / "summary.json").read_text())["models_requested"] == 15


def test_no_assigned_predictions_fails(config_file):
    config = yaml.safe_load(config_file.read_text())
    Path(config["inputs"]["fastas"][0]["path"]).write_text(">Aax_HD1_pred_foo\nACDE\n")
    with pytest.raises(ValueError, match="No assigned predicted"):
        prepare(config_file)


def test_config_strict_and_beta_supported(config_file):
    config = yaml.safe_load(config_file.read_text())
    config["inputs"]["subloci"] = ["Ab"]
    config_file.write_text(yaml.safe_dump(config))
    assert len(load_manifest(prepare(config_file))["targets"]) == 1
    config["model"]["unknown"] = True
    config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="requires exactly"):
        load_config(config_file)


def test_manifest_tampering_detected(config_file):
    path = prepare(config_file)
    data = json.loads(path.read_text())
    data["targets"][0]["sequence"] = "WRONG"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Manifest has changed"):
        load_manifest(path)


def test_duplicate_ids_rejected(config_file):
    config = yaml.safe_load(config_file.read_text())
    Path(config["inputs"]["fastas"][0]["path"]).write_text(
        ">Aa1_HD1_pred_x\nACD\n>Aa1_HD1_pred_x\nEFG\n")
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(config_file)


def test_confidence_scale_and_geometry():
    sequence, ca, plddt = read_structure(cif("ACDE", 83))
    assert sequence == "ACDE"
    assert np.all(plddt == 83)
    stats = confidence_metrics(plddt, np.ones((4, 4)) * 5)
    assert stats["mean_plddt"] == 83
    assert stats["fraction_below_low"] == 0
    assert stats["mean_offdiagonal_pae"] == 5
    assert superposed_rmsd(ca, ca + [2, 7, 1]) < 1e-5
    with pytest.raises(ValueError, match="PAE"):
        confidence_metrics(plddt, np.full((4, 4), np.nan))


def test_shared_af3_runs_once_for_both_monomers(tmp_path, monkeypatch):
    from esmfold2.af3_comparison import report, submission
    from esmfold2.common import digest, file_sha, save_json, write_tsv

    af3 = {"enabled": True, "submission_manifest": str(tmp_path / "af3.tsv"),
           "output_directory": str(tmp_path)}
    paths, submitted = [], []
    for locus, job in [("Aa", "111"), ("Ab", "222")]:
        protein = locus + "1_HD1_ref"
        target = {**parse_id(protein, "reference"), "sequence": "ACDEFG",
                  "relative_directory": "proteins/test"}
        config = {"run": {"name": locus + "_monomer", "mode": "monomer"},
                  "output": {"directory": str(tmp_path / locus)}, "qc": {"af3": af3},
                  "slurm": {"qc_partition": "cpu", "qc_qos": ""}}
        manifest = {"code": {}, "targets": [target], "config": config, "smoke": False}
        manifest["fingerprint"] = digest(manifest)
        path = tmp_path / (locus + ".json")
        save_json(path, manifest)
        paths.append(path)
        root = run_root(manifest)
        save_json(root / "submission.json", {"qc_job_id": job})
        save_json(root / "qc/summary.json", {"complete_proteins": 1, "incomplete_proteins": 0})
        model = root / "proteins/test/selected.cif"
        model.parent.mkdir(parents=True)
        model.write_text(cif("ACDEFG", 90))
        save_json(model.parent / "selection.json", {"selected_cif_sha256": file_sha(model)})
        if locus == "Ab":
            directory = tmp_path / protein
            directory.mkdir()
            (directory / (protein + "_model.cif")).write_text(cif("CDEF", 80))
            raw = directory / "input.json"
            save_json(raw, {"sequences": [{"protein": {"sequence": "CDEF"}}]})
            submitted.append(dict(sequence_id=protein, build_status="success", af3_job_name=protein,
                                  raw_json_path=str(raw), sequence_sha256=hashlib.sha256(b"CDEF").hexdigest()))
    write_tsv(af3["submission_manifest"], submitted, list(submitted[0]))
    commands = []
    def fake_submit(command, text):
        commands.append(command)
        return "333"
    monkeypatch.setattr(submission.subprocess, "check_output", fake_submit)
    submission.schedule(*paths)
    submission.schedule(*paths)
    assert len(commands) == 1 and "--dependency=afterok:111:222" in commands[0]
    _, output = submission.pair_inputs(*paths)
    report.combine(*paths, output)
    rows = read_tsv(output / "reference_controls.tsv")
    assert [row["status"] for row in rows] == ["skipped", "compared"]
    assert rows[1]["matched_residues"] == "4"
    assert (output / "shared_reference_confidence.png").is_file()
    with pytest.raises(ValueError):
        submission.pair_inputs(*reversed(paths))


def test_cropped_matching_is_exact_and_unique():
    assert matched_slice("ACDEFGH", "DEF") == slice(2, 5)
    with pytest.raises(ValueError):
        matched_slice("ACDACD", "ACD")
    with pytest.raises(ValueError):
        matched_slice("ACDEFGH", "WWW")


def test_af3_comparison_references_only(tmp_path):
    protein_id = "Aa6_HD1_ref_uniprot_Z6_Strain_Q1"
    target = {**parse_id(protein_id, "reference"), "sequence": "ACDEFG"}
    esm = tmp_path / "esm.cif"
    esm.write_text(cif("ACDEFG", 90))
    directory = tmp_path / protein_id
    directory.mkdir()
    (directory / f"{protein_id}_model.cif").write_text(cif("CDEF", 80))
    raw = tmp_path / "input.json"
    raw.write_text(json.dumps({"sequences": [{"protein": {"sequence": "CDEF"}}]}))
    submitted = {protein_id: {"build_status": "success", "af3_job_name": protein_id,
                             "raw_json_path": str(raw),
                             "sequence_sha256": hashlib.sha256(b"CDEF").hexdigest()}}
    row = compare_reference(target, esm, submitted, tmp_path)
    assert row["status"] == "compared"
    assert (row["matched_start"], row["matched_end"]) == (2, 5)
    assert row["ca_rmsd_A"] < 1e-5
    assert row["esm_mean_plddt_matched"] == 90
    target["af3_reference"] = False
    assert compare_reference(target, esm, submitted, tmp_path)["reason"] == "not_a_reference_control"
    target["af3_reference"] = True
    assert compare_reference(target, esm, {}, tmp_path)["reason"] == "not_in_successful_af3_submission"
    submitted[protein_id]["sequence_sha256"] = "wrong"
    assert "hash mismatch" in compare_reference(target, esm, submitted, tmp_path)["reason"]


@pytest.fixture
def fake_native(monkeypatch):
    import torch
    import esmfold2.prediction.predict as module
    calls = []
    monkeypatch.setattr(module, "validate_installation", lambda c: {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "TEST FIXTURE")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 12345)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    class Model:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()
        def eval(self):
            return self
        def set_kernel_backend(self, backend):
            pass
    class Builder:
        def fold(self, model, input, **kwargs):
            sequences = [chain.sequence for chain in input.sequences]
            seq = "".join(sequences)
            calls.append((seq, kwargs))
            seed = kwargs["seed"]
            return types.SimpleNamespace(
                plddt=torch.tensor([.85] * len(seq)), ptm=.5 + seed * .01, iptm=.75,
                pae=torch.ones(len(seq), len(seq)) * 4,
                complex=types.SimpleNamespace(to_mmcif=lambda: cif(seq, 85, sequences)),
            )
    fake = types.ModuleType("esm.models.esmfold2")
    fake.EsmFold2Model = Model
    fake.ESMFold2InputBuilder = Builder
    fake.ProteinInput = types.SimpleNamespace
    fake.StructurePredictionInput = types.SimpleNamespace
    monkeypatch.setitem(sys.modules, "esm.models.esmfold2", fake)
    return calls


def test_prediction_resume_qc_and_corrupt_retry(config_file, fake_native):
    path = prepare(config_file)
    manifest = load_manifest(path)
    predict(path, 0)
    assert len(fake_native) == 15
    assert all(call[1]["num_diffusion_samples"] == 1 for call in fake_native)
    predict(path, 0)
    assert len(fake_native) == 15
    root = run_root(manifest)
    assert collect(path)
    selected = read_tsv(root / "qc/tables/proteins.tsv")
    assert len(selected) == 3
    assert {r["seed"] for r in selected} == {"5"}
    assert {r["mean_plddt"] for r in selected} == {"85.0"}
    assert len(read_tsv(root / "qc/tables/samples.tsv")) == 15
    assert list((root / "qc/plots/alleles").glob("*.png"))
    target = manifest["targets"][0]
    broken = root / "predictions" / target["target_key"] / "seed_1/model.cif"
    broken.write_text("BROKEN")
    assert not collect(path)
    summary = json.loads((root / "qc/summary.json").read_text())
    assert summary["valid_samples"] == 14
    assert summary["complete_proteins"] == 2
    assert not (root / "selected" / f"{target['target_key']}.cif").exists()
    predict(path, 0)
    assert len(fake_native) == 16
    assert collect(path)


def test_qc_reports_entirely_missing_run(config_file):
    path = prepare(config_file)
    assert not collect(path)
    summary = json.loads((run_root(load_manifest(path)) / "qc/summary.json").read_text())
    assert summary["complete_proteins"] == 0
    assert summary["expected_samples"] == 15


def test_failed_seed_is_reported_and_other_seeds_continue(config_file, fake_native, monkeypatch):
    builder = sys.modules["esm.models.esmfold2"].ESMFold2InputBuilder
    original = builder.fold
    def fail_one_seed(self, model, input, **kwargs):
        if kwargs["seed"] == 3:
            raise RuntimeError("TEST simulated fold failure")
        return original(self, model, input, **kwargs)
    monkeypatch.setattr(builder, "fold", fail_one_seed)
    path = prepare(config_file)
    with pytest.raises(RuntimeError, match="3 seeded predictions failed"):
        predict(path, 0)
    assert len(fake_native) == 12
    assert not collect(path)
    root = run_root(load_manifest(path))
    states = read_tsv(root / "qc/tables/sample_status.tsv")
    assert sum(row["state"] == "failed" for row in states) == 3
    assert not list((root / "selected").glob("*.cif"))
    monkeypatch.setattr(builder, "fold", original)
    predict(path, 0)
    assert len(fake_native) == 15
    assert collect(path)


def test_multitask_partition_and_invalid_index(config_file, fake_native):
    config = yaml.safe_load(config_file.read_text())
    config["execution"]["targets_per_task"] = 2
    config_file.write_text(yaml.safe_dump(config))
    path = prepare(config_file)
    manifest = load_manifest(path)
    assert manifest["task_count"] == 2
    with pytest.raises(ValueError, match="No targets"):
        predict(path, 2)
    predict(path, 1)
    assert len(fake_native) == 5
    assert not collect(path)
    predict(path, 0)
    assert len(fake_native) == 15
    assert collect(path)


def test_submit_dry_run_never_calls_scheduler(config_file, monkeypatch, capsys):
    import subprocess
    path = prepare(config_file)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: pytest.fail("Unexpected submission"))
    submit(path)
    assert "DRY RUN" in capsys.readouterr().out
    array, qc = submission_commands(path, load_manifest(path))
    assert "--array=0-0%4" in array
    assert "--dependency=afterany:ARRAY_JOB_ID" in qc
    assert "--gres=gpu:1" in array
    assert "--qos=cpu" in qc
    assert "--partition=lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-hgx-h100-94x4" in array


def test_regions_validate_coordinates(config_file, tmp_path):
    config = yaml.safe_load(config_file.read_text())
    regions = tmp_path / "regions.tsv"
    regions.write_text("protein_id\tregion\tstart\tend\nAa6_HD1_pred_g1_Strain_ai1\tHD\t2\t999\n")
    config["qc"]["regions_tsv"] = str(regions)
    config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Invalid region"):
        prepare(config_file)


def test_sae_configuration_rejects_masked_inputs(config_file):
    config = yaml.safe_load(config_file.read_text())
    config["sae"]["enabled"] = True
    config["model"]["lm_mask_pct"] = .1
    config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="unmasked"):
        load_config(config_file)


def test_capture_hook_preserves_forward_rng_and_strips_special_tokens(config_file, tmp_path):
    import torch
    from esmfold2.prediction.capture import capture_during_fold, valid_capture, cache_directory
    config = load_config(config_file)
    config["sae"]["enabled"] = True
    seq = "ACDE"
    target = {"sequence": seq, "length": len(seq), "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest()}
    class Backbone(torch.nn.Module):
        def forward(self, input_ids):
            return types.SimpleNamespace(hidden_states=torch.arange(81., dtype=torch.float32)[:, None, None, None]
                                         .expand(81, 1, len(seq) + 3, 2560))
    backbone = Backbone().eval()
    model = types.SimpleNamespace(esmc=backbone)
    tokens = torch.tensor([[0, 5, 23, 13, 9, 2, 1]])
    expected = backbone(input_ids=tokens)
    rng = torch.random.get_rng_state().clone()
    with capture_during_fold(model, tmp_path, target, config):
        observed = backbone(input_ids=tokens)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.equal(expected.hidden_states, observed.hidden_states)
    assert not backbone._forward_hooks
    assert valid_capture(tmp_path, target, config)
    with np.load(cache_directory(tmp_path, target) / "layer60.npz") as saved:
        assert saved["embeddings"].shape == (4, 2560)
        assert np.all(saved["embeddings"] == 60)
    tokens[0, 1] = 32
    other = tmp_path / "masked"
    with pytest.raises(ValueError, match="tokens differ"):
        with capture_during_fold(model, other, target, config):
            backbone(input_ids=tokens)
    assert not backbone._forward_hooks


def test_native_sae_chunking_matches_direct_forward():
    import torch
    from esm.models.esmc.sae import EsmcSaeLayer, EsmcSaeParams
    from esmfold2.sae_annotation.annotate import encode_residues, feature_statistics
    # Small CPU fixture, never a scientific output or downloaded checkpoint.
    torch.manual_seed(3)
    layer = EsmcSaeLayer(EsmcSaeParams(d_model=8, codebook_dim=128, k=64, layer=60)).eval()
    with torch.no_grad():
        layer.W_enc.normal_(std=.2)
        layer.W_dec.normal_(std=.2)
    states = np.arange(96, dtype=np.float32).reshape(12, 8)
    arrays = encode_residues(layer, states, np.ones(128) * 2, np.ones(128) * 4, 3)
    reconstructed = np.zeros((12, 128))
    np.put_along_axis(reconstructed, arrays["feature_ids"], arrays["raw"], axis=1)
    with torch.no_grad():
        expected = layer(torch.from_numpy(states)).feature_magnitudes.numpy()
    np.testing.assert_allclose(reconstructed, expected, atol=1e-6)
    np.testing.assert_allclose(arrays["normalized"], arrays["raw"] / 2)
    peaks, means, counts = feature_statistics(arrays)
    np.testing.assert_allclose(peaks[:128], expected.max(axis=0) / 2, atol=1e-6)
    np.testing.assert_allclose(means[:128], expected.mean(axis=0) / 2, atol=1e-6)
    np.testing.assert_equal(counts[:128], (expected > 0).sum(axis=0))


def test_transformer_engine_has_separate_prediction_and_sae_cache_identity(config_file, tmp_path):
    from esmfold2.prediction.capture import DIMENSION, save_capture, valid_capture
    from esmfold2.prediction.reuse import folding_signature

    baseline = load_config(config_file)
    legacy = {**baseline, "model": baseline["model"].copy()}
    del legacy["model"]["esmc_transformer_engine"]
    fused = {**baseline, "model": {**baseline["model"], "esmc_transformer_engine": "2.15.0"}}
    sequence = "ACDE"
    sha = hashlib.sha256(sequence.encode()).hexdigest()
    assert folding_signature(baseline, sha, 1) == folding_signature(legacy, sha, 1)
    assert folding_signature(baseline, sha, 1) != folding_signature(fused, sha, 1)

    target = {"sequence_sha256": sha, "sequence": sequence, "length": len(sequence)}
    states = np.zeros((len(sequence), DIMENSION), dtype=np.float32)
    save_capture(tmp_path, target, baseline, states, source="test")
    assert valid_capture(tmp_path, target, legacy)
    assert not valid_capture(tmp_path, target, fused)
    save_capture(tmp_path, target, fused, states, source="test")
    assert valid_capture(tmp_path, target, fused)
    assert not valid_capture(tmp_path, target, baseline)


def test_cross_run_reuse_does_not_refold_for_qc_change(config_file, fake_native):
    original = prepare(config_file)
    predict(original, 0)
    assert len(fake_native) == 15
    config = yaml.safe_load(config_file.read_text())
    config["qc"]["dpi"] += 1
    config_file.write_text(yaml.safe_dump(config))
    updated = prepare(config_file)
    assert updated != original
    predict(updated, 0)
    assert len(fake_native) == 15
    root = run_root(load_manifest(updated))
    task = json.loads((root / "tasks/task_0_status.json").read_text())
    assert task["reused_samples"] == 15
    assert collect(updated)
    config["model"]["num_loops"] += 1
    config_file.write_text(yaml.safe_dump(config))
    changed = prepare(config_file)
    predict(changed, 0)
    assert len(fake_native) == 30


def test_reference_source_includes_manual_candidates(config_file):
    config = yaml.safe_load(config_file.read_text())
    reference = Path(config["inputs"]["fastas"][1]["path"])
    with reference.open("a") as handle:
        handle.write(">Aa6_HD1_cand_manual_not_reference\nACDEFG\n")
    manifest = load_manifest(prepare(config_file))
    manual = next(t for t in manifest["targets"] if "_cand_manual_" in t["protein_id"])
    assert manual["source"] == "reference"
    assert manual["af3_reference"]


def test_sae_submission_depends_on_qc_and_uses_cpu(config_file, monkeypatch):
    import esmfold2.pipeline as pipeline
    import esmfold2.prediction.predict as prediction
    import esmfold2.sae_annotation.assets as assets
    config = yaml.safe_load(config_file.read_text())
    config["sae"]["enabled"] = True
    config_file.write_text(yaml.safe_dump(config))
    manifest = prepare(config_file)
    monkeypatch.setattr(prediction, "validate_installation", lambda c: {})
    monkeypatch.setattr(assets, "validate", lambda c: {})
    calls = []
    def scheduler(command, **kwargs):
        calls.append(command)
        return str(101 + len(calls))
    monkeypatch.setattr(pipeline.subprocess, "check_output", scheduler)
    submit(manifest, execute=True)
    assert len(calls) == 3
    assert "--dependency=afterany:102" in calls[1]
    assert "--dependency=afterany:103" in calls[2]
    assert not any("gres=gpu" in arg for arg in calls[2])


def test_annotation_plots_explicit_denominators(tmp_path):
    from esmfold2.sae_annotation.plots import plot_catalogue, plot_protein
    target = {"protein_id": "Aa1_HD2_ref_Y1", "target_key": "example", "length": 4,
              "allele": "Aa1", "hd_class": "AaHD2", "source": "reference"}
    dictionary = [{"summary": "Example feature", "category": "Structural motif"}]
    settings = {"dpi": 40, "top_features": 1}
    plot_protein(tmp_path, target, [0], np.ones((1, 4)), dictionary, np.ones(4) * 85, [], settings)
    record = {"target": target, "peaks": np.ones(1), "counts": np.ones(1, dtype=int) * 4}
    plot_catalogue(tmp_path, [record], dictionary, {"Structural motif": 4},
                   {("Structural motif", "Structural motif"): 4}, {1: 4}, 4, settings)
    assert len(list((tmp_path / "plots").rglob("*.png"))) == 5


def test_annotation_stage_with_pinned_native_sae(config_file, monkeypatch):
    from esmfold2.prediction.capture import save_capture
    import esmfold2.sae_annotation.annotate as stage
    config = yaml.safe_load(config_file.read_text())
    if not (Path(config["sae"]["directory"]) / "installation.json").exists():
        pytest.skip("Pinned SAE assets not installed")
    config["sae"].update(enabled=True, top_features=2, dpi=40)
    config_file.write_text(yaml.safe_dump(config))
    path = prepare(config_file)
    manifest = load_manifest(path)
    root = run_root(manifest)
    for target in manifest["targets"]:
        # Synthetic unit-test states stay inside pytest's temporary directory.
        states = np.random.default_rng(42).normal(size=(target["length"], 2560)).astype(np.float32)
        save_capture(root, target, manifest["config"], states, source="synthetic_unit_test_only")
    assert stage.annotate(path)
    summary = json.loads((root / "sae/summary.json").read_text())
    assert summary["annotated_proteins"] == 3
    assert summary["unique_sequences"] == 2
    assert summary["residue_instances"] == 19
    assert len(list((root / "sae/plots/proteins").glob("*.png"))) == 3
    assert (root / "sae/annotation_complete.json").exists()
    monkeypatch.setattr(stage, "encode_residues", lambda *a: pytest.fail("Cached activations recomputed"))
    assert stage.annotate(path)


@pytest.fixture
def catalogue_config(config_file, tmp_path):
    from esmfold2.common import write_tsv
    base = tmp_path / "catalogue"
    assignments = [dict(renamed_protein_id=pid, original_protein_id=pid,
                        assigned_allele="Aa6", hd_type=hd, gene_slot=1, cluster_label=hd + "C01")
                   for pid, hd in [("Aa6_HD1_pred_g1_Strain_ai1", "HD1"),
                                   ("Aa6_HD2_pred_g2_Strain_ti2", "HD2")]]
    references = [dict(Protein_header="Aa6_HD1_ref_uniprot_Z6_Strain_Q1", Allele="Aa6",
                       normalized_hd_type="HD1", cluster_label="HD1C01", join_status="joined", is_noise="false")]
    write_tsv(base / "tables/assignments/allele_assignment.tsv", assignments, list(assignments[0]))
    write_tsv(base / "tables/assignments/gene_numbering.tsv", assignments, list(assignments[0]))
    write_tsv(base / "tables/references/reference_cluster_membership.tsv", references, list(references[0]))
    config = yaml.safe_load(config_file.read_text())
    config["inputs"]["allele_directory"] = str(base)
    config["model"]["seeds"] = [1]
    config_file.write_text(yaml.safe_dump(config))
    return config_file


def test_catalogue_monomer_end_to_end(catalogue_config, fake_native):
    from esmfold2.common import target_directory
    path = prepare(catalogue_config)
    manifest = load_manifest(path)
    assert len(manifest["targets"]) == 2
    assert sum(t["member_count"] for t in manifest["targets"]) == 3
    predict(path, 0)
    assert collect(path)
    for target in manifest["targets"]:
        assert (target_directory(run_root(manifest), target) / "plots/quality.png").exists()


@pytest.mark.parametrize("case", ["valid", "noise", "duplicate", "unmapped"])
def test_manual_reference_cluster_fallback(catalogue_config, tmp_path, case):
    from esmfold2.common import write_tsv
    config = yaml.safe_load(catalogue_config.read_text())
    pid = "Aa6_HD1_cand_manual_Z6_example"
    reference = Path(config["inputs"]["fastas"][1]["path"])
    reference.write_text(reference.read_text() + f">{pid}\nACDEFA\n")
    raw = tmp_path / "raw_clusters.tsv"
    row = dict(protein_id=pid, is_noise="True" if case == "noise" else "False",
               biological_class="Aa HD1", hd_type="HD1", locus="Aa",
               cluster_label="99" if case == "unmapped" else "0")
    write_tsv(raw, [row, row] if case == "duplicate" else [row], list(row))
    mapping = dict(biological_class="Aa HD1", assignment_source=str(raw),
                   raw_cluster_label="0", cluster_id="HD1C01")
    write_tsv(Path(config["inputs"]["allele_directory"]) / "tables/references/cluster_id_mapping.tsv",
              [mapping], list(mapping))
    if case != "valid":
        with pytest.raises(ValueError):
            prepare(catalogue_config)
        return
    manifest = load_manifest(prepare(catalogue_config))
    manual = next(t for t in manifest["targets"] if t["protein_id"] == pid)
    assert manual["source"] == "reference"
    assert manual["cluster_label"] == "HD1C01"
    assert manual["hd_gene"] == "HD1_1"
    assert manual["reference_count"] == 1
    assert manual["relative_directory"].startswith("proteins/Aa6/HD1_1/")
    assert any(r["path"] == str(raw) and r["sha256"] for r in manifest["inputs"])


def test_measured_auto_resources(catalogue_config, fake_native):
    smoke_path = prepare(catalogue_config, smoke=True)
    predict(smoke_path, 0)
    assert collect(smoke_path)
    config = yaml.safe_load(catalogue_config.read_text())
    config["execution"]["auto_resources"] = {
        "smoke_manifests": [str(smoke_path)], "max_array_tasks": 1,
        "safety_factor": 4, "overhead_minutes": 10}
    catalogue_config.write_text(yaml.safe_dump(config))
    full = load_manifest(prepare(catalogue_config))
    assert full["task_count"] == 1
    assert full["config"]["execution"]["targets_per_task"] == 2
    assert full["resource_plan"]["allocated_seconds"] >= full["resource_plan"]["required_seconds"]
    # Corrupted sample evidence must not silently become a runtime estimate.
    from esmfold2.common import target_directory
    smoke = load_manifest(smoke_path)
    (target_directory(run_root(smoke), smoke["targets"][0]) / "seed_1/model.cif").write_text("broken")
    with pytest.raises(ValueError, match="integrity"):
        prepare(catalogue_config)


@pytest.mark.parametrize("count,batch,tasks", [(172, 9, 20), (351, 18, 20), (1, 1, 1), (20, 1, 20)])
def test_batch_calculator(count, batch, tasks):
    from esmfold2.preparation.resources import calculate_resources
    settings = {"max_array_tasks": 20, "safety_factor": 4, "overhead_minutes": 10}
    plan = calculate_resources(count, 1, 162, 69, settings, "01:00:00")
    assert plan["targets_per_task"] == batch
    assert plan["array_tasks"] == tasks
    assert plan["allocated_seconds"] >= 4 * (162 + batch * 69) + 600
    assert plan["allocated_seconds"] >= 3600
    assert plan["allocated_seconds"] % 900 == 0


def test_native_multimer_path_and_chain_qc(catalogue_config, fake_native, tmp_path):
    from esmfold2.common import target_directory, selected_path
    config_file = catalogue_config
    config = yaml.safe_load(config_file.read_text())
    config["model"]["seeds"] = [1]
    pairs = tmp_path / "pairs.tsv"
    pair_header = "pair_id\tprotein_a\tprotein_b"
    pair = "fixture_pair\tAa6_HD1_pred_g1_Strain_ai1\tAa6_HD2_pred_g2_Strain_ti2"
    pairs.write_text(f"{pair_header}\n{pair}\n")
    config["runs"] = {"multimer": {"mode": "multimer", "subloci": ["Aa"], "pairs_tsv": str(pairs)}}
    config_file.write_text(yaml.safe_dump(config))
    path = prepare(config_file, "multimer")
    manifest = load_manifest(path)
    predict(path, 0)
    assert collect(path)
    root = run_root(manifest)
    target = manifest["targets"][0]
    assert selected_path(root, target).exists()
    metrics = json.loads((target_directory(root, target) / "seed_1/metrics.json").read_text())
    assert metrics["iptm"] == .75
    assert metrics["ca_chain_breaks_over_4_5A"] == 0
    assert metrics["mean_interchain_pae"] == 4
    assert (target_directory(root, target) / "plots/quality.png").exists()
    for record in (target, json.loads((target_directory(root, target) / "identity.json").read_text())):
        assert {"expected_label", "evidence_basis"}.isdisjoint(record)
    qc_table = root / "qc/tables/complexes.tsv"
    assert read_tsv(qc_table)[0]["expected_label"] == "unknown"

    labels = path.parent / "pairs.tsv"
    labels.write_text(labels.read_text().replace("\tunknown\t", "\tpositive\tIndependent assay"))
    pairs.write_text(f"{pair_header}\texpected_label\n{pair}\tnegative\n")
    assert prepare(config_file, "multimer") == path
    predict(path, 0)
    assert len(fake_native) == 1
    assert collect(path)
    assert read_tsv(qc_table)[0]["expected_label"] == "positive"


@pytest.mark.parametrize("seconds,complete,error", [(10, True, None), (900, True, "safety budget"),
                                                   (10, False, "incomplete")])
def test_submission_gate_checks_before_submitting(catalogue_config, monkeypatch, seconds, complete, error):
    import esmfold2.pipeline as pipeline
    import esmfold2.prediction.predict as prediction
    from esmfold2.common import save_json, target_directory
    full_path = prepare(catalogue_config)
    smoke_path = prepare(catalogue_config, smoke=True)
    smoke = load_manifest(smoke_path)
    root = run_root(smoke)
    save_json(root / "qc/summary.json", {"complete_proteins": 1 if complete else 0})
    save_json(root / "tasks/task_0_environment.json", {"model_load_seconds": 20})
    save_json(target_directory(root, smoke["targets"][0]) / "seed_1/metrics.json", {"seconds": seconds})
    # Synthetic timing and validity fixtures test orchestration, not GPU performance.
    monkeypatch.setattr(prediction, "valid_sample", lambda *args: True)
    calls = []
    monkeypatch.setattr(pipeline, "submit", lambda path, execute: calls.append(path))
    monkeypatch.setattr(sys, "argv", ["gate", str(smoke_path), str(full_path)])
    shell = (PIPELINE / "preparation/submit_after_smoke.sh").read_text()
    source = shell.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    if error:
        with pytest.raises(ValueError, match=error):
            exec(compile(source, "submission_gate", "exec"), {})
        assert not calls
    else:
        exec(compile(source, "submission_gate", "exec"), {})
        assert calls == [str(full_path)]


def test_literature_contact_report_distinguishes_missing_from_zero(tmp_path):
    from esmfold2.common import digest, file_sha, save_json, target_directory
    from esmfold2.prediction.predict import sample_fingerprint
    from esmfold2.quality_control.contacts import analyze
    chains = [dict(chain_id=c, protein_id=g, target_key=g, sequence="ACD")
              for c, g in zip("AB", ("Y4", "Z4"))]
    prototype = dict(chains=chains, sequence_sha256=digest(["ACD", "ACD"]),
                     expected_label="negative", evidence_basis="N-terminal recognition")
    targets = [dict(prototype, protein_id=k, target_key=k) for k in ("near", "far", "missing")]
    m = dict(fingerprint="fixture", targets=targets,
             config=dict(output=dict(directory=str(tmp_path)), model=dict(seeds=[1]),
                         run=dict(literature_test=dict(matrix_order=["Y4", "Z4"]))),
             panel_variants={g: dict(gene=g, pre_hd_length=2, reference_positions=[1, 2])
                             for g in ("Y4", "Z4")})
    root = run_root(m)
    for target in targets[:2]:
        sample = target_directory(root, target) / "seed_1"
        sample.mkdir(parents=True)
        text = cif(None, sequences=["ACD", "ACD"])
        if target["protein_id"] == "near":
            text = text.replace("10.000", "4.000")
        (sample / "model.cif").write_text(text)
        np.savez(sample / "confidence.npz", plddt=np.ones(6))
        save_json(sample / "metrics.json", dict(seed=1, ptm=.7, mean_plddt=80,
                  sample_fingerprint=sample_fingerprint(m, target, 1),
                  files={p.name: file_sha(p) for p in sample.iterdir()}))
    analyze(m)
    table = root / "contacts/tables"
    rows = read_tsv(table / "variant_pairs.tsv")
    assert [r["status"] for r in rows] == ["complete", "complete", "missing_or_invalid"]
    assert int(rows[0]["n_contacts"]) > 0 and rows[1]["n_contacts"] == "0"
    frequency = read_tsv(table / "aligned_contact_frequencies.tsv")
    assert frequency and {float(r["frequency"]) for r in frequency} == {.5}
    assert (root / "contacts/plots/contact_matrix.png").is_file()


def test_editing_literature_expectations_keeps_pair_identity(tmp_path):
    from esmfold2.quality_control.contacts import apply_pair_labels
    from esmfold2.common import write_tsv
    target = dict(protein_id="YZ", expected_label="unknown",
                  chains=[dict(protein_id=g, target_key=g) for g in ("Z4", "Y5")])
    manifest = dict(targets=[target], panel_variants={g: dict(gene=g) for g in ("Z4", "Y5")})
    row = dict(pair_id="YZ", gene_a="Y5", protein_a="Y5", gene_b="Z4", protein_b="Z4",
               expected_label="positive", evidence_basis="corrected")
    path = tmp_path / "pairs.tsv"
    write_tsv(path, [row], row.keys())
    apply_pair_labels(manifest, path)
    assert target["expected_label"] == "positive"
    write_tsv(path, [dict(row, protein_b="Z5")], row.keys())
    with pytest.raises(ValueError, match="different proteins"):
        apply_pair_labels(manifest, path)
