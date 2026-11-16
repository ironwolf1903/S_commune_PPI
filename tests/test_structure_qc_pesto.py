"""Scientific mapping and integration checks without requiring PeSTo weights."""

import json
import sys
from pathlib import Path
import numpy as np
import pytest
from test_structure_annotation import load_module, write_cif, CONVERSION, ROOT

BASE = ROOT / "scripts/structure_annotation"
sys.path.insert(0, str(BASE / "pesto"))
QC = load_module("af3_qc", ROOT / "scripts/af3/03_qc/run_qc.py")
PESTO = load_module("structure_pesto", BASE / "pesto/run_pesto.py")
from backend import CHANNELS, read_protein
from plotting import (
    crop_before_homeodomain,
    hd_group,
    plot_groups,
    project_alignment,
    secondary_structure_segments,
    summarize_columns,
)
from common import load_config, StructureAnnotationError


@pytest.mark.parametrize("stage", ["dssp", "pesto"])
def test_independent_configs(stage):
    config = load_config(ROOT / f"configs/structure_annotation/{stage}.yaml", stage)
    assert config["stage"] == stage
    assert all(Path(p).is_absolute() for p in config["paths"].values())
    with pytest.raises(StructureAnnotationError):
        load_config(ROOT / f"configs/structure_annotation/{stage}.yaml", "nonexistent")


def test_qc_config_is_owned_by_af3():
    config = QC.load_config(ROOT / "configs/af3/stage_yamls/03_qc.yaml")
    assert config["stage"] == "qc"
    assert all(Path(path).is_absolute() for path in config["paths"].values())


def test_qc_ranks_samples_and_checks_winner(tmp_path):
    name = "Aa1_HD1_ref_test"
    job = tmp_path / name
    job.mkdir()
    cif = job / f"{name}_model.cif"
    write_cif(cif)
    for sample in range(2):
        directory = job / f"seed-1_sample-{sample}"
        directory.mkdir()
        (directory / f"{name}_model.cif").write_bytes(cif.read_bytes())
        (directory / "sample_summary_confidences.json").write_text(
            json.dumps(dict(ptm=0.5, fraction_disordered=0.1, has_clash=0))
        )
    (job / f"{name}_ranking_scores.csv").write_text(
        "seed,sample,ranking_score\n1,0,0.4\n1,1,0.6\n"
    )
    (job / f"{name}_summary_confidences.json").write_text(
        json.dumps(
            dict(ranking_score=0.6, ptm=0.5, fraction_disordered=0.1, has_clash=0)
        )
    )
    (job / f"{name}_confidences.json").write_text(json.dumps({"pae": [[0, 4], [8, 0]]}))
    item = CONVERSION.ModelInput(name, job, cif)
    result, samples, rows, plddt, pae = QC.read_prediction(
        item, dict(low_plddt=70, very_low_plddt=50)
    )
    assert result["sample"] == 1 and result["ranking_margin"] == pytest.approx(0.2)
    assert result["mean_offdiagonal_pae"] == 6
    assert result["mean_residue_plddt"] == 90
    assert samples[1]["selected"] and not samples[0]["selected"]
    cif.write_text(cif.read_text() + "\n# wrong model\n")
    with pytest.raises(QC.StructureAnnotationError, match="differs"):
        QC.read_prediction(item, dict(low_plddt=70, very_low_plddt=50))


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Aa4_HD1_ref_test", "AaHD1"),
        ("Aa6_HD2_ref_test", "AaHD2"),
        ("Ab1_HD1.1_ref_test", "AbHD1"),
        ("Ab4_HD1.2_ref_test", "AbHD1"),
        ("Ab6_HD2.2_ref_test", "AbHD2"),
    ],
)
def test_grouping(name, expected):
    assert hd_group(name) == expected


def make_rows(name, sequence, probabilities, plddt):
    return [
        dict(
            structure_id=name,
            chain_id="A",
            residue_number=i + 1,
            insertion_code="",
            sequence_index=i + 1,
            amino_acid=aa,
            mean_atom_plddt=plddt[i],
            **{f"p_{c}": probabilities[i] for c in CHANNELS},
        )
        for i, aa in enumerate(sequence)
    ]


def test_gap_low_confidence_and_missing_dssp_do_not_bias_mean():
    names = ["Aa1_HD1_ref_a", "Aa2_HD1_ref_b"]
    by_name = {
        names[0]: make_rows(names[0], "AC", [0.2, 0.8], [90, 30]),
        names[1]: make_rows(names[1], "AGC", [0.6, 0.9, 0.4], [90, 90, 90]),
    }
    alignment = {names[0]: "A-C", names[1]: "AGC"}
    dssp = {
        (names[0], "A", 1, ""): dict(amino_acid="A", secondary_structure_class="helix"),
        (names[1], "A", 1, ""): dict(amino_acid="A", secondary_structure_class="coil"),
    }
    p, ss, present, confident, mapping = project_alignment(
        names, alignment, by_name, dssp, 70
    )
    means, sd, count, frequencies, ss_count = summarize_columns(p, ss, 0.5)
    assert means[:, 0] == pytest.approx([0.4, 0.9, 0.4])
    assert list(count) == [2, 1, 1]
    assert list(present.sum(axis=0)) == [2, 1, 2]
    assert list(ss_count) == [2, 0, 0]
    assert frequencies[:, 0] == pytest.approx([0.5, 0, 0.5])
    assert np.isnan(frequencies[:, 1:]).all()
    means, *_ = summarize_columns(p, ss, 1.0)
    assert np.isnan(means[1:]).all()


def test_native_probabilities_preserve_keys_and_plddt_table(tmp_path):
    cif = tmp_path / "Aa1_HD1_ref_test_model.cif"
    write_cif(cif, residue_numbers=(5, 7))
    result = CONVERSION.convert_one(
        CONVERSION.ModelInput("Aa1_HD1_ref_test", tmp_path, cif), tmp_path / "pdb"
    )
    structure, metadata, features = read_protein(result.manifest_row["output_pdb"])
    rows = PESTO.prediction_rows(metadata, np.array([[0.1] * 5, [0.9] * 5]))
    paths = PESTO.write_native(structure, rows, tmp_path / "native", "test")
    from Bio.PDB import PDBParser

    residues = list(
        PDBParser(QUIET=True).get_structure("test", paths[0]).get_residues()
    )
    assert [r.id[1] for r in residues] == [5, 7]
    assert [r["CA"].bfactor for r in residues] == pytest.approx([0.1, 0.9])
    assert [r["mean_atom_plddt"] for r in rows] == [90, 90]
    assert features["resid"].tolist() == [1] * 4 + [2] * 4
    with pytest.raises(StructureAnnotationError):
        PESTO.prediction_rows(metadata, np.ones((2, 4)))
    with pytest.raises(StructureAnnotationError):
        PESTO.prediction_rows(metadata, np.full((2, 5), np.nan))


def test_plot_single_sequence_without_mafft(tmp_path):
    name = "Ab1_HD1.2_ref_test"
    rows = make_rows(name, "AC", [0.2, 0.8], [90, 90])
    config = load_config(ROOT / "configs/structure_annotation/pesto.yaml")
    for key in config["paths"]:
        config["paths"][key] = str(tmp_path / key)
    config["plots"]["formats"] = ["png"]
    config["plots"]["mafft_executable"] = "does-not-exist"
    dssp = tmp_path / "dssp.tsv"
    dssp.write_text(
        "structure_id\tchain_id\tpdb_residue_number\tpdb_insertion_code\tamino_acid\tsecondary_structure_class\n"
        + f"{name}\tA\t1\t\tA\thelix\n{name}\tA\t2\t\tC\tcoil\n"
    )
    config["inputs"]["dssp_table"] = str(dssp)
    annotations = tmp_path / "homeodomains.tsv"
    annotations.write_text(
        "protein_id\thas_homeodomain\tselected_hd_start\tclipped_length\n"
        + f"{name}\tTrue\t2\t2\n"
    )
    config["inputs"]["homeodomain_predictions_tsv"] = str(annotations)
    plot_groups(rows, config)
    group_dir = tmp_path / "plot_dir/AbHD1"
    assert (group_dir / "summary_full_prediction.png").stat().st_size > 1000
    assert (group_dir / "summary_pre_homeodomain.png").stat().st_size > 1000
    assert (
        group_dir / "residue_alignment_pre_homeodomain.png"
    ).stat().st_size > 1000
    assert (tmp_path / "alignment_dir/AbHD1/residue_mapping.tsv").exists()


def test_pre_homeodomain_crop_and_gap_spanning_secondary_structure():
    names = ["Aa1_HD1_ref_a", "Aa2_HD1_ref_b"]
    alignment = {names[0]: "AC-DE", names[1]: "A-GDE"}
    probabilities = np.ones((2, 5, 5))
    ss = np.array([[0, 0, -1, 0, 2], [0, -1, -1, 1, 2]])
    present = np.array([[1, 1, 0, 1, 1], [1, 0, 1, 1, 1]], dtype=bool)
    confident = present.copy()
    cropped_alignment, arrays = crop_before_homeodomain(
        names,
        alignment,
        {names[0]: 4, names[1]: 3},
        (probabilities, ss, present, confident),
    )
    assert cropped_alignment == {names[0]: "AC-D", names[1]: "A-G-"}
    assert arrays[0].shape == (2, 4, 5)
    assert np.isnan(arrays[0][1, 3]).all()
    # The alignment gap between C and D does not split consecutive helix residues.
    assert secondary_structure_segments("AC-D", np.array([0, 0, -1, 0])) == [
        (0, 0, 3)
    ]


def test_full_prediction_plot_can_be_disabled(tmp_path):
    name = "Aa1_HD1_ref_test"
    rows = make_rows(name, "ACD", [0.2, 0.8, 0.4], [90, 40, 90])
    config = load_config(ROOT / "configs/structure_annotation/pesto.yaml")
    for key in config["paths"]:
        config["paths"][key] = str(tmp_path / key)
    config["plots"].update(
        formats=["png"],
        mafft_executable="does-not-exist",
        generate_full_prediction_plots=False,
    )
    dssp = tmp_path / "dssp.tsv"
    dssp.write_text(
        "structure_id\tchain_id\tpdb_residue_number\tpdb_insertion_code\tamino_acid\tsecondary_structure_class\n"
        + f"{name}\tA\t1\t\tA\thelix\n{name}\tA\t2\t\tC\thelix\n{name}\tA\t3\t\tD\tcoil\n"
    )
    annotation = tmp_path / "homeodomains.tsv"
    annotation.write_text(
        "protein_id\thas_homeodomain\tselected_hd_start\tclipped_length\n"
        + f"{name}\tTrue\t3\t3\n"
    )
    config["inputs"].update(
        dssp_table=str(dssp), homeodomain_predictions_tsv=str(annotation)
    )
    plot_groups(rows, config)
    group_dir = tmp_path / "plot_dir/AaHD1"
    assert (group_dir / "summary_pre_homeodomain.png").exists()
    assert (group_dir / "residue_alignment_pre_homeodomain.png").exists()
    assert not (group_dir / "summary_full_prediction.png").exists()


def test_prediction_resume_and_failure_manifest(tmp_path, monkeypatch):
    """Exercise the full prediction writer/reuse path with a test model."""
    name = "Aa1_HD1_ref_test"
    cif = tmp_path / f"{name}_model.cif"
    write_cif(cif)
    CONVERSION.convert_one(CONVERSION.ModelInput(name, tmp_path, cif), tmp_path / "pdb")
    config = load_config(ROOT / "configs/structure_annotation/pesto.yaml")
    config["inputs"]["pdb_dir"] = str(tmp_path / "pdb")
    for key in config["paths"]:
        config["paths"][key] = str(tmp_path / key)
    config["plots"]["enabled"] = False
    config["pesto"]["overwrite"] = False
    monkeypatch.setattr(
        PESTO, "code_fingerprint", lambda _: {"checkpoint": "fixture", "code": {}}
    )
    calls = []

    class Predictor:
        def __init__(self, settings):
            pass

        def predict(self, features):
            calls.append(True)
            return np.full((len(np.unique(features["resid"])), 5), 0.3)

    PESTO.run_predictions(config, predictor_factory=Predictor)
    PESTO.run_predictions(config, predictor_factory=Predictor)
    assert len(calls) == 1
    table = (
        Path(config["paths"]["table_dir"])
        / "per_sequence"
        / f"{name}.pesto.tsv"
    )
    assert table.exists()
    pdb = tmp_path / "pdb" / f"{name}.pdb"
    pdb.write_text(pdb.read_text() + "REMARK changed\n")
    with pytest.raises(StructureAnnotationError, match="PeSTo failed"):
        PESTO.run_predictions(config, predictor_factory=Predictor)
    from common import read_tsv

    assert (
        read_tsv(
            Path(config["paths"]["manifest_dir"])
            / "all"
            / "pesto_manifest.tsv"
        )[0]["status"]
        == "failed"
    )
    assert (
        read_tsv(
            Path(config["paths"]["table_dir"])
            / "all"
            / "pesto_all_residues.tsv"
        )
        == []
    )


def test_dssp_changed_input_rejected(tmp_path):
    import subprocess
    from test_structure_annotation import DSSP, dssp_output

    cif = tmp_path / "target_model.cif"
    write_cif(cif)
    converted = CONVERSION.convert_one(
        CONVERSION.ModelInput("target", tmp_path, cif), tmp_path / "pdb"
    )
    pdb = Path(converted.manifest_row["output_pdb"])
    mapping = {("target", "A", i, ""): {"sequence_index": str(i)} for i in (1, 2)}

    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, dssp_output("H", "E"), "")

    args = (pdb, tmp_path / "raw", tmp_path / "tables", "mkdssp", (4, 4, 0), mapping)
    assert DSSP.annotate_one(*args, runner=runner).manifest_row["status"] == "annotated"
    assert (
        DSSP.annotate_one(*args, runner=runner).manifest_row["status"]
        == "skipped_existing"
    )
    pdb.write_text(pdb.read_text() + "REMARK changed coordinates\n")
    with pytest.raises(StructureAnnotationError, match="stale/incomplete"):
        DSSP.annotate_one(*args, runner=runner)


def test_mafft_failure_and_sequence_integrity(tmp_path, monkeypatch):
    import subprocess
    import plotting
    from plotting import align_sequences

    def bad_runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, ">s0000\nAC\n>s0001\nTT\n", "")

    monkeypatch.setattr(plotting.subprocess, "run", bad_runner)
    with pytest.raises(StructureAnnotationError, match="changed an input sequence"):
        align_sequences({"a": "AC", "b": "AG"}, tmp_path, "AaHD1", "mafft")
