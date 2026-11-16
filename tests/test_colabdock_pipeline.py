import json
import gzip
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts.docking.common import pair_id, read_tsv, unordered_pairs
from scripts.docking.colabdock.core import Config, STAGES, proteins
from scripts.docking.colabdock.preparation import pair_restraints
from scripts.docking.colabdock.prediction import (archive_runtime_log, complex_pdb, config_source,
                                                   parse_summary, run_prediction)
from scripts.docking.colabdock.scoring import restraint_geometry
from scripts.docking.colabdock.analysis import display_group


REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/docking/colabdock/pipeline.yaml"


def test_pilot_config_and_tables_are_reference_aa_only():
    config = Config(CONFIG)
    assert list(config.data["stage_yamls"]) == STAGES
    metadata = proteins(config)
    assert len(metadata) == 11
    assert len(list(unordered_pairs(metadata))) == 66
    assert all(row["sublocus"] == "Aa" for row in metadata.values())
    assert all("_ref_" in protein_id for protein_id in metadata)
    known = read_tsv(config.inputs["known_interactions"])
    assert len(known) == 9
    assert all(row["protein_a"] in metadata and row["protein_b"] in metadata for row in known)
    assert config.models["af2"] == REPO / "data/af2/model"
    assert config.root == REPO / "data/docking/colabdock"
    assert config.stage_slurm["01_input_preparation"]["environment"] == "scommune-colabdock"
    assert config.stage_slurm["02_prediction"]["environment"] == "scommune-colabdock"
    assert config.stage_slurm["02_prediction"]["collector"]["environment"] == "hdockking"
    assert config.stage_slurm["03_scoring"]["environment"] == "hdockking"
    assert config.stage_slurm["04_analysis"]["environment"] == "hdockking"


def test_mvn_restraints_are_bidirectional_and_offset_chain_b():
    a = {"dockable": True, "length": 10, "active": [2, 4],
         "candidate": [1, 2, 3, 4], "pre_hd": [1, 2, 3, 4, 5, 6]}
    b = {"dockable": True, "length": 8, "active": [3],
         "candidate": [2, 3, 5], "pre_hd": [1, 2, 3, 4, 5]}
    anchors, required = pair_restraints(
        a, b, {"mvn_required_fraction": .25, "mvn_target_mode": "all_pre_hd"})
    assert anchors == [[2, [11, 12, 13, 14, 15]], [4, [11, 12, 13, 14, 15]],
                       [13, [1, 2, 3, 4, 5, 6]]]
    assert required == 1


def test_mvn_can_optionally_use_selected_passive_candidates():
    a = {"dockable": True, "length": 10, "active": [2],
         "candidate": [1, 2, 3], "pre_hd": [1, 2, 3, 4, 5]}
    b = {"dockable": True, "length": 8, "active": [3],
         "candidate": [2, 3, 5], "pre_hd": [1, 2, 3, 4, 5, 6]}
    anchors, _ = pair_restraints(
        a, b, {"mvn_required_fraction": .25, "mvn_target_mode": "selected_candidates"})
    assert anchors == [[2, [12, 13, 15]], [13, [1, 2, 3]]]


def test_complex_pdb_uses_two_chains(tmp_path):
    line = "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 90.00           C  \n"
    a, b = tmp_path / "a.pdb", tmp_path / "b.pdb"
    a.write_text(line + "TER\nEND\n")
    b.write_text(line + "TER\nEND\n")
    merged = complex_pdb(a, b)
    atom_lines = [value for value in merged.splitlines() if value.startswith("ATOM")]
    assert [value[21] for value in atom_lines] == ["A", "B"]


def test_generated_colabdock_config_has_one_seed_and_mvn(tmp_path):
    restraint = {"mvn_anchors": json.dumps([[1, [4, 5]], [4, [1, 2]]]), "mvn_required": "1"}
    settings = {"restraint_distance_angstrom": 8, "repulsive_distance_angstrom": 12,
                "crop_length": None, "rounds": 2, "steps": 50, "save_every_n_step": 1,
                "bfloat": True, "use_multimer": True, "seed": 917}
    source = config_source(tmp_path / "template.pdb", tmp_path / "result",
                           tmp_path / "models", restraint, settings)
    assert "'seed': 917" in source
    assert "'rest_MvN': [[1, [4, 5]], [4, [1, 2]], 1]" in source


def test_slurm_launcher_uses_durable_scratch_and_rejects_partial_collection():
    launcher = (REPO / "scripts/docking/colabdock/slurm_common.sh").read_text()
    assert '.stage("02_prediction") / "scratch"' in launcher
    assert 'export TMPDIR="${COLABDOCK_JOB_TMPDIR}"' in launcher
    assert "COLABDOCK_SCRATCH_ROOT" in launcher
    assert "Refusing to collect an incomplete prediction stage" in launcher


def test_summary_parser_copies_exactly_five_ranked_models(tmp_path):
    docked, target = tmp_path / "docked", tmp_path / "models"
    docked.mkdir()
    line_a = "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 90.00           C  \n"
    line_b = "ATOM      2  CA  ALA B   1      13.000  10.000  10.000  1.00 90.00           C  \n"
    names = ["1st_best", "2nd_best", "3rd_best", "4th_best", "5th_best"]
    for name in names:
        (docked / f"{name}.pdb").write_text(line_a + line_b + "TER\nEND\n")
    (docked / "summary.txt").write_text(
        "pdb\tiptm\t# of satisfied restraints\n" +
        "".join(f"{name}.pdb\t0.750\t3/4\n" for name in names))
    target.mkdir()
    rows = parse_summary(docked / "summary.txt", pair_id("A", "B"), "A", "B", target)
    assert len(rows) == 5
    assert rows[0]["iptm"] == .75
    assert rows[0]["restraint_satisfaction_fraction"] == .75


def test_restraint_geometry_uses_chain_order_when_chain_b_numbering_is_offset(tmp_path):
    def atom(serial, name, chain, resid, x):
        return (f"ATOM  {serial:5d} {name:^4s} ALA {chain}{resid:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}          C  \n")

    model = tmp_path / "offset_chain_b.pdb"
    model.write_text("".join([
        atom(1, "CB", "A", 1, 0.0), atom(2, "CB", "A", 2, 10.0),
        atom(3, "CB", "B", 53, 5.0), atom(4, "CB", "B", 54, 20.0),
        "TER\nEND\n",
    ]))
    result = restraint_geometry(model, [[1, [3, 4]], [3, [1, 2]]], 2, 8.0)
    assert result["restraint_satisfied_geometry"] == 2
    assert result["restraint_count_geometry"] == 2
    assert result["restraint_distance_mean"] == pytest.approx(5.0)


def test_failed_runtime_log_is_preserved_and_batch_continues(tmp_path):
    raw, archived = tmp_path / "runtime.log", tmp_path / "runtime.log.gz"
    raw.write_text("first\nsecond\n")
    assert archive_runtime_log(raw, archived) == "first\nsecond"
    with gzip.open(archived, "rt") as handle:
        assert handle.read() == raw.read_text()

    pairs = [{"pair_id": "pair_a"}, {"pair_id": "pair_b"}]
    with patch("scripts.docking.colabdock.prediction.prepared_tables",
               return_value=(pairs, {"pair_a": {}, "pair_b": {}}, {})), \
         patch("scripts.docking.colabdock.prediction.run_pair",
               side_effect=[RuntimeError("first failed"), "completed"]) as worker:
        with pytest.raises(RuntimeError, match="1/2 pair predictions failed"):
            run_prediction(object())
    assert worker.call_count == 2


def test_truth_display_never_creates_prediction_groups():
    assert display_group({"label": "positive", "label_kind": "explicit"}) == "explicit_positive"
    assert display_group({"label": "positive", "label_kind": "explicit",
                          "inferred_label": "positive"}) == "explicit_inferred_positive"
    assert display_group({"label": "negative", "label_kind": "inferred_rule"}) == "inferred_negative"
    assert display_group({"label": "unknown", "label_kind": "unknown"}) == "unknown"


def test_slurm_plan_uses_one_a100_per_batched_array_element(tmp_path):
    document = yaml.safe_load(CONFIG.read_text())
    document["output_root"] = str(tmp_path / "output")
    document["inputs"] = {key: str((CONFIG.parent / value).resolve())
                          for key, value in document["inputs"].items()}
    document["models"]["af2"] = str(tmp_path / "af2")
    document["stage_yamls"] = {key: str((CONFIG.parent / value).resolve())
                               for key, value in document["stage_yamls"].items()}
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    config = Config(path)
    from scripts.docking.colabdock.slurm import plan
    with patch("subprocess.run") as submitted:
        commands = plan(config, submit=False)
    submitted.assert_not_called()
    prediction = next(item for item in commands if item["stage"] == "02_prediction")
    command = prediction["command"]
    assert "--partition=lrz-hgx-a100-80x4" in command
    assert "--qos=gpu" in command
    assert "--gres=gpu:1" in command
    assert "--cpus-per-task=4" in command
    assert any(value.startswith("--array=0-6%4") for value in command)
    assert command[-1] == "resume"
    assert "--mail-type=NONE" in command


def test_slurm_force_is_forwarded_to_prediction_array(tmp_path):
    document = yaml.safe_load(CONFIG.read_text())
    document["output_root"] = str(tmp_path / "output")
    document["inputs"] = {key: str((CONFIG.parent / value).resolve())
                          for key, value in document["inputs"].items()}
    document["models"]["af2"] = str(tmp_path / "af2")
    document["stage_yamls"] = {key: str((CONFIG.parent / value).resolve())
                               for key, value in document["stage_yamls"].items()}
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    from scripts.docking.colabdock.slurm import plan
    with patch("subprocess.run") as submitted:
        commands = plan(Config(path), submit=False, force_prediction=True)
    submitted.assert_not_called()
    prediction = next(item for item in commands if item["stage"] == "02_prediction")
    assert prediction["command"][-1] == "force"
