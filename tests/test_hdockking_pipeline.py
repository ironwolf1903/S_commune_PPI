"""Contracts and a synthetic end-to-end test for the merged HD docking pipeline."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import yaml

from scripts.docking.hdockking.core.common import (Config, STAGES, completed, finish, pair_id, pairs,
                                            proteins, read_json, read_tsv, write_json, write_tsv)
from scripts.docking.hdockking.core.structure import atoms
from scripts.docking.hdockking.stages.preprocessing import air_table, run_preprocessing, select_residues
from scripts.docking.hdockking.stages.docking import (collect_docking, model_path, next_restart,
                                              pair_result_settings, pair_signature,
                                              render_recipe, run_docking)
from scripts.docking.hdockking.stages.affinity import delta_g_to_pkd
from scripts.docking.hdockking.stages.labels import infer_label, label_pairs
from scripts.docking.hdockking.stages.analysis import run_analysis
from scripts.docking.hdockking.stages.plots import plot_label_group, run_docking_plots

REPO = Path(__file__).resolve().parents[1]
REAL_SUBPROCESS_RUN = subprocess.run


def test_haddock_output_root_is_backend_isolated():
    config = Config(REPO / "configs/docking/hdockking/pipeline.yaml")
    assert config.root == REPO / "data/docking/hdockking"


def atom_line(serial, resid, x, chain="A", name="CA"):
    return f"ATOM  {serial:5d} {name:^4s} ALA {chain}{resid:4d}    {x:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{80.:6.2f}          C \n"


@pytest.fixture
def fixture_config(tmp_path):
    config_dir = tmp_path / "config"
    stages_dir = config_dir / "stage_yamls"
    stages_dir.mkdir(parents=True)
    root = yaml.safe_load((REPO / "configs/docking/hdockking/pipeline.yaml").read_text())
    root["output_root"] = str(tmp_path / "outputs")
    root["inputs"] = {"proteins": str(tmp_path / "proteins.tsv"),
                      "known_interactions": str(tmp_path / "known.tsv"),
                      "pesto": str(tmp_path / "pesto.tsv"),
                      "dssp": str(tmp_path / "dssp.tsv")}
    for stage in STAGES:
        document = yaml.safe_load((REPO / "configs/docking/hdockking/stage_yamls" / f"{stage}.yaml").read_text())
        if stage == "02_docking":
            document["settings"]["general"]["ncores"] = 1
            document["settings"]["pair_workers"] = 1
            document["settings"]["scoring"]["top_models"] = 2
            document["settings"]["affinity"]["top_n"] = 2
            document["settings"]["affinity"]["ncores"] = 1
            document["settings"]["cleanup"]["retain_top_models"] = 0
            document["slurm"]["cpus"] = 1
        if stage == "03_analysis":
            document["settings"].update(formats=["png"], dpi=40)
        path = stages_dir / f"{stage}.yaml"
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        root["stage_yamls"][stage] = str(path)
    rows, residue_rows = [], []
    for pid, allele, hd in [("A", "Aa1", "HD1"), ("B", "Aa2", "HD2")]:
        pdb = tmp_path / f"{pid}.pdb"
        pdb.write_text("".join(atom_line(i, i + 10, i * 3.) for i in range(1, 9)) + "END\n")
        rows.append(dict(protein_id=pid, structure_id=pid, pdb_path=str(pdb), chain_id="A",
                         hd_start=5, hd_type=hd, allele=allele, sublocus="Aa", sequence_offset=0))
        residue_rows += [dict(structure_id=pid, chain_id="A", residue_number=i + 10,
                             insertion_code="", sequence_index=i, amino_acid="A", mean_atom_plddt=80,
                             p_protein=.9 if i in [1, 2, 5, 6, 7, 8] else .5) for i in range(1, 9)]
    write_tsv(tmp_path / "proteins.tsv", rows)
    write_tsv(tmp_path / "pesto.tsv", residue_rows)
    write_tsv(tmp_path / "dssp.tsv", [
        dict(structure_id=row["structure_id"], chain_id=row["chain_id"],
             sequence_index=row["sequence_index"], amino_acid=row["amino_acid"],
             pdb_residue_number=row["residue_number"],
             pdb_insertion_code=row["insertion_code"], relative_accessibility=.8)
        for row in residue_rows
    ])
    write_tsv(tmp_path / "known.tsv", [],
              ["protein_a", "protein_b", "label", "source", "confidence", "notes"])
    path = config_dir / "pipeline.yaml"
    path.write_text(yaml.safe_dump(root, sort_keys=False))
    return Config(path)


def test_split_yaml_contract(fixture_config):
    assert list(fixture_config.stage_files) == STAGES
    assert all(path.parent.name == "stage_yamls" for path in fixture_config.stage_files.values())


def test_triangular_identity_is_stable():
    rows = list(pairs({"C": {}, "A": {}, "B": {}}))
    assert len(rows) == 6 and sum(row["is_self"] for row in rows) == 3
    assert pair_id("B", "A") == pair_id("A", "B")
    assert pair_id("a_b", "c") != pair_id("a", "b_c")


def test_preprocessing_strict_boundary_matrix_and_mapping(fixture_config):
    run_preprocessing(fixture_config)
    out = fixture_config.stage("01_preprocessing")
    audit = read_tsv(out / "proteins/A/residues.tsv")
    assert [int(row["docking_resid"]) for row in audit if row["selection"] == "active"] == [1, 2]
    assert all(row["selection"] == "excluded" for row in audit
               if int(row["original_sequence_index"]) >= 5)
    assert len(read_tsv(out / "pairs.tsv")) == 3
    assert [a["resid"] for a in atoms(out / "proteins/A/molecule_A.pdb")] == list(range(1, 9))


def test_active_cap_and_accessible_passive_routes(fixture_config):
    fixture_config.data["01_preprocessing"]["max_active_residues"] = 1
    run_preprocessing(fixture_config)
    audit = read_tsv(fixture_config.stage("01_preprocessing") / "proteins/A/residues.tsv")
    assert [int(row["docking_resid"]) for row in audit if row["selection"] == "active"] == [1]
    by_residue = {int(row["docking_resid"]): row for row in audit}
    assert by_residue[2]["selection"] == "passive"
    assert by_residue[2]["reason"] == "active_cap_overflow_and_accessible"
    assert by_residue[3]["selection"] == "passive"
    assert by_residue[3]["reason"] == "accessible_active_neighbor"
    assert float(by_residue[3]["relative_accessibility"]) == .8


def test_production_pilot_is_complete_a_alpha_set():
    config = Config(REPO / "configs/docking/hdockking/pipeline.yaml")
    metadata = proteins(config)
    assert len(metadata) == 14
    assert {row["sublocus"] for row in metadata.values()} == {"Aa"}
    assert len(list(pairs(metadata))) == 105
    assert any("Aa1_HD2_cand_manual" in protein_id for protein_id in metadata)
    assert any("Aa4_HD1_cand_manual" in protein_id for protein_id in metadata)
    assert any("Aa4_HD2_cand_manual" in protein_id for protein_id in metadata)


def test_production_sampling_and_slurm_contract():
    config = Config(REPO / "configs/docking/hdockking/pipeline.yaml")
    modules = {row["name"]: row["params"] for row in config["02_docking"]["modules"]}
    assert modules["rigidbody"]["sampling"] == 1000
    assert modules["seletop"]["select"] == 200
    assert modules["clustfcc"]["min_population"] == 10
    assert all(modules[name]["randremoval"] is True for name in ["rigidbody", "flexref", "emref"])
    assert config["02_docking"]["scoring"]["top_models"] == 50
    assert config["02_docking"]["affinity"]["top_n"] == 30
    assert config.stage_slurm["02_docking"]["cpus"] == 40
    assert config["02_docking"]["array"]["max_concurrent_tasks"] == 5


def test_non_dockable_pairs_remain_in_manifest(fixture_config):
    fixture_config.data["01_preprocessing"]["active_probability"] = .99
    run_preprocessing(fixture_config)
    rows = read_tsv(fixture_config.stage("01_preprocessing") / "pairs.tsv")
    assert len(rows) == 3 and all(row["dockable"] == "False" for row in rows)
    run_docking(fixture_config)
    collect_docking(fixture_config)
    assert all(row["docking_status"] == "blocked"
               for row in read_tsv(fixture_config.stage("02_docking") / "pair_metrics.tsv"))
    assert not read_tsv(fixture_config.stage("02_docking") / "failures.tsv")
    assert not any((fixture_config.stage("02_docking") / row["pair_id"]).exists() for row in rows)


def test_receipt_checks_contents(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.write_text("first")
    finish(tmp_path, "abc", [artifact])
    assert completed(tmp_path, "abc")
    artifact.write_text("edited")
    assert not completed(tmp_path, "abc")


def test_explicit_override_and_singleton_allele_rule(fixture_config):
    metadata, matrix = proteins(fixture_config), list(pairs(proteins(fixture_config)))
    settings = fixture_config["03_analysis"]["labels"]
    inferred = infer_label(metadata["A"], metadata["B"], settings,
                           {("Aa", "Aa1"): {"HD1"}, ("Aa", "Aa2"): {"HD2"}})
    assert inferred["label"] == "positive"
    assert inferred["label_source"] == "rule:singleton_allele_opposite_hd_positive"
    assert inferred["label_confidence"] == 1.0
    explicit = [dict(protein_a="B", protein_b="A", label="unknown", source="curation",
                     confidence="1", notes="override")]
    edge = next(row for row in label_pairs(metadata, matrix, explicit, settings)
                if row["pair_id"] == pair_id("A", "B"))
    assert edge["label"] == "unknown" and edge["label_kind"] == "explicit"
    assert edge["inferred_label"] == "positive"


def test_single_hd_family_allele_rule_allows_multiple_same_type_instances(fixture_config):
    settings = fixture_config["03_analysis"]["labels"]
    y1 = {"protein_id": "Y1_copy_1", "sublocus": "Aa", "allele": "Y1", "hd_type": "HD2"}
    z2 = {"protein_id": "Z2_copy_1", "sublocus": "Aa", "allele": "Z2", "hd_type": "HD1"}
    families = {("Aa", "Y1"): {"HD2"}, ("Aa", "Z2"): {"HD1", "HD2"}}
    inferred = infer_label(y1, z2, settings, families)
    assert inferred["label"] == "positive"
    assert inferred["label_source"] == "rule:singleton_allele_opposite_hd_positive"
    families[("Aa", "Y1")].add("HD1")
    assert infer_label(y1, z2, settings, families)["label"] == "unknown"


def test_single_hd_family_rule_labels_every_same_family_instance(fixture_config):
    settings = fixture_config["03_analysis"]["labels"]
    metadata = {
        "Y1_a": {"protein_id": "Y1_a", "sublocus": "Aa", "allele": "Y1", "hd_type": "HD2"},
        "Y1_b": {"protein_id": "Y1_b", "sublocus": "Aa", "allele": "Y1", "hd_type": "HD2.2"},
        "Z1": {"protein_id": "Z1", "sublocus": "Aa", "allele": "Z1", "hd_type": "HD1"},
        "Z2": {"protein_id": "Z2", "sublocus": "Aa", "allele": "Z2", "hd_type": "HD1"},
    }
    labeled = label_pairs(metadata, list(pairs(metadata)), [], settings)
    inferred = {(row["protein_a"], row["protein_b"]) for row in labeled
                if row["label_source"] == "rule:singleton_allele_opposite_hd_positive"}
    assert inferred == {("Y1_a", "Z1"), ("Y1_a", "Z2"),
                        ("Y1_b", "Z1"), ("Y1_b", "Z2")}


@pytest.mark.parametrize(("label", "kind", "expected"), [
    ("positive", "explicit", "explicit_positive"),
    ("negative", "explicit", "explicit_negative"),
    ("positive", "inferred_rule", "inferred_positive"),
    ("negative", "inferred_rule", "inferred_negative"),
    ("unknown", "unknown", "unknown"),
])
def test_plot_label_groups_distinguish_rule_inference(label, kind, expected):
    assert plot_label_group({"label": label, "label_kind": kind}) == expected


def test_plot_label_group_preserves_explicit_and_rule_support():
    row = {"label": "positive", "label_kind": "explicit", "inferred_label": "positive"}
    assert plot_label_group(row) == "explicit_inferred_positive"


def test_pkd_sign_and_temperature():
    assert delta_g_to_pkd(-10, 25) == pytest.approx(7.33, abs=.02)
    assert delta_g_to_pkd(-10, 40) < delta_g_to_pkd(-10, 25)
    with pytest.raises(ValueError):
        delta_g_to_pkd(-10, -273.15)


def test_air_records_fit_cns_limit(fixture_config):
    selected = {"active": list(range(1, 101)), "passive": list(range(101, 201))}
    text = air_table(selected, selected, fixture_config["01_preprocessing"])
    assert max(map(len, text.splitlines())) < 80 and text.count("assign") == 200


def fake_subprocess(command, **kwargs):
    if command[0] == "haddock3":
        import re
        text = Path(command[1]).read_text()
        run = Path(json.loads(re.search(r"^run_dir = (.+)$", text, re.M)[1]))
        for i, name in enumerate(["topoaa", "rigidbody", "seletop", "flexref", "emref", "clustfcc", "caprieval"]):
            folder = run / f"{i}_{name}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "io.json").write_text("{}")
        capri = run / "6_caprieval"
        rows = []
        for model in [1, 2]:
            pdb = run / "4_emref" / f"model_{model}.pdb"
            pdb.write_text("REMARK energies: -70,0,0,0,0,-30,-50,5,0,0,0,0,0,0,0\n"
                           "REMARK buried surface area: 850\nREMARK Desolvation energy: -15\n" +
                           "".join(atom_line(i, i, i * 3, "A") for i in range(1, 9)) +
                           "".join(atom_line(i + 8, i, i * 3 + 2, "B") for i in range(1, 9)) + "END\n")
            rows.append(dict(model=f"../4_emref/{pdb.name}", score=-100 + model,
                             cluster_id=1, cluster_ranking=1, **{"model-cluster_ranking": model}))
        write_tsv(capri / "capri_ss.tsv", rows)
        write_tsv(capri / "capri_clt.tsv", [dict(cluster_rank=1, cluster_id=1, n=2, score=-98.5)])
    elif "scripts.docking.hdockking.stages.affinity_worker" in command:
        request = read_json(command[-1])
        out = Path(request["output_dir"])
        mapping = {f"model_{i:05d}.pdb": row["model_path"]
                   for i, row in enumerate(request["models"], 1)}
        write_json(out / "model_mapping.json", mapping)
        write_json(out / "versions.json", {"haddock3": "test", "prodigy-prot": "test"})
        write_tsv(out / "0_prodigyprotein/prodigyprotein.tsv",
                  [dict(structure=name, score=-10 - i) for i, name in enumerate(mapping)])
    else:
        return REAL_SUBPROCESS_RUN(command, **kwargs)
    return subprocess.CompletedProcess(command, 0)


def test_merged_pipeline_compacts_models_and_reports(fixture_config):
    config = fixture_config
    run_preprocessing(config)
    with patch("subprocess.run", side_effect=fake_subprocess):
        run_docking(config)
    collect_docking(config)
    run_analysis(config)
    rows = read_tsv(config.stage("03_analysis") / "tables/pair_metrics.tsv")
    assert len(rows) == 3
    assert all(float(row["delta_g_median"]) == -10.5 for row in rows)
    assert all(float(row["bsa_top_median"]) == 850 for row in rows)
    pair_folder = config.stage("02_docking") / pair_id("A", "B")
    assert not list(pair_folder.rglob("*.pdb")) and not list(pair_folder.rglob("*.pdb.gz"))
    assert "model_path" not in read_tsv(pair_folder / "models.tsv")[0]
    assert (pair_folder / "haddock.log.gz").is_file()
    assert list((config.stage("03_analysis") / "plots").rglob("*.png"))
    labels = read_tsv(config.stage("03_analysis") / "tables/labels.tsv")
    assert all(row["protein_a"] and row["protein_b"] for row in labels)
    assert (config.stage("03_analysis") / "tables/pca_coordinates.tsv").is_file()
    assert not (config.root / "04_classification").exists()


def test_individual_docking_plots_can_be_disabled(fixture_config, tmp_path):
    config = fixture_config
    for switch in config.data["03_analysis"]["plots"]:
        config.data["03_analysis"]["plots"][switch] = False
    out = tmp_path / "plots_off"
    out.mkdir()
    artifacts = run_docking_plots(config, out, [])
    assert artifacts == []
    assert not (out / "plots").exists()


def test_pair_failure_isolated_and_retryable(fixture_config):
    config = fixture_config
    run_preprocessing(config)
    with patch("subprocess.run", side_effect=RuntimeError("engine failed")):
        with pytest.raises(RuntimeError):
            run_docking(config, index=0)
    folder = config.stage("02_docking") / pair_id("A", "A")
    first = read_json(folder / "state.json")["attempt"]
    assert Path(first).is_dir()
    with patch("subprocess.run", side_effect=fake_subprocess):
        run_docking(config, index=0)
    assert completed(folder, read_json(folder / "complete.json")["signature"])


def test_pair_signature_ignores_execution_and_missing_output_policy(fixture_config):
    config = fixture_config
    run_preprocessing(config)
    pair = read_tsv(config.stage("01_preprocessing") / "pairs.tsv")[0]
    before = pair_signature(config, pair)
    config.data["02_docking"]["array"]["max_concurrent_tasks"] += 2
    config.data["02_docking"]["pair_workers"] += 1
    config.data["02_docking"]["general"]["ncores"] += 1
    next(module for module in config.data["02_docking"]["modules"]
         if module["name"] == "flexref")["params"]["tolerance"] += 10
    assert pair_signature(config, pair) == before
    assert "array" not in pair_result_settings(config)


def test_pair_signature_changes_for_scientific_settings(fixture_config):
    config = fixture_config
    run_preprocessing(config)
    pair = read_tsv(config.stage("01_preprocessing") / "pairs.tsv")[0]
    before = pair_signature(config, pair)
    next(module for module in config.data["02_docking"]["modules"]
         if module["name"] == "rigidbody")["params"]["sampling"] += 1
    assert pair_signature(config, pair) != before


def test_array_plan_uses_compact_dependency_graph(fixture_config):
    from scripts.docking.hdockking.orchestration.slurm import plan
    commands = plan(fixture_config)
    assert [row["stage"] for row in commands] == ["01_preprocessing", "02_docking",
                                                    "02_docking_collect", "03_analysis"]
    docking = commands[1]["command"]
    assert any(arg.startswith("--array=") for arg in docking)
    assert all("--mail-type=NONE" in row["command"] for row in commands)
    batch_file = next(Path(arg) for arg in docking if str(arg).endswith("docking_batches.tsv"))
    repeated = plan(fixture_config)
    repeated_batch = next(Path(arg) for arg in repeated[1]["command"]
                          if str(arg).endswith("docking_batches.tsv"))
    assert repeated_batch == batch_file
    assert len(list((fixture_config.root / "submissions").glob("batches_*"))) == 1


def test_array_plan_excludes_only_verified_completed_pairs(fixture_config):
    from scripts.docking.hdockking.orchestration.slurm import plan
    config = fixture_config
    run_preprocessing(config)
    pair = read_tsv(config.stage("01_preprocessing") / "pairs.tsv")[0]
    folder = config.stage("02_docking") / pair["pair_id"]
    artifact = folder / "pair_metrics.tsv"
    write_tsv(artifact, [{"pair_id": pair["pair_id"], "docking_status": "completed"}])
    finish(folder, pair_signature(config, pair), [artifact])
    commands = plan(config)
    batch_file = next(Path(arg) for arg in commands[1]["command"]
                      if str(arg).endswith("docking_batches.tsv"))
    queued = {int(value) for row in read_tsv(batch_file)
              for value in row["pair_indices"].split(",")}
    assert int(pair["pair_index"]) not in queued
    artifact.write_text("changed\n")
    commands = plan(config)
    batch_file = next(Path(arg) for arg in commands[1]["command"]
                      if str(arg).endswith("docking_batches.tsv"))
    queued = {int(value) for row in read_tsv(batch_file)
              for value in row["pair_indices"].split(",")}
    assert int(pair["pair_index"]) in queued


def test_array_plan_skips_docking_when_all_pairs_are_complete(fixture_config):
    from scripts.docking.hdockking.orchestration.slurm import plan
    config = fixture_config
    run_preprocessing(config)
    for pair in read_tsv(config.stage("01_preprocessing") / "pairs.tsv"):
        folder = config.stage("02_docking") / pair["pair_id"]
        artifact = folder / "pair_metrics.tsv"
        write_tsv(artifact, [{"pair_id": pair["pair_id"], "docking_status": "completed"}])
        finish(folder, pair_signature(config, pair), [artifact])
    commands = plan(config)
    assert [row["stage"] for row in commands] == ["01_preprocessing", "02_docking_collect",
                                                    "03_analysis"]
    assert commands[1]["command"][0] == "sbatch"
    assert not any(arg.startswith("--array=") for row in commands for arg in row["command"])


def test_internal_concurrency_cpu_guard(fixture_config, monkeypatch):
    config = fixture_config
    config.data["02_docking"]["pair_workers"] = 2
    run_preprocessing(config)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    with pytest.raises(ValueError, match="exceeds"):
        run_docking(config)
