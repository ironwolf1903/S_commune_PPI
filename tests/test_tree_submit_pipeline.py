"""Slurm planning and safe tree-run initialization require no cluster jobs."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

from scripts.tree.shared.common import DEFAULTS, load_config, output_root, selected_classes


TREE_DIR = Path(__file__).resolve().parents[1] / "scripts/tree/00_pipeline"


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, TREE_DIR / filename)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


submitter = module("tree_submitter_tests", "submit_pipeline.py")
initializer = module("tree_initializer_tests", "initialize_run.py")


@pytest.fixture
def config(tmp_path):
    result = deepcopy(DEFAULTS)
    source = tmp_path / "input.tsv"
    source.write_text("fixture\n")
    result["inputs"].update(embedding_config=str(source), allele_assignments=str(source))
    result["output"]["directory"] = str(tmp_path / "full_length")
    result["alignment"]["vcmsa"]["cpu_only"] = False
    return result


def arguments():
    return submitter.parser().parse_args([])


def test_gpu_alignment_is_only_gpu_stage(config, tmp_path):
    args = arguments()
    align = submitter.stage_command("alignment", config, tmp_path / "frozen.yaml", tmp_path, args, "afterok:42")
    assert "--gres=gpu:1" in align
    assert "--partition=lrz-dgx-1-v100x8" in align
    assert "--array=0-1%2" in align
    assert "--cpus-per-task=16" in align
    assert "--dependency=afterok:42" in align
    for stage in ("prepare", "inference", "visualization"):
        command = submitter.stage_command(stage, config, tmp_path / "frozen.yaml", tmp_path, args, None)
        assert "--gres=gpu:1" not in command
        assert "--partition=lrz-cpu" in command
        assert "--qos=cpu" in command


@pytest.mark.parametrize("engine,cpu_only", [("mafft", False), ("vcmsa", True)])
def test_cpu_alignment_does_not_request_gpu(config, tmp_path, engine, cpu_only):
    config["alignment"]["engine"] = engine
    config["alignment"]["vcmsa"]["cpu_only"] = cpu_only
    command = submitter.stage_command("alignment", config, tmp_path / "config.yaml", tmp_path, arguments(), None)
    assert "--partition=lrz-cpu" in command
    assert "--gres=gpu:1" not in command


def test_both_subloci_expand_array(config, tmp_path):
    config["selection"]["subloci"] = ["mat_Aa", "mat_Ab"]
    command = submitter.stage_command("alignment", config, tmp_path / "c.yaml", tmp_path, arguments(), None)
    assert "--array=0-3%2" in command


@pytest.mark.parametrize("value,expected", [(None, None), ("123", "afterok:123"),
    ("afterok:123:456", "afterok:123:456"), ("afterany:12", "afterany:12")])
def test_dependencies(value, expected):
    assert submitter.normalized_dependency(value) == expected


@pytest.mark.parametrize("value", ["123; touch data", "afterok:$JOB", "123_4", "singleton", "afterok:"])
def test_unsafe_or_invalid_dependencies_rejected(value):
    with pytest.raises(ValueError):
        submitter.normalized_dependency(value)


def test_dry_run_has_no_files_or_subprocesses(config, tmp_path, monkeypatch):
    monkeypatch.setattr(submitter, "load_config", lambda _: config)
    monkeypatch.setattr(submitter.subprocess, "run", lambda *a, **k: pytest.fail("No Slurm call allowed"))
    args = submitter.parser().parse_args(["--dry-run"])
    summary = submitter.submit(args)
    assert summary["status"] == "dry_run"
    assert len(summary["commands"]) == 4
    assert "--dependency=afterok:{PREPARE_JOB}" in summary["commands"][1]
    assert not (tmp_path / "submissions").exists()
    assert not Path(config["output"]["directory"]).exists()


def test_submission_chains_jobs_and_keeps_audit_outside_output(config, tmp_path, monkeypatch):
    monkeypatch.setattr(submitter, "load_config", lambda _: config)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=f"{100 + len(calls)};lrz\n", stderr="")
    monkeypatch.setattr(submitter.subprocess, "run", run)
    summary = submitter.submit(submitter.parser().parse_args(["--dependency", "99"]))
    assert summary["status"] == "submitted"
    assert [job["job_id"] for job in summary["jobs"]] == ["101", "102", "103", "104"]
    assert "--dependency=afterok:99" in calls[0]
    assert "--dependency=afterok:101" in calls[1]
    assert "--dependency=afterok:102" in calls[2]
    assert "--dependency=afterok:103" in calls[3]
    saved = Path(summary["submission_directory"])
    assert saved.parent == tmp_path / "submissions"
    assert (saved / "config.snapshot.yaml").is_file()
    assert json.loads((saved / "submission.json").read_text())["status"] == "submitted"
    assert not Path(config["output"]["directory"]).exists()


def test_partial_submission_cancels_only_new_jobs(config, tmp_path, monkeypatch):
    monkeypatch.setattr(submitter, "load_config", lambda _: config)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "scancel":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, command, stderr="queue failure")
        return subprocess.CompletedProcess(command, 0, stdout="701;lrz\n", stderr="")
    monkeypatch.setattr(submitter.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        submitter.submit(arguments())
    assert calls[-1] == ["scancel", "--clusters=lrz", "701"]
    saved = list((tmp_path / "submissions").glob("*/submission.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["status"] == "submission_failed"


def test_archiving_preserves_old_run_and_external_submission(config, tmp_path):
    root = Path(config["output"]["directory"])
    root.mkdir()
    (root / "old-tree.nwk").write_text("(a,b);\n")
    external = tmp_path / "submissions" / "retained.json"
    external.parent.mkdir()
    external.write_text("audit\n")
    summary = initializer.initialize(config)
    archived = Path(summary["archived_previous_output"])
    assert archived.parent == tmp_path / "archive"
    assert (archived / "old-tree.nwk").read_text() == "(a,b);\n"
    assert not (root / "old-tree.nwk").exists()
    assert external.read_text() == "audit\n"
    assert (root / "provenance/config.resolved.yaml").is_file()


def test_checked_in_sublocus_runs_have_disjoint_classes_and_sibling_output_roots():
    project = Path(__file__).resolve().parents[1]
    alpha = load_config(project / "configs/tree/pipeline.yaml")
    beta = load_config(project / "configs/tree/pipeline_mat_Ab.yaml")
    assert selected_classes(alpha) == ["AaHD1", "AaHD2"]
    assert selected_classes(beta) == ["AbHD1", "AbHD2"]
    alpha_root, beta_root = output_root(alpha), output_root(beta)
    assert alpha_root != beta_root
    assert alpha_root.parent == beta_root.parent
    assert alpha_root not in beta_root.parents
    assert beta_root not in alpha_root.parents
    assert beta["preparation"] == {"region": "full_length", "deduplicate": True}
    assert beta["alignment"]["engine"] == "mafft"
    assert beta["inference"]["model"] == "MFP"


def test_archiving_beta_run_preserves_alpha_sibling_byte_for_byte(config, tmp_path):
    alpha_root = tmp_path / "full_length"
    marker = alpha_root / "03_inference/AaHD1/tree.rooted.nwk"
    marker.parent.mkdir(parents=True)
    original = b"(alpha_one:0.1,alpha_two:0.2);\n"
    marker.write_bytes(original)
    original_stat = marker.stat()
    beta_root = tmp_path / "full_length_mat_Ab"
    beta_root.mkdir()
    (beta_root / "old-beta-tree.nwk").write_text("(beta_one,beta_two);\n")
    config["selection"]["subloci"] = ["mat_Ab"]
    config["output"]["directory"] = str(beta_root)
    config["execution"]["existing_output"] = "archive"

    summary = initializer.initialize(config)

    assert Path(summary["output_directory"]) == beta_root
    archive = Path(summary["archived_previous_output"])
    assert (archive / "old-beta-tree.nwk").read_text() == "(beta_one,beta_two);\n"
    assert marker.read_bytes() == original
    assert marker.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert marker.stat().st_ino == original_stat.st_ino
    assert (beta_root / "provenance/config.resolved.yaml").is_file()


def test_resume_accepts_policy_change_not_biological_change(config):
    initializer.initialize(config)
    config["execution"]["existing_output"] = "resume"
    assert initializer.initialize(config)["archived_previous_output"] is None
    config["alignment"]["threads"] = 8
    with pytest.raises(ValueError, match="identical"):
        initializer.initialize(config)


def test_existing_output_error_is_nondestructive(config):
    root = Path(config["output"]["directory"])
    root.mkdir()
    marker = root / "keep"
    marker.write_text("keep")
    config["execution"]["existing_output"] = "error"
    with pytest.raises(ValueError, match="exists"):
        initializer.initialize(config)
    assert marker.read_text() == "keep"


def test_missing_static_input_rejected_before_submission(config, monkeypatch):
    config["inputs"]["allele_assignments"] += "missing"
    monkeypatch.setattr(submitter, "load_config", lambda _: config)
    monkeypatch.setattr(submitter.subprocess, "run", lambda *a, **k: pytest.fail("No Slurm call allowed"))
    with pytest.raises(ValueError, match="allele_assignments"):
        submitter.submit(arguments())


def test_compute_wrapper_environment_survives_slurm_spool_relocation():
    text = (TREE_DIR / "run_stage.sh").read_text()
    root = Path(__file__).resolve().parents[1]
    assert f"source {root / 'scripts/configuration/env.sh'}" in text
    assert 'source "${TREE_SCRIPT_DIR}' not in text
    assert 'conda activate "${TREE_ENV:?}"' in text
