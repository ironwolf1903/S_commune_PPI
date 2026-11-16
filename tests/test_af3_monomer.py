"""Tests for the manifest-driven, batched AlphaFold 3 monomer workflow."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
AF3_DIR = ROOT / "scripts" / "af3"
DATA_PIPELINE_DIR = AF3_DIR / "01_data_pipeline"
INFERENCE_DIR = AF3_DIR / "02_inference"
for directory in (AF3_DIR, DATA_PIPELINE_DIR, INFERENCE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import af3_workflow_common as common  # noqa: E402
import build_monomer_inputs as build  # noqa: E402
import run_data_pipeline as pipeline  # noqa: E402
import run_inference as inference  # noqa: E402


SEQUENCE = "MPEPTIDE"
CHECKSUM = hashlib.sha256(SEQUENCE.encode("ascii")).hexdigest()


def write_tsv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def raw_payload(job: str, sequence: str = SEQUENCE) -> dict[str, Any]:
    return {
        "name": job,
        "modelSeeds": [1],
        "sequences": [{"protein": {"id": "A", "sequence": sequence}}],
        "dialect": "alphafold3",
        "version": 4,
    }


def processed_payload(job: str, sequence: str = SEQUENCE) -> dict[str, Any]:
    payload = raw_payload(job, sequence)
    payload["sequences"][0]["protein"].update(
        {
            "modifications": [],
            "unpairedMsa": f">query\n{sequence}\n",
            "pairedMsa": "",
            "templates": [],
        }
    )
    return payload


def write_prediction(output_dir: Path, job: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{job}_model.cif").write_text(
        "data_model\n#\n", encoding="utf-8"
    )
    (output_dir / f"{job}_ranking_scores.csv").write_text(
        "seed,sample,ranking_score\n1,0,0.75\n", encoding="utf-8"
    )
    (output_dir / f"{job}_summary_confidences.json").write_text(
        '{"ranking_score": 0.75}\n', encoding="utf-8"
    )


def mount_source(command: Sequence[str], destination: str) -> Path:
    mount_arg = next(item for item in command if item.startswith("--container-mounts="))
    for mount in mount_arg.split("=", 1)[1].split(","):
        source, mounted = mount.split(":", 1)
        if mounted == destination:
            return Path(source)
    raise AssertionError(f"mount {destination} not found")


def stage_files(tmp_path: Path) -> dict[str, Path]:
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "af3.bin.zstd").write_bytes(b"parameters")
    database_dir = tmp_path / "database"
    database_dir.mkdir(exist_ok=True)
    image = tmp_path / "af3.sqsh"
    image.write_bytes(b"image")
    return {"model_dir": model_dir, "database_dir": database_dir, "image": image}


def build_config(tmp_path: Path, fastas: Sequence[Path]) -> dict[str, Any]:
    path = tmp_path / "build.yaml"
    payload = {
        "inputs": {"fastas": [str(item) for item in fastas]},
        "paths": {
            "input_json_dir": str(tmp_path / "raw"),
            "manifest_path": str(tmp_path / "manifests" / "build.tsv"),
        },
        "alphafold3": {"input_version": 4, "model_seeds": [1]},
        "execution": {"resume": True, "overwrite_existing": False},
        "validation": {
            "fail_on_duplicate_ids": True,
            "fail_on_invalid_amino_acids": True,
        },
        "logging": {"level": "INFO"},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return build.load_config(path)


def pipeline_config(
    tmp_path: Path,
    build_manifest: Path,
    *,
    batch_size: int = 25,
    **execution: bool,
) -> dict[str, Any]:
    external = stage_files(tmp_path)
    path = tmp_path / "pipeline.yaml"
    payload = {
        "inputs": {"build_manifest": str(build_manifest)},
        "paths": {
            "pipeline_output_dir": str(tmp_path / "pipeline_output"),
            "manifest_path": str(tmp_path / "manifests" / "data_pipeline.tsv"),
            "model_dir": str(external["model_dir"]),
            "temporary_batch_dir": str(tmp_path / "tmp" / "data_pipeline"),
            "per_target_log_dir": str(tmp_path / "logs" / "data_pipeline"),
        },
        "alphafold3": {
            "database_dir": str(external["database_dir"]),
            "enroot_image": str(external["image"]),
        },
        "batching": {"batch_size": batch_size},
        "execution": {
            "resume": True,
            "rerun_failed": True,
            "overwrite_successful": False,
            "continue_after_failed_batch": True,
            **execution,
        },
        "validation": {
            "require_valid_raw_json": True,
            "require_valid_processed_json": True,
        },
        "logging": {"level": "INFO"},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return pipeline.load_config(path)


def inference_config(
    tmp_path: Path,
    data_manifest: Path,
    *,
    batch_size: int = 25,
    **execution: bool,
) -> dict[str, Any]:
    external = stage_files(tmp_path)
    path = tmp_path / "inference.yaml"
    payload = {
        "inputs": {"data_pipeline_manifest": str(data_manifest)},
        "paths": {
            "inference_output_dir": str(tmp_path / "inference_output"),
            "manifest_path": str(tmp_path / "manifests" / "inference.tsv"),
            "model_dir": str(external["model_dir"]),
            "temporary_batch_dir": str(tmp_path / "tmp" / "inference"),
            "per_target_log_dir": str(tmp_path / "logs" / "inference"),
        },
        "alphafold3": {"enroot_image": str(external["image"])},
        "batching": {"batch_size": batch_size},
        "execution": {
            "resume": True,
            "rerun_failed": True,
            "overwrite_successful": False,
            "continue_after_failed_batch": True,
            **execution,
        },
        "validation": {
            "require_model_cif": True,
            "require_ranking_scores": True,
            "require_summary_confidences": True,
        },
        "logging": {"level": "INFO"},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return inference.load_config(path)


def build_rows(tmp_path: Path, jobs: Sequence[str], *, failed: set[str] | None = None) -> Path:
    failed = failed or set()
    manifest = tmp_path / "build_manifest.tsv"
    rows = []
    for job in jobs:
        raw_json = tmp_path / "raw" / f"{job}.json"
        write_json(raw_json, raw_payload(job))
        rows.append(
            {
                "sequence_id": job,
                "af3_job_name": job,
                "source_fasta": str(tmp_path / "input.faa"),
                "sequence_length_aa": len(SEQUENCE),
                "raw_json_path": str(raw_json),
                "sequence_sha256": CHECKSUM,
                "build_status": "failed" if job in failed else "success",
                "validation_status": "invalid" if job in failed else "valid",
            }
        )
    write_tsv(manifest, pipeline.BUILD_REQUIRED_COLUMNS, rows)
    return manifest


def pipeline_rows(
    tmp_path: Path, jobs: Sequence[str], *, failed: set[str] | None = None
) -> Path:
    failed = failed or set()
    manifest = tmp_path / "data_pipeline_manifest.tsv"
    rows = []
    for job in jobs:
        processed = tmp_path / "processed" / job / f"{job}_data.json"
        write_json(processed, processed_payload(job))
        rows.append(
            {
                "sequence_id": job,
                "af3_job_name": job,
                "source_fasta": str(tmp_path / "input.faa"),
                "sequence_length_aa": len(SEQUENCE),
                "sequence_sha256": CHECKSUM,
                "processed_json_path": str(processed),
                "status": "failed" if job in failed else "success",
                "validation_status": "invalid" if job in failed else "valid",
            }
        )
    write_tsv(manifest, inference.PIPELINE_REQUIRED_COLUMNS, rows)
    return manifest


def pipeline_runner(
    calls: list[list[str]], *, omit: set[str] | None = None, return_code: int = 0
) -> Callable[[Sequence[str], Path], int]:
    omit = omit or set()

    def run(command: Sequence[str], _log_path: Path) -> int:
        assert "--input_dir=/workspace/batch_input" in command
        assert not any(argument.startswith("--json_path") for argument in command)
        input_root = mount_source(command, "/workspace/batch_input")
        output_root = mount_source(command, "/workspace/batch_output")
        inputs = sorted(input_root.glob("*.json"))
        assert all(item.is_symlink() for item in inputs)
        jobs = []
        for input_path in inputs:
            payload = json.loads(input_path.read_text(encoding="utf-8"))
            job = payload["name"]
            jobs.append(job)
            if job not in omit:
                write_json(
                    output_root / job / f"{job}_data.json",
                    processed_payload(job, payload["sequences"][0]["protein"]["sequence"]),
                )
        calls.append(jobs)
        return return_code

    return run


def inference_runner(
    calls: list[list[str]], *, omit: set[str] | None = None, return_code: int = 0
) -> Callable[[Sequence[str], Path], int]:
    omit = omit or set()

    def run(command: Sequence[str], _log_path: Path) -> int:
        assert "--input_dir=/workspace/batch_input" in command
        assert not any(argument.startswith("--json_path") for argument in command)
        input_root = mount_source(command, "/workspace/batch_input")
        output_root = mount_source(command, "/workspace/batch_output")
        inputs = sorted(input_root.glob("*.json"))
        assert all(item.is_symlink() for item in inputs)
        jobs = []
        for input_path in inputs:
            job = json.loads(input_path.read_text(encoding="utf-8"))["name"]
            jobs.append(job)
            if job not in omit:
                write_prediction(output_root / job, job)
        calls.append(jobs)
        return return_code

    return run


def write_previous_pipeline_manifest(
    config: Mapping[str, Any], targets: Sequence[pipeline.PipelineTarget], states: Mapping[str, str]
) -> None:
    rows = []
    for target in targets:
        status = states[target.job_name]
        row = pipeline._base_row(target, config, 1)
        row.update(
            status=status,
            validation_status="valid" if status == "success" else "invalid",
        )
        rows.append(row)
    write_tsv(Path(config["paths"]["manifest_path"]), pipeline.DATA_MANIFEST_COLUMNS, rows)


def write_previous_inference_manifest(
    config: Mapping[str, Any], targets: Sequence[inference.InferenceTarget], states: Mapping[str, str]
) -> None:
    rows = []
    for target in targets:
        status = states[target.job_name]
        row = inference._base_row(target, config, 1)
        row.update(
            status=status,
            validation_status="valid" if status == "success" else "invalid",
        )
        rows.append(row)
    write_tsv(
        Path(config["paths"]["manifest_path"]),
        inference.INFERENCE_MANIFEST_COLUMNS,
        rows,
    )


def test_build_supports_multiple_fastas_and_one_json_per_protein(tmp_path: Path) -> None:
    first = tmp_path / "first.faa"
    second = tmp_path / "second.faa"
    first.write_text(">one description\nMPEPTIDE\n>two\nAAAA\n", encoding="utf-8")
    second.write_text(">three\nGGGG\n", encoding="utf-8")
    config = build_config(tmp_path, [first, second])
    summary = build.build_inputs(config)
    assert summary["fasta_count"] == 2
    assert summary["protein_count"] == 3
    assert sorted(path.name for path in (tmp_path / "raw").glob("*.json")) == [
        "one.json",
        "three.json",
        "two.json",
    ]
    for path in (tmp_path / "raw").glob("*.json"):
        payload = json.loads(path.read_text())
        assert len(payload["sequences"]) == 1
        assert payload["sequences"][0]["protein"]["id"] == "A"


def test_build_resume_preserves_json_row_and_timestamp(tmp_path: Path) -> None:
    fasta = tmp_path / "input.faa"
    fasta.write_text(">one\nMPEPTIDE\n", encoding="utf-8")
    config = build_config(tmp_path, [fasta])
    build.build_inputs(config)
    raw = tmp_path / "raw" / "one.json"
    before_mtime = raw.stat().st_mtime_ns
    before_row = read_tsv(tmp_path / "manifests" / "build.tsv")[0]
    summary = build.build_inputs(config)
    after_row = read_tsv(tmp_path / "manifests" / "build.tsv")[0]
    assert summary["valid_existing_json_count"] == 1
    assert raw.stat().st_mtime_ns == before_mtime
    assert after_row == before_row
    assert after_row["sequence_sha256"] == CHECKSUM


@pytest.mark.parametrize("change", ["sequence", "malformed"])
def test_build_rebuilds_changed_sequence_or_malformed_json(tmp_path: Path, change: str) -> None:
    fasta = tmp_path / "input.faa"
    fasta.write_text(">one\nMPEPTIDE\n", encoding="utf-8")
    config = build_config(tmp_path, [fasta])
    build.build_inputs(config)
    raw = tmp_path / "raw" / "one.json"
    old_hash = read_tsv(tmp_path / "manifests" / "build.tsv")[0]["sequence_sha256"]
    if change == "sequence":
        fasta.write_text(">one\nMPEPTIDK\n", encoding="utf-8")
    else:
        raw.write_text("{not-json", encoding="utf-8")
    summary = build.build_inputs(config)
    payload = json.loads(raw.read_text())
    assert summary["rebuilt_stale_json_count"] == 1
    assert payload["sequences"][0]["protein"]["sequence"] in {"MPEPTIDE", "MPEPTIDK"}
    if change == "sequence":
        assert read_tsv(tmp_path / "manifests" / "build.tsv")[0]["sequence_sha256"] != old_hash


def test_build_detects_duplicate_ids_across_fastas(tmp_path: Path) -> None:
    first = tmp_path / "first.faa"
    second = tmp_path / "second.faa"
    first.write_text(">same\nAAAA\n", encoding="utf-8")
    second.write_text(">same\nGGGG\n", encoding="utf-8")
    with pytest.raises(build.AF3InputError, match="duplicate protein ID"):
        build.build_inputs(build_config(tmp_path, [first, second]))


def test_pipeline_manifest_is_authoritative(tmp_path: Path) -> None:
    manifest = build_rows(tmp_path, ["good", "bad"], failed={"bad"})
    write_json(tmp_path / "raw" / "not_in_manifest.json", raw_payload("not_in_manifest"))
    config = pipeline_config(tmp_path, manifest)
    targets, ignored = pipeline.discover_targets(config)
    assert [target.job_name for target in targets] == ["good"]
    assert ignored == 1


@pytest.mark.parametrize(("batch_size", "expected_sizes"), [(50, [28]), (10, [10, 10, 8])])
def test_pipeline_batches_28_targets_with_one_srun_per_batch(
    tmp_path: Path, batch_size: int, expected_sizes: list[int]
) -> None:
    jobs = [f"job_{index:02d}" for index in range(28)]
    config = pipeline_config(tmp_path, build_rows(tmp_path, jobs), batch_size=batch_size)
    calls: list[list[str]] = []
    summary = pipeline.run_stage(config, command_runner=pipeline_runner(calls))
    assert [len(call) for call in calls] == expected_sizes
    assert summary["batch_count"] == len(expected_sizes)
    assert summary["newly_successful"] == 28
    assert not Path(config["paths"]["temporary_batch_dir"]).exists()
    audits = read_tsv(Path(config["paths"]["batch_manifest_path"]))
    assert len(audits) == len(expected_sizes)
    assert all(row["status"] == "success" for row in audits)


def test_pipeline_excludes_complete_and_retries_failed_in_same_batch(tmp_path: Path) -> None:
    config = pipeline_config(tmp_path, build_rows(tmp_path, ["done", "retry", "new"]), batch_size=10)
    targets, _ = pipeline.discover_targets(config)
    write_json(targets[0].processed_json, processed_payload("done"))
    write_previous_pipeline_manifest(
        config, targets[:2], {"done": "success", "retry": "failed"}
    )
    before = targets[0].processed_json.stat().st_mtime_ns
    calls: list[list[str]] = []
    pipeline.run_stage(config, command_runner=pipeline_runner(calls))
    assert calls == [["new", "retry"]] or calls == [["retry", "new"]]
    assert targets[0].processed_json.stat().st_mtime_ns == before
    rows = {row["af3_job_name"]: row for row in read_tsv(Path(config["paths"]["manifest_path"]))}
    assert rows["done"]["attempt_count"] == "1"
    assert rows["retry"]["attempt_count"] == "2"
    assert rows["new"]["attempt_count"] == "1"


def test_pipeline_partial_success_and_retry_only_failed_target(tmp_path: Path) -> None:
    jobs = ["one", "two", "three"]
    config = pipeline_config(tmp_path, build_rows(tmp_path, jobs), batch_size=20)
    first_calls: list[list[str]] = []
    first = pipeline.run_stage(
        config,
        command_runner=pipeline_runner(first_calls, omit={"two"}, return_code=17),
    )
    assert first_calls == [["one", "three", "two"]] or set(first_calls[0]) == set(jobs)
    assert first["successful_after_run"] == 2
    rows = {row["af3_job_name"]: row for row in read_tsv(Path(config["paths"]["manifest_path"]))}
    assert rows["one"]["status"] == "success"
    assert rows["two"]["status"] == "failed"
    assert rows["three"]["status"] == "success"

    second_calls: list[list[str]] = []
    second = pipeline.run_stage(config, command_runner=pipeline_runner(second_calls))
    assert second_calls == [["two"]]
    assert second["successful_after_run"] == 3
    rows = {row["af3_job_name"]: row for row in read_tsv(Path(config["paths"]["manifest_path"]))}
    assert rows["two"]["attempt_count"] == "2"
    assert rows["one"]["attempt_count"] == "1"


def test_pipeline_invalid_success_output_is_rerun_as_corrupt(tmp_path: Path) -> None:
    config = pipeline_config(tmp_path, build_rows(tmp_path, ["corrupt"]))
    [target], _ = pipeline.discover_targets(config)
    target.output_dir.mkdir(parents=True)
    target.processed_json.write_text("{}", encoding="utf-8")
    write_previous_pipeline_manifest(config, [target], {"corrupt": "success"})
    calls: list[list[str]] = []
    pipeline.run_stage(config, command_runner=pipeline_runner(calls))
    [row] = read_tsv(Path(config["paths"]["manifest_path"]))
    assert calls == [["corrupt"]]
    assert row["attempt_count"] == "2"
    assert row["last_action"] == "rerun_corrupt"
    assert target.processed_json.is_file()


def test_inference_manifest_is_authoritative_and_validates_mmcif(tmp_path: Path) -> None:
    manifest = pipeline_rows(tmp_path, ["good", "bad"], failed={"bad"})
    config = inference_config(tmp_path, manifest)
    targets, ignored = inference.discover_targets(config)
    assert [target.job_name for target in targets] == ["good"]
    assert ignored == 1
    write_prediction(targets[0].output_dir, "good")
    validation, _ = inference._validate_output(targets[0].output_dir, targets[0], config)
    assert validation.valid
    targets[0].model_cif.write_text("not mmcif\n", encoding="utf-8")
    validation, _ = inference._validate_output(targets[0].output_dir, targets[0], config)
    assert not validation.valid


def test_inference_batches_processed_jsons_and_skips_valid_structure(tmp_path: Path) -> None:
    jobs = ["done"] + [f"job_{index:02d}" for index in range(27)]
    config = inference_config(tmp_path, pipeline_rows(tmp_path, jobs), batch_size=50)
    targets, _ = inference.discover_targets(config)
    write_prediction(targets[0].output_dir, "done")
    write_previous_inference_manifest(config, [targets[0]], {"done": "success"})
    before = targets[0].model_cif.stat().st_mtime_ns
    calls: list[list[str]] = []
    summary = inference.run_stage(config, command_runner=inference_runner(calls))
    assert len(calls) == 1
    assert len(calls[0]) == 27
    assert "done" not in calls[0]
    assert summary["batch_count"] == 1
    assert targets[0].model_cif.stat().st_mtime_ns == before
    assert not Path(config["paths"]["temporary_batch_dir"]).exists()


def test_inference_batch_size_ten_creates_three_srun_calls(tmp_path: Path) -> None:
    jobs = [f"job_{index:02d}" for index in range(28)]
    config = inference_config(tmp_path, pipeline_rows(tmp_path, jobs), batch_size=10)
    calls: list[list[str]] = []
    inference.run_stage(config, command_runner=inference_runner(calls))
    assert [len(call) for call in calls] == [10, 10, 8]


def test_inference_partial_success_retries_only_missing_structure(tmp_path: Path) -> None:
    jobs = ["one", "two", "three"]
    config = inference_config(tmp_path, pipeline_rows(tmp_path, jobs), batch_size=20)
    first_calls: list[list[str]] = []
    first = inference.run_stage(
        config,
        command_runner=inference_runner(first_calls, omit={"two"}, return_code=12),
    )
    assert first["final_successful_count"] == 2
    rows = {row["af3_job_name"]: row for row in read_tsv(Path(config["paths"]["manifest_path"]))}
    assert rows["two"]["status"] == "failed"
    second_calls: list[list[str]] = []
    inference.run_stage(config, command_runner=inference_runner(second_calls))
    assert second_calls == [["two"]]
    rows = {row["af3_job_name"]: row for row in read_tsv(Path(config["paths"]["manifest_path"]))}
    assert rows["two"]["attempt_count"] == "2"
    assert rows["one"]["attempt_count"] == "1"


def test_atomic_manifest_write_uses_same_directory_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "manifest.tsv"
    calls: list[tuple[Path, Path]] = []
    real_replace = common.os.replace

    def replace(source: str | Path, target: str | Path) -> None:
        calls.append((Path(source), Path(target)))
        real_replace(source, target)

    monkeypatch.setattr(common.os, "replace", replace)
    common.atomic_write_tsv(destination, ("id",), [{"id": "one"}])
    assert calls[-1][1] == destination
    assert calls[-1][0].parent == destination.parent
    assert not calls[-1][0].exists()


def test_stable_ordering_and_batch_ids_follow_upstream_manifest(tmp_path: Path) -> None:
    jobs = ["zeta", "alpha", "middle"]
    config = pipeline_config(tmp_path, build_rows(tmp_path, jobs), batch_size=2)
    calls: list[list[str]] = []
    pipeline.run_stage(config, command_runner=pipeline_runner(calls))
    assert calls == [["alpha", "zeta"], ["middle"]] or [set(call) for call in calls] == [
        {"zeta", "alpha"},
        {"middle"},
    ]
    audits = read_tsv(Path(config["paths"]["batch_manifest_path"]))
    assert audits[0]["batch_id"].endswith("batch_0001")
    assert audits[1]["batch_id"].endswith("batch_0002")
    assert audits[0]["target_ids"] == "zeta,alpha"


@pytest.mark.parametrize(
    ("script_path", "config_name"),
    [
        ("01_data_pipeline/run_build_monomer_inputs.sh", "01_build_inputs.yaml"),
        ("01_data_pipeline/run_data_pipeline.sh", "01_data_pipeline.yaml"),
        ("02_inference/run_inference.sh", "02_inference.yaml"),
    ],
)
def test_sbatch_scripts_are_no_argument_and_use_fixed_configs(
    script_path: str, config_name: str
) -> None:
    script = (AF3_DIR / script_path).read_text(encoding="utf-8")
    assert "if [[ $# -ne 0 ]]" in script
    assert (
        f'CONFIG_PATH="${{REPO_ROOT}}/configs/af3/stage_yamls/{config_name}"'
        in script
    )
    assert "--mem=0" not in script


def test_shell_resources_and_stage_configs_are_independent() -> None:
    build_script = (DATA_PIPELINE_DIR / "run_build_monomer_inputs.sh").read_text()
    data_script = (DATA_PIPELINE_DIR / "run_data_pipeline.sh").read_text()
    inference_script = (INFERENCE_DIR / "run_inference.sh").read_text()
    assert 'conda activate "${ScPPIenv}"' in build_script
    assert "#SBATCH --cpus-per-task=50" in data_script
    assert "#SBATCH --gres=gpu:1" in inference_script
    config_dir = ROOT / "configs" / "af3" / "stage_yamls"
    data_config = yaml.safe_load((config_dir / "01_data_pipeline.yaml").read_text())
    inference_config_payload = yaml.safe_load(
        (config_dir / "02_inference.yaml").read_text()
    )
    assert set(data_config["inputs"]) == {"build_manifest"}
    assert set(inference_config_payload["inputs"]) == {"data_pipeline_manifest"}
    assert "database" not in json.dumps(inference_config_payload).lower()


def test_source_contains_input_dir_and_no_target_json_flag() -> None:
    for path in (
        DATA_PIPELINE_DIR / "run_data_pipeline.py",
        INFERENCE_DIR / "run_inference.py",
    ):
        source = path.read_text(encoding="utf-8")
        assert '"--input_dir=/workspace/batch_input"' in source
        assert "--json_path" not in source
