#!/usr/bin/env python3
"""Run AF3 inference in resumable multi-target input-directory batches."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shlex
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

AF3_DIR = Path(__file__).resolve().parents[1]
if str(AF3_DIR) not in sys.path:
    sys.path.insert(0, str(AF3_DIR))

from af3_workflow_common import (  # noqa: E402
    AF3WorkflowError,
    MANIFEST_VERSION,
    CommandRunner,
    ValidationResult,
    atomic_write_json,
    atomic_write_tsv,
    chunks,
    clean_field,
    clean_successful_batch_input,
    cleanup_temporary_tree,
    create_batch_directory,
    ensure_inference_model_alias,
    load_yaml,
    logging_level,
    make_run_id,
    parse_attempt_count,
    promote_directory,
    read_manifest,
    require_bool,
    require_mapping,
    require_positive_int,
    require_safe_job_name,
    resolve_path,
    run_logged_command,
    stage_input_symlink,
    utc_now,
    validate_exact_keys,
    validate_inference_output,
    validate_processed_json,
)


LOGGER = logging.getLogger("af3_inference")
AF3_EXECUTABLE = "/app/alphafold/run_alphafold.py"

TOP_LEVEL_KEYS = frozenset(
    {"inputs", "paths", "alphafold3", "batching", "execution", "validation", "logging"}
)
SECTION_KEYS = {
    "inputs": frozenset({"data_pipeline_manifest"}),
    "paths": frozenset(
        {
            "inference_output_dir",
            "manifest_path",
            "model_dir",
            "temporary_batch_dir",
            "per_target_log_dir",
        }
    ),
    "alphafold3": frozenset({"enroot_image"}),
    "batching": frozenset({"batch_size"}),
    "execution": frozenset(
        {
            "resume",
            "rerun_failed",
            "overwrite_successful",
            "continue_after_failed_batch",
        }
    ),
    "validation": frozenset(
        {
            "require_model_cif",
            "require_ranking_scores",
            "require_summary_confidences",
        }
    ),
    "logging": frozenset({"level"}),
}

PIPELINE_REQUIRED_COLUMNS = (
    "sequence_id",
    "af3_job_name",
    "source_fasta",
    "sequence_length_aa",
    "sequence_sha256",
    "processed_json_path",
    "status",
    "validation_status",
)

INFERENCE_MANIFEST_COLUMNS = (
    "manifest_version",
    "sequence_id",
    "af3_job_name",
    "source_fasta",
    "sequence_length_aa",
    "sequence_sha256",
    "processed_json_path",
    "inference_output_dir",
    "model_cif_path",
    "ranking_scores_path",
    "summary_confidences_path",
    "batch_id",
    "status",
    "validation_status",
    "attempt_count",
    "last_start_timestamp",
    "last_end_timestamp",
    "runtime_seconds",
    "last_action",
    "node",
    "gpu",
    "error_message",
    "log_path",
    "container_image",
)

BATCH_MANIFEST_COLUMNS = (
    "batch_id",
    "target_count",
    "target_ids",
    "input_dir",
    "output_dir",
    "node",
    "gpu",
    "start_timestamp",
    "end_timestamp",
    "return_code",
    "status",
    "log_path",
)


@dataclass(frozen=True)
class InferenceTarget:
    sequence_id: str
    job_name: str
    source_fasta: str
    sequence_length: int
    sequence_sha256: str
    processed_json: Path
    output_dir: Path
    model_cif: Path
    ranking_scores: Path
    summary_confidences: Path


@dataclass(frozen=True)
class WorkItem:
    target: InferenceTarget
    action: str


def load_config(config_path: str | Path) -> dict[str, Any]:
    path, root = load_yaml(config_path)
    validate_exact_keys(root, TOP_LEVEL_KEYS, "configuration")
    config: dict[str, Any] = {}
    for section_name, expected_keys in SECTION_KEYS.items():
        section = require_mapping(root[section_name], section_name)
        validate_exact_keys(section, expected_keys, section_name)
        config[section_name] = dict(section)
    config["inputs"]["data_pipeline_manifest"] = resolve_path(
        config["inputs"]["data_pipeline_manifest"],
        "inputs.data_pipeline_manifest",
        path.parent,
    )
    for key in SECTION_KEYS["paths"]:
        config["paths"][key] = resolve_path(
            config["paths"][key], f"paths.{key}", path.parent
        )
    manifest_path = Path(config["paths"]["manifest_path"])
    config["paths"]["batch_manifest_path"] = str(
        manifest_path.with_name("inference_batches.tsv")
    )
    config["paths"]["summary_path"] = str(
        manifest_path.with_name("inference_summary.json")
    )
    config["alphafold3"]["enroot_image"] = resolve_path(
        config["alphafold3"]["enroot_image"],
        "alphafold3.enroot_image",
        path.parent,
    )
    config["batching"]["batch_size"] = require_positive_int(
        config["batching"]["batch_size"], "batching.batch_size"
    )
    for key in SECTION_KEYS["execution"]:
        config["execution"][key] = require_bool(
            config["execution"][key], f"execution.{key}"
        )
    for key in SECTION_KEYS["validation"]:
        config["validation"][key] = require_bool(
            config["validation"][key], f"validation.{key}"
        )
    if not config["validation"]["require_model_cif"]:
        raise AF3WorkflowError("validation.require_model_cif must remain true")
    config["logging"]["level"] = logging_level(config["logging"]["level"])
    if Path(config["paths"]["temporary_batch_dir"]).name != "inference":
        raise AF3WorkflowError(
            "paths.temporary_batch_dir must end with 'inference'"
        )
    config["_config_path"] = str(path)
    return config


def discover_targets(config: Mapping[str, Any]) -> tuple[list[InferenceTarget], int]:
    """Preserve authoritative data-pipeline manifest order."""

    rows, _indexed = read_manifest(
        config["inputs"]["data_pipeline_manifest"], PIPELINE_REQUIRED_COLUMNS
    )
    output_root = Path(config["paths"]["inference_output_dir"])
    targets: list[InferenceTarget] = []
    ignored = 0
    for row in rows:
        if row["status"] != "success" or row["validation_status"] != "valid":
            ignored += 1
            continue
        try:
            sequence_length = int(row["sequence_length_aa"])
        except ValueError as exc:
            raise AF3WorkflowError(
                f"invalid sequence_length_aa for {row['af3_job_name']!r}"
            ) from exc
        if sequence_length <= 0:
            raise AF3WorkflowError(
                f"sequence_length_aa must be positive for {row['af3_job_name']!r}"
            )
        checksum = row["sequence_sha256"]
        if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
            raise AF3WorkflowError(
                f"invalid sequence_sha256 for {row['af3_job_name']!r}"
            )
        job_name = require_safe_job_name(row["af3_job_name"])
        output_dir = output_root / job_name
        targets.append(
            InferenceTarget(
                sequence_id=row["sequence_id"],
                job_name=job_name,
                source_fasta=row["source_fasta"],
                sequence_length=sequence_length,
                sequence_sha256=checksum,
                processed_json=Path(row["processed_json_path"])
                .expanduser()
                .resolve(strict=False),
                output_dir=output_dir,
                model_cif=output_dir / f"{job_name}_model.cif",
                ranking_scores=output_dir / f"{job_name}_ranking_scores.csv",
                summary_confidences=output_dir / f"{job_name}_summary_confidences.json",
            )
        )
    return targets, ignored


def preflight(config: Mapping[str, Any]) -> tuple[list[InferenceTarget], int]:
    upstream = Path(config["inputs"]["data_pipeline_manifest"])
    if not upstream.is_file():
        raise AF3WorkflowError(f"data-pipeline manifest not found: {upstream}")
    ensure_inference_model_alias(config["paths"]["model_dir"])
    image = Path(config["alphafold3"]["enroot_image"])
    if not image.is_file():
        raise AF3WorkflowError(f"AF3 container image not found: {image}")
    for key in ("inference_output_dir", "temporary_batch_dir", "per_target_log_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
    for key in ("manifest_path", "batch_manifest_path", "summary_path"):
        Path(config["paths"][key]).parent.mkdir(parents=True, exist_ok=True)
    return discover_targets(config)


def _previous_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    _rows, indexed = read_manifest(
        path,
        (
            "af3_job_name",
            "processed_json_path",
            "model_cif_path",
            "status",
            "validation_status",
            "attempt_count",
        ),
    )
    return indexed


def _previous_batches(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    rows, _indexed = read_manifest(path, BATCH_MANIFEST_COLUMNS, key="batch_id")
    return rows


def _base_row(
    target: InferenceTarget, config: Mapping[str, Any], attempt_count: int
) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "sequence_id": target.sequence_id,
        "af3_job_name": target.job_name,
        "source_fasta": target.source_fasta,
        "sequence_length_aa": target.sequence_length,
        "sequence_sha256": target.sequence_sha256,
        "processed_json_path": target.processed_json,
        "inference_output_dir": target.output_dir,
        "model_cif_path": target.model_cif,
        "ranking_scores_path": target.ranking_scores,
        "summary_confidences_path": target.summary_confidences,
        "batch_id": "",
        "status": "pending",
        "validation_status": "not_validated",
        "attempt_count": attempt_count,
        "last_start_timestamp": "",
        "last_end_timestamp": "",
        "runtime_seconds": "",
        "last_action": "",
        "node": os.environ.get("SLURMD_NODENAME", socket.gethostname()),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "managed_by_slurm"),
        "error_message": "",
        "log_path": "",
        "container_image": config["alphafold3"]["enroot_image"],
    }


def _write_manifest(
    manifest_path: Path,
    targets: Sequence[InferenceTarget],
    rows_by_job: Mapping[str, Mapping[str, Any]],
) -> None:
    atomic_write_tsv(
        manifest_path,
        INFERENCE_MANIFEST_COLUMNS,
        (rows_by_job[target.job_name] for target in targets if target.job_name in rows_by_job),
    )


def _write_batches(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_tsv(path, BATCH_MANIFEST_COLUMNS, rows)


def _mount_spec(source: Path, destination: str | Path) -> str:
    source_text = str(source)
    destination_text = str(destination)
    if "," in source_text or "," in destination_text:
        raise AF3WorkflowError("container mount paths must not contain commas")
    return f"{source_text}:{destination_text}"


def build_command(
    batch_dir: Path,
    targets: Sequence[InferenceTarget],
    config: Mapping[str, Any],
) -> list[str]:
    mounts = [
        _mount_spec(batch_dir / "input", "/workspace/batch_input"),
        _mount_spec(batch_dir / "output", "/workspace/batch_output"),
        _mount_spec(Path(config["paths"]["model_dir"]), "/workspace/models"),
    ]
    for parent in sorted({target.processed_json.parent for target in targets}, key=str):
        mounts.append(_mount_spec(parent, parent))
    return [
        "srun",
        f"--container-image={config['alphafold3']['enroot_image']}",
        f"--container-mounts={','.join(mounts)}",
        "python3",
        AF3_EXECUTABLE,
        "--input_dir=/workspace/batch_input",
        "--output_dir=/workspace/batch_output",
        "--model_dir=/workspace/models",
        "--run_data_pipeline=false",
        "--run_inference=true",
        "--force_output_dir=false",
    ]


def _validate_output(
    path: Path, target: InferenceTarget, config: Mapping[str, Any]
) -> tuple[ValidationResult, dict[str, Path]]:
    return validate_inference_output(
        path,
        target.job_name,
        require_model_cif=config["validation"]["require_model_cif"],
        require_ranking_scores=config["validation"]["require_ranking_scores"],
        require_summary_confidences=config["validation"][
            "require_summary_confidences"
        ],
    )


def _prior_matches_target(prior: Mapping[str, str] | None, target: InferenceTarget) -> bool:
    return bool(
        prior
        and prior.get("status") == "success"
        and prior.get("validation_status") == "valid"
        and prior.get("sequence_id") == target.sequence_id
        and prior.get("sequence_length_aa") == str(target.sequence_length)
        and prior.get("sequence_sha256") == target.sequence_sha256
        and prior.get("processed_json_path") == str(target.processed_json)
        and prior.get("model_cif_path") == str(target.model_cif)
    )


def _append_batch_log_header(
    log_path: Path, batch_id: str, items: Sequence[WorkItem], command: Sequence[str]
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"=== inference {batch_id} ===\n")
        handle.write(f"timestamp={utc_now()}\n")
        handle.write(f"target_count={len(items)}\n")
        handle.write(f"target_ids={','.join(item.target.job_name for item in items)}\n")
        handle.write(f"exact_af3_command={shlex.join(command)}\n")


def _run_stage(
    config: Mapping[str, Any],
    *,
    command_runner: CommandRunner = run_logged_command,
) -> dict[str, Any]:
    started_at = utc_now()
    run_id = make_run_id()
    targets, ignored_upstream = preflight(config)
    manifest_path = Path(config["paths"]["manifest_path"])
    batch_manifest_path = Path(config["paths"]["batch_manifest_path"])
    previous = _previous_manifest(manifest_path)
    batch_rows = _previous_batches(batch_manifest_path)
    rows_by_job: dict[str, dict[str, Any]] = {}
    work: list[WorkItem] = []
    counts = {
        "total_upstream_targets": len(targets) + ignored_upstream,
        "eligible_processed_proteins": 0,
        "ignored_unsuccessful_upstream": ignored_upstream,
        "already_valid": 0,
        "invalid_upstream": 0,
        "invalid_or_corrupt_existing": 0,
        "previous_failures": 0,
        "missing": 0,
        "targets_requiring_work": 0,
        "batch_count": 0,
        "new_structures": 0,
        "retried_structures": 0,
        "skipped_successful_structures": 0,
        "skipped_failed": 0,
        "newly_successful": 0,
        "retry_successful": 0,
    }

    for target in targets:
        prior = previous.get(target.job_name)
        attempts = parse_attempt_count(prior)
        upstream_validation = validate_processed_json(
            target.processed_json,
            expected_job_name=target.job_name,
            expected_length=target.sequence_length,
        )
        checksum_matches = bool(
            upstream_validation.valid
            and upstream_validation.sequence
            and hashlib.sha256(upstream_validation.sequence.encode("ascii")).hexdigest()
            == target.sequence_sha256
        )
        if not upstream_validation.valid or not checksum_matches:
            row = _base_row(target, config, attempts)
            row.update(
                status="failed",
                validation_status="invalid_upstream",
                last_end_timestamp=utc_now(),
                last_action="reject_invalid_processed_json",
                error_message=(
                    upstream_validation.message
                    if not upstream_validation.valid
                    else "processed JSON sequence checksum differs from data-pipeline manifest"
                ),
            )
            rows_by_job[target.job_name] = row
            counts["invalid_upstream"] += 1
            continue

        counts["eligible_processed_proteins"] += 1
        existing, _paths = _validate_output(target.output_dir, target, config)
        complete = _prior_matches_target(prior, target) and existing.valid
        if complete and not config["execution"]["overwrite_successful"]:
            rows_by_job[target.job_name] = dict(prior)
            counts["already_valid"] += 1
            counts["skipped_successful_structures"] += 1
            continue

        if complete:
            action = "overwrite_successful"
        elif prior and prior.get("status") == "failed":
            counts["previous_failures"] += 1
            action = "rerun_failed"
            if not config["execution"]["rerun_failed"]:
                rows_by_job[target.job_name] = dict(prior)
                counts["skipped_failed"] += 1
                continue
        elif prior is None:
            counts["missing"] += 1
            action = "new"
        else:
            counts["invalid_or_corrupt_existing"] += 1
            action = "rerun_corrupt"

        if action == "new":
            counts["new_structures"] += 1
        else:
            counts["retried_structures"] += 1
        work.append(WorkItem(target=target, action=action))
        if action == "rerun_failed" and prior:
            rows_by_job[target.job_name] = dict(prior)
        else:
            row = _base_row(target, config, attempts)
            if action == "rerun_corrupt":
                row.update(
                    status="invalid_existing_output",
                    validation_status="invalid",
                    error_message=existing.message,
                )
            rows_by_job[target.job_name] = row

    counts["targets_requiring_work"] = len(work)
    batches = chunks(work, config["batching"]["batch_size"])
    counts["batch_count"] = len(batches)
    _write_manifest(manifest_path, targets, rows_by_job)

    LOGGER.info("stage=inference run_id=%s", run_id)
    LOGGER.info("target_counts=%s", counts)
    for batch_number, items in enumerate(batches, start=1):
        batch_id = f"{run_id}_batch_{batch_number:04d}"
        batch_dir = create_batch_directory(config["paths"]["temporary_batch_dir"], batch_id)
        for item in items:
            stage_input_symlink(
                item.target.processed_json,
                batch_dir / "input" / f"{item.target.job_name}.json",
            )
        command = build_command(batch_dir, [item.target for item in items], config)
        log_path = Path(config["paths"]["per_target_log_dir"]) / f"{batch_id}.log"
        _append_batch_log_header(log_path, batch_id, items, command)
        batch_start = utc_now()
        for item in items:
            prior_row = rows_by_job[item.target.job_name]
            row = _base_row(item.target, config, parse_attempt_count(prior_row) + 1)
            row.update(
                batch_id=batch_id,
                status="running",
                validation_status="pending",
                last_start_timestamp=batch_start,
                last_action=item.action,
                log_path=log_path,
            )
            rows_by_job[item.target.job_name] = row
        _write_manifest(manifest_path, targets, rows_by_job)
        audit = {
            "batch_id": batch_id,
            "target_count": len(items),
            "target_ids": ",".join(item.target.job_name for item in items),
            "input_dir": batch_dir / "input",
            "output_dir": batch_dir / "output",
            "node": os.environ.get("SLURMD_NODENAME", socket.gethostname()),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "managed_by_slurm"),
            "start_timestamp": batch_start,
            "end_timestamp": "",
            "return_code": "",
            "status": "running",
            "log_path": log_path,
        }
        batch_rows.append(audit)
        _write_batches(batch_manifest_path, batch_rows)
        LOGGER.info(
            "batch_id=%s target_count=%d exact_af3_command=%s",
            batch_id,
            len(items),
            shlex.join(command),
        )

        monotonic_start = time.monotonic()
        runner_error = ""
        try:
            return_code = command_runner(command, log_path)
        except Exception as exc:  # Validate any partial outputs even after runner failure.
            return_code = -1
            runner_error = clean_field(exc)
        runtime = time.monotonic() - monotonic_start
        failed_in_batch = 0
        for item in items:
            target = item.target
            row = rows_by_job[target.job_name]
            candidate_dir = batch_dir / "output" / target.job_name
            validation, _candidate_paths = _validate_output(candidate_dir, target, config)
            if validation.valid:
                try:
                    label = (
                        "replaced"
                        if item.action == "overwrite_successful"
                        else "untracked"
                        if item.action == "new" and target.output_dir.exists()
                        else "invalid"
                    )
                    promote_directory(candidate_dir, target.output_dir, archive_label=label)
                    final_validation, _final_paths = _validate_output(
                        target.output_dir, target, config
                    )
                    if not final_validation.valid:
                        raise AF3WorkflowError(final_validation.message)
                    row.update(
                        status="success",
                        validation_status="valid",
                        last_end_timestamp=utc_now(),
                        runtime_seconds=f"{runtime:.3f}",
                        error_message="",
                    )
                    if item.action == "new":
                        counts["newly_successful"] += 1
                    else:
                        counts["retry_successful"] += 1
                except Exception as exc:
                    validation = ValidationResult(False, f"output promotion failed: {exc}")
            if not validation.valid:
                failed_in_batch += 1
                process_context = (
                    f"; batch return code={return_code}"
                    if return_code != 0
                    else ""
                )
                if runner_error:
                    process_context += f"; command error={runner_error}"
                row.update(
                    status="failed",
                    validation_status="invalid",
                    last_end_timestamp=utc_now(),
                    runtime_seconds=f"{runtime:.3f}",
                    error_message=f"{validation.message}{process_context}",
                )
            rows_by_job[target.job_name] = row
        _write_manifest(manifest_path, targets, rows_by_job)

        audit.update(
            end_timestamp=utc_now(),
            return_code=return_code,
            status=(
                "success"
                if failed_in_batch == 0
                else "failed"
                if failed_in_batch == len(items)
                else "partial_failure"
            ),
        )
        _write_batches(batch_manifest_path, batch_rows)
        if failed_in_batch == 0:
            clean_successful_batch_input(batch_dir)
        elif not config["execution"]["continue_after_failed_batch"]:
            break

    current_rows = [rows_by_job[target.job_name] for target in targets]
    final_successful = sum(
        row.get("status") == "success" and row.get("validation_status") == "valid"
        for row in current_rows
    )
    final_failed = sum(
        row.get("status") in {"failed", "invalid_existing_output"}
        for row in current_rows
    )
    summary = {
        "manifest_version": MANIFEST_VERSION,
        "stage": "inference",
        "run_id": run_id,
        "config_path": config["_config_path"],
        "upstream_manifest": config["inputs"]["data_pipeline_manifest"],
        "manifest_path": str(manifest_path),
        "batch_manifest_path": str(batch_manifest_path),
        "start_timestamp": started_at,
        "end_timestamp": utc_now(),
        **counts,
        "final_successful_count": final_successful,
        "final_failed_count": final_failed,
    }
    atomic_write_json(config["paths"]["summary_path"], summary)
    LOGGER.info("summary=%s", summary)
    return summary


def run_stage(
    config: Mapping[str, Any],
    *,
    command_runner: CommandRunner = run_logged_command,
) -> dict[str, Any]:
    """Run the stage and remove its complete private temporary tree."""

    try:
        return _run_stage(config, command_runner=command_runner)
    finally:
        cleanup_temporary_tree(config["paths"]["temporary_batch_dir"], "inference")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="inference-stage YAML path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"]),
            format="%(asctime)s %(levelname)s %(message)s",
        )
        LOGGER.info("host=%s slurm_job_id=%s gpu=%s", socket.gethostname(), os.environ.get("SLURM_JOB_ID", "none"), os.environ.get("CUDA_VISIBLE_DEVICES", "managed_by_slurm"))
        summary = run_stage(config)
        return 1 if summary["final_failed_count"] else 0
    except (AF3WorkflowError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
