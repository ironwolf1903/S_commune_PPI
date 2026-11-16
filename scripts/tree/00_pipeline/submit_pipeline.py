#!/usr/bin/env python3
"""Submit the allele-tree stages to Slurm; never compute alignments on login nodes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.tree.shared.common import load_config, output_root, selected_classes, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/tree/pipeline.yaml"
WRAPPER = Path(__file__).with_name("run_stage.sh")


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def normalized_dependency(value: str | None) -> str | None:
    if not value:
        return None
    value = value if ":" in value else "afterok:" + value
    if not re.fullmatch(r"(?:afterok|afterany|aftercorr):[0-9]+(?:[:][0-9]+)*", value):
        raise ValueError("--dependency must be a job ID or afterok/afterany/aftercorr:ID[:ID]")
    return value


def validate_inputs(config: dict) -> None:
    """Validate static inputs now; new outgroup H5s may be created by a dependency."""
    for key in ("embedding_config", "allele_assignments", "outgroups"):
        value = config["inputs"].get(key)
        if value and not Path(value).is_file():
            raise ValueError(f"inputs.{key} does not exist: {value}")
    if not WRAPPER.is_file():
        raise ValueError(f"Slurm stage wrapper is missing: {WRAPPER}")
    root = output_root(config)
    if root in {Path("/"), PROJECT_ROOT, Path.home(), PROJECT_ROOT / "data"}:
        raise ValueError(f"Refusing broad tree output directory: {root}")
    if root == PROJECT_ROOT / "data/tree":
        raise ValueError("Use a named tree output directory, e.g. data/tree/full_length")


def public_config(config: dict) -> dict:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def config_digest(config: dict) -> str:
    scientific = public_config(config).copy()
    # Changing only archive/error/resume is not a biological analysis change.
    scientific.pop("execution", None)
    return hashlib.sha256(json.dumps(scientific, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()


def is_gpu_alignment(config: dict) -> bool:
    return config["alignment"]["engine"] == "vcmsa" and not config["alignment"]["vcmsa"]["cpu_only"]


def stage_command(stage: str, config: dict, snapshot: Path, log_dir: Path,
                  args: argparse.Namespace, dependency: str | None) -> list[str]:
    gpu = stage == "alignment" and is_gpu_alignment(config)
    cluster = args.gpu_cluster if gpu else args.cpu_cluster
    partition = args.gpu_partition if gpu else args.cpu_partition
    qos = args.gpu_qos if gpu else args.cpu_qos
    cpus = {"prepare": args.prep_cpus, "alignment": config["alignment"]["threads"],
            "inference": config["inference"]["threads"], "visualization": args.plot_cpus}[stage]
    memory = {"prepare": args.prep_mem, "alignment": args.align_mem,
              "inference": args.inference_mem, "visualization": args.plot_mem}[stage]
    duration = {"prepare": args.prep_time, "alignment": args.align_time,
                "inference": args.inference_time, "visualization": args.plot_time}[stage]
    command = ["sbatch", "--parsable", "--get-user-env", f"--clusters={cluster}",
        f"--partition={partition}", f"--job-name=tree_{stage}", f"--cpus-per-task={cpus}",
        f"--mem={memory}", f"--time={duration}", "--mail-type=NONE",
        f"--output={log_dir / (stage + '_%A_%a.out')}",
        f"--error={log_dir / (stage + '_%A_%a.err')}", f"--chdir={PROJECT_ROOT}"]
    if qos:
        command.append(f"--qos={qos}")
    if args.account:
        command.append(f"--account={args.account}")
    if dependency:
        command.extend([f"--dependency={dependency}", "--kill-on-invalid-dep=yes"])
    if stage in {"alignment", "inference"}:
        command.append(f"--array=0-{len(selected_classes(config)) - 1}%{args.array_concurrency}")
    if gpu:
        command.append("--gres=gpu:1")
    command.extend([str(WRAPPER), stage, str(snapshot)])
    return command


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    result.add_argument("--dependency", help="Wait for an existing job (normally outgroup embeddings)")
    result.add_argument("--dry-run", action="store_true", help="Validate and print commands without creating files or submitting")
    result.add_argument("--cpu-cluster", default="lrz")
    result.add_argument("--cpu-partition", default="lrz-cpu")
    result.add_argument("--cpu-qos", default="cpu")
    result.add_argument("--gpu-cluster", default="lrz")
    result.add_argument("--gpu-partition", default="lrz-dgx-1-v100x8")
    result.add_argument("--gpu-qos", default="")
    result.add_argument("--account")
    result.add_argument("--array-concurrency", type=positive_int, default=2)
    result.add_argument("--prep-cpus", type=positive_int, default=4)
    result.add_argument("--prep-mem", default="16G")
    result.add_argument("--prep-time", default="01:00:00")
    result.add_argument("--align-mem", default="64G")
    result.add_argument("--align-time", default="24:00:00")
    result.add_argument("--inference-mem", default="32G")
    result.add_argument("--inference-time", default="08:00:00")
    result.add_argument("--plot-cpus", type=positive_int, default=4)
    result.add_argument("--plot-mem", default="16G")
    result.add_argument("--plot-time", default="01:00:00")
    return result


def submit(args: argparse.Namespace) -> dict:
    config = load_config(args.config)
    validate_inputs(config)
    dependency = normalized_dependency(args.dependency)
    digest = config_digest(config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    # Outside output.directory: preparation may archive the whole scientific run.
    submission_dir = output_root(config).parent / "submissions" / (stamp + "_" + digest[:12])
    snapshot = submission_dir / "config.snapshot.yaml"
    logs = submission_dir / "logs"
    stages = ("prepare", "alignment", "inference", "visualization")
    summary = dict(status="dry_run" if args.dry_run else "submitting", config_sha256=digest,
        source_config=str(Path(args.config).resolve()), snapshot=str(snapshot),
        output_directory=str(output_root(config)), selected_classes=selected_classes(config),
        submission_directory=str(submission_dir), jobs=[], commands=[])
    if not args.dry_run:
        logs.mkdir(parents=True, exist_ok=False)
        snapshot.write_text(yaml.safe_dump(public_config(config), sort_keys=False))
        write_json(submission_dir / "submission.json", summary)
    try:
        for stage in stages:
            command = stage_command(stage, config, snapshot, logs, args, dependency)
            summary["commands"].append(command)
            if args.dry_run:
                print(shlex.join(command))
                dependency = "afterok:{" + stage.upper() + "_JOB}"
                continue
            completed = subprocess.run(command, check=True, text=True, capture_output=True)
            raw_id = completed.stdout.strip().splitlines()[-1]
            match = re.fullmatch(r"([0-9]+)(?:;([^;\s]+))?", raw_id)
            if not match:
                raise RuntimeError(f"Unexpected sbatch --parsable response: {raw_id!r}")
            gpu = stage == "alignment" and is_gpu_alignment(config)
            job = dict(stage=stage, job_id=match[1], cluster=match[2] or
                       (args.gpu_cluster if gpu else args.cpu_cluster))
            summary["jobs"].append(job)
            dependency = "afterok:" + job["job_id"]
            write_json(submission_dir / "submission.json", summary)
        summary["status"] = "dry_run" if args.dry_run else "submitted"
    except Exception as error:
        summary["status"] = "submission_failed"
        summary["error"] = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            summary["slurm_stderr"] = (error.stderr or "").strip()
        # Do not leave a partially submitted new pipeline running unattended.
        for job in summary["jobs"]:
            canceled = subprocess.run(["scancel", "--clusters=" + job["cluster"], job["job_id"]],
                text=True, capture_output=True, check=False)
            job["cancel_returncode"] = canceled.returncode
        if not args.dry_run:
            write_json(submission_dir / "submission.json", summary)
        raise
    if not args.dry_run:
        write_json(submission_dir / "submission.json", summary)
    return summary


if __name__ == "__main__":
    try:
        print(json.dumps(submit(parser().parse_args()), indent=2))
    except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
        detail = f"\n{error.stderr.strip()}" if isinstance(error, subprocess.CalledProcessError) and error.stderr else ""
        raise SystemExit(f"Tree submission failed: {error}{detail}")
