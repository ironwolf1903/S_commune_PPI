#!/usr/bin/env python3
"""Explicit stage commands; submission is always opt-in."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "esmfold2"

from .common import DEFAULT_CONFIG, PIPELINE, load_config, load_manifest, lock, save_json


def submission_commands(manifest_path, manifest):
    from .prediction.predict import run_root
    config = manifest["config"]["slurm"]
    root = run_root(manifest)
    logs = root / "logs"
    run = manifest["config"].get("run", {})
    job_name = run["name"] if run.get("literature_test") else "esmfold2"
    array = [
        "sbatch", "--parsable", f"--job-name={job_name}",
        f"--partition={config['partition']}",
    ]
    if config["qos"]:
        array.append(f"--qos={config['qos']}")
    array += [
        "--gres=gpu:1",
        f"--cpus-per-task={config['cpus_per_task']}", f"--mem={config['memory']}",
        f"--time={config['time']}",
        f"--array=0-{manifest['task_count']-1}%{config['max_concurrent']}",
        f"--output={logs}/predict_%A_%a.out", f"--error={logs}/predict_%A_%a.err",
        str(PIPELINE / "prediction/run.sh"), str(Path(manifest_path).resolve()),
    ]
    qc = [
        "sbatch", "--parsable", f"--job-name={job_name}_qc",
        f"--partition={config['qc_partition']}",
    ]
    if config["qc_qos"]:
        qc.append(f"--qos={config['qc_qos']}")
    qc += [
        "--cpus-per-task=2", "--mem=8G",
        ("--time=08:00:00" if run.get("literature_test") else "--time=02:00:00"), "--dependency=afterany:ARRAY_JOB_ID",
        f"--output={logs}/qc_%j.out", f"--error={logs}/qc_%j.err",
        str(PIPELINE / "quality_control/run.sh"), str(Path(manifest_path).resolve()),
    ]
    return array, qc


def annotation_command(manifest_path, manifest):
    from .prediction.predict import run_root
    config = manifest["config"]["slurm"]
    logs = run_root(manifest) / "logs"
    command = ["sbatch", "--parsable", "--job-name=esmfold2_sae",
               f"--partition={config['qc_partition']}"]
    if config["qc_qos"]:
        command.append(f"--qos={config['qc_qos']}")
    command += ["--cpus-per-task=4", "--mem=16G", "--time=04:00:00",
                "--dependency=afterany:QC_JOB_ID", f"--output={logs}/sae_%j.out", f"--error={logs}/sae_%j.err",
                str(PIPELINE / "sae_annotation/run.sh"), str(Path(manifest_path).resolve())]
    return command


def submit(manifest_path, execute=False, resubmit=False):
    from .prediction.predict import run_root, validate_installation
    manifest = load_manifest(manifest_path)
    array, qc = submission_commands(manifest_path, manifest)
    if not execute:
        print("DRY RUN — nothing submitted\n" + shlex.join(array) + "\n" + shlex.join(qc))
        if manifest["config"].get("sae", {}).get("enabled", False):
            print(shlex.join(annotation_command(manifest_path, manifest)))
            visualization = visualization_command(manifest_path, manifest, "SAE_JOB_ID")
            if visualization:
                print(shlex.join(visualization))
        return
    validate_installation(manifest["config"])
    if manifest["config"].get("sae", {}).get("enabled", False):
        from .sae_annotation.assets import validate
        validate(manifest["config"]["sae"])
    root = run_root(manifest)
    with lock(root / "locks/submit.lock"):
        if (root / "submission.json").exists() and not resubmit:
            raise ValueError("This run has a submission record. Check its state before using --resubmit.")
        (root / "logs").mkdir(parents=True, exist_ok=True)
        result = subprocess.check_output(array, text=True).strip()
        job = result.split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch response: {result}")
        record = {"array_job_id": job, "array_command": array, "qc_command": qc}
        save_json(root / "submission.json", record)
        qc = [arg.replace("ARRAY_JOB_ID", job) for arg in qc]
        try:
            qc_job = subprocess.check_output(qc, text=True).strip().split(";")[0]
        except subprocess.CalledProcessError:
            print(f"Array {job} accepted; QC submission failed. Submit QC manually after completion.")
            raise
        save_json(root / "submission.json", {**record, "qc_job_id": qc_job, "qc_command": qc})
        print(f"Prediction array: {job}; QC: {qc_job}")
        if manifest["config"].get("sae", {}).get("enabled", False):
            command = [arg.replace("QC_JOB_ID", qc_job) for arg in annotation_command(manifest_path, manifest)]
            try:
                sae_job = subprocess.check_output(command, text=True).strip().split(";")[0]
            except subprocess.CalledProcessError:
                print("Prediction/QC accepted; SAE submission failed. Run stage 04 manually after QC.")
                raise
            save_json(root / "submission.json", {**record, "qc_job_id": qc_job, "qc_command": qc,
                                                 "sae_job_id": sae_job, "sae_command": command})
            print(f"SAE annotation: {sae_job} (after QC, including partial failures)")
            command = visualization_command(manifest_path, manifest, sae_job)
            if command:
                viz_job = subprocess.check_output(command, text=True).strip().split(";")[0]
                saved = json.loads((root / "submission.json").read_text())
                save_json(root / "submission.json", {**saved, "visualization_job_id": viz_job,
                                                     "visualization_command": command})
                print(f"Allele structure overlays: {viz_job} (after successful SAE)")


def visualization_command(manifest_path, manifest, dependency):
    settings = manifest["config"].get("visualization", {})
    if (not settings.get("enabled") or manifest.get("smoke")
            or manifest["config"].get("run", {}).get("mode") == "multimer"
            or not set(settings["subloci"]) & set(manifest["config"]["inputs"]["subloci"])):
        return None
    from .prediction.predict import run_root
    config = manifest["config"]["slurm"]
    command = ["sbatch", "--parsable", "--job-name=esmfold2_overlays", f"--partition={config['qc_partition']}",
               "--cpus-per-task=2", "--mem=8G", "--time=01:00:00",
               f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes",
               f"--output={run_root(manifest)}/logs/overlays_%j.out"]
    if config["qc_qos"]:
        command.append(f"--qos={config['qc_qos']}")
    return [*command, str(PIPELINE / "visualization/run.sh"), str(Path(manifest_path).resolve())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    contacts = commands.add_parser("contacts", help="Recreate literature contact tables and plots from stored models")
    contacts.add_argument("--manifest", required=True)
    paired = commands.add_parser("submit-monomers", help="Submit both production chains and one shared AF3 report")
    paired.add_argument("--aa", required=True)
    paired.add_argument("--ab", required=True)
    paired.add_argument("--execute", action="store_true")
    comparison = commands.add_parser("submit-af3", help="Queue one comparison for two already submitted runs")
    comparison.add_argument("--aa", required=True)
    comparison.add_argument("--ab", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    prepare_parser.add_argument("--run", help="Named run from the shared YAML")
    prepare_parser.add_argument("--smoke", action="store_true", help="Fold the longest target in an isolated smoke output")
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--config", default=str(DEFAULT_CONFIG))
    preflight.add_argument("--run")
    install_sae = commands.add_parser("install-sae", help="Download pinned SAE weights and descriptions")
    install_sae.add_argument("--config", default=str(DEFAULT_CONFIG))
    install_sae.add_argument("--run")
    visual = commands.add_parser("visualize", help="Render allele overlays from existing structures and SAE caches")
    visual.add_argument("--manifest", required=True)
    visual.add_argument("--config", help="Visualization settings for an existing completed run")
    for name in ["sae", "extract-sae"]:
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--config", help="SAE settings for an existing legacy manifest; never changes folding settings")
        if name == "extract-sae":
            sub.add_argument("--task-index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    for name in ["predict", "qc", "submit"]:
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", required=True)
        if name == "predict":
            sub.add_argument("--task-index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
        if name == "submit":
            sub.add_argument("--execute", action="store_true", help="Actually call sbatch (default: dry run)")
            sub.add_argument("--resubmit", action="store_true")
    args = parser.parse_args()
    if args.command in {"predict", "extract-sae"}:
        from .prediction.transformer_engine import activate_runtime
        manifest = load_manifest(args.manifest, verify_code=args.command == "predict")
        activate_runtime(manifest["config"]["model"].get("esmc_transformer_engine"))
    if args.command == "submit-monomers":
        from .af3_comparison.submission import pair_inputs, schedule
        from .prediction.predict import run_root
        manifests, output = pair_inputs(args.aa, args.ab)
        for path, manifest in zip((args.aa,args.ab),manifests):
            receipt = run_root(manifest) / "submission.json"
            if receipt.exists():
                if "qc_job_id" not in json.loads(receipt.read_text()):
                    raise ValueError(f"Incomplete submission record: {receipt}")
                print(f"Using already submitted monomer run: {receipt}")
            else:
                submit(path, execute=args.execute)
        if args.execute:
            schedule(args.aa,args.ab)
        elif manifests[0]["config"]["qc"]["af3"]["enabled"]:
            print(f"AF3 CPU report after both successful QC jobs: {output}")
    elif args.command == "submit-af3":
        from .af3_comparison.submission import schedule
        schedule(args.aa,args.ab)
    elif args.command == "prepare":
        from .preparation.prepare import prepare
        prepare(args.config, args.run, args.smoke)
    elif args.command == "predict":
        from .prediction.predict import predict
        predict(args.manifest, args.task_index)
    elif args.command == "contacts":
        from .quality_control.contacts import rerender
        rerender(args.manifest)
    elif args.command == "qc":
        from .quality_control.qc import collect
        if not collect(args.manifest):
            raise SystemExit("QC written; run is incomplete (see sample_status.tsv).")
    elif args.command == "visualize":
        from .visualization.overlays import render
        render(args.manifest, args.config)
    elif args.command == "submit":
        submit(args.manifest, args.execute, args.resubmit)
    elif args.command == "install-sae":
        from .sae_annotation.assets import install
        install(load_config(args.config, args.run)["sae"])
    elif args.command == "sae":
        from .sae_annotation.annotate import annotate
        if not annotate(args.manifest, args.config):
            raise SystemExit("Partial SAE outputs written; see sae/tables/protein_status.tsv")
    elif args.command == "extract-sae":
        from .prediction.capture import extract_existing
        extract_existing(args.manifest, args.config, args.task_index)
    else:
        from .prediction.predict import validate_installation
        record = validate_installation(load_config(args.config, args.run))
        print(json.dumps({"installation": "validated", "torch": record["torch"],
                          "cuda_build": record["cuda_build"],
                          "note": "GPU driver compatibility and inference require a GPU smoke test."}, indent=2))


if __name__ == "__main__":
    main()
