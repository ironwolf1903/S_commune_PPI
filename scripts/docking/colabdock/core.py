"""Configuration, receipts, protein metadata and stage orchestration."""
from __future__ import annotations

import logging
import os
from pathlib import Path
import re

import yaml

from scripts.docking.common import (completed, digest, finish, lock, now, read_json,
                                    read_tsv, sha256, unordered_pairs, write_json)

STAGES = ["01_input_preparation", "02_prediction", "03_scoring", "04_analysis"]
LOG = logging.getLogger("colabdock")


class Config:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = yaml.safe_load(self.path.read_text())
        if self.data.get("schema_version") != 1:
            raise ValueError("Expected schema_version: 1")
        stage_map = self.data.get("stage_yamls", {})
        if list(stage_map) != STAGES:
            raise ValueError(f"stage_yamls must define these ordered stages: {STAGES}")
        self.stage_files, self.stage_slurm = {}, {}
        for stage in STAGES:
            path = self.resolve(stage_map[stage])
            document = yaml.safe_load(path.read_text())
            if document.get("stage") != stage or not isinstance(document.get("settings"), dict):
                raise ValueError(f"{path}: expected stage: {stage} and a settings mapping")
            if not isinstance(document.get("slurm"), dict):
                raise ValueError(f"{path}: missing slurm mapping")
            self.data[stage] = document["settings"]
            self.stage_files[stage] = path
            self.stage_slurm[stage] = document["slurm"]
            if not document["slurm"].get("environment"):
                raise ValueError(f"{path}: slurm.environment must name a Conda environment")
        collector = self.stage_slurm["02_prediction"].get("collector", {})
        if not collector.get("environment"):
            raise ValueError("02_prediction collector must name a Conda environment")
        if str(self.data.get("slurm", {}).get("mail_type", "NONE")).upper() != "NONE":
            raise ValueError("slurm.mail_type must remain NONE")
        prediction = self.data["02_prediction"]
        if prediction["seeds_per_pair"] != 1:
            raise ValueError("The pilot intentionally supports exactly one seed per pair")
        array = prediction["array"]
        if any(type(array[key]) is not int or array[key] < 1
               for key in ["pairs_per_task", "max_concurrent_tasks"]):
            raise ValueError("Prediction array sizes must be positive integers")
        scoring = self.data["03_scoring"]
        if not 1 <= scoring["top_models"] <= 5 or scoring["workers"] < 1:
            raise ValueError("Scoring requires 1-5 top models and at least one worker")
        retained = scoring["cleanup"]["retain_models_per_pair"]
        if not 1 <= retained <= scoring["top_models"]:
            raise ValueError("cleanup.retain_models_per_pair must be within scored top_models")
        analysis = self.data["04_analysis"]
        if any(extension not in {"png", "pdf", "svg"} for extension in analysis["formats"]):
            raise ValueError("Analysis formats must be png, pdf or svg")
        if not analysis["plots"] or any(type(value) is not bool for value in analysis["plots"].values()):
            raise ValueError("Every plot switch must be boolean")
        self.root = self.resolve(self.data["output_root"])
        self.inputs = {key: self.resolve(value) for key, value in self.data["inputs"].items()}
        self.models = {key: self.resolve(value) for key, value in self.data["models"].items()}
        package = Path(__file__).resolve().parent
        shared = package.parent
        files = [path for path in package.rglob("*.py") if "__pycache__" not in path.parts]
        files.extend(shared / name for name in ["common.py", "structure.py", "scoring.py"])
        self.code_hash = digest({str(path): sha256(path) for path in sorted(files)})

    def resolve(self, value):
        return (self.path.parent / os.path.expandvars(str(value))).resolve()

    def stage(self, name):
        return self.root / name

    def __getitem__(self, key):
        return self.data[key]

    def signature(self, stage, files=(), extra=None):
        return digest({"schema": 1, "stage": stage, "settings": self[stage],
                       "code": self.code_hash, "extra": extra,
                       "files": {str(Path(path)): sha256(path)
                                 for path in sorted(map(Path, files))}})


def proteins(config):
    required = ["protein_id", "structure_id", "pdb_path", "chain_id", "hd_start",
                "hd_type", "allele", "sublocus", "sequence_offset"]
    result = {}
    for row in read_tsv(config.inputs["proteins"], required):
        protein_id = row["protein_id"]
        if protein_id in result or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", protein_id):
            raise ValueError(f"Duplicate or unsafe protein ID: {protein_id!r}")
        if int(row["hd_start"]) < 2 or int(row["sequence_offset"]) < 0:
            raise ValueError(f"Invalid HD boundary/offset: {protein_id}")
        row["pdb_path"] = str((config.inputs["proteins"].parent / row["pdb_path"]).resolve())
        result[protein_id] = row
    if not result:
        raise ValueError("Pilot proteins table is empty")
    return result


def run_stage(config, stage, inputs, work, force=False, extra=None):
    directory = config.stage(stage)
    signature = config.signature(stage, inputs, extra)
    with lock(directory):
        if not force and completed(directory, signature):
            LOG.info("%s: verified output already complete", stage)
            return
        (directory / "complete.json").unlink(missing_ok=True)
        try:
            artifacts = work(directory)
            finish(directory, signature, artifacts)
            write_json(directory / "status.json", {"status": "completed", "time": now()})
        except Exception as error:
            write_json(directory / "status.json", {"status": "failed", "time": now(),
                                                    "error": str(error)})
            raise


def require_stage(config, stage):
    receipt = config.stage(stage) / "complete.json"
    if not receipt.is_file():
        raise ValueError(f"Required stage is incomplete: {stage}")
    data = read_json(receipt)
    if not completed(config.stage(stage), data["signature"]):
        raise ValueError(f"Artifacts changed after {stage}; rerun it")
    return receipt


def pairs(config):
    return list(unordered_pairs(proteins(config)))


def prediction_pair_directory(config, pair_id):
    return config.stage("02_prediction") / "models" / pair_id[5:7] / pair_id


def prediction_signature(config, pair, prepared_files):
    return config.signature("02_prediction", prepared_files,
                            {"pair_id": pair["pair_id"], "seed": config["02_prediction"]["seed"]})
