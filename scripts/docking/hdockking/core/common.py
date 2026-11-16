"""Configuration, atomic artifacts, provenance and pair identities."""
from __future__ import annotations

import contextlib
import csv
import fcntl
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone

import yaml

from scripts.docking.common import pair_id as shared_pair_id, unordered_pairs

STAGES = ["01_preprocessing", "02_docking", "03_analysis"]
LOG = logging.getLogger("hdockking")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tmp_", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def read_tsv(path, required=()):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def write_tsv(path, rows, fields=None):
    import io
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        raise ValueError(f"Explicit columns required for empty table: {path}")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "" if v is None or isinstance(v, float) and not math.isfinite(v) else v
                         for k, v in row.items()})
    atomic_text(path, stream.getvalue())


def number(value, default=float("nan")):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (ValueError, TypeError):
        return default


def pair_id(a, b):
    return shared_pair_id(a, b)


def pairs(proteins):
    yield from unordered_pairs(proteins)


class Config:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = yaml.safe_load(self.path.read_text())
        if self.data.get("schema_version") != 2:
            raise ValueError("Expected schema_version: 2")
        stage_map = self.data.get("stage_yamls", {})
        if set(stage_map) != set(STAGES):
            raise ValueError(f"stage_yamls must define exactly {STAGES}")
        self.stage_files, self.stage_slurm = {}, {}
        for stage in STAGES:
            stage_path = self.resolve(stage_map[stage])
            document = yaml.safe_load(stage_path.read_text())
            if document.get("stage") != stage or not isinstance(document.get("settings"), dict):
                raise ValueError(f"{stage_path}: expected stage: {stage} and a settings mapping")
            if not isinstance(document.get("slurm"), dict):
                raise ValueError(f"{stage_path}: missing slurm resource mapping")
            self.data[stage] = document["settings"]
            self.stage_files[stage] = stage_path
            self.stage_slurm[stage] = document["slurm"]
        for section, keys in {"02_docking": ["pair_workers"],
                              "03_analysis": ["dpi", "contacts_per_pair",
                                              "max_pairs_per_overview"]}.items():
            for key in keys:
                if not isinstance(self.data[section][key], (int, float)) or self.data[section][key] <= 0:
                    raise ValueError(f"{section}.{key} must be positive")
        docking = self.data["02_docking"]
        for key in ["pairs_per_task", "max_concurrent_tasks"]:
            if type(docking["array"][key]) is not int or docking["array"][key] < 1:
                raise ValueError(f"02_docking.array.{key} must be a positive integer")
        if type(docking["array"]["requeue_limit"]) is not int or docking["array"]["requeue_limit"] < 0:
            raise ValueError("02_docking.array.requeue_limit must be a nonnegative integer")
        if docking["cleanup"]["retain_top_models"] < 0:
            raise ValueError("02_docking.cleanup.retain_top_models cannot be negative")
        analysis = self.data["03_analysis"]
        if any(fmt not in {"png", "pdf", "svg"} for fmt in analysis["formats"]):
            raise ValueError("03_analysis plot formats must be png, pdf or svg")
        if not analysis["plots"] or any(type(value) is not bool for value in analysis["plots"].values()):
            raise ValueError("03_analysis plot switches must be booleans")
        labels = analysis["labels"]
        if set(labels["rule_order"]) != set(labels["rules"]):
            raise ValueError("03_analysis.labels.rule_order must contain every configured rule exactly once")
        if any(type(rule.get("enabled")) is not bool for rule in labels["rules"].values()):
            raise ValueError("Every inferred label rule requires an enabled boolean")
        if str(self.data.get("slurm", {}).get("mail_type", "NONE")).upper() != "NONE":
            raise ValueError("slurm.mail_type must remain NONE")
        self.root = self.resolve(self.data["output_root"])
        self.inputs = {k: self.resolve(v) for k, v in self.data["inputs"].items()}
        package_root = Path(__file__).resolve().parents[1]
        code_files = [p for p in package_root.rglob("*.py")
                      if "tests" not in p.parts and "__pycache__" not in p.parts]
        code_files.extend(package_root.parent / name for name in ["common.py", "structure.py", "scoring.py"])
        self.code_hash = digest({str(p): sha256(p) for p in sorted(code_files)})

    def resolve(self, path):
        return (self.path.parent / os.path.expandvars(str(path))).resolve()

    def stage(self, name):
        return self.root / name

    def __getitem__(self, key):
        return self.data[key]

    def signature(self, stage, files=(), extra=None):
        return digest({"schema": 2, "stage": stage, "settings": self[stage],
                       "code": self.code_hash, "extra": extra,
                       "files": {str(Path(p)): sha256(p) for p in sorted(map(Path, files))}})


def proteins(config):
    required = ["protein_id", "structure_id", "pdb_path", "chain_id", "hd_start",
                "hd_type", "allele", "sublocus", "sequence_offset"]
    rows = read_tsv(config.inputs["proteins"], required)
    result = {}
    for row in rows:
        pid = row["protein_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pid) or pid in result:
            raise ValueError(f"Duplicate/unsafe protein ID: {pid!r}")
        if int(row["hd_start"]) < 2 or int(row["sequence_offset"]) < 0:
            raise ValueError(f"Invalid HD boundary/sequence offset: {pid}")
        row["pdb_path"] = str((config.inputs["proteins"].parent / row["pdb_path"]).resolve())
        result[pid] = row
    if not result:
        raise ValueError("proteins.tsv is empty")
    return result


@contextlib.contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process owns {directory}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def completed(directory, signature):
    receipt = Path(directory) / "complete.json"
    if not receipt.exists():
        return False
    data = read_json(receipt)
    return (data["signature"] == signature and all(
        Path(p).is_file() and sha256(p) == checksum for p, checksum in data["artifacts"].items()))


def finish(directory, signature, artifacts):
    write_json(Path(directory) / "complete.json", {
        "signature": signature, "completed_at": now(),
        "artifacts": {str(Path(p).resolve()): sha256(p) for p in artifacts}})


def require_receipt(directory):
    receipt = Path(directory) / "complete.json"
    if not receipt.exists():
        raise ValueError(f"Required stage has not completed: {directory}")
    data = read_json(receipt)
    if not completed(directory, data["signature"]):
        raise ValueError(f"Upstream artifacts changed; rerun {directory}")
    return receipt


def require_signature(config, stage, inputs):
    receipt = require_receipt(config.stage(stage))
    if read_json(receipt)["signature"] != config.signature(stage, inputs):
        raise ValueError(f"Inputs/configuration changed: rerun {stage}")
    return receipt


def run_stage(config, stage, inputs, work, *, force=False, extra=None):
    directory = config.stage(stage)
    signature = config.signature(stage, inputs, extra)
    with lock(directory):
        if not force and completed(directory, signature):
            LOG.info("%s: skip completed (verified content hashes)", stage)
            return
        (directory / "complete.json").unlink(missing_ok=True)
        try:
            artifacts = work(directory)
            finish(directory, signature, artifacts)
            write_json(directory / "status.json", {"status": "completed", "time": now()})
        except Exception as error:
            write_json(directory / "status.json", {"status": "failed", "error": str(error), "time": now()})
            raise


def manifest(config):
    # The merged preprocessing receipt covers residue selection, AIR generation,
    # normalized molecules, and the triangular pair matrix.
    metadata = proteins(config)
    inputs = [config.inputs["proteins"], config.inputs["pesto"], config.inputs["dssp"],
              *[p["pdb_path"] for p in metadata.values()]]
    receipt = require_receipt(config.stage("01_preprocessing"))
    if read_json(receipt)["signature"] != config.signature("01_preprocessing", inputs):
        raise ValueError("Preprocessing inputs/configuration changed: rerun 01_preprocessing")
    return read_tsv(config.stage("01_preprocessing") / "pairs.tsv",
                    ["pair_id", "protein_a", "protein_b"])


def select_pairs(rows, pair=None, index=None, indices=None):
    if indices is not None:
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate pair indices in batch")
        selected = [r for r in rows if int(r["pair_index"]) in indices]
        if len(selected) != len(indices):
            raise ValueError("Batch contains an unknown pair index")
        return selected
    elif pair is not None:
        selected = [r for r in rows if r["pair_id"] == pair]
    elif index is not None:
        selected = [r for r in rows if int(r["pair_index"]) == index]
    else:
        return rows
    if len(selected) != 1:
        raise ValueError(f"Expected one pair for ID={pair}, index={index}")
    return selected
