"""Shared, dependency-light helpers for docking backends."""
from __future__ import annotations

import contextlib
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tmp_", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n")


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
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        raise ValueError(f"Explicit columns required for empty table: {path}")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "" if row.get(key) is None or
                          isinstance(row.get(key), float) and not math.isfinite(row[key])
                          else row.get(key, "") for key in fields})
    atomic_text(path, stream.getvalue())


def number(value, default=float("nan")):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def pair_id(protein_a, protein_b):
    return "pair_" + digest(sorted([protein_a, protein_b]))[:20]


def unordered_pairs(metadata):
    for index, (protein_a, protein_b) in enumerate(
            itertools.combinations_with_replacement(sorted(metadata), 2)):
        yield {"pair_index": index, "pair_id": pair_id(protein_a, protein_b),
               "protein_a": protein_a, "protein_b": protein_b,
               "is_self": protein_a == protein_b}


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
    return data.get("signature") == signature and all(
        Path(path).is_file() and sha256(path) == checksum
        for path, checksum in data.get("artifacts", {}).items())


def finish(directory, signature, artifacts):
    write_json(Path(directory) / "complete.json", {
        "signature": signature,
        "completed_at": now(),
        "artifacts": {str(Path(path).resolve()): sha256(path) for path in artifacts},
    })
