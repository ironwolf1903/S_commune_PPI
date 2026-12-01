"""Validated configuration, stable identities and atomic pipeline records."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile

import yaml

PIPELINE = Path(__file__).resolve().parent
INSTALLATION = PIPELINE.parents[1] / "data/esmfold2/model"
DEFAULT_CONFIG = PIPELINE.parents[1] / "configs/esmfold2/config.yaml"
SECTIONS = {
    "inputs": {"fastas", "subloci", "require_assigned_predictions"},
    "output": {"directory"},
    "model": {"directory", "revision", "source_commit", "seeds", "num_loops",
              "num_sampling_steps", "lm_dropout", "lm_mask_pct", "kernel_backend"},
    "execution": {"targets_per_task", "max_sequence_length", "reuse_from"},
    "slurm": {"partition", "qos", "cpus_per_task", "memory", "time", "max_concurrent",
              "qc_partition", "qc_qos"},
    "qc": {"low_plddt", "very_low_plddt", "dpi", "alleles_per_page", "regions_tsv", "af3"},
    "sae": {"enabled", "directory", "model_revision", "annotations_revision",
            "residue_batch_size", "top_features", "dpi"},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exact_keys(value, keys, label):
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} requires exactly: {', '.join(sorted(keys))}")


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def load_config(path, run_name=None):
    path = Path(path).resolve()
    c = yaml.safe_load(path.read_text())
    runs = c.pop("runs", {})
    if runs:
        if run_name not in runs:
            raise ValueError(f"Select --run from: {', '.join(runs)}")
        run = runs[run_name]
        panel = run.get("literature_test")
        exact_keys(run, {"mode", "subloci", "pairs_tsv"} | ({"literature_test"} if panel is not None else set()), "run")
        if panel is not None:
            if run["mode"] != "multimer" or run["pairs_tsv"] or len(run["subloci"]) != 1:
                raise ValueError("Literature tests require one multimer sublocus and a class table")
            exact_keys(panel, {"classes_tsv", "matrix_order", "time", "targets_per_task"}, "literature_test")
            order = panel["matrix_order"]
            if not isinstance(order, list) or not order or len(set(order)) != len(order):
                raise ValueError("Expected unique gene names in matrix_order")
            panel["classes_tsv"] = str((path.parent / panel["classes_tsv"]).resolve())
            c["execution"]["auto_resources"] = None
            c["execution"]["targets_per_task"] = panel["targets_per_task"]
            c["slurm"]["time"] = panel["time"]
        if run["mode"] not in {"monomer", "multimer"}:
            raise ValueError("run.mode must be monomer or multimer")
        c["inputs"]["subloci"] = run["subloci"]
        c["output"]["directory"] = str(Path(c["output"]["directory"]) / run_name)
    elif run_name is not None:
        raise ValueError("No named runs configured")
    catalogue = c["inputs"].pop("allele_directory", None)
    auto_resources = c["execution"].pop("auto_resources", None)
    visualization = c.pop("visualization", None)
    exact_keys(c, set(SECTIONS), "configuration")
    for section, keys in SECTIONS.items():
        if section == "model" and "esmc_transformer_engine" in c["model"]:
            keys = keys | {"esmc_transformer_engine"}
        exact_keys(c[section], keys, section)
    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a nonempty path")
        return str((path.parent / value).resolve())
    if visualization is not None:
        for key, default in {"representation": "ca_trace", "fit_region": "hd", "panel_fill": .90}.items():
            visualization.setdefault(key, default)
        exact_keys(visualization, {"enabled", "subloci", "annotations_tsv", "feature_id", "min_plddt", "min_fit_positions", "dpi", "representation", "fit_region", "panel_fill"}, "visualization")
        if visualization["representation"] not in {"cartoon", "ca_trace"}:
            raise ValueError("visualization.representation must be cartoon or ca_trace")
        if visualization["fit_region"] not in {"pre_hd", "hd", "pre_hd_plus_hd"}:
            raise ValueError("visualization.fit_region must be pre_hd, hd or pre_hd_plus_hd")
        if type(visualization["panel_fill"]) not in (int, float) or not .3 <= visualization["panel_fill"] <= .98:
            raise ValueError("visualization.panel_fill must be in [0.3,0.98]")
        if type(visualization["enabled"]) is not bool:
            raise ValueError("visualization.enabled must be boolean")
        if not isinstance(visualization["subloci"], list) or not visualization["subloci"] or not set(visualization["subloci"]) <= {"Aa", "Ab"}:
            raise ValueError("visualization.subloci must select Aa and/or Ab")
        if type(visualization["feature_id"]) is not int or not 0 <= visualization["feature_id"] < 16384:
            raise ValueError("visualization.feature_id must be in [0,16384)")
        if type(visualization["min_plddt"]) not in (int, float) or not 0 <= visualization["min_plddt"] <= 100:
            raise ValueError("visualization.min_plddt must be in [0,100]")
        positive_int(visualization["min_fit_positions"], "min_fit_positions")
        if visualization["min_fit_positions"] < 3:
            raise ValueError("At least three fit positions required")
        positive_int(visualization["dpi"], "visualization.dpi")
        visualization["annotations_tsv"] = resolve(visualization["annotations_tsv"])
        c["visualization"] = visualization
    if auto_resources is not None:
        exact_keys(auto_resources, {"smoke_manifests", "max_array_tasks", "safety_factor", "overhead_minutes"}, "auto_resources")
        positive_int(auto_resources["max_array_tasks"], "max_array_tasks")
        positive_int(auto_resources["overhead_minutes"], "overhead_minutes")
        factor = auto_resources["safety_factor"]
        if type(factor) not in (int, float) or not math.isfinite(factor) or factor < 1:
            raise ValueError("safety_factor must be finite and >= 1")
        paths = auto_resources["smoke_manifests"]
        if not isinstance(paths, list) or not paths:
            raise ValueError("auto_resources.smoke_manifests must be a nonempty list")
        auto_resources["smoke_manifests"] = [resolve(p) for p in paths]
        c["execution"]["auto_resources"] = auto_resources
    if not isinstance(c["inputs"]["fastas"], list) or not c["inputs"]["fastas"]:
        raise ValueError("inputs.fastas must be a nonempty list")
    for entry in c["inputs"]["fastas"]:
        exact_keys(entry, {"path", "source"}, "FASTA")
        entry["path"] = resolve(entry["path"])
        if entry["source"] not in {"predicted", "reference"}:
            raise ValueError("FASTA source must be predicted or reference")
    loci = c["inputs"]["subloci"]
    if not isinstance(loci, list) or not loci or not set(loci) <= {"Aa", "Ab"}:
        raise ValueError("subloci must select Aa and/or Ab")
    if type(c["inputs"]["require_assigned_predictions"]) is not bool:
        raise ValueError("require_assigned_predictions must be boolean")
    for section in ["output", "model"]:
        c[section]["directory"] = resolve(c[section]["directory"])
    m = c["model"]
    for key in ["revision", "source_commit"]:
        if not isinstance(m[key], str) or not re.fullmatch(r"[0-9a-f]{40}", m[key]):
            raise ValueError(f"model.{key} must be an immutable commit")
    if not isinstance(m["seeds"], list) or not m["seeds"] or any(
        type(s) is not int or not 0 <= s < 2**32 for s in m["seeds"]
    ) or len(set(m["seeds"])) != len(m["seeds"]):
        raise ValueError("seeds must be unique integers in [0, 2**32)")
    for key in ["num_loops", "num_sampling_steps"]:
        positive_int(m[key], key)
    for key in ["lm_dropout", "lm_mask_pct"]:
        if type(m[key]) not in (int, float) or not 0 <= m[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    if m["kernel_backend"] not in (None, "fused", "cuequivariance"):
        raise ValueError("Unsupported kernel_backend")
    engine = m.get("esmc_transformer_engine")
    if engine is not None and (not isinstance(engine, str) or not re.fullmatch(r"\d+\.\d+\.\d+", engine)):
        raise ValueError("model.esmc_transformer_engine must be a quoted package version or null")
    for key in ["targets_per_task", "max_sequence_length"]:
        positive_int(c["execution"][key], key)
    if not isinstance(c["execution"]["reuse_from"], list):
        raise ValueError("execution.reuse_from must list prior output roots")
    c["execution"]["reuse_from"] = [resolve(p) for p in c["execution"]["reuse_from"]]
    for key in ["cpus_per_task", "max_concurrent"]:
        positive_int(c["slurm"][key], key)
    for key in ["partition", "qc_partition", "memory", "time"]:
        if not isinstance(c["slurm"][key], str) or not c["slurm"][key].strip():
            raise ValueError(f"slurm.{key} must be a nonempty string")
    for key in ["qos", "qc_qos"]:
        value = c["slurm"][key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"slurm.{key} must be null or a nonempty string")
    q = c["qc"]
    for key in ["dpi", "alleles_per_page"]:
        positive_int(q[key], key)
    if any(type(q[k]) not in (int, float) for k in ["very_low_plddt", "low_plddt"]) or not (
        0 <= q["very_low_plddt"] < q["low_plddt"] <= 100
    ):
        raise ValueError("Invalid QC pLDDT thresholds")
    q["regions_tsv"] = resolve(q["regions_tsv"]) if q["regions_tsv"] else None
    exact_keys(q["af3"], {"enabled", "submission_manifest", "output_directory"}, "qc.af3")
    if type(q["af3"]["enabled"]) is not bool:
        raise ValueError("qc.af3.enabled must be boolean")
    for key in ["submission_manifest", "output_directory"]:
        q["af3"][key] = resolve(q["af3"][key])
    s = c["sae"]
    if type(s["enabled"]) is not bool:
        raise ValueError("sae.enabled must be boolean")
    s["directory"] = resolve(s["directory"])
    for key in ["model_revision", "annotations_revision"]:
        if not isinstance(s[key], str) or not re.fullmatch(r"[0-9a-f]{40}", s[key]):
            raise ValueError(f"sae.{key} must be an immutable commit")
    for key in ["residue_batch_size", "top_features", "dpi"]:
        positive_int(s[key], f"sae.{key}")
    if s["top_features"] > 16384:
        raise ValueError("sae.top_features cannot exceed the codebook size")
    if s["enabled"] and m["lm_mask_pct"] != 0:
        raise ValueError("SAE capture requires model.lm_mask_pct: 0 (unmasked sequence)")
    if catalogue:
        c["inputs"]["allele_directory"] = resolve(catalogue)
    if runs:
        c["run"] = {"name": run_name, **run,
                    "pairs_tsv": resolve(run["pairs_tsv"]) if run["pairs_tsv"] else None}
        if run["mode"] == "multimer":
            c["sae"]["enabled"] = False  # SAE belongs to the monomer components.
            c["qc"]["af3"]["enabled"] = False
    return c


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_tsv(path, rows, fields):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, text.getvalue())


def read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process owns {path}") from None
        yield


def parse_id(protein_id, source):
    """Only parse the biological prefix; preserve all strain/ti/ai suffixes."""
    match = re.match(r"^(Aa|Ab)([^_]+)_(HD[12])(?:[.-]([1-9][0-9]*))?_", protein_id)
    if not match:
        raise ValueError(f"Expected Aa<allele>_HD1/2_ or Ab<allele>_HD1/2_: {protein_id}")
    sublocus, allele, hd, slot = match.groups()
    assigned = bool(re.fullmatch(r"(?:[0-9]+|NOVEL[0-9]+)", allele))
    return {
        "protein_id": protein_id, "sublocus": sublocus, "hd_type": hd,
        "hd_class": sublocus + hd, "allele": sublocus + allele,
        "assigned": assigned, "source": source,
        "gene_slot": int(slot) if slot else None,
        # Source is declared in YAML, not inferred from naming conventions.
        # AF3 comparison separately requires an exact successful submission match.
        "af3_reference": source == "reference",
    }


def read_fasta(path):
    from Bio import SeqIO
    seen = set()
    records = []
    for record in SeqIO.parse(path, "fasta"):
        if record.id in seen:
            raise ValueError(f"Duplicate protein ID: {record.id}")
        seen.add(record.id)
        seq = str(record.seq).upper()
        if seq.endswith("*"):
            seq = seq[:-1]
        if not seq or set(seq) - set("ACDEFGHIKLMNPQRSTVWYX"):
            raise ValueError(f"Unsupported/empty amino-acid sequence: {record.id}")
        records.append((record.id, seq))
    if not records:
        raise ValueError(f"Empty FASTA: {path}")
    return records


def load_manifest(path, *, verify_code=True):
    manifest = json.loads(Path(path).read_text())
    expected = manifest.pop("fingerprint")
    if digest(manifest) != expected:
        raise ValueError("Manifest has changed: prepare a new immutable manifest")
    manifest["fingerprint"] = expected
    for name, sha in manifest["code"].items():
        if verify_code and file_sha(PIPELINE / name) != sha:
            raise ValueError("Pipeline code changed; prepare again before running")
    return manifest


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite confidence value")
    return result


def target_directory(root, target):
    """Biological layout for new runs; old immutable runs keep their paths."""
    relative = target.get("relative_directory")
    if relative:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unsafe target directory")
        return Path(root) / path
    return Path(root) / "predictions" / target["target_key"]


def selected_path(root, target):
    if target.get("relative_directory"):
        return target_directory(root, target) / "selected.cif"
    return Path(root) / "selected" / f"{target['target_key']}.cif"


def model_rank(metrics):
    return (-metrics.get("iptm", metrics["ptm"]), -metrics["ptm"],
            -metrics["mean_plddt"], metrics["seed"])
