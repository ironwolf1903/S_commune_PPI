"""Small, independent I/O and configuration contracts for the allele tree pipeline."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import yaml


HD_CLASSES = ("AaHD1", "AaHD2", "AbHD1", "AbHD2")
DEFAULTS = {
    "inputs": {"embedding_config": None, "allele_assignments": None,
               "include_references": True, "outgroups": None},
    "selection": {"subloci": ["mat_Aa"]},
    "output": {"directory": None},
    "preparation": {"region": "full_length", "deduplicate": True},
    "alignment": {"engine": "vcmsa", "threads": 16, "seed": 42,
                  "mafft": {"executable": "mafft", "strategy": "auto"},
                  "vcmsa": {"executable": "vcmsa", "python": None, "cpu_only": True,
                            "max_iterations": 100, "sequence_similarity_threshold": 0.7}},
    "inference": {"executable": "iqtree3", "model": "MFP", "threads": 16,
                  "auto_threads": False,
                  "seed": 42, "bootstrap_replicates": 1000, "alrt_replicates": 1000,
                  "site_filter": {"minimum_occupancy": 0.1,
                                  "maximum_ambiguous_fraction": 0.5},
                  "rooting": {"enabled": True,
                              "minimum_shared_ingroup_sites": 30,
                              "minimum_shared_fraction": 0.1}},
    "visualization": {},
    "execution": {"existing_output": "archive"},
}


def merge_known(default: Any, supplied: Any, name: str = "config") -> Any:
    if isinstance(default, dict):
        if not isinstance(supplied, dict):
            raise ValueError(f"{name} must be a mapping")
        # Rendering options are owned and validated by the visualization stage.
        if name == "config.visualization":
            return supplied
        unknown = set(supplied) - set(default)
        if unknown:
            raise ValueError(f"{name}: unknown keys {sorted(unknown)}")
        return {key: merge_known(value, supplied[key], f"{name}.{key}")
                if key in supplied else value for key, value in default.items()}
    return supplied


def resolve_path(value: str | Path, base: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (expanded if expanded.is_absolute() else base / expanded).resolve()


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = merge_known(DEFAULTS, yaml.safe_load(path.read_text()) or {})
    for name in ("embedding_config", "allele_assignments"):
        value = config["inputs"][name]
        if not value:
            raise ValueError(f"inputs.{name} is required")
        config["inputs"][name] = str(resolve_path(value, path.parent))
    if config["inputs"]["outgroups"]:
        config["inputs"]["outgroups"] = str(resolve_path(config["inputs"]["outgroups"], path.parent))
    if not config["output"]["directory"]:
        raise ValueError("output.directory is required")
    config["output"]["directory"] = str(resolve_path(config["output"]["directory"], path.parent))
    if not config["selection"]["subloci"] or set(config["selection"]["subloci"]) - {"mat_Aa", "mat_Ab"}:
        raise ValueError("selection.subloci must select mat_Aa and/or mat_Ab")
    if config["preparation"]["region"] not in {"full_length", "pre_homeodomain"}:
        raise ValueError("preparation.region must be full_length or pre_homeodomain")
    if config["alignment"]["engine"] not in {"vcmsa", "mafft"}:
        raise ValueError("alignment.engine must be vcmsa or mafft")
    if config["alignment"]["mafft"]["strategy"] not in {"auto", "localpair", "globalpair"}:
        raise ValueError("MAFFT strategy must be auto, localpair, or globalpair")
    for section in ("alignment", "inference"):
        value = config[section]["threads"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{section}.threads must be positive")
        seed = config[section]["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"{section}.seed must be a nonnegative integer")
    for key in ("seed", "bootstrap_replicates", "alrt_replicates"):
        value = config["inference"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"inference.{key} must be a nonnegative integer")
    for key in ("bootstrap_replicates", "alrt_replicates"):
        if 0 < config["inference"][key] < 1000:
            raise ValueError(f"inference.{key} must be 0 (disabled) or >=1000")
    for key, value in config["inference"]["site_filter"].items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"inference.site_filter.{key} must be a fraction in [0,1]")
    for section, key in (("inputs", "include_references"), ("preparation", "deduplicate"),
                         ("inference", "auto_threads")):
        if not isinstance(config[section][key], bool):
            raise ValueError(f"{section}.{key} must be a boolean")
    for key in ("enabled",):
        if not isinstance(config["inference"]["rooting"][key], bool):
            raise ValueError(f"inference.rooting.{key} must be a boolean")
    rooting = config["inference"]["rooting"]
    if (isinstance(rooting["minimum_shared_ingroup_sites"], bool)
            or not isinstance(rooting["minimum_shared_ingroup_sites"], int)
            or rooting["minimum_shared_ingroup_sites"] < 1):
        raise ValueError("inference.rooting.minimum_shared_ingroup_sites must be positive")
    if (isinstance(rooting["minimum_shared_fraction"], bool)
            or not isinstance(rooting["minimum_shared_fraction"], (int, float))
            or not 0 <= rooting["minimum_shared_fraction"] <= 1):
        raise ValueError("inference.rooting.minimum_shared_fraction must be in [0,1]")
    vcmsa = config["alignment"]["vcmsa"]
    if not isinstance(vcmsa["cpu_only"], bool):
        raise ValueError("alignment.vcmsa.cpu_only must be a boolean")
    if (isinstance(vcmsa["max_iterations"], bool) or not isinstance(vcmsa["max_iterations"], int)
            or vcmsa["max_iterations"] < 1):
        raise ValueError("alignment.vcmsa.max_iterations must be positive")
    if (isinstance(vcmsa["sequence_similarity_threshold"], bool)
            or not isinstance(vcmsa["sequence_similarity_threshold"], (int, float))
            or not 0 <= vcmsa["sequence_similarity_threshold"] <= 1):
        raise ValueError("alignment.vcmsa.sequence_similarity_threshold must be in [0,1]")
    if config["execution"]["existing_output"] not in {"archive", "error", "resume"}:
        raise ValueError("execution.existing_output must be archive, error, or resume")
    config["_config_path"] = str(path)
    return config


def selected_classes(config: dict) -> list[str]:
    prefixes = {"mat_Aa": "Aa", "mat_Ab": "Ab"}
    return [name for name in HD_CLASSES if name[:2] in {prefixes[x] for x in config["selection"]["subloci"]}]


def output_root(config: dict) -> Path:
    return Path(config["output"]["directory"])


def read_tsv(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], columns: list[str] | tuple[str, ...] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns or (list(rows[0]) if rows else []))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def read_fasta(path: Path | str) -> dict[str, str]:
    records: dict[str, str] = {}
    identifier = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            identifier = line[1:].split()[0]
            if identifier in records:
                raise ValueError(f"Duplicate FASTA identifier {identifier} in {path}")
            records[identifier] = ""
        elif identifier is None:
            raise ValueError(f"Sequence before FASTA header in {path}")
        else:
            records[identifier] += line.upper()
    if not records or any(not sequence for sequence in records.values()):
        raise ValueError(f"Empty FASTA file/sequence in {path}")
    return records


def write_fasta(path: Path, sequences: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{identifier}\n{sequence}\n" for identifier, sequence in sequences.items()))


def parse_identifier(identifier: str) -> tuple[str, str]:
    match = re.match(r"^(Aa|Ab)([^_]+)_HD([12])(?:[._-]|$)", identifier)
    if not match:
        raise ValueError(f"Cannot parse annotated protein ID {identifier}")
    return match[1] + match[2], match[1] + "HD" + match[3]


def allocation_threads(requested: int) -> int:
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", requested))
    if requested > allocated:
        raise ValueError(f"Requested {requested} threads exceeds Slurm allocation {allocated}")
    return requested
