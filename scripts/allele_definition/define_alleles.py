#!/usr/bin/env python3
"""Define Aa/Ab alleles from current embedding cluster assignments.

Known allele signatures are derived from ``sources.tsv`` on every run.  The
pipeline then builds genomic-instance signatures for all configured prediction
FASTAs, performs exact within-sublocus matching, assigns stable provisional
identifiers to novel signatures, and writes auditable tables and FASTAs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml


LOGGER = logging.getLogger("allele_definition")

DEFAULT_CONFIG: dict[str, Any] = {
    "inputs": {
        "cluster_assignments": None,
        "sources": None,
        "fastas": [],
    },
    "output": {
        "directory": None,
        "write_combined_fasta": True,
        "write_sublocus_fastas": True,
    },
    "allele_assignment": {
        "require_complete_signature": True,
        "reject_noise_for_assignment": True,
        "novel_prefix": {"mat_Aa": "AaNOVEL", "mat_Ab": "AbNOVEL"},
        "novel_number_width": 3,
    },
    "validation": {
        "fail_on_missing_prediction_cluster_assignment": True,
        "fail_on_missing_reference_cluster_assignment": True,
        "fail_on_reference_class_conflict": True,
        "fail_on_duplicate_protein_id": True,
        "fail_on_final_id_collision": True,
    },
    "execution": {"overwrite": False, "resume": False},
    "logging": {"level": "INFO"},
}

CLUSTER_COLUMNS = (
    "protein_id", "dataset_name", "role", "biological_class",
    "cluster_label", "is_noise",
)
SOURCE_COLUMNS = (
    "Protein_header", "Strain", "Sublocus", "Allele", "Gene_name",
    "HD_type", "Source", "Identifier", "Paper", "Link",
)
REFERENCE_MEMBERSHIP_COLUMNS = (
    "Protein_header", "Strain", "original_Sublocus", "normalized_sublocus",
    "Allele", "Gene_name", "original_HD_type", "normalized_hd_type",
    "Source", "Identifier", "Paper", "Link", "cluster_label", "is_noise",
    "biological_class", "join_status",
)
REFERENCE_SIGNATURE_COLUMNS = (
    "sublocus", "known_allele", "HD1_clusters", "HD2_clusters",
    "cluster_signature", "reference_protein_headers", "reference_gene_names",
    "reference_strains", "identifiers", "sources", "papers",
    "consistency_status", "notes",
)
GENE_MEMBERSHIP_COLUMNS = (
    "protein_id", "source_fasta", "sample", "strain_token", "instance",
    "inferred_sublocus", "hd_type", "biological_class", "cluster_label",
    "is_noise", "contig", "reference_status", "known_reference_allele",
)
CONSISTENCY_COLUMNS = (
    "sample", "strain_token", "instance", "inferred_sublocus",
    "n_HD1_proteins", "HD1_protein_ids", "HD1_clusters",
    "n_HD2_proteins", "HD2_protein_ids", "HD2_clusters",
    "cluster_signature", "consistency_status", "assigned_allele",
    "assignment_type", "matched_reference_signature",
    "matched_reference_proteins",
)
CATALOG_COLUMNS = (
    "sublocus", "assigned_allele", "cluster_signature", "reference_status",
    "known_reference_allele", "n_instances", "n_strains", "strains",
    "instances", "reference_protein_headers", "reference_gene_names",
)
ASSIGNMENT_COLUMNS = (
    "original_protein_id", "source_fasta", "sample", "strain_token",
    "instance", "inferred_sublocus", "hd_type", "cluster_label",
    "cluster_signature", "assigned_allele", "assignment_type",
    "renamed_protein_id",
)
ISSUE_COLUMNS = (
    "issue_type", "blocking", "protein_id", "source", "details",
)
OUTPUT_FILENAMES = (
    "reference_cluster_membership.tsv",
    "reference_allele_signatures.tsv",
    "gene_cluster_membership.tsv",
    "gene_cluster_consistency.tsv",
    "allele_catalog.tsv",
    "allele_assignment.tsv",
    "validation_issues.tsv",
    "run_summary.json",
    "run_config.resolved.yaml",
    "allele_assigned_all.faa",
    "matAa_allele_assigned.faa",
    "matAb_allele_assigned.faa",
)

SUBLOCUS_NORMALIZATION = {"A-alpha": "mat_Aa", "A-beta": "mat_Ab"}
HD_NORMALIZATION = {"1": "HD1", "2": "HD2"}
EXPECTED_CLASS = {
    ("mat_Aa", "HD1"): "Aa HD1",
    ("mat_Aa", "HD2"): "Aa HD2",
    ("mat_Ab", "HD1"): "Ab HD1",
    ("mat_Ab", "HD2"): "Ab HD2",
}
PREDICTION_PREFIX = {
    "Aax": "mat_Aa",
    "Abx": "mat_Ab",
}
INSTANCE_SUFFIX = re.compile(r"(ti\d+|ai\d+)$")
PREDICTION_ID = re.compile(r"^(Aax|Abx)_(HD1|HD2)_(.+)$")


class AlleleDefinitionError(ValueError):
    """Indicate invalid configuration, input, or output state."""


class ValidationFailed(AlleleDefinitionError):
    """Indicate that configured strict validation checks blocked output."""


@dataclass(frozen=True)
class FastaRecord:
    """One FASTA record with its original header and source provenance."""

    protein_id: str
    header: str
    sequence: str
    source_fasta: str


@dataclass(frozen=True)
class ParsedPredictionId:
    """Fields encoded by one final allele-unassigned prediction identifier."""

    sublocus: str
    hd_type: str
    sample: str
    strain_token: str
    instance: str
    contig: str = ""


@dataclass
class Issue:
    """One deterministic validation issue."""

    issue_type: str
    blocking: bool
    protein_id: str = ""
    source: str = ""
    details: str = ""

    def as_row(self) -> dict[str, Any]:
        """Return this issue in validation table form."""
        return {
            "issue_type": self.issue_type,
            "blocking": str(self.blocking).lower(),
            "protein_id": self.protein_id,
            "source": self.source,
            "details": self.details,
        }


@dataclass
class Prediction:
    """One prediction FASTA record joined to its cluster assignment."""

    record: FastaRecord
    parsed: ParsedPredictionId
    biological_class: str = ""
    cluster_label: str = ""
    is_noise: bool = False
    join_status: str = "joined"
    class_conflict: bool = False


def strict_merge(template: Any, user: Any, path: str = "") -> Any:
    """Merge a YAML mapping while rejecting unknown keys."""
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise AlleleDefinitionError(f"{path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            raise AlleleDefinitionError(
                f"{path or 'config'}: unknown keys: {', '.join(unknown)}"
            )
        return {
            key: strict_merge(template_value, user[key], f"{path}.{key}".strip("."))
            if key in user else template_value
            for key, template_value in template.items()
        }
    return user


def _resolve_path(value: str, config_path: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = config_path.parent / expanded
    return expanded.resolve()


def _require_bool(config: dict[str, Any], section: str, key: str) -> None:
    if not isinstance(config[section][key], bool):
        raise AlleleDefinitionError(f"{section}.{key} must be true or false")


def load_config(path: Path | str) -> dict[str, Any]:
    """Load, strictly validate, and resolve the allele-definition YAML."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        user = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise AlleleDefinitionError(f"Invalid YAML in {config_path}: {exc}") from exc
    config = strict_merge(DEFAULT_CONFIG, user)

    for key in ("cluster_assignments", "sources"):
        value = config["inputs"][key]
        if not isinstance(value, str) or not value.strip():
            raise AlleleDefinitionError(f"inputs.{key} is required")
        resolved = _resolve_path(value, config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Configured input file not found: {resolved}")
        config["inputs"][key] = str(resolved)

    fastas = config["inputs"]["fastas"]
    if not isinstance(fastas, list) or not fastas:
        raise AlleleDefinitionError("inputs.fastas must be a list of one or more paths")
    resolved_fastas: list[str] = []
    for index, value in enumerate(fastas):
        if not isinstance(value, str) or not value.strip():
            raise AlleleDefinitionError(
                f"inputs.fastas[{index}] must be a non-empty path"
            )
        resolved = _resolve_path(value, config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Configured FASTA not found: {resolved}")
        resolved_fastas.append(str(resolved))
    config["inputs"]["fastas"] = resolved_fastas

    output = config["output"]["directory"]
    if not isinstance(output, str) or not output.strip():
        raise AlleleDefinitionError("output.directory is required")
    config["output"]["directory"] = str(_resolve_path(output, config_path))

    for section, keys in {
        "output": ("write_combined_fasta", "write_sublocus_fastas"),
        "allele_assignment": (
            "require_complete_signature", "reject_noise_for_assignment",
        ),
        "validation": tuple(DEFAULT_CONFIG["validation"]),
        "execution": ("overwrite", "resume"),
    }.items():
        for key in keys:
            _require_bool(config, section, key)

    if config["execution"]["overwrite"] and config["execution"]["resume"]:
        raise AlleleDefinitionError("execution.overwrite and execution.resume are exclusive")

    prefixes = config["allele_assignment"]["novel_prefix"]
    for sublocus in ("mat_Aa", "mat_Ab"):
        prefix = prefixes[sublocus]
        expected = "Aa" if sublocus == "mat_Aa" else "Ab"
        if (
            not isinstance(prefix, str)
            or not prefix.startswith(expected)
            or re.search(r"\s|_", prefix)
        ):
            raise AlleleDefinitionError(
                f"allele_assignment.novel_prefix.{sublocus} must be an "
                f"underscore-free token beginning with {expected}"
            )
    width = config["allele_assignment"]["novel_number_width"]
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise AlleleDefinitionError(
            "allele_assignment.novel_number_width must be a positive integer"
        )
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise AlleleDefinitionError(f"Invalid logging.level: {level!r}")
    config["_config_path"] = str(config_path)
    return config


def _read_tsv(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = sorted(set(required) - set(reader.fieldnames or ()))
        if missing:
            raise AlleleDefinitionError(
                f"{path}: missing required column(s): {', '.join(missing)}"
            )
        return [{key: value or "" for key, value in row.items()} for row in reader]


def parse_bool(value: str, context: str) -> bool:
    """Parse an explicit boolean from a clustering table."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise AlleleDefinitionError(f"{context}: invalid boolean {value!r}")


def load_clusters(path: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load cluster rows and index them by stripped exact protein ID."""
    raw_rows = _read_tsv(path, CLUSTER_COLUMNS)
    rows: list[dict[str, Any]] = []
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line_number, raw in enumerate(raw_rows, start=2):
        row = {key: value.strip() for key, value in raw.items()}
        if not row["protein_id"]:
            raise AlleleDefinitionError(f"{path}:{line_number}: blank protein_id")
        row["is_noise"] = parse_bool(
            row["is_noise"], f"{path}:{line_number}:is_noise"
        )
        rows.append(row)
        by_id[row["protein_id"]].append(row)
    return rows, dict(by_id)


def iter_fasta(path: Path) -> Iterable[FastaRecord]:
    """Yield validated FASTA records while preserving source provenance."""
    header: str | None = None
    sequence: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if line.startswith(">"):
                if header is not None:
                    yield _make_fasta_record(header, sequence, path)
                header = line[1:]
                sequence = []
                if not header.strip():
                    raise AlleleDefinitionError(f"{path}:{line_number}: blank FASTA header")
            elif header is None:
                if line.strip():
                    raise AlleleDefinitionError(
                        f"{path}:{line_number}: sequence before first FASTA header"
                    )
            else:
                sequence.append("".join(line.split()))
    if header is not None:
        yield _make_fasta_record(header, sequence, path)


def _make_fasta_record(header: str, sequence: list[str], path: Path) -> FastaRecord:
    protein_id = header.split(None, 1)[0].strip()
    if not protein_id:
        raise AlleleDefinitionError(f"{path}: FASTA header has no primary ID")
    joined = "".join(sequence)
    if not joined:
        raise AlleleDefinitionError(f"{path}: {protein_id} has an empty sequence")
    return FastaRecord(protein_id, header, joined, str(path.resolve()))


def load_fastas(paths: Sequence[str]) -> list[FastaRecord]:
    """Load all configured FASTAs as one ordered logical dataset."""
    return [record for value in paths for record in iter_fasta(Path(value))]


def parse_prediction_id(protein_id: str) -> ParsedPredictionId:
    """Parse sublocus, HD type, sample, and existing ti/ai identity."""
    match = PREDICTION_ID.match(protein_id)
    if not match:
        raise AlleleDefinitionError(
            f"Unsupported prediction ID prefix (expected Aax/Abx and HD1/HD2): "
            f"{protein_id}"
        )
    prefix, hd_type = match.group(1), match.group(2)
    tokens = protein_id.split("_")
    strand_positions = [
        index for index, token in enumerate(tokens[2:], start=2)
        if token in {"F", "R"}
    ]
    if not strand_positions:
        raise AlleleDefinitionError(f"Prediction ID has no F/R strand token: {protein_id}")
    strand_index = strand_positions[-1]
    if strand_index <= 6:
        raise AlleleDefinitionError(
            f"Prediction ID has no encoded strain token: {protein_id}"
        )
    # Stage 05 emits six fixed components before the normalized strain.  A
    # normalized strain may itself contain underscores, so consume through the
    # rightmost F/R token instead of taking just the preceding component.
    strain_token = "_".join(tokens[6:strand_index])
    sample = "_".join(tokens[strand_index + 1:])
    instance_match = INSTANCE_SUFFIX.search(strain_token)
    instance = instance_match.group(1) if instance_match else ""
    if not sample:
        sample = INSTANCE_SUFFIX.sub("", strain_token)
    return ParsedPredictionId(
        PREDICTION_PREFIX[prefix], hd_type, sample, strain_token, instance
    )


def natural_key(value: str) -> tuple[Any, ...]:
    """Return a case-insensitive numeric-aware deterministic sorting key."""
    return tuple(
        int(token) if token.isdigit() else token.casefold()
        for token in re.split(r"(\d+)", value)
    )


def sorted_join(values: Iterable[str]) -> str:
    """Return unique non-empty values in stable numeric-aware order."""
    return ",".join(sorted({value for value in values if value}, key=natural_key))


def make_signature(hd1_clusters: Iterable[str], hd2_clusters: Iterable[str]) -> str:
    """Build the canonical multi-gene cluster-set signature."""
    return f"HD1:{sorted_join(hd1_clusters)}|HD2:{sorted_join(hd2_clusters)}"


def _pipe_join(values: Iterable[str]) -> str:
    return "|".join(sorted({value for value in values if value}, key=natural_key))


def _add_issue(
    issues: list[Issue], issue_type: str, blocking: bool,
    protein_id: str = "", source: str = "", details: str = "",
) -> None:
    issues.append(Issue(issue_type, blocking, protein_id, source, details))


def build_reference_tables(
    source_path: Path,
    cluster_by_id: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
    issues: list[Issue],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join sources.tsv and derive all reference allele signatures."""
    raw_rows = _read_tsv(source_path, SOURCE_COLUMNS)
    memberships: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for line_number, raw in enumerate(raw_rows, start=2):
        if not any(value.strip() for value in raw.values()):
            continue
        stripped_header = raw["Protein_header"].strip()
        missing_core = [
            key for key in ("Protein_header", "Sublocus", "Allele", "HD_type")
            if not raw[key].strip()
        ]
        if missing_core:
            _add_issue(
                issues, "partially_populated_source_row", True,
                stripped_header, f"{source_path}:{line_number}",
                "missing=" + ",".join(missing_core),
            )

        original_sublocus = raw["Sublocus"]
        original_hd = raw["HD_type"]
        normalized_sublocus = SUBLOCUS_NORMALIZATION.get(original_sublocus.strip(), "")
        normalized_hd = HD_NORMALIZATION.get(original_hd.strip(), "")
        if original_sublocus.strip() and not normalized_sublocus:
            _add_issue(
                issues, "unknown_reference_sublocus", True, stripped_header,
                f"{source_path}:{line_number}", repr(original_sublocus.strip()),
            )
        if original_hd.strip() and not normalized_hd:
            _add_issue(
                issues, "unknown_reference_hd_type", True, stripped_header,
                f"{source_path}:{line_number}", repr(original_hd.strip()),
            )

        matches = cluster_by_id.get(stripped_header, []) if stripped_header else []
        cluster: dict[str, Any] | None = None
        if not stripped_header:
            join_status = "partial_source_row"
        elif not matches:
            join_status = "missing_reference_cluster_assignment"
            _add_issue(
                issues, join_status,
                config["validation"]["fail_on_missing_reference_cluster_assignment"],
                stripped_header, str(source_path), "no exact cluster row",
            )
        elif len(matches) > 1:
            join_status = "duplicate_reference_cluster_assignment"
            _add_issue(
                issues, join_status, True, stripped_header, str(source_path),
                f"exact_cluster_rows={len(matches)}",
            )
        elif not matches[0]["cluster_label"]:
            join_status = "missing_reference_cluster_assignment"
            _add_issue(
                issues, join_status,
                config["validation"]["fail_on_missing_reference_cluster_assignment"],
                stripped_header, str(source_path), "exact cluster row has no cluster_label",
            )
        else:
            cluster = matches[0]
            join_status = "joined"

        class_conflict = False
        if cluster is not None and normalized_sublocus and normalized_hd:
            expected = EXPECTED_CLASS[(normalized_sublocus, normalized_hd)]
            if cluster["biological_class"] != expected:
                class_conflict = True
                join_status = "reference_class_conflict"
                _add_issue(
                    issues, "reference_class_conflict",
                    config["validation"]["fail_on_reference_class_conflict"],
                    stripped_header, str(source_path),
                    f"sources={expected}; cluster={cluster['biological_class']}",
                )

        membership = {
            "Protein_header": raw["Protein_header"],
            "Strain": raw["Strain"],
            "original_Sublocus": original_sublocus,
            "normalized_sublocus": normalized_sublocus,
            "Allele": raw["Allele"],
            "Gene_name": raw["Gene_name"],
            "original_HD_type": original_hd,
            "normalized_hd_type": normalized_hd,
            "Source": raw["Source"],
            "Identifier": raw["Identifier"],
            "Paper": raw["Paper"],
            "Link": raw["Link"],
            "cluster_label": cluster["cluster_label"] if cluster else "",
            "is_noise": str(cluster["is_noise"]).lower() if cluster else "",
            "biological_class": cluster["biological_class"] if cluster else "",
            "join_status": join_status,
            "_cluster": cluster,
            "_class_conflict": class_conflict,
        }
        memberships.append(membership)
        allele = raw["Allele"].strip()
        if normalized_sublocus and allele:
            grouped[(normalized_sublocus, allele)].append(membership)

    signatures: list[dict[str, Any]] = []
    for (sublocus, allele), rows in sorted(
        grouped.items(), key=lambda item: (item[0][0], natural_key(item[0][1]))
    ):
        hd_clusters: dict[str, set[str]] = {"HD1": set(), "HD2": set()}
        statuses: list[str] = []
        for row in rows:
            cluster = row["_cluster"]
            if row["join_status"] in {
                "missing_reference_cluster_assignment",
                "duplicate_reference_cluster_assignment",
                "partial_source_row",
            }:
                statuses.append(row["join_status"])
            if row["_class_conflict"]:
                statuses.append("reference_class_conflict")
            if cluster is not None and cluster["is_noise"]:
                statuses.append("noise_reference")
            if (
                cluster is not None
                and not cluster["is_noise"]
                and row["normalized_hd_type"] in hd_clusters
            ):
                hd_clusters[row["normalized_hd_type"]].add(cluster["cluster_label"])

        signature = make_signature(hd_clusters["HD1"], hd_clusters["HD2"])
        if statuses:
            priority = (
                "duplicate_reference_cluster_assignment",
                "missing_reference_cluster_assignment",
                "reference_class_conflict",
                "noise_reference",
                "partial_source_row",
            )
            consistency = next(name for name in priority if name in statuses)
        elif not hd_clusters["HD1"] or not hd_clusters["HD2"]:
            consistency = "incomplete_reference_signature"
        else:
            consistency = "consistent"
        signatures.append({
            "sublocus": sublocus,
            "known_allele": allele,
            "HD1_clusters": sorted_join(hd_clusters["HD1"]),
            "HD2_clusters": sorted_join(hd_clusters["HD2"]),
            "cluster_signature": signature,
            "reference_protein_headers": _pipe_join(
                row["Protein_header"].strip() for row in rows
            ),
            "reference_gene_names": _pipe_join(row["Gene_name"].strip() for row in rows),
            "reference_strains": _pipe_join(row["Strain"].strip() for row in rows),
            "identifiers": _pipe_join(row["Identifier"].strip() for row in rows),
            "sources": _pipe_join(row["Source"].strip() for row in rows),
            "papers": _pipe_join(row["Paper"].strip() for row in rows),
            "consistency_status": consistency,
            "notes": _pipe_join(statuses),
        })

    by_signature: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in signatures:
        if row["consistency_status"] == "consistent":
            by_signature[(row["sublocus"], row["cluster_signature"])].append(row)
    for key, rows in by_signature.items():
        alleles = {row["known_allele"] for row in rows}
        if len(alleles) > 1:
            joined_alleles = sorted_join(alleles)
            _add_issue(
                issues, "ambiguous_reference_signature", False,
                source=str(source_path),
                details=(
                    f"sublocus={key[0]}; signature={key[1]}; "
                    f"known_alleles={joined_alleles}"
                ),
            )
            for row in rows:
                row["consistency_status"] = "ambiguous_reference_signature"
                row["notes"] = f"matching_known_alleles={joined_alleles}"

    for row in memberships:
        row.pop("_cluster", None)
        row.pop("_class_conflict", None)
    return memberships, signatures


def join_predictions(
    records: Sequence[FastaRecord],
    cluster_rows: Sequence[dict[str, Any]],
    cluster_by_id: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
    issues: list[Issue],
) -> list[Prediction]:
    """Parse and exactly join all prediction FASTA records."""
    record_sources: dict[str, list[str]] = defaultdict(list)
    for record in records:
        record_sources[record.protein_id].append(record.source_fasta)
    for protein_id, sources in sorted(record_sources.items(), key=lambda item: natural_key(item[0])):
        if len(sources) > 1:
            _add_issue(
                issues, "duplicate_protein_id",
                config["validation"]["fail_on_duplicate_protein_id"],
                protein_id, _pipe_join(sources), f"occurrences={len(sources)}",
            )

    fasta_ids = set(record_sources)
    for cluster in cluster_rows:
        protein_id = cluster["protein_id"]
        if PREDICTION_ID.match(protein_id) and protein_id not in fasta_ids:
            _add_issue(
                issues, "cluster_prediction_protein_missing_fasta", False,
                protein_id, config["inputs"]["cluster_assignments"],
                "prediction-like cluster row is absent from configured FASTAs",
            )

    predictions: list[Prediction] = []
    for record in records:
        try:
            parsed = parse_prediction_id(record.protein_id)
        except AlleleDefinitionError as exc:
            _add_issue(
                issues, "invalid_prediction_id", True, record.protein_id,
                record.source_fasta, str(exc),
            )
            continue
        matches = cluster_by_id.get(record.protein_id, [])
        if not matches or (len(matches) == 1 and not matches[0]["cluster_label"]):
            _add_issue(
                issues, "missing_prediction_cluster_assignment",
                config["validation"]["fail_on_missing_prediction_cluster_assignment"],
                record.protein_id, record.source_fasta,
                "no exact cluster row or exact row has no cluster_label",
            )
            predictions.append(Prediction(record, parsed, join_status="missing"))
            continue
        if len(matches) > 1:
            _add_issue(
                issues, "duplicate_prediction_cluster_assignment", True,
                record.protein_id, config["inputs"]["cluster_assignments"],
                f"exact_cluster_rows={len(matches)}",
            )
            predictions.append(Prediction(record, parsed, join_status="duplicate"))
            continue
        cluster = matches[0]
        expected = EXPECTED_CLASS[(parsed.sublocus, parsed.hd_type)]
        conflict = cluster["biological_class"] != expected
        if conflict:
            _add_issue(
                issues, "prediction_biological_class_disagreement", False,
                record.protein_id, record.source_fasta,
                f"identifier={expected}; cluster={cluster['biological_class']}",
            )
        if cluster["is_noise"]:
            _add_issue(
                issues, "noise_prediction", False, record.protein_id,
                record.source_fasta, f"cluster_label={cluster['cluster_label']}",
            )
        predictions.append(Prediction(
            record=record,
            parsed=parsed,
            biological_class=cluster["biological_class"],
            cluster_label=cluster["cluster_label"],
            is_noise=cluster["is_noise"],
            class_conflict=conflict,
        ))
    return predictions


def _reference_indexes(
    signatures: Sequence[dict[str, Any]],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[tuple[str, str, str], set[str]],
]:
    exact: dict[tuple[str, str], dict[str, Any]] = {}
    ambiguous: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    cluster_refs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in signatures:
        key = (row["sublocus"], row["cluster_signature"])
        if row["consistency_status"] == "consistent":
            exact[key] = row
        elif row["consistency_status"] == "ambiguous_reference_signature":
            ambiguous[key].append(row)
        if row["consistency_status"] in {"consistent", "ambiguous_reference_signature"}:
            for hd_type in ("HD1", "HD2"):
                for cluster in filter(None, row[f"{hd_type}_clusters"].split(",")):
                    cluster_refs[(row["sublocus"], hd_type, cluster)].add(
                        row["known_allele"]
                    )
    return exact, dict(ambiguous), dict(cluster_refs)


def build_prediction_tables(
    predictions: Sequence[Prediction],
    reference_signatures: Sequence[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build protein memberships and assign genomic-instance signatures."""
    exact_refs, ambiguous_refs, cluster_refs = _reference_indexes(reference_signatures)
    groups: dict[tuple[str, str, str], list[Prediction]] = defaultdict(list)
    for prediction in predictions:
        key = (
            prediction.parsed.sample,
            prediction.parsed.sublocus,
            prediction.parsed.instance,
        )
        groups[key].append(prediction)

    memberships: list[dict[str, Any]] = []
    for prediction in predictions:
        ref_alleles = cluster_refs.get((
            prediction.parsed.sublocus,
            prediction.parsed.hd_type,
            prediction.cluster_label,
        ), set())
        memberships.append({
            "protein_id": prediction.record.protein_id,
            "source_fasta": prediction.record.source_fasta,
            "sample": prediction.parsed.sample,
            "strain_token": prediction.parsed.strain_token,
            "instance": prediction.parsed.instance,
            "inferred_sublocus": prediction.parsed.sublocus,
            "hd_type": prediction.parsed.hd_type,
            "biological_class": prediction.biological_class,
            "cluster_label": prediction.cluster_label,
            "is_noise": str(prediction.is_noise).lower(),
            "contig": prediction.parsed.contig,
            "reference_status": (
                "known_reference_cluster" if ref_alleles
                else "no_known_reference_cluster"
            ),
            "known_reference_allele": sorted_join(ref_alleles),
        })

    instance_rows: list[dict[str, Any]] = []
    novel_candidates: dict[str, set[str]] = {"mat_Aa": set(), "mat_Ab": set()}
    for (sample, sublocus, instance), proteins in sorted(
        groups.items(),
        key=lambda item: (
            natural_key(item[0][0]), item[0][1], natural_key(item[0][2])
        ),
    ):
        by_hd = {
            hd: [protein for protein in proteins if protein.parsed.hd_type == hd]
            for hd in ("HD1", "HD2")
        }
        hd_clusters = {
            hd: {protein.cluster_label for protein in by_hd[hd] if protein.cluster_label}
            for hd in ("HD1", "HD2")
        }
        signature = make_signature(hd_clusters["HD1"], hd_clusters["HD2"])
        noise = any(protein.is_noise for protein in proteins)
        unresolved_join = any(
            protein.join_status != "joined" or protein.class_conflict
            for protein in proteins
        )
        missing_hd1 = not by_hd["HD1"] or not hd_clusters["HD1"]
        missing_hd2 = not by_hd["HD2"] or not hd_clusters["HD2"]
        if unresolved_join:
            consistency = "unresolved"
        elif noise:
            consistency = "noise_present"
        elif missing_hd1 and missing_hd2:
            consistency = "unresolved"
        elif missing_hd1:
            consistency = "missing_HD1"
        elif missing_hd2:
            consistency = "missing_HD2"
        else:
            consistency = "complete"

        assignment_type = ""
        assigned = ""
        matched_signature = ""
        matched_proteins = ""
        eligible = not unresolved_join
        if noise and config["allele_assignment"]["reject_noise_for_assignment"]:
            eligible = False
            assignment_type = "unresolved_noise"
        incomplete = missing_hd1 or missing_hd2
        if (
            incomplete
            and config["allele_assignment"]["require_complete_signature"]
            and not assignment_type
        ):
            eligible = False
            assignment_type = "unresolved_incomplete"
        if unresolved_join:
            assignment_type = "unresolved"

        ref_key = (sublocus, signature)
        if eligible and ref_key in ambiguous_refs:
            rows = ambiguous_refs[ref_key]
            assignment_type = "ambiguous_reference_signature"
            matched_signature = signature
            matched_proteins = _pipe_join(
                header
                for row in rows
                for header in row["reference_protein_headers"].split("|")
            )
        elif eligible and ref_key in exact_refs:
            reference = exact_refs[ref_key]
            assigned = reference["known_allele"]
            assignment_type = "known_reference_match"
            matched_signature = reference["cluster_signature"]
            matched_proteins = reference["reference_protein_headers"]
        elif eligible:
            assignment_type = "novel_signature"
            novel_candidates[sublocus].add(signature)

        strain_tokens = _pipe_join(protein.parsed.strain_token for protein in proteins)
        instance_rows.append({
            "sample": sample,
            "strain_token": strain_tokens,
            "instance": instance,
            "inferred_sublocus": sublocus,
            "n_HD1_proteins": len(by_hd["HD1"]),
            "HD1_protein_ids": _pipe_join(p.record.protein_id for p in by_hd["HD1"]),
            "HD1_clusters": sorted_join(hd_clusters["HD1"]),
            "n_HD2_proteins": len(by_hd["HD2"]),
            "HD2_protein_ids": _pipe_join(p.record.protein_id for p in by_hd["HD2"]),
            "HD2_clusters": sorted_join(hd_clusters["HD2"]),
            "cluster_signature": signature,
            "consistency_status": consistency,
            "assigned_allele": assigned,
            "assignment_type": assignment_type,
            "matched_reference_signature": matched_signature,
            "matched_reference_proteins": matched_proteins,
            "_group_key": (sample, sublocus, instance),
        })

    novel_ids: dict[tuple[str, str], str] = {}
    width = config["allele_assignment"]["novel_number_width"]
    for sublocus in ("mat_Aa", "mat_Ab"):
        prefix = config["allele_assignment"]["novel_prefix"][sublocus]
        for number, signature in enumerate(sorted(novel_candidates[sublocus]), start=1):
            novel_ids[(sublocus, signature)] = f"{prefix}{number:0{width}d}"
    for row in instance_rows:
        if row["assignment_type"] == "novel_signature":
            row["assigned_allele"] = novel_ids[
                (row["inferred_sublocus"], row["cluster_signature"])
            ]
    return memberships, instance_rows


def replace_allele_token(
    protein_id: str, sublocus: str, assigned_allele: str
) -> str:
    """Replace only the initial Aax/Abx token for an assigned protein."""
    if not assigned_allele:
        return protein_id
    short = "Aa" if sublocus == "mat_Aa" else "Ab"
    expected = short + "x"
    token = assigned_allele if assigned_allele.startswith(short) else short + assigned_allele
    if not protein_id.startswith(expected + "_"):
        raise AlleleDefinitionError(
            f"Cannot replace {expected} token in prediction ID: {protein_id}"
        )
    return token + protein_id[len(expected):]


def build_assignments(
    predictions: Sequence[Prediction],
    instance_rows: Sequence[dict[str, Any]],
    config: dict[str, Any],
    issues: list[Issue],
) -> list[dict[str, Any]]:
    """Map each protein to its instance assignment and collision-check IDs."""
    by_group = {row["_group_key"]: row for row in instance_rows}
    rows: list[dict[str, Any]] = []
    final_sources: dict[str, list[str]] = defaultdict(list)
    for prediction in predictions:
        key = (
            prediction.parsed.sample,
            prediction.parsed.sublocus,
            prediction.parsed.instance,
        )
        instance = by_group[key]
        renamed = replace_allele_token(
            prediction.record.protein_id,
            prediction.parsed.sublocus,
            instance["assigned_allele"],
        )
        final_sources[renamed].append(prediction.record.protein_id)
        rows.append({
            "original_protein_id": prediction.record.protein_id,
            "source_fasta": prediction.record.source_fasta,
            "sample": prediction.parsed.sample,
            "strain_token": prediction.parsed.strain_token,
            "instance": prediction.parsed.instance,
            "inferred_sublocus": prediction.parsed.sublocus,
            "hd_type": prediction.parsed.hd_type,
            "cluster_label": prediction.cluster_label,
            "cluster_signature": instance["cluster_signature"],
            "assigned_allele": instance["assigned_allele"],
            "assignment_type": instance["assignment_type"],
            "renamed_protein_id": renamed,
        })
    for final_id, originals in sorted(final_sources.items(), key=lambda item: natural_key(item[0])):
        if len(originals) > 1:
            _add_issue(
                issues, "final_id_collision",
                config["validation"]["fail_on_final_id_collision"],
                final_id, details="original_ids=" + _pipe_join(originals),
            )
    return rows


def build_catalog(
    reference_signatures: Sequence[dict[str, Any]],
    instance_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create a combined known-reference and observed-assignment catalog."""
    catalog: dict[tuple[str, str, str], dict[str, Any]] = {}
    for reference in reference_signatures:
        key = (
            reference["sublocus"], reference["known_allele"],
            reference["cluster_signature"],
        )
        catalog[key] = {
            "sublocus": reference["sublocus"],
            "assigned_allele": reference["known_allele"],
            "cluster_signature": reference["cluster_signature"],
            "reference_status": reference["consistency_status"],
            "known_reference_allele": reference["known_allele"],
            "n_instances": 0,
            "n_strains": 0,
            "strains": "",
            "instances": "",
            "reference_protein_headers": reference["reference_protein_headers"],
            "reference_gene_names": reference["reference_gene_names"],
            "_strain_set": set(),
            "_instance_set": set(),
        }
    for instance in instance_rows:
        allele = instance["assigned_allele"]
        if not allele:
            continue
        key = (
            instance["inferred_sublocus"], allele,
            instance["cluster_signature"],
        )
        if key not in catalog:
            catalog[key] = {
                "sublocus": instance["inferred_sublocus"],
                "assigned_allele": allele,
                "cluster_signature": instance["cluster_signature"],
                "reference_status": "novel",
                "known_reference_allele": "",
                "n_instances": 0,
                "n_strains": 0,
                "strains": "",
                "instances": "",
                "reference_protein_headers": "",
                "reference_gene_names": "",
                "_strain_set": set(),
                "_instance_set": set(),
            }
        row = catalog[key]
        row["_strain_set"].add(instance["strain_token"])
        row["_instance_set"].add(
            "|".join((
                instance["sample"], instance["inferred_sublocus"],
                instance["instance"] or "default",
            ))
        )
    for row in catalog.values():
        row["n_instances"] = len(row.pop("_instance_set"))
        strains = row.pop("_strain_set")
        row["n_strains"] = len(strains)
        row["strains"] = _pipe_join(strains)
        # instances are reconstructed from matching rows for readable audit.
        row["instances"] = _pipe_join(
            "|".join((
                instance["sample"], instance["inferred_sublocus"],
                instance["instance"] or "default",
            ))
            for instance in instance_rows
            if instance["assigned_allele"] == row["assigned_allele"]
            and instance["inferred_sublocus"] == row["sublocus"]
            and instance["cluster_signature"] == row["cluster_signature"]
        )
    return sorted(
        catalog.values(),
        key=lambda row: (
            row["sublocus"], natural_key(str(row["assigned_allele"])),
            row["cluster_signature"],
        ),
    )


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
        prefix=f".{path.name}.", delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _render_tsv(rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> str:
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.seek(0)
        return handle.read()


def _resolved_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in config.items()
        if not key.startswith("_")
    }


def _resume_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Return result-affecting configuration without run-control switches."""
    identity = yaml.safe_load(yaml.safe_dump(_resolved_config(config)))
    identity.pop("execution", None)
    return identity


def _preflight_output(config: dict[str, Any]) -> dict[str, Any] | None:
    output_dir = Path(config["output"]["directory"])
    existing = [output_dir / name for name in OUTPUT_FILENAMES if (output_dir / name).exists()]
    if config["execution"]["resume"]:
        summary_path = output_dir / "run_summary.json"
        resolved_path = output_dir / "run_config.resolved.yaml"
        if not summary_path.is_file() or not resolved_path.is_file():
            raise AlleleDefinitionError(
                "execution.resume requires completed run_summary.json and "
                "run_config.resolved.yaml"
            )
        previous = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
        if _resume_identity(previous) != _resume_identity(config):
            raise AlleleDefinitionError(
                "execution.resume configuration differs from run_config.resolved.yaml"
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "completed":
            raise AlleleDefinitionError("execution.resume found no completed run")
        required = {
            "reference_cluster_membership.tsv",
            "reference_allele_signatures.tsv",
            "gene_cluster_membership.tsv",
            "gene_cluster_consistency.tsv",
            "allele_catalog.tsv",
            "allele_assignment.tsv",
            "validation_issues.tsv",
            "run_summary.json",
            "run_config.resolved.yaml",
        }
        if config["output"]["write_combined_fasta"]:
            required.add("allele_assigned_all.faa")
        if config["output"]["write_sublocus_fastas"]:
            required.update({"matAa_allele_assigned.faa", "matAb_allele_assigned.faa"})
        missing = sorted(name for name in required if not (output_dir / name).is_file())
        if missing:
            raise AlleleDefinitionError(
                "execution.resume found an incomplete output set: " + ", ".join(missing)
            )
        LOGGER.info("Completed matching run already exists; resume is a no-op")
        return summary
    if existing and not config["execution"]["overwrite"]:
        raise FileExistsError(
            "Output files already exist and execution.overwrite=false: "
            + ", ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if config["execution"]["overwrite"]:
        # Remove only this utility's explicitly owned files. This prevents stale
        # FASTAs from a previous successful run surviving a newly failed strict
        # validation or a configuration that disables one FASTA output.
        for path in existing:
            path.unlink()
    return None


def _fasta_text(
    predictions: Sequence[Prediction], assignments: Sequence[dict[str, Any]],
    sublocus: str | None = None,
) -> str:
    renamed_by_record = {
        (row["original_protein_id"], row["source_fasta"]): row["renamed_protein_id"]
        for row in assignments
    }
    lines: list[str] = []
    for prediction in predictions:
        if sublocus and prediction.parsed.sublocus != sublocus:
            continue
        record = prediction.record
        renamed = renamed_by_record[(record.protein_id, record.source_fasta)]
        description = record.header[len(record.protein_id):]
        lines.append(">" + renamed + description)
        lines.extend(
            record.sequence[offset:offset + 80]
            for offset in range(0, len(record.sequence), 80)
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _summary(
    memberships: Sequence[dict[str, Any]],
    reference_signatures: Sequence[dict[str, Any]],
    records: Sequence[FastaRecord],
    instance_rows: Sequence[dict[str, Any]],
    issues: Sequence[Issue],
) -> dict[str, Any]:
    issue_counts: dict[str, int] = defaultdict(int)
    for issue in issues:
        issue_counts[issue.issue_type] += 1
    ambiguous_keys = {
        (row["sublocus"], row["cluster_signature"])
        for row in reference_signatures
        if row["consistency_status"] == "ambiguous_reference_signature"
    }
    novel = {
        row["assigned_allele"] for row in instance_rows
        if row["assignment_type"] == "novel_signature"
    }
    return {
        "status": "validation_failed" if any(issue.blocking for issue in issues) else "completed",
        "number_of_source_reference_proteins": sum(
            bool(row["Protein_header"].strip()) for row in memberships
        ),
        "reference_proteins_joined": sum(bool(row["cluster_label"]) for row in memberships),
        "reference_proteins_missing": issue_counts["missing_reference_cluster_assignment"],
        "noise_references": sum(row["is_noise"] == "true" for row in memberships),
        "reference_class_conflicts": issue_counts["reference_class_conflict"],
        "known_Aa_alleles_represented": len({
            row["known_allele"] for row in reference_signatures
            if row["sublocus"] == "mat_Aa"
        }),
        "known_Ab_alleles_represented": len({
            row["known_allele"] for row in reference_signatures
            if row["sublocus"] == "mat_Ab"
        }),
        "FASTA_input_count": len({record.source_fasta for record in records}),
        "prediction_protein_count": len(records),
        "Aa_instance_count": sum(
            row["inferred_sublocus"] == "mat_Aa" for row in instance_rows
        ),
        "Ab_instance_count": sum(
            row["inferred_sublocus"] == "mat_Ab" for row in instance_rows
        ),
        "known_assignments": sum(
            row["assignment_type"] == "known_reference_match" for row in instance_rows
        ),
        "novel_signatures": len(novel),
        "ambiguous_reference_signatures": len(ambiguous_keys),
        "unresolved_incomplete_instances": sum(
            row["assignment_type"] == "unresolved_incomplete" for row in instance_rows
        ),
        "unresolved_noise_instances": sum(
            row["assignment_type"] == "unresolved_noise" for row in instance_rows
        ),
        "validation_issue_count": len(issues),
        "blocking_issue_count": sum(issue.blocking for issue in issues),
        "validation_issue_counts": dict(sorted(issue_counts.items())),
    }


def run_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Execute one validated allele-definition configuration."""
    resumed = _preflight_output(config)
    if resumed is not None:
        return resumed
    output_dir = Path(config["output"]["directory"])
    issues: list[Issue] = []
    cluster_rows, cluster_by_id = load_clusters(
        Path(config["inputs"]["cluster_assignments"])
    )
    reference_memberships, reference_signatures = build_reference_tables(
        Path(config["inputs"]["sources"]), cluster_by_id, config, issues
    )
    records = load_fastas(config["inputs"]["fastas"])
    predictions = join_predictions(
        records, cluster_rows, cluster_by_id, config, issues
    )
    memberships, instance_rows = build_prediction_tables(
        predictions, reference_signatures, config
    )
    assignments = build_assignments(predictions, instance_rows, config, issues)
    catalog = build_catalog(reference_signatures, instance_rows)
    summary = _summary(
        reference_memberships, reference_signatures, records, instance_rows, issues
    )

    for row in instance_rows:
        row.pop("_group_key", None)
    issue_rows = [
        issue.as_row() for issue in sorted(
            issues,
            key=lambda item: (
                item.issue_type, natural_key(item.protein_id), item.source, item.details
            ),
        )
    ]
    outputs = {
        "reference_cluster_membership.tsv": _render_tsv(
            reference_memberships, REFERENCE_MEMBERSHIP_COLUMNS
        ),
        "reference_allele_signatures.tsv": _render_tsv(
            reference_signatures, REFERENCE_SIGNATURE_COLUMNS
        ),
        "gene_cluster_membership.tsv": _render_tsv(
            memberships, GENE_MEMBERSHIP_COLUMNS
        ),
        "gene_cluster_consistency.tsv": _render_tsv(
            instance_rows, CONSISTENCY_COLUMNS
        ),
        "allele_catalog.tsv": _render_tsv(catalog, CATALOG_COLUMNS),
        "allele_assignment.tsv": _render_tsv(assignments, ASSIGNMENT_COLUMNS),
        "validation_issues.tsv": _render_tsv(issue_rows, ISSUE_COLUMNS),
        "run_summary.json": json.dumps(summary, indent=2, sort_keys=True) + "\n",
        "run_config.resolved.yaml": yaml.safe_dump(
            _resolved_config(config), sort_keys=False
        ),
    }
    for filename, text in outputs.items():
        _atomic_write(output_dir / filename, text)

    if summary["blocking_issue_count"]:
        raise ValidationFailed(
            f"Allele definition blocked by {summary['blocking_issue_count']} strict "
            f"validation issue(s); see {output_dir / 'validation_issues.tsv'}"
        )

    if config["output"]["write_combined_fasta"]:
        _atomic_write(
            output_dir / "allele_assigned_all.faa",
            _fasta_text(predictions, assignments),
        )
    if config["output"]["write_sublocus_fastas"]:
        _atomic_write(
            output_dir / "matAa_allele_assigned.faa",
            _fasta_text(predictions, assignments, "mat_Aa"),
        )
        _atomic_write(
            output_dir / "matAb_allele_assigned.faa",
            _fasta_text(predictions, assignments, "mat_Ab"),
        )
    LOGGER.info(
        "Completed %d proteins across %d genomic allele instances",
        len(records), len(instance_rows),
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path,
        help="Allele-definition YAML (contains every runtime input and output path)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"].upper()),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        summary = run_pipeline(config)
    except (AlleleDefinitionError, FileNotFoundError, FileExistsError) as exc:
        LOGGER.error("%s", exc)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
