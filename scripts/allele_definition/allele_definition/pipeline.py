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
import itertools
import json
import logging
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from allele_definition.common import (
    AlleleDefinitionError,
    ValidationFailed,
    natural_key,
    output_path,
)
from allele_definition.pattern_plots import (
    render_cluster_sharing_circle as render_pattern_chord_circle,
)


LOGGER = logging.getLogger("allele_definition")

DEFAULT_CONFIG: dict[str, Any] = {
    "inputs": {
        "cluster_assignments": [],
        "sources": None,
        "fastas": [],
        "subloci": ["mat_Aa", "mat_Ab"],
        "exclude_protein_ids": [],
    },
    "distance_qc": {
        "enabled": False,
        "metric": "cosine",
        "coordinates": {"Aa HD1": None, "Aa HD2": None, "Ab HD1": None, "Ab HD2": None},
    },
    "output": {
        "directory": None,
        "write_combined_fasta": True,
        "write_sublocus_fastas": True,
        "plot_formats": ["png", "pdf"],
    },
    "pattern_plot": {
        "enabled": True,
        "subloci": ["mat_Ab"],
        "show_cluster_ids": True,
        "edge_alpha": 1.0,
        "edge_linewidth": 1.35,
        "edge_midpoint_linewidth": 0.24,
        "edge_curve_segments": 48,
        "edge_inward_pull": 0.22,
        "edge_mode": "all_pairs",
        "gene_track_inner_radius": 0.91,
        "gene_track_height": 0.095,
        "allele_sector_gap": 0.18,
        "connectivity_bar_max_height": 0.075,
    },
    "pattern_companion_plots": {
        "enabled": True,
        "subloci": ["mat_Ab"],
        "ego_top_n": 6,
    },
    "cluster_naming": {
        "prefixes": {
            "Aa HD1": "AaH1C",
            "Aa HD2": "AaH2C",
            "Ab HD1": "AbH1C",
            "Ab HD2": "AbH2C",
        },
        "number_width": 2,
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
    "Source", "Identifier", "Paper", "Link", "raw_cluster_label",
    "cluster_label", "is_noise", "biological_class", "join_status",
)
REFERENCE_SIGNATURE_COLUMNS = (
    "sublocus", "known_allele", "reference_strain", "HD1_clusters", "HD2_clusters",
    "cluster_signature", "reference_protein_headers", "reference_gene_names",
    "identifiers", "sources", "papers", "consistency_status", "notes",
)
GENE_MEMBERSHIP_COLUMNS = (
    "protein_id", "source_fasta", "sample", "strain_token", "instance",
    "inferred_sublocus", "hd_type", "biological_class", "cluster_label",
    "raw_cluster_label", "is_noise", "contig", "work_unit_id", "gene_id",
    "reference_status", "known_reference_allele", "cluster_occurrence",
    "gene_slot", "numbered_hd_gene",
)
CONSISTENCY_COLUMNS = (
    "sample", "strain_token", "instance", "inferred_sublocus",
    "work_unit_ids", "n_HD1_proteins", "HD1_protein_ids", "HD1_gene_ids",
    "HD1_clusters", "n_HD2_proteins", "HD2_protein_ids", "HD2_gene_ids",
    "HD2_clusters",
    "HD1_numbered_genes", "HD2_numbered_genes",
    "cluster_signature", "consistency_status", "assigned_allele",
    "included_for_allele_assignment", "exclusion_reason", "assignment_type",
    "matched_reference_signature",
    "matched_reference_proteins", "pattern_support_instances",
    "pattern_support_strains",
)
CATALOG_COLUMNS = (
    "sublocus", "assigned_allele", "cluster_signature", "reference_status",
    "known_reference_allele", "n_instances", "n_strains", "strains",
    "instances", "reference_protein_headers", "reference_gene_names",
)
ASSIGNMENT_COLUMNS = (
    "original_protein_id", "source_fasta", "sample", "strain_token",
    "instance", "inferred_sublocus", "hd_type", "cluster_label",
    "cluster_occurrence", "gene_slot", "numbered_hd_gene",
    "cluster_signature", "assigned_allele", "assignment_type",
    "renamed_protein_id",
)
ISSUE_COLUMNS = (
    "issue_type", "blocking", "protein_id", "source", "details",
)
CLUSTER_MAP_COLUMNS = (
    "biological_class", "assignment_source", "raw_cluster_label",
    "cluster_id", "n_proteins", "n_references",
)
ALERT_COLUMNS = (
    "sample", "inferred_sublocus", "alert_type", "action",
    "protein_ids", "cluster_signature", "details",
)
SUPPORT_COLUMNS = (
    "sublocus", "assigned_allele", "assignment_type", "cluster_signature",
    "supporting_instances", "supporting_strains", "strains",
)
GENE_NUMBERING_COLUMNS = (
    "sublocus", "assigned_allele", "cluster_signature", "hd_type",
    "cluster_label", "cluster_occurrence",
    "gene_slot", "numbered_hd_gene", "slot_source", "reference_anchor_type",
    "reference_gene_names", "reference_protein_headers",
    "supporting_instances", "supporting_strains", "strains",
)
ALLELE_GENE_PATTERN_COLUMNS = (
    "sublocus", "assigned_allele", "hd_type", "numbered_hd_gene",
    "gene_slot", "cluster_label", "cluster_occurrence", "supporting_strains",
)
SHARED_CLUSTER_EDGE_COLUMNS = (
    "sublocus", "hd_type", "cluster_label", "allele_a", "gene_a",
    "allele_b", "gene_b",
)
OUTPUT_FILENAMES = (
    "excluded_proteins.tsv",
    "reference_cluster_membership.tsv",
    "reference_allele_signatures.tsv",
    "cluster_id_mapping.tsv",
    "gene_cluster_membership.tsv",
    "gene_cluster_consistency.tsv",
    "matAa_sublocus_assignments.tsv",
    "matAb_sublocus_assignments.tsv",
    "allele_assignment_alerts.tsv",
    "allele_support.tsv",
    "allele_catalog.tsv",
    "allele_assignment.tsv",
    "gene_numbering.tsv",
    "allele_gene_patterns.tsv",
    "shared_cluster_edges.tsv",
    "validation_issues.tsv",
    "run_summary.json",
    "run_config.resolved.yaml",
    "allele_assigned_all.faa",
    "matAa_allele_assigned.faa",
    "matAb_allele_assigned.faa",
    "allele_support.png",
    "allele_support.pdf",
    "matAb_cluster_sharing_circle.png",
    "matAb_cluster_sharing_circle.pdf",
    *(
        f"{locus}_{plot}.{extension}"
        for locus in ("matAa", "matAb")
        for plot in (
            "cluster_prevalence", "balanced_jaccard_heatmap",
            "allele_cluster_bipartite", "cluster_ego_subgraphs",
        )
        for extension in ("png", "pdf")
    ),
    "allele_distance_proteins.tsv",
    "allele_centroid_distances.tsv",
    "allele_centroids.tsv",
    "allele_distance_summary.tsv",
    "allele_distance_provenance.json",
    *(
        f"{locus}_{plot}.{extension}"
        for locus in ("matAa", "matAb")
        for plot in ("allele_support", "HD1_allele_distances", "HD2_allele_distances",
                     "HD1_centroid_distances", "HD2_centroid_distances")
        for extension in ("png", "pdf")
    ),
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
UNIQUE_HASH_SUFFIX = re.compile(r"__hash_[0-9a-f]{16,64}$", re.IGNORECASE)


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
    work_unit_id: str = ""
    gene_id: str = ""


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
    raw_cluster_label: str = ""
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
    excluded = config['inputs']['exclude_protein_ids']
    if (not isinstance(excluded, list) or
        any(not isinstance(value, str) or not value.strip() for value in excluded) or
        len(excluded) != len(set(excluded))):
        raise AlleleDefinitionError('inputs.exclude_protein_ids must be a unique list of protein IDs')
    subloci = config["inputs"]["subloci"]
    if (not isinstance(subloci, list) or not subloci or
        any(value not in {"mat_Aa", "mat_Ab"} for value in subloci) or
        len(subloci) != len(set(subloci))):
        raise AlleleDefinitionError("inputs.subloci must select mat_Aa and/or mat_Ab")
    dq = config["distance_qc"]
    _require_bool(config, "distance_qc", "enabled")
    if dq["metric"] not in {"cosine", "euclidean"}:
        raise AlleleDefinitionError("distance_qc.metric must be cosine or euclidean")
    for locus in subloci:
        for hd in ("HD1", "HD2"):
            cls = EXPECTED_CLASS[(locus, hd)]
            value = dq["coordinates"][cls]
            if dq["enabled"]:
                if not isinstance(value, str) or not value.strip():
                    raise AlleleDefinitionError(f"distance_qc.coordinates.{cls} is required")
                resolved = _resolve_path(value, config_path)
                if not resolved.is_file():
                    raise FileNotFoundError(resolved)
                dq["coordinates"][cls] = str(resolved)

    cluster_inputs = config["inputs"]["cluster_assignments"]
    # A scalar remains accepted for backwards compatibility; production uses
    # one independent assignment file per biological class.
    if isinstance(cluster_inputs, str):
        cluster_inputs = [cluster_inputs]
    if not isinstance(cluster_inputs, list) or not cluster_inputs:
        raise AlleleDefinitionError(
            "inputs.cluster_assignments must be one path or a list of paths"
        )
    resolved_clusters: list[str] = []
    for index, value in enumerate(cluster_inputs):
        if not isinstance(value, str) or not value.strip():
            raise AlleleDefinitionError(
                f"inputs.cluster_assignments[{index}] must be a non-empty path"
            )
        resolved = _resolve_path(value, config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Configured input file not found: {resolved}")
        resolved_clusters.append(str(resolved))
    if len(resolved_clusters) != len(set(resolved_clusters)):
        raise AlleleDefinitionError("inputs.cluster_assignments contains duplicate paths")
    config["inputs"]["cluster_assignments"] = resolved_clusters

    source_value = config["inputs"]["sources"]
    if not isinstance(source_value, str) or not source_value.strip():
        raise AlleleDefinitionError("inputs.sources is required")
    resolved = _resolve_path(source_value, config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configured input file not found: {resolved}")
    config["inputs"]["sources"] = str(resolved)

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

    formats = config["output"]["plot_formats"]
    if (
        not isinstance(formats, list)
        or not formats
        or any(value not in {"png", "pdf"} for value in formats)
        or len(formats) != len(set(formats))
    ):
        raise AlleleDefinitionError(
            "output.plot_formats must be a unique non-empty list containing png and/or pdf"
        )

    pattern_plot = config["pattern_plot"]
    _require_bool(config, "pattern_plot", "enabled")
    _require_bool(config, "pattern_plot", "show_cluster_ids")
    plot_subloci = pattern_plot["subloci"]
    if (not isinstance(plot_subloci, list)
            or any(value not in {"mat_Aa", "mat_Ab"} for value in plot_subloci)
            or len(plot_subloci) != len(set(plot_subloci))):
        raise AlleleDefinitionError(
            "pattern_plot.subloci must be a unique list containing mat_Aa and/or mat_Ab"
        )
    alpha = pattern_plot["edge_alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 <= alpha <= 1:
        raise AlleleDefinitionError("pattern_plot.edge_alpha must be between 0 and 1")
    linewidth = pattern_plot["edge_linewidth"]
    if (isinstance(linewidth, bool) or not isinstance(linewidth, (int, float))
            or linewidth <= 0):
        raise AlleleDefinitionError("pattern_plot.edge_linewidth must be greater than zero")
    midpoint_width = pattern_plot["edge_midpoint_linewidth"]
    if (isinstance(midpoint_width, bool)
            or not isinstance(midpoint_width, (int, float))
            or midpoint_width <= 0 or midpoint_width > linewidth):
        raise AlleleDefinitionError(
            "pattern_plot.edge_midpoint_linewidth must be greater than zero and "
            "no larger than edge_linewidth"
        )
    segments = pattern_plot["edge_curve_segments"]
    if isinstance(segments, bool) or not isinstance(segments, int) or segments < 8:
        raise AlleleDefinitionError("pattern_plot.edge_curve_segments must be an integer >= 8")
    if pattern_plot["edge_mode"] not in {"bundled", "all_pairs"}:
        raise AlleleDefinitionError("pattern_plot.edge_mode must be bundled or all_pairs")
    for key in (
        "edge_inward_pull", "gene_track_inner_radius", "gene_track_height",
        "allele_sector_gap", "connectivity_bar_max_height",
    ):
        value = pattern_plot[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise AlleleDefinitionError(f"pattern_plot.{key} must be greater than zero")
    if not 0 < pattern_plot["edge_inward_pull"] < 1:
        raise AlleleDefinitionError("pattern_plot.edge_inward_pull must be between 0 and 1")
    if not 0 < pattern_plot["allele_sector_gap"] < 0.8:
        raise AlleleDefinitionError("pattern_plot.allele_sector_gap must be between 0 and 0.8")

    companion = config["pattern_companion_plots"]
    _require_bool(config, "pattern_companion_plots", "enabled")
    companion_subloci = companion["subloci"]
    if (not isinstance(companion_subloci, list)
            or any(value not in {"mat_Aa", "mat_Ab"} for value in companion_subloci)
            or len(companion_subloci) != len(set(companion_subloci))):
        raise AlleleDefinitionError(
            "pattern_companion_plots.subloci must be a unique list containing "
            "mat_Aa and/or mat_Ab"
        )
    ego_top_n = companion["ego_top_n"]
    if isinstance(ego_top_n, bool) or not isinstance(ego_top_n, int) or ego_top_n < 1:
        raise AlleleDefinitionError("pattern_companion_plots.ego_top_n must be >= 1")

    cluster_prefixes = config["cluster_naming"]["prefixes"]
    for biological_class in EXPECTED_CLASS.values():
        value = cluster_prefixes[biological_class]
        if not isinstance(value, str) or not value or re.search(r"\s|_", value):
            raise AlleleDefinitionError(
                f"cluster_naming.prefixes.{biological_class} must be a non-empty "
                "underscore-free token"
            )
    cluster_width = config["cluster_naming"]["number_width"]
    if isinstance(cluster_width, bool) or not isinstance(cluster_width, int) or cluster_width < 1:
        raise AlleleDefinitionError("cluster_naming.number_width must be a positive integer")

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


def load_clusters(
    paths: Sequence[Path], config: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    """Merge selected rows from independent class-specific clustering runs.

    Every clustering output contains all pooled proteins, but rows outside that
    run's selection have a blank ``cluster_label``. Only non-blank selected
    rows are retained. Raw labels are then placed in explicit class namespaces
    so identically numbered HDBSCAN labels from separate fits cannot collide.
    """
    rows: list[dict[str, Any]] = []
    for path in paths:
        raw_rows = _read_tsv(path, CLUSTER_COLUMNS)
        for line_number, raw in enumerate(raw_rows, start=2):
            row = {key: value.strip() for key, value in raw.items()}
            selected_classes = {EXPECTED_CLASS[(locus, hd)]
                                for locus in config["inputs"]["subloci"] for hd in ("HD1", "HD2")}
            if row["biological_class"] in EXPECTED_CLASS.values() and row["biological_class"] not in selected_classes:
                continue
            if not row["protein_id"]:
                raise AlleleDefinitionError(f"{path}:{line_number}: blank protein_id")
            row["is_noise"] = parse_bool(
                row["is_noise"], f"{path}:{line_number}:is_noise"
            )
            # Unselected pooled rows are intentionally blank and are supplied
            # by exactly one of the other class-specific files.
            if not row["cluster_label"]:
                if row["is_noise"]:
                    raise AlleleDefinitionError(
                        f"{path}:{line_number}: noise row has no cluster_label"
                    )
                continue
            if row["biological_class"] not in config["cluster_naming"]["prefixes"]:
                raise AlleleDefinitionError(
                    f"{path}:{line_number}: unsupported biological_class "
                    f"{row['biological_class']!r}"
                )
            row["assignment_source"] = str(path.resolve())
            row["raw_cluster_label"] = row["cluster_label"]
            rows.append(row)

    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_id[row["protein_id"]].append(row)

    width = config["cluster_naming"]["number_width"]
    friendly: dict[tuple[str, str], str] = {}
    mapping_rows: list[dict[str, Any]] = []
    for biological_class in sorted(
        config["cluster_naming"]["prefixes"], key=natural_key
    ):
        class_rows = [
            row for row in rows
            if row["biological_class"] == biological_class and not row["is_noise"]
        ]
        raw_labels = sorted(
            {row["raw_cluster_label"] for row in class_rows}, key=natural_key
        )
        prefix = config["cluster_naming"]["prefixes"][biological_class]
        for number, raw_label in enumerate(raw_labels, start=1):
            cluster_id = f"{prefix}{number:0{width}d}"
            friendly[(biological_class, raw_label)] = cluster_id
            members = [row for row in class_rows if row["raw_cluster_label"] == raw_label]
            mapping_rows.append({
                "biological_class": biological_class,
                "assignment_source": _pipe_join(
                    row["assignment_source"] for row in members
                ),
                "raw_cluster_label": raw_label,
                "cluster_id": cluster_id,
                "n_proteins": len(members),
                "n_references": sum(
                    str(row.get("is_reference", "")).lower() == "true"
                    for row in members
                ),
            })
    for row in rows:
        row["cluster_label"] = (
            "NOISE" if row["is_noise"]
            else friendly[(row["biological_class"], row["raw_cluster_label"])]
        )
    return rows, dict(by_id), mapping_rows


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
    parsed_id = UNIQUE_HASH_SUFFIX.sub("", protein_id)
    match = PREDICTION_ID.match(parsed_id)
    if not match:
        raise AlleleDefinitionError(
            f"Unsupported prediction ID prefix (expected Aax/Abx and HD1/HD2): "
            f"{protein_id}"
        )
    prefix, hd_type = match.group(1), match.group(2)
    tokens = parsed_id.split("_")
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


def parse_prediction_record(record: FastaRecord) -> ParsedPredictionId:
    """Parse current key/value FASTA metadata, with legacy-ID fallback."""
    if PREDICTION_ID.match(UNIQUE_HASH_SUFFIX.sub("", record.protein_id)):
        return parse_prediction_id(record.protein_id)
    metadata: dict[str, str] = {}
    description = record.header[len(record.protein_id):].strip()
    for token in description.split():
        key, separator, value = token.partition("=")
        if separator and key and value:
            metadata[key] = value
    missing = [
        key for key in ("sample", "hd_type") if not metadata.get(key)
    ]
    sublocus = metadata.get("inferred_sublocus") or metadata.get("locus", "")
    if not sublocus:
        missing.append("inferred_sublocus/locus")
    if missing:
        raise AlleleDefinitionError(
            f"Current prediction header lacks required metadata "
            f"({', '.join(missing)}): {record.protein_id}"
        )
    normalized_sublocus = {
        "mat_Aa": "mat_Aa", "Aa": "mat_Aa", "A-alpha": "mat_Aa",
        "mat_Ab": "mat_Ab", "Ab": "mat_Ab", "A-beta": "mat_Ab",
    }.get(sublocus, "")
    if not normalized_sublocus:
        raise AlleleDefinitionError(
            f"Unsupported prediction sublocus {sublocus!r}: {record.protein_id}"
        )
    hd_type = metadata["hd_type"]
    if hd_type not in {"HD1", "HD2"}:
        raise AlleleDefinitionError(
            f"Unsupported prediction hd_type {hd_type!r}: {record.protein_id}"
        )
    sample = metadata["sample"]
    return ParsedPredictionId(
        sublocus=normalized_sublocus,
        hd_type=hd_type,
        sample=sample,
        strain_token=sample,
        instance="",
        contig=metadata.get("contig", ""),
        work_unit_id=metadata.get("work_unit_id", ""),
        gene_id=metadata.get("gene_id", ""),
    )


def sorted_join(values: Iterable[str]) -> str:
    """Return unique non-empty values in stable numeric-aware order."""
    return ",".join(sorted({value for value in values if value}, key=natural_key))


def canonical_allele(sublocus: str, value: str) -> str:
    """Return a visible Aa*/Ab* allele token from a source-table value."""
    stripped = value.strip()
    if not stripped:
        return ""
    prefix = "Aa" if sublocus == "mat_Aa" else "Ab"
    return stripped if stripped.startswith(prefix) else prefix + stripped


def cluster_pattern(values: Iterable[str]) -> str:
    """Render a deterministic multiset, preserving duplicated components."""
    counts = Counter(value for value in values if value and value != "NOISE")
    return ",".join(
        f"{value}x{counts[value]}" if counts[value] > 1 else value
        for value in sorted(counts, key=natural_key)
    )


def _pattern_counts(row: dict[str, Any]) -> Counter[str]:
    """Expand rendered HD component patterns for subset comparisons."""
    counts: Counter[str] = Counter()
    for hd_type in ("HD1", "HD2"):
        for token in filter(None, str(row[f"{hd_type}_clusters"]).split(",")):
            match = re.fullmatch(r"(.+?)x(\d+)", token)
            cluster, count = (match.group(1), int(match.group(2))) if match else (token, 1)
            counts[f"{hd_type}:{cluster}"] += count
    return counts


def _counter_subset(left: Counter[str], right: Counter[str]) -> bool:
    return all(count <= right[key] for key, count in left.items())


def make_signature(hd1_clusters: Iterable[str], hd2_clusters: Iterable[str]) -> str:
    """Build the canonical multi-gene cluster-multiset signature."""
    return f"HD1:{cluster_pattern(hd1_clusters)}|HD2:{cluster_pattern(hd2_clusters)}"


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
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for line_number, raw in enumerate(raw_rows, start=2):
        if not any(value.strip() for value in raw.values()):
            continue
        locus = SUBLOCUS_NORMALIZATION.get(raw["Sublocus"].strip())
        if locus and locus not in config["inputs"]["subloci"]:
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

        allele = canonical_allele(normalized_sublocus, raw["Allele"])
        reference_strain = raw["Strain"].strip() or "unknown_reference_strain"
        # One curated source row lacks the otherwise consistent leading "Sc".
        # Normalize this obvious strain-token form while keeping the raw source
        # value in reference_cluster_membership.tsv for complete auditability.
        if reference_strain[:1].isdigit():
            normalized_reference_strain = "Sc" + reference_strain
            _add_issue(
                issues, "normalized_reference_strain", False, stripped_header,
                f"{source_path}:{line_number}",
                f"{reference_strain}->{normalized_reference_strain}",
            )
            reference_strain = normalized_reference_strain
        membership = {
            "Protein_header": raw["Protein_header"],
            "Strain": raw["Strain"],
            "original_Sublocus": original_sublocus,
            "normalized_sublocus": normalized_sublocus,
            "Allele": allele,
            "Gene_name": raw["Gene_name"],
            "original_HD_type": original_hd,
            "normalized_hd_type": normalized_hd,
            "Source": raw["Source"],
            "Identifier": raw["Identifier"],
            "Paper": raw["Paper"],
            "Link": raw["Link"],
            "raw_cluster_label": cluster["raw_cluster_label"] if cluster else "",
            "cluster_label": cluster["cluster_label"] if cluster else "",
            "is_noise": str(cluster["is_noise"]).lower() if cluster else "",
            "biological_class": cluster["biological_class"] if cluster else "",
            "join_status": join_status,
            "_cluster": cluster,
            "_class_conflict": class_conflict,
        }
        memberships.append(membership)
        if normalized_sublocus and allele:
            grouped[(normalized_sublocus, allele, reference_strain)].append(membership)

    signatures: list[dict[str, Any]] = []
    for (sublocus, allele, reference_strain), rows in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0], natural_key(item[0][1]), natural_key(item[0][2])
        ),
    ):
        # Dedupe repeated database representations of the same named gene,
        # while retaining two distinct genes that land in the same component
        # cluster as a true multiset count.
        hd_components: dict[str, set[tuple[str, str]]] = {
            "HD1": set(), "HD2": set(),
        }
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
                and row["normalized_hd_type"] in hd_components
            ):
                component_name = (
                    row["Gene_name"].strip() or row["Protein_header"].strip()
                )
                hd_components[row["normalized_hd_type"]].add(
                    (component_name, cluster["cluster_label"])
                )

        hd_clusters = {
            hd: [cluster for _, cluster in sorted(values, key=lambda x: natural_key(x[0]))]
            for hd, values in hd_components.items()
        }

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
        elif (
            (not hd_clusters["HD1"] or not hd_clusters["HD2"])
            and config["allele_assignment"]["require_complete_signature"]
        ):
            consistency = "incomplete_reference_signature"
        else:
            consistency = "consistent"
        signatures.append({
            "sublocus": sublocus,
            "known_allele": allele,
            "reference_strain": reference_strain,
            "HD1_clusters": cluster_pattern(hd_clusters["HD1"]),
            "HD2_clusters": cluster_pattern(hd_clusters["HD2"]),
            "cluster_signature": signature,
            "reference_protein_headers": _pipe_join(
                row["Protein_header"].strip() for row in rows
            ),
            "reference_gene_names": _pipe_join(row["Gene_name"].strip() for row in rows),
            "identifiers": _pipe_join(row["Identifier"].strip() for row in rows),
            "sources": _pipe_join(row["Source"].strip() for row in rows),
            "papers": _pipe_join(row["Paper"].strip() for row in rows),
            "consistency_status": consistency,
            "notes": _pipe_join(statuses),
        })

    # A named allele may have several reference representations. A smaller
    # strain-specific pattern may simply be a partial record of a complete one;
    # accept it as subsumed. Incomparable patterns remain conservatively
    # inconsistent and cannot anchor predictions.
    by_allele: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in signatures:
        if row["consistency_status"] == "consistent":
            by_allele[(row["sublocus"], row["known_allele"])].append(row)
    for key, rows in by_allele.items():
        patterns = {row["cluster_signature"] for row in rows}
        counters = {signature: _pattern_counts(row) for signature, row in (
            (row["cluster_signature"], row) for row in rows
        )}
        maximal = {
            signature for signature, counts in counters.items()
            if not any(
                signature != other
                and _counter_subset(counts, other_counts)
                and counts != other_counts
                for other, other_counts in counters.items()
            )
        }
        if len(maximal) == 1:
            maximal_signature = next(iter(maximal))
            for row in rows:
                if row["cluster_signature"] != maximal_signature:
                    row["consistency_status"] = "subsumed_reference_pattern"
                    row["notes"] = f"subsumed_by={maximal_signature}"
        elif len(patterns) > 1:
            details = _pipe_join(patterns)
            _add_issue(
                issues, "inconsistent_reference_allele_patterns", False,
                source=str(source_path),
                details=f"sublocus={key[0]}; allele={key[1]}; patterns={details}",
            )
            for row in rows:
                row["consistency_status"] = "inconsistent_reference_allele_patterns"
                row["notes"] = f"allele_patterns={details}"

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
        is_reference = str(cluster.get("is_reference", "")).lower() == "true"
        if not is_reference and protein_id not in fasta_ids:
            _add_issue(
                issues, "cluster_prediction_protein_missing_fasta", False,
                protein_id, _pipe_join(config["inputs"]["cluster_assignments"]),
                "prediction-like cluster row is absent from configured FASTAs",
            )

    predictions: list[Prediction] = []
    for record in records:
        try:
            parsed = parse_prediction_record(record)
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
                record.protein_id,
                _pipe_join(config["inputs"]["cluster_assignments"]),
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
            raw_cluster_label=cluster["raw_cluster_label"],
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
            if key not in exact:
                exact[key] = dict(row)
            else:
                exact[key]["reference_protein_headers"] = _pipe_join((
                    exact[key]["reference_protein_headers"],
                    row["reference_protein_headers"],
                ))
        elif row["consistency_status"] == "ambiguous_reference_signature":
            ambiguous[key].append(row)
        if row["consistency_status"] in {"consistent", "ambiguous_reference_signature"}:
            for hd_type in ("HD1", "HD2"):
                for cluster in filter(None, row[f"{hd_type}_clusters"].split(",")):
                    cluster = re.sub(r"x\d+$", "", cluster)
                    cluster_refs[(row["sublocus"], hd_type, cluster)].add(
                        row["known_allele"]
                    )
    return exact, dict(ambiguous), dict(cluster_refs)


def _allocate_novel_ids(
    novel_candidates: dict[str, set[str]],
    reference_signatures: Sequence[dict[str, Any]],
    config: dict[str, Any],
) -> dict[tuple[str, str], str]:
    """Assign deterministic novel IDs without reusing reference allele numbers."""
    reserved: dict[str, set[int]] = {"mat_Aa": set(), "mat_Ab": set()}
    for row in reference_signatures:
        sublocus = row["sublocus"]
        short = "Aa" if sublocus == "mat_Aa" else "Ab"
        match = re.fullmatch(rf"{short}(\d+)", str(row["known_allele"]))
        if match:
            reserved[sublocus].add(int(match.group(1)))

    novel_ids: dict[tuple[str, str], str] = {}
    width = config["allele_assignment"]["novel_number_width"]
    for sublocus in ("mat_Aa", "mat_Ab"):
        prefix = config["allele_assignment"]["novel_prefix"][sublocus]
        number = 1
        for signature in sorted(novel_candidates[sublocus]):
            while number in reserved[sublocus]:
                number += 1
            novel_ids[(sublocus, signature)] = f"{prefix}{number:0{width}d}"
            number += 1
    return novel_ids


def build_prediction_tables(
    predictions: Sequence[Prediction],
    reference_signatures: Sequence[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build protein memberships and assign genomic-instance signatures."""
    exact_refs, ambiguous_refs, cluster_refs = _reference_indexes(reference_signatures)
    groups: dict[tuple[str, str, str], list[Prediction]] = defaultdict(list)
    noisy_subloci = {
        (p.parsed.sample, p.parsed.sublocus) for p in predictions if p.is_noise
    }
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
            "raw_cluster_label": prediction.raw_cluster_label,
            "is_noise": str(prediction.is_noise).lower(),
            "contig": prediction.parsed.contig,
            "work_unit_id": prediction.parsed.work_unit_id,
            "gene_id": prediction.parsed.gene_id,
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
            hd: [
                protein.cluster_label for protein in by_hd[hd]
                if protein.cluster_label and not protein.is_noise
            ]
            for hd in ("HD1", "HD2")
        }
        signature = make_signature(hd_clusters["HD1"], hd_clusters["HD2"])
        noise = (sample, sublocus) in noisy_subloci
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
            consistency = (
                "missing_HD1"
                if config["allele_assignment"]["require_complete_signature"]
                else "single_family_HD2"
            )
        elif missing_hd2:
            consistency = (
                "missing_HD2"
                if config["allele_assignment"]["require_complete_signature"]
                else "single_family_HD1"
            )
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
            "work_unit_ids": _pipe_join(
                protein.parsed.work_unit_id for protein in proteins
            ),
            "n_HD1_proteins": len(by_hd["HD1"]),
            "HD1_protein_ids": _pipe_join(p.record.protein_id for p in by_hd["HD1"]),
            "HD1_gene_ids": _pipe_join(p.parsed.gene_id for p in by_hd["HD1"]),
            "HD1_clusters": cluster_pattern(hd_clusters["HD1"]),
            "n_HD2_proteins": len(by_hd["HD2"]),
            "HD2_protein_ids": _pipe_join(p.record.protein_id for p in by_hd["HD2"]),
            "HD2_gene_ids": _pipe_join(p.parsed.gene_id for p in by_hd["HD2"]),
            "HD2_clusters": cluster_pattern(hd_clusters["HD2"]),
            "cluster_signature": signature,
            "consistency_status": consistency,
            "assigned_allele": assigned,
            "included_for_allele_assignment": "",
            "exclusion_reason": "",
            "assignment_type": assignment_type,
            "matched_reference_signature": matched_signature,
            "matched_reference_proteins": matched_proteins,
            "pattern_support_instances": 0,
            "pattern_support_strains": 0,
            "_group_key": (sample, sublocus, instance),
        })

    novel_ids = _allocate_novel_ids(
        novel_candidates, reference_signatures, config
    )
    for row in instance_rows:
        if row["assignment_type"] == "novel_signature":
            row["assigned_allele"] = novel_ids[
                (row["inferred_sublocus"], row["cluster_signature"])
            ]
        included = bool(row["assigned_allele"])
        row["included_for_allele_assignment"] = str(included).lower()
        row["exclusion_reason"] = "" if included else row["assignment_type"]
    support: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in instance_rows:
        if row["assigned_allele"]:
            support[(row["inferred_sublocus"], row["cluster_signature"])].append(row)
    for row in instance_rows:
        matching = support.get(
            (row["inferred_sublocus"], row["cluster_signature"]), []
        )
        row["pattern_support_instances"] = len(matching)
        row["pattern_support_strains"] = len({item["sample"] for item in matching})
    return memberships, instance_rows


def assign_gene_numbers(
    predictions: Sequence[Prediction],
    instance_rows: Sequence[dict[str, Any]],
    reference_memberships: Sequence[dict[str, Any]],
    issues: list[Issue],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Assign reference-aware, allele-pattern-local HD gene slots.

    Published suffixes such as ``HD1.2`` are positions within a reference
    allele, not universal orthology labels. Different reference-allele clusters
    carrying the same suffix can occur together in recombinant/composite A-beta
    patterns, so a single global cluster-to-slot map is impossible. Exact known
    reference patterns retain every published slot. Novel patterns preserve all
    non-conflicting reference preferences and deterministically relocate only
    colliding or unreferenced components. Numbering is therefore identical for
    every strain carrying the same allele pattern and unique within that
    pattern's HD family.
    """
    assigned_groups = {
        row["_group_key"] for row in instance_rows if row["assigned_allele"]
    }
    instance_by_key = {row["_group_key"]: row for row in instance_rows}
    grouped: dict[tuple[str, str, str, str], list[Prediction]] = defaultdict(list)
    for prediction in predictions:
        group_key = (
            prediction.parsed.sample, prediction.parsed.sublocus,
            prediction.parsed.instance,
        )
        if (group_key in assigned_groups and prediction.cluster_label
                and not prediction.is_noise):
            grouped[(prediction.parsed.sublocus, prediction.parsed.hd_type,
                     prediction.parsed.sample, prediction.parsed.instance)].append(prediction)

    # Node fields: sublocus, allele, signature, HD type, cluster, occurrence.
    Node = tuple[str, str, str, str, str, int]
    protein_node: dict[tuple[str, str], Node] = {}
    node_instances: dict[Node, set[tuple[str, str]]] = defaultdict(set)
    node_strains: dict[Node, set[str]] = defaultdict(set)
    group_nodes: dict[tuple[str, str, str, str], list[Node]] = {}
    pattern_nodes: dict[tuple[str, str, str, str], set[Node]] = defaultdict(set)
    for key, proteins in sorted(grouped.items(), key=lambda item: tuple(natural_key(x) for x in item[0])):
        sublocus, hd_type, sample, instance = key
        instance_row = instance_by_key[(sample, sublocus, instance)]
        assigned_allele = instance_row["assigned_allele"]
        signature = instance_row["cluster_signature"]
        counts: Counter[str] = Counter()
        nodes: list[Node] = []
        ordered = sorted(
            proteins,
            key=lambda p: (
                natural_key(p.cluster_label), natural_key(p.parsed.gene_id),
                natural_key(p.record.protein_id),
            ),
        )
        for protein in ordered:
            counts[protein.cluster_label] += 1
            node = (
                sublocus, assigned_allele, signature, hd_type,
                protein.cluster_label, counts[protein.cluster_label],
            )
            nodes.append(node)
            protein_node[(protein.record.protein_id, protein.record.source_fasta)] = node
            node_instances[node].add((sample, instance))
            node_strains[node].add(sample)
            pattern_nodes[(sublocus, assigned_allele, signature, hd_type)].add(node)
        group_nodes[key] = nodes

    # Derive biological slot anchors from curated reference names. Explicit
    # suffixes have priority. Unsuffixed reference genes anchor slot 1 only when
    # they are the sole named member of that allele and HD family (the normal
    # A-alpha case). This avoids misreading the legacy unsuffixed V6 record.
    valid_references = [
        row for row in reference_memberships
        if row.get("join_status") == "joined"
        and row.get("cluster_label")
        and str(row.get("is_noise", "")).lower() == "false"
        and row.get("normalized_sublocus")
        and row.get("normalized_hd_type")
    ]
    reference_family_genes: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in valid_references:
        family = (row["normalized_sublocus"], row["Allele"], row["normalized_hd_type"])
        reference_family_genes[family].add(
            row.get("Gene_name", "").strip() or row.get("Protein_header", "").strip()
        )

    anchor_candidates: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    slot_pattern = re.compile(r"(?:^|_)(HD[12])(?:[.-](\d+))?(?=_ref(?:_|$))")
    for row in valid_references:
        header = row.get("Protein_header", "").strip()
        match = slot_pattern.search(header)
        explicit_slot = None
        if match and match.group(1) == row["normalized_hd_type"] and match.group(2):
            explicit_slot = int(match.group(2))
        family = (row["normalized_sublocus"], row["Allele"], row["normalized_hd_type"])
        implicit_singleton = len(reference_family_genes[family]) == 1
        if explicit_slot is None and not implicit_singleton:
            continue
        key = (
            row["normalized_sublocus"], row["normalized_hd_type"],
            row["cluster_label"],
        )
        anchor_candidates[key].append({
            "slot": explicit_slot if explicit_slot is not None else 1,
            "anchor_type": "explicit_suffix" if explicit_slot is not None else "singleton_family",
            "gene_name": row.get("Gene_name", "").strip(),
            "protein_header": header,
        })

    anchors: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, candidates in sorted(anchor_candidates.items()):
        slots = {candidate["slot"] for candidate in candidates}
        if len(slots) != 1:
            _add_issue(
                issues, "reference_gene_slot_conflict", True,
                source="sources.tsv",
                details=(
                    f"sublocus={key[0]}; hd_type={key[1]}; cluster={key[2]}; "
                    f"slots={','.join(map(str, sorted(slots)))}; "
                    f"headers={_pipe_join(c['protein_header'] for c in candidates)}"
                ),
            )
            continue
        anchors[key] = {
            "slot": next(iter(slots)),
            "anchor_type": _pipe_join(c["anchor_type"] for c in candidates),
            "gene_names": _pipe_join(c["gene_name"] for c in candidates),
            "protein_headers": _pipe_join(c["protein_header"] for c in candidates),
        }

    colors: dict[Node, int] = {}
    slot_sources: dict[Node, str] = {}
    for partition, node_set in sorted(
        pattern_nodes.items(),
        key=lambda item: tuple(natural_key(str(value)) for value in item[0]),
    ):
        sublocus, assigned_allele, signature, hd_type = partition
        nodes = sorted(node_set, key=lambda node: (natural_key(node[4]), node[5]))
        preferred: dict[int, list[Node]] = defaultdict(list)
        for node in nodes:
            # Only the first occurrence can inherit a cluster-level preference;
            # repeated copies of one cluster remain separate numbered genes.
            anchor = anchors.get((sublocus, hd_type, node[4])) if node[5] == 1 else None
            if anchor:
                preferred[anchor["slot"]].append(node)

        is_known = any(
            row["assigned_allele"] == assigned_allele
            and row["cluster_signature"] == signature
            and row["assignment_type"] == "known_reference_match"
            for row in instance_rows
        )
        occupied: set[int] = set()
        displaced: set[Node] = set()
        for slot, candidates in sorted(preferred.items()):
            ordered_candidates = sorted(
                candidates,
                key=lambda node: (
                    -len(node_instances[node]), natural_key(node[4]), node[5]
                ),
            )
            winner = ordered_candidates[0]
            colors[winner] = slot
            slot_sources[winner] = "reference"
            occupied.add(slot)
            if len(ordered_candidates) > 1:
                displaced.update(ordered_candidates[1:])
                _add_issue(
                    issues, "reference_gene_slot_preference_collision", is_known,
                    source="sources.tsv",
                    details=(
                        f"sublocus={sublocus}; allele={assigned_allele}; "
                        f"hd_type={hd_type}; slot={slot}; "
                        f"kept_cluster={winner[4]}; displaced_clusters="
                        f"{','.join(node[4] for node in ordered_candidates[1:])}"
                    ),
                )

        # Resolve displaced preferences before entirely unreferenced components,
        # then assign the smallest free slot in deterministic cluster order.
        order = sorted(
            (node for node in nodes if node not in colors),
            key=lambda node: (
                0 if node in displaced else 1,
                anchors.get((sublocus, hd_type, node[4]), {}).get("slot", 10**9),
                natural_key(node[4]), node[5],
            ),
        )
        for node in order:
            slot = 1
            while slot in occupied:
                slot += 1
            colors[node] = slot
            slot_sources[node] = (
                "reference_preference_displaced"
                if node in displaced else "allele_pattern"
            )
            occupied.add(slot)

    result: dict[tuple[str, str], dict[str, Any]] = {}
    for protein_key, node in protein_node.items():
        slot = colors[node]
        result[protein_key] = {
            "cluster_occurrence": node[5],
            "gene_slot": slot,
            "numbered_hd_gene": f"{node[3]}-{slot}",
        }

    for row in instance_rows:
        key3 = row["_group_key"]
        for hd_type in ("HD1", "HD2"):
            nodes = group_nodes.get((row["inferred_sublocus"], hd_type, key3[0], key3[2]), [])
            labels = [f"{hd_type}-{colors[node]}" for node in nodes]
            row[f"{hd_type}_numbered_genes"] = cluster_pattern(labels)

    rows = []
    for node in sorted(
        colors,
        key=lambda value: (
            value[0], natural_key(value[1]), value[3], colors[value],
            natural_key(value[4]), value[5],
        ),
    ):
        anchor = anchors.get((node[0], node[3], node[4])) if node[5] == 1 else None
        rows.append({
            "sublocus": node[0], "assigned_allele": node[1],
            "cluster_signature": node[2], "hd_type": node[3],
            "cluster_label": node[4], "cluster_occurrence": node[5],
            "gene_slot": colors[node],
            "numbered_hd_gene": f"{node[3]}-{colors[node]}",
            "slot_source": slot_sources[node],
            "reference_anchor_type": anchor["anchor_type"] if anchor else "",
            "reference_gene_names": anchor["gene_names"] if anchor else "",
            "reference_protein_headers": anchor["protein_headers"] if anchor else "",
            "supporting_instances": len(node_instances[node]),
            "supporting_strains": len(node_strains[node]),
            "strains": _pipe_join(node_strains[node]),
        })
    return result, rows


def replace_allele_token(
    protein_id: str, sublocus: str, assigned_allele: str
) -> str:
    """Replace only the initial Aax/Abx token for an assigned protein."""
    if not assigned_allele:
        return protein_id
    short = "Aa" if sublocus == "mat_Aa" else "Ab"
    expected = short + "x"
    token = assigned_allele if assigned_allele.startswith(short) else short + assigned_allele
    # Current production IDs are stable accession-derived IDs and carry allele
    # metadata in their descriptions. They must not be rewritten. Legacy IDs
    # explicitly beginning Aax_/Abx_ retain the historical renaming behaviour.
    if not protein_id.startswith(expected + "_"):
        return protein_id
    return token + protein_id[len(expected):]


def replace_hd_gene_token(protein_id: str, hd_type: str, numbered_hd_gene: str) -> str:
    """Replace the first exact HD-family token with its stable numbered label."""
    if not numbered_hd_gene:
        return protein_id
    return re.sub(rf"(?<=_){re.escape(hd_type)}(?=_)", numbered_hd_gene,
                  protein_id, count=1)


def build_assignments(
    predictions: Sequence[Prediction],
    instance_rows: Sequence[dict[str, Any]],
    gene_numbers: dict[tuple[str, str], dict[str, Any]],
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
        number = gene_numbers.get(
            (prediction.record.protein_id, prediction.record.source_fasta), {}
        )
        renamed = replace_hd_gene_token(
            renamed, prediction.parsed.hd_type, number.get("numbered_hd_gene", "")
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
            "cluster_occurrence": number.get("cluster_occurrence", ""),
            "gene_slot": number.get("gene_slot", ""),
            "numbered_hd_gene": number.get("numbered_hd_gene", ""),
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
        row["_strain_set"].add(instance["sample"])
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


def build_alerts(instance_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create a concise, sublocus-scoped review queue."""
    alerts: list[dict[str, Any]] = []
    for row in instance_rows:
        protein_ids = _pipe_join((
            row["HD1_protein_ids"], row["HD2_protein_ids"]
        ))
        assignment_type = row["assignment_type"]
        if assignment_type == "unresolved_noise":
            alerts.append({
                "sample": row["sample"],
                "inferred_sublocus": row["inferred_sublocus"],
                "alert_type": "noise_present",
                "action": "excluded_this_sublocus_only",
                "protein_ids": protein_ids,
                "cluster_signature": row["cluster_signature"],
                "details": (
                    "At least one protein in this sample's sublocus is HDBSCAN noise; "
                    "all its instances are excluded. The other "
                    "sublocus of this sample remains independently eligible."
                ),
            })
        elif assignment_type in {
            "unresolved", "unresolved_incomplete", "ambiguous_reference_signature"
        }:
            alerts.append({
                "sample": row["sample"],
                "inferred_sublocus": row["inferred_sublocus"],
                "alert_type": assignment_type,
                "action": "excluded_from_allele_assignment",
                "protein_ids": protein_ids,
                "cluster_signature": row["cluster_signature"],
                "details": f"consistency_status={row['consistency_status']}",
            })
        elif row["consistency_status"].startswith("single_family_"):
            alerts.append({
                "sample": row["sample"],
                "inferred_sublocus": row["inferred_sublocus"],
                "alert_type": row["consistency_status"],
                "action": "retained_as_valid_pattern",
                "protein_ids": protein_ids,
                "cluster_signature": row["cluster_signature"],
                "details": (
                    "Single-family patterns are permitted; this includes the "
                    "biologically expected Aa1 HD2-only pattern."
                ),
            })
        if "|" in row["work_unit_ids"]:
            alerts.append({
                "sample": row["sample"],
                "inferred_sublocus": row["inferred_sublocus"],
                "alert_type": "multiple_work_units",
                "action": "review_locus_assembly",
                "protein_ids": protein_ids,
                "cluster_signature": row["cluster_signature"],
                "details": f"work_unit_ids={row['work_unit_ids']}",
            })
    return sorted(
        alerts,
        key=lambda row: (
            natural_key(row["sample"]), row["inferred_sublocus"],
            row["alert_type"],
        ),
    )


def build_support(instance_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize independent sample support for every assigned pattern."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in instance_rows:
        if row["assigned_allele"]:
            grouped[(
                row["inferred_sublocus"], row["assigned_allele"],
                row["cluster_signature"],
            )].append(row)
    output: list[dict[str, Any]] = []
    for (sublocus, allele, signature), rows in grouped.items():
        output.append({
            "sublocus": sublocus,
            "assigned_allele": allele,
            "assignment_type": _pipe_join(row["assignment_type"] for row in rows),
            "cluster_signature": signature,
            "supporting_instances": len(rows),
            "supporting_strains": len({row["sample"] for row in rows}),
            "strains": _pipe_join(row["sample"] for row in rows),
        })
    return sorted(
        output,
        key=lambda row: (
            row["sublocus"], -int(row["supporting_strains"]),
            natural_key(row["assigned_allele"]),
        ),
    )


def build_allele_gene_patterns(
    assignments: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collapse protein assignments into allele gene boxes and shared-cluster edges."""
    grouped: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for row in assignments:
        if not row["assigned_allele"] or not row["numbered_hd_gene"]:
            continue
        key = (
            row["inferred_sublocus"], row["assigned_allele"], row["hd_type"],
            row["numbered_hd_gene"], int(row["gene_slot"]), row["cluster_label"],
            int(row["cluster_occurrence"]),
        )
        grouped[key].add(row["sample"])
    patterns = [
        {
            "sublocus": key[0], "assigned_allele": key[1], "hd_type": key[2],
            "numbered_hd_gene": key[3], "gene_slot": key[4],
            "cluster_label": key[5], "cluster_occurrence": key[6],
            "supporting_strains": len(strains),
        }
        for key, strains in grouped.items()
    ]
    patterns.sort(key=lambda row: (
        row["sublocus"], natural_key(row["assigned_allele"]), row["hd_type"],
        int(row["gene_slot"]), natural_key(row["cluster_label"]),
        int(row["cluster_occurrence"]),
    ))
    by_cluster: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in patterns:
        by_cluster[(row["sublocus"], row["hd_type"], row["cluster_label"])].append(row)
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for (sublocus, hd_type, cluster), rows in sorted(by_cluster.items()):
        for left, right in itertools.combinations(rows, 2):
            if left["assigned_allele"] == right["assigned_allele"]:
                continue
            pair = sorted(
                [(left["assigned_allele"], left["numbered_hd_gene"]),
                 (right["assigned_allele"], right["numbered_hd_gene"])],
                key=lambda value: (natural_key(value[0]), natural_key(value[1])),
            )
            identity = (sublocus, hd_type, cluster, *pair[0], *pair[1])
            if identity in seen:
                continue
            seen.add(identity)
            edges.append({
                "sublocus": sublocus, "hd_type": hd_type, "cluster_label": cluster,
                "allele_a": pair[0][0], "gene_a": pair[0][1],
                "allele_b": pair[1][0], "gene_b": pair[1][1],
            })
    return patterns, edges


def _allele_components(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, set[str]]]:
    """Return typed cluster sets for each allele pattern."""
    components: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"HD1": set(), "HD2": set()}
    )
    for row in rows:
        components[row["assigned_allele"]][row["hd_type"]].add(row["cluster_label"])
    return dict(components)


def _set_jaccard(left: set[str], right: set[str]) -> float | None:
    """Jaccard similarity; jointly absent families do not influence the mean."""
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def _balanced_jaccard(
    left: dict[str, set[str]], right: dict[str, set[str]],
) -> float:
    """Give HD1 and HD2 equal influence whenever each family is observable."""
    values = [
        value
        for hd_type in ("HD1", "HD2")
        if (value := _set_jaccard(left[hd_type], right[hd_type])) is not None
    ]
    return sum(values) / len(values) if values else 1.0


def _circular_allele_order(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Globally order patterns with a Christofides cycle on Jaccard distance."""
    import networkx as nx

    components = _allele_components(rows)
    alleles = sorted(components, key=natural_key)
    if len(alleles) <= 2:
        return alleles
    graph = nx.Graph()
    graph.add_nodes_from(alleles)
    for left, right in itertools.combinations(alleles, 2):
        similarity = _balanced_jaccard(components[left], components[right])
        graph.add_edge(left, right, weight=1.0 - similarity)
    route = nx.approximation.traveling_salesman_problem(
        graph, cycle=True, method=nx.approximation.christofides, weight="weight"
    )
    if route and route[-1] == route[0]:
        route = route[:-1]
    if len(route) != len(alleles) or set(route) != set(alleles):
        raise AlleleDefinitionError("Christofides ordering did not return one visit per allele")

    preferred = next(
        (allele for allele in ("Aa1", "Ab1") if allele in components),
        min(route, key=natural_key),
    )
    pivot = route.index(preferred)
    route = route[pivot:] + route[:pivot]
    reverse = [route[0], *reversed(route[1:])]
    if natural_key(reverse[1]) < natural_key(route[1]):
        route = reverse
    return route


def _save_pattern_figure(
    figure: Any, output_dir: Path, stem: str, formats: Sequence[str],
) -> None:
    for extension in formats:
        path = output_path(output_dir, f"{stem}.{extension}")
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300, bbox_inches="tight")


def _pattern_statistics(
    rows: Sequence[dict[str, Any]], assignments: Sequence[dict[str, Any]],
    support_rows: Sequence[dict[str, Any]], sublocus: str,
) -> tuple[
    list[dict[str, Any]], dict[str, int], dict[str, dict[str, set[str]]], list[str],
]:
    locus_rows = [row for row in rows if row["sublocus"] == sublocus]
    components = _allele_components(locus_rows)
    order = _circular_allele_order(locus_rows)
    support = {
        row["assigned_allele"]: int(row["supporting_strains"])
        for row in support_rows if row["sublocus"] == sublocus
    }
    allele_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
    strain_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in assignments:
        if row["inferred_sublocus"] != sublocus or not row["assigned_allele"]:
            continue
        key = (row["hd_type"], row["cluster_label"])
        allele_sets[key].add(row["assigned_allele"])
        strain_sets[key].add(row["sample"])
    prevalence = [
        {
            "hd_type": key[0], "cluster_label": key[1],
            "alleles": allele_sets[key], "strains": strain_sets[key],
            "allele_count": len(allele_sets[key]), "strain_count": len(strain_sets[key]),
        }
        for key in sorted(allele_sets, key=lambda value: (value[0], natural_key(value[1])))
    ]
    return prevalence, support, components, order


def _render_cluster_prevalence(
    prevalence: Sequence[dict[str, Any]], allele_count: int, strain_count: int,
    sublocus: str, output_dir: Path, formats: Sequence[str],
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"HD1": "#3B82F6", "HD2": "#F97316"}
    ordered = sorted(
        prevalence,
        key=lambda row: (
            row["hd_type"], int(row["allele_count"]), int(row["strain_count"]),
            natural_key(row["cluster_label"]),
        ),
    )
    height = max(5.0, 0.34 * len(ordered) + 2.5)
    figure, axes = plt.subplots(1, 2, figsize=(13, height), sharey=True,
                               constrained_layout=True)
    y = np.arange(len(ordered))
    labels = [row["cluster_label"] for row in ordered]
    for axis, field, denominator, title in (
        (axes[0], "allele_count", allele_count, "Allele-pattern breadth"),
        (axes[1], "strain_count", strain_count, "Strain prevalence"),
    ):
        values = [int(row[field]) for row in ordered]
        for index, (row, value) in enumerate(zip(ordered, values)):
            color = colors[row["hd_type"]]
            axis.hlines(index, 0, value, color=color, linewidth=2.3)
            axis.scatter(value, index, s=55, color=color, edgecolor="#111827",
                         linewidth=.65, zorder=3)
            axis.text(value + max(denominator * .012, .25), index,
                      f"{value} ({100 * value / max(1, denominator):.1f}%)",
                      va="center", fontsize=7)
        observed_maximum = max(values, default=1)
        axis.set_xlim(0, max(1, observed_maximum) * 1.28)
        axis.set_xlabel(f"Count (denominator n={denominator})")
        axis.set_title(title, fontweight="bold")
        axis.grid(axis="x", alpha=.20)
    axes[0].set_yticks(y, labels, fontsize=8)
    locus_title = "A beta" if sublocus == "mat_Ab" else "A alpha"
    figure.suptitle(
        f"{locus_title} HD-cluster prevalence (n={len(ordered)} clusters)",
        fontsize=14, fontweight="bold",
    )
    _save_pattern_figure(
        figure, output_dir,
        f"{sublocus.replace('_', '')}_cluster_prevalence", formats,
    )
    plt.close(figure)


def _render_jaccard_heatmap(
    components: dict[str, dict[str, set[str]]], order: Sequence[str],
    sublocus: str, output_dir: Path, formats: Sequence[str],
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.asarray([
        [_balanced_jaccard(components[left], components[right]) for right in order]
        for left in order
    ], dtype=float)
    size = min(18.0, max(8.0, 5.0 + .22 * len(order)))
    figure, axis = plt.subplots(figsize=(size, size), constrained_layout=True)
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", interpolation="none")
    axis.set_xticks(range(len(order)), order, rotation=90, fontsize=max(5, 9-len(order)/16))
    axis.set_yticks(range(len(order)), order, fontsize=max(5, 9-len(order)/16))
    axis.set_xlabel("Allele pattern (Christofides order)")
    axis.set_ylabel("Allele pattern (Christofides order)")
    locus_title = "A beta" if sublocus == "mat_Ab" else "A alpha"
    pair_count = len(order) * (len(order) - 1) // 2
    axis.set_title(
        f"{locus_title} HD1/HD2-balanced Jaccard similarity\n"
        f"n={len(order)} allele patterns; n={pair_count} unique pairs",
        fontsize=13, fontweight="bold",
    )
    colorbar = figure.colorbar(image, ax=axis, shrink=.82)
    colorbar.set_label("Balanced Jaccard similarity")
    _save_pattern_figure(
        figure, output_dir,
        f"{sublocus.replace('_', '')}_balanced_jaccard_heatmap", formats,
    )
    plt.close(figure)


def _render_bipartite_pattern_graph(
    prevalence: Sequence[dict[str, Any]], support: dict[str, int],
    components: dict[str, dict[str, set[str]]], order: Sequence[str],
    sublocus: str, output_dir: Path, formats: Sequence[str],
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"HD1": "#3B82F6", "HD2": "#F97316"}
    cluster_rows = sorted(
        prevalence,
        key=lambda row: (row["hd_type"], -int(row["allele_count"]),
                         natural_key(row["cluster_label"])),
    )
    height = min(24.0, max(12.0, .31 * max(len(order), len(cluster_rows)) + 3.0))
    figure, axis = plt.subplots(figsize=(15, height), constrained_layout=True)
    axis.axis("off")
    allele_y = {allele: value for allele, value in zip(order, np.linspace(1, 0, len(order)))}
    hd_rows = {
        hd: [row for row in cluster_rows if row["hd_type"] == hd]
        for hd in ("HD1", "HD2")
    }
    cluster_y: dict[tuple[str, str], float] = {}
    for hd_type in ("HD1", "HD2"):
        values = np.linspace(1, 0, max(1, len(hd_rows[hd_type])))
        for row, value in zip(hd_rows[hd_type], values):
            cluster_y[(hd_type, row["cluster_label"])] = float(value)
    x_by_hd = {"HD1": 1.0, "HD2": 2.0}
    for allele in order:
        for hd_type in ("HD1", "HD2"):
            for cluster in components[allele][hd_type]:
                axis.plot(
                    [0.0, x_by_hd[hd_type]],
                    [allele_y[allele], cluster_y[(hd_type, cluster)]],
                    color=colors[hd_type], linewidth=.7, alpha=.22, zorder=1,
                )
    allele_sizes = [35 + 10 * math.sqrt(max(1, support.get(allele, 1))) for allele in order]
    axis.scatter([0.0] * len(order), [allele_y[a] for a in order], s=allele_sizes,
                 color="#374151", edgecolor="#111827", linewidth=.5, zorder=3)
    for allele in order:
        axis.text(-.035, allele_y[allele], allele, ha="right", va="center", fontsize=6.2)
    for row in cluster_rows:
        hd_type = row["hd_type"]
        x = x_by_hd[hd_type]
        y = cluster_y[(hd_type, row["cluster_label"])]
        size = 50 + 15 * math.sqrt(max(1, int(row["allele_count"])))
        axis.scatter(x, y, s=size, color=colors[hd_type], edgecolor="#111827",
                     linewidth=.6, zorder=3)
        axis.text(x + .035, y, row["cluster_label"], ha="left", va="center", fontsize=7)
    axis.text(0.0, 1.035, "Allele patterns", ha="center", fontweight="bold")
    axis.text(1.0, 1.035, "HD1 clusters", ha="center", fontweight="bold", color=colors["HD1"])
    axis.text(2.0, 1.035, "HD2 clusters", ha="center", fontweight="bold", color=colors["HD2"])
    axis.set_xlim(-.35, 2.42)
    axis.set_ylim(-.035, 1.075)
    locus_title = "A beta" if sublocus == "mat_Ab" else "A alpha"
    incidence_count = sum(len(values[hd]) for values in components.values() for hd in ("HD1", "HD2"))
    axis.set_title(
        f"{locus_title} allele–cluster incidence graph\n"
        f"n={len(order)} allele patterns; n={len(cluster_rows)} clusters; "
        f"n={incidence_count} incidences",
        fontsize=14, fontweight="bold", pad=18,
    )
    _save_pattern_figure(
        figure, output_dir,
        f"{sublocus.replace('_', '')}_allele_cluster_bipartite", formats,
    )
    plt.close(figure)


def _render_cluster_ego_subgraphs(
    prevalence: Sequence[dict[str, Any]], support: dict[str, int],
    sublocus: str, output_dir: Path, formats: Sequence[str], top_n: int,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"HD1": "#3B82F6", "HD2": "#F97316"}
    selected = sorted(
        prevalence,
        key=lambda row: (-int(row["allele_count"]), -int(row["strain_count"]),
                         row["hd_type"], natural_key(row["cluster_label"])),
    )[:top_n]
    columns = 2
    rows_count = max(1, math.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows_count, columns, figsize=(14, 6.5 * rows_count),
                               constrained_layout=True, squeeze=False)
    for axis in axes.flat:
        axis.set_aspect("equal")
        axis.axis("off")
    for axis, row in zip(axes.flat, selected):
        alleles = sorted(row["alleles"], key=natural_key)
        angles = np.linspace(math.pi / 2, math.pi / 2 - 2 * math.pi,
                             len(alleles), endpoint=False)
        color = colors[row["hd_type"]]
        for allele, angle in zip(alleles, angles):
            x, y = math.cos(angle), math.sin(angle)
            axis.plot([0, x], [0, y], color=color, linewidth=1.5, zorder=1)
            size = 45 + 12 * math.sqrt(max(1, support.get(allele, 1)))
            axis.scatter(x, y, s=size, color="#F9FAFB", edgecolor=color,
                         linewidth=1.3, zorder=3)
            axis.text(1.10 * x, 1.10 * y, allele, ha="center", va="center", fontsize=7)
        axis.scatter(0, 0, s=600, color=color, edgecolor="#111827", linewidth=1.0, zorder=4)
        centre_label = re.sub(r"(H[12])", r"\1\n", row["cluster_label"], count=1)
        axis.text(0, 0, centre_label, color="white", ha="center", va="center",
                  fontsize=6.5, fontweight="bold", zorder=5)
        axis.set_xlim(-1.34, 1.34)
        axis.set_ylim(-1.34, 1.34)
        axis.set_title(
            f"{row['cluster_label']} ({row['hd_type']})\n"
            f"n={row['allele_count']} allele patterns; n={row['strain_count']} strains",
            fontsize=11, fontweight="bold",
        )
    for axis in list(axes.flat)[len(selected):]:
        axis.set_visible(False)
    locus_title = "A beta" if sublocus == "mat_Ab" else "A alpha"
    figure.suptitle(
        f"{locus_title} most widely reused HD-cluster ego subgraphs "
        f"(top n={len(selected)})",
        fontsize=15, fontweight="bold",
    )
    _save_pattern_figure(
        figure, output_dir,
        f"{sublocus.replace('_', '')}_cluster_ego_subgraphs", formats,
    )
    plt.close(figure)


def render_pattern_companion_plots(
    pattern_rows: Sequence[dict[str, Any]], assignments: Sequence[dict[str, Any]],
    support_rows: Sequence[dict[str, Any]], output_dir: Path,
    formats: Sequence[str], config: dict[str, Any],
) -> None:
    """Render prevalence, Jaccard, bipartite, and cluster-ego diagnostics."""
    if not config["pattern_companion_plots"]["enabled"]:
        return
    import matplotlib
    matplotlib.use("Agg")

    for sublocus in config["pattern_companion_plots"]["subloci"]:
        if sublocus not in config["inputs"]["subloci"]:
            continue
        prevalence, support, components, order = _pattern_statistics(
            pattern_rows, assignments, support_rows, sublocus
        )
        locus_assignments = [
            row for row in assignments
            if row["inferred_sublocus"] == sublocus and row["assigned_allele"]
        ]
        strain_count = len({row["sample"] for row in locus_assignments})
        _render_cluster_prevalence(
            prevalence, len(order), strain_count, sublocus, output_dir, formats
        )
        _render_jaccard_heatmap(components, order, sublocus, output_dir, formats)
        _render_bipartite_pattern_graph(
            prevalence, support, components, order, sublocus, output_dir, formats
        )
        _render_cluster_ego_subgraphs(
            prevalence, support, sublocus, output_dir, formats,
            int(config["pattern_companion_plots"]["ego_top_n"]),
        )


def render_support_plot(
    support_rows: Sequence[dict[str, Any]], output_dir: Path,
    formats: Sequence[str], subloci: Sequence[str] = ("mat_Aa", "mat_Ab"),
) -> None:
    """Render publication-ready support bars separately for Aa and Ab."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("mat_Aa", "A alpha allele patterns", "#2563EB", "#93C5FD"),
        ("mat_Ab", "A beta allele patterns", "#C2410C", "#FDBA74"),
    ]
    for sublocus, title, known_color, novel_color in panels:
        if sublocus not in subloci:
            continue
        rows = [row for row in support_rows if row["sublocus"] == sublocus]
        figure, axis = plt.subplots(
            figsize=(8, max(4.0, 0.35 * len(rows) + 2.2)), constrained_layout=True,
        )
        rows = sorted(
            rows,
            key=lambda row: (
                int(row["supporting_strains"]), natural_key(row["assigned_allele"])
            ),
        )
        labels = [row["assigned_allele"] for row in rows]
        values = [int(row["supporting_strains"]) for row in rows]
        positions = list(range(len(rows)))
        colors = [
            known_color if row["assignment_type"] == "known_reference_match"
            else novel_color
            for row in rows
        ]
        axis.barh(positions, values, color=colors, alpha=0.92, edgecolor="white")
        axis.set_yticks(positions, labels=labels)
        axis.set_title(
            title + "\nDark = known; light = provisional", fontweight="bold"
        )
        axis.set_xlabel("Supporting unique strains")
        axis.grid(axis="x", color="#D1D5DB", linewidth=0.7, alpha=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        if values:
            axis.set_xlim(0, max(values) * 1.15 + 0.5)
            for position, value in zip(positions, values):
                axis.text(value + 0.12, position, str(value), va="center", fontsize=9)
        else:
            axis.text(
                0.5, 0.5, "No eligible allele patterns", ha="center", va="center",
                transform=axis.transAxes, color="#6B7280",
            )
            axis.set_yticks([])
        for extension in formats:
            path = output_path(output_dir, f"{sublocus.replace('_', '')}_allele_support.{extension}")
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, dpi=300)
        plt.close(figure)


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
    existing = [output_path(output_dir, name) for name in OUTPUT_FILENAMES
                if output_path(output_dir, name).exists()]
    if config["execution"]["resume"]:
        summary_path = output_path(output_dir, "run_summary.json")
        resolved_path = output_path(output_dir, "run_config.resolved.yaml")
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
            "excluded_proteins.tsv",
            "reference_cluster_membership.tsv",
            "reference_allele_signatures.tsv",
            "cluster_id_mapping.tsv",
            "gene_cluster_membership.tsv",
            "gene_cluster_consistency.tsv",
            "allele_assignment_alerts.tsv",
            "allele_support.tsv",
            "allele_catalog.tsv",
            "allele_assignment.tsv",
            "gene_numbering.tsv",
            "allele_gene_patterns.tsv",
            "shared_cluster_edges.tsv",
            "validation_issues.tsv",
            "run_summary.json",
            "run_config.resolved.yaml",
        }
        required.update(
            f"{locus.replace('_', '')}_allele_support.{extension}"
            for locus in config["inputs"]["subloci"]
            for extension in config["output"]["plot_formats"]
        )
        required.update(f"{locus.replace('_', '')}_sublocus_assignments.tsv"
                        for locus in config["inputs"]["subloci"])
        if config["pattern_plot"]["enabled"]:
            required.update(
                f"{locus.replace('_', '')}_cluster_sharing_circle.{extension}"
                for locus in config["pattern_plot"]["subloci"]
                if locus in config["inputs"]["subloci"]
                for extension in config["output"]["plot_formats"]
            )
        if config["pattern_companion_plots"]["enabled"]:
            required.update(
                f"{locus.replace('_', '')}_{plot}.{extension}"
                for locus in config["pattern_companion_plots"]["subloci"]
                if locus in config["inputs"]["subloci"]
                for plot in (
                    "cluster_prevalence", "balanced_jaccard_heatmap",
                    "allele_cluster_bipartite", "cluster_ego_subgraphs",
                )
                for extension in config["output"]["plot_formats"]
            )
        if config["output"]["write_combined_fasta"]:
            required.add("allele_assigned_all.faa")
        if config["output"]["write_sublocus_fastas"]:
            required.update(f"{locus.replace('_', '')}_allele_assigned.faa"
                            for locus in config["inputs"]["subloci"])
        if config["distance_qc"]["enabled"]:
            required.update({"allele_distance_proteins.tsv", "allele_centroid_distances.tsv", "allele_centroids.tsv",
                             "allele_distance_summary.tsv", "allele_distance_provenance.json"})
            required.update(
                f"{locus.replace('_', '')}_{hd}_{kind}.{ext}"
                for locus in config["inputs"]["subloci"] for hd in ("HD1", "HD2")
                for kind in ("allele_distances", "centroid_distances")
                for ext in config["output"]["plot_formats"])
        missing = sorted(name for name in required if not output_path(output_dir, name).is_file())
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
    assignment_by_record = {
        (row["original_protein_id"], row["source_fasta"]): row
        for row in assignments if row["assigned_allele"]
    }
    lines: list[str] = []
    for prediction in predictions:
        if sublocus and prediction.parsed.sublocus != sublocus:
            continue
        record = prediction.record
        if (record.protein_id, record.source_fasta) not in assignment_by_record:
            continue
        assignment = assignment_by_record[(record.protein_id, record.source_fasta)]
        renamed = assignment["renamed_protein_id"]
        description = record.header[len(record.protein_id):]
        metadata = (
            f" assigned_allele={assignment['assigned_allele']}"
            f" hd_gene={assignment['numbered_hd_gene']}"
            f" embedding_cluster={assignment['cluster_label']}"
        )
        lines.append(">" + renamed + description + metadata)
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
        "reference_anchored_Aa_alleles": len({
            row["known_allele"] for row in reference_signatures
            if row["sublocus"] == "mat_Aa"
            and row["consistency_status"] == "consistent"
        }),
        "reference_anchored_Ab_alleles": len({
            row["known_allele"] for row in reference_signatures
            if row["sublocus"] == "mat_Ab"
            and row["consistency_status"] == "consistent"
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
        "assigned_Aa_subloci": sum(
            row["inferred_sublocus"] == "mat_Aa" and bool(row["assigned_allele"])
            for row in instance_rows
        ),
        "assigned_Ab_subloci": sum(
            row["inferred_sublocus"] == "mat_Ab" and bool(row["assigned_allele"])
            for row in instance_rows
        ),
        "excluded_Aa_subloci": sum(
            row["inferred_sublocus"] == "mat_Aa" and not row["assigned_allele"]
            for row in instance_rows
        ),
        "excluded_Ab_subloci": sum(
            row["inferred_sublocus"] == "mat_Ab" and not row["assigned_allele"]
            for row in instance_rows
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
    cluster_rows, cluster_by_id, cluster_mapping = load_clusters(
        [Path(path) for path in config["inputs"]["cluster_assignments"]], config
    )
    reference_memberships, reference_signatures = build_reference_tables(
        Path(config["inputs"]["sources"]), cluster_by_id, config, issues
    )
    records = load_fastas(config["inputs"]["fastas"])
    selected_records = []
    for record in records:
        try:
            locus = parse_prediction_record(record).sublocus
        except AlleleDefinitionError:
            selected_records.append(record)  # Preserve normal blocking validation.
        else:
            if locus in config["inputs"]["subloci"]:
                selected_records.append(record)
    omitted_records = len(records) - len(selected_records)
    excluded_ids = set(config['inputs']['exclude_protein_ids'])
    available_ids = {record.protein_id for record in selected_records}
    if excluded_ids - available_ids:
        raise AlleleDefinitionError('Configured exclusions not found in selected FASTAs: ' +
                                    ', '.join(sorted(excluded_ids - available_ids)))
    excluded_records = [record for record in selected_records if record.protein_id in excluded_ids]
    records = [record for record in selected_records if record.protein_id not in excluded_ids]
    predictions = join_predictions(
        records, [row for row in cluster_rows if row['protein_id'] not in excluded_ids],
        cluster_by_id, config, issues
    )
    memberships, instance_rows = build_prediction_tables(
        predictions, reference_signatures, config
    )
    gene_numbers, gene_numbering_rows = assign_gene_numbers(
        predictions, instance_rows, reference_memberships, issues
    )
    for row in memberships:
        number = gene_numbers.get((row["protein_id"], row["source_fasta"]), {})
        row.update({
            "cluster_occurrence": number.get("cluster_occurrence", ""),
            "gene_slot": number.get("gene_slot", ""),
            "numbered_hd_gene": number.get("numbered_hd_gene", ""),
        })
    assignments = build_assignments(
        predictions, instance_rows, gene_numbers, config, issues
    )
    allele_gene_patterns, shared_cluster_edges = build_allele_gene_patterns(assignments)
    catalog = build_catalog(reference_signatures, instance_rows)
    alerts = build_alerts(instance_rows)
    support_rows = build_support(instance_rows)
    summary = _summary(
        reference_memberships, reference_signatures, records, instance_rows, issues
    )
    summary["selected_subloci"] = config["inputs"]["subloci"]
    summary["omitted_unselected_proteins"] = omitted_records
    summary['manually_excluded_proteins'] = len(excluded_records)
    summary["assigned_fasta_proteins"] = sum(bool(row["assigned_allele"]) for row in assignments)
    summary["numbered_hd_genes"] = sum(bool(row["numbered_hd_gene"]) for row in assignments)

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
        'excluded_proteins.tsv': _render_tsv([
            {'protein_id': r.protein_id, 'source_fasta': r.source_fasta,
             'reason': 'explicit_manual_exclusion'} for r in excluded_records
        ], ['protein_id', 'source_fasta', 'reason']),
        "reference_cluster_membership.tsv": _render_tsv(
            reference_memberships, REFERENCE_MEMBERSHIP_COLUMNS
        ),
        "reference_allele_signatures.tsv": _render_tsv(
            reference_signatures, REFERENCE_SIGNATURE_COLUMNS
        ),
        "cluster_id_mapping.tsv": _render_tsv(
            cluster_mapping, CLUSTER_MAP_COLUMNS
        ),
        "gene_cluster_membership.tsv": _render_tsv(
            memberships, GENE_MEMBERSHIP_COLUMNS
        ),
        "gene_cluster_consistency.tsv": _render_tsv(
            instance_rows, CONSISTENCY_COLUMNS
        ),
        "matAa_sublocus_assignments.tsv": _render_tsv(
            [row for row in instance_rows if row["inferred_sublocus"] == "mat_Aa"],
            CONSISTENCY_COLUMNS,
        ),
        "matAb_sublocus_assignments.tsv": _render_tsv(
            [row for row in instance_rows if row["inferred_sublocus"] == "mat_Ab"],
            CONSISTENCY_COLUMNS,
        ),
        "allele_assignment_alerts.tsv": _render_tsv(alerts, ALERT_COLUMNS),
        "allele_support.tsv": _render_tsv(support_rows, SUPPORT_COLUMNS),
        "allele_catalog.tsv": _render_tsv(catalog, CATALOG_COLUMNS),
        "allele_assignment.tsv": _render_tsv(assignments, ASSIGNMENT_COLUMNS),
        "gene_numbering.tsv": _render_tsv(gene_numbering_rows, GENE_NUMBERING_COLUMNS),
        "allele_gene_patterns.tsv": _render_tsv(
            allele_gene_patterns, ALLELE_GENE_PATTERN_COLUMNS
        ),
        "shared_cluster_edges.tsv": _render_tsv(
            shared_cluster_edges, SHARED_CLUSTER_EDGE_COLUMNS
        ),
        "validation_issues.tsv": _render_tsv(issue_rows, ISSUE_COLUMNS),
        "run_summary.json": json.dumps(summary, indent=2, sort_keys=True) + "\n",
        "run_config.resolved.yaml": yaml.safe_dump(
            _resolved_config(config), sort_keys=False
        ),
    }
    for locus in ("mat_Aa", "mat_Ab"):
        if locus not in config["inputs"]["subloci"]:
            outputs.pop(f"{locus.replace('_', '')}_sublocus_assignments.tsv")
    if not summary["blocking_issue_count"]:
        summary["status"] = "running"
        outputs["run_summary.json"] = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    for filename, text in outputs.items():
        _atomic_write(output_path(output_dir, filename), text)

    if summary["blocking_issue_count"]:
        raise ValidationFailed(
            f"Allele definition blocked by {summary['blocking_issue_count']} strict "
            f"validation issue(s); see {output_path(output_dir, 'validation_issues.tsv')}"
        )

    render_support_plot(
        support_rows, output_dir, config["output"]["plot_formats"], config["inputs"]["subloci"]
    )
    render_pattern_chord_circle(
        allele_gene_patterns, shared_cluster_edges, output_dir,
        config["output"]["plot_formats"], config,
    )
    render_pattern_companion_plots(
        allele_gene_patterns, assignments, support_rows, output_dir,
        config["output"]["plot_formats"], config,
    )
    if config["distance_qc"]["enabled"]:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from allele_definition.distance_qc import write_distance_qc
        write_distance_qc(assignments, config, output_dir)

    if config["output"]["write_combined_fasta"]:
        _atomic_write(
            output_path(output_dir, "allele_assigned_all.faa"),
            _fasta_text(predictions, assignments),
        )
    if config["output"]["write_sublocus_fastas"]:
        for locus in config["inputs"]["subloci"]:
            _atomic_write(
                output_path(output_dir, f"{locus.replace('_', '')}_allele_assigned.faa"),
                _fasta_text(predictions, assignments, locus),
            )
    summary["status"] = "completed"
    _atomic_write(output_path(output_dir, "run_summary.json"), json.dumps(summary, indent=2, sort_keys=True) + "\n")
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
