#!/usr/bin/env python3
"""Run complete-record AUGUSTUS prediction, HMMER typing, and collection.

This final computational stage validates the authoritative stage-03 manifest,
runs AUGUSTUS exactly once on each complete original FASTA record, searches all
predicted proteins against the HD1 and HD2 profiles, and selects one eligible
transcript independently for each authoritative stage-03 candidate. It parses
AUGUSTUS evidence-support comments, rejects wrong-strand/non-overlapping models
before ranking, and preserves raw, all-alternative, and selected outputs.

Structural HD1/HD2 classification uses the strongest accepted domain bit score
from each Bart profile. Separate InterPro homeodomain profiles measure model
quality for ranking; they never determine HD type. Eligible alternatives are
ranked within one candidate using relative AUGUSTUS hint support,
candidate-relative InterPro homeodomain evidence, candidate-relative
N-terminal evidence, and candidate-relative protein length. Aa uses the Y/Z
N-terminal HMM matching its structural HD type; Ab uses the number of residues
preceding the strongest accepted InterPro homeodomain. Candidate metadata—not
optional GFF hints—is authoritative.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

SCRIPT_PATH = Path(__file__).resolve()
SRC_ROOT = SCRIPT_PATH.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hd_gene_prediction.common.execution import (  # noqa: E402
    execute_parallel,
    resolve_cpu_allocation,
)
from hd_gene_prediction.common.config import write_resolved_config  # noqa: E402
from hd_gene_prediction.common.fasta import iter_raw_fasta, safe_identifier  # noqa: E402
from hd_gene_prediction.common.intervals import (  # noqa: E402
    half_open_to_inclusive,
    inclusive_to_half_open,
    overlap_length,
)
from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    atomic_write_tsv,
    configuration_hash,
    file_provenance,
    git_commit,
    relative_path,
    sha256_file,
    utc_timestamp,
    validate_upstream_manifest,
    load_contig_manifest,
    update_contig_manifest,
)
from hd_gene_prediction.common.paths import (  # noqa: E402
    LAYOUT_VERSION,
    SCHEMA_VERSION,
    PipelinePaths,
)
from hd_gene_prediction.common.summaries import semicolon_join  # noqa: E402

LOGGER = logging.getLogger("hd_gene_prediction.04_prediction")
STAGE_NAME = "04_prediction"
STAGE_VERSION = "4.0"

DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": {"output_root": None},
    "upstream": {"hints_manifest": None, "verify_hashes": True},
    "augustus": {
        "executable": None,
        "environment_variable": "AUGUSTUS_ENV",
        "species": "schco3",
        "extrinsic_config": None,
        "alternatives_from_evidence": False,
        "predict_utr": False,
        "records_without_hints": "skip",
        "zero_predictions_fatal": False,
        "extra_args": [],
    },
    "hmmer": {
        "executable": None,
        "environment_variable": "HMMER_ENV",
        "hd1_model": None,
        "hd2_model": None,
        "interpro_homeodomain": {
            "profiles": {},
            "aggregation": "max",
        },
        "aa_nterminal": {
            "HD1": {
                "hmm": None,
                "threshold_mode": "cut_ga",
                "maximum_domain_evalue": None,
            },
            "HD2": {
                "hmm": None,
                "threshold_mode": "cut_ga",
                "maximum_domain_evalue": None,
            },
        },
        "cpu_per_model": 1,
        "run_models_in_parallel": True,
        "keep_raw_outputs": False,
        "extra_args": [],
    },
    "classification": {
        "hd1": {
            "minimum_domain_score": 20.0,
            "maximum_domain_evalue": 1.0e-3,
            "minimum_hmm_coverage": 0.40,
        },
        "hd2": {
            "minimum_domain_score": 20.0,
            "maximum_domain_evalue": 1.0e-3,
            "minimum_hmm_coverage": 0.40,
        },
        "ambiguity_margin": 2.0,
        "minimum_pre_hd_aa": 0,
        "pre_hd_filter_mode": "flag",
        "ambiguous_filter_mode": "flag",
        "unclassified_filter_mode": "flag",
    },
    "candidate_selection": {
        "minimum_overlap_bp": 1,
        "minimum_core_fraction_covered": 0.0,
        "minimum_expanded_fraction_covered": 0.0,
        "maximum_internal_stop_codons": 0,
        "scoring_weights": {
            "mat_Aa": {
                "hint_support": 0.35,
                "interpro_homeodomain": 0.35,
                "n_terminal": 0.20,
                "protein_length": 0.10,
            },
            "mat_Ab": {
                "hint_support": 0.35,
                "interpro_homeodomain": 0.35,
                "n_terminal": 0.20,
                "protein_length": 0.10,
            },
        },
    },
    "final_collection": {
        "accepted_hd_types": ["HD1", "HD2"],
        "minimum_protein_length_aa": 100,
        "maximum_internal_stop_codons": 0,
        "require_complete_start": False,
        "require_complete_stop": False,
    },
    "execution": {
        "total_cpus": None,
        "maximum_parallel_work_units": None,
        "fail_fast": False,
        "overwrite": False,
        "resume": True,
        "fail_stage_on_work_unit_failure": True,
    },
    "logging": {"level": "INFO"},
    "provenance": {
        "hash_outputs": True,
        "verify_existing_outputs_on_resume": True,
    },
}


class PredictionConfigurationError(ValueError):
    """Indicate invalid final-stage configuration."""


def _require_boolean(mapping: dict[str, Any], key: str, path: str) -> None:
    """Require a configuration value to be a real YAML Boolean.

    Args:
        mapping: Configuration mapping containing ``key``.
        key: Key whose value is validated.
        path: Complete dotted key path used in errors.

    Raises:
        PredictionConfigurationError: If the value is not ``true`` or
            ``false``. Strings are deliberately rejected because
            ``bool("false")`` is true in Python.
    """
    if not isinstance(mapping[key], bool):
        raise PredictionConfigurationError(f"{path} must be true or false")


def _require_integer(
    mapping: dict[str, Any], key: str, path: str, minimum: int
) -> int:
    """Require and return an integer configuration value.

    Args:
        mapping: Configuration mapping containing ``key``.
        key: Key whose value is validated.
        path: Complete dotted key path used in errors.
        minimum: Smallest accepted integer.

    Returns:
        The validated integer.

    Raises:
        PredictionConfigurationError: If the value is a Boolean, non-integer,
            or smaller than ``minimum``.
    """
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PredictionConfigurationError(
            f"{path} must be an integer >= {minimum}"
        )
    return value


def _require_number(
    mapping: dict[str, Any], key: str, path: str, minimum: float
) -> float:
    """Require and return a finite numeric configuration value.

    Args:
        mapping: Configuration mapping containing ``key``.
        key: Key whose value is validated.
        path: Complete dotted key path used in errors.
        minimum: Smallest accepted value.

    Returns:
        The validated value as a float.

    Raises:
        PredictionConfigurationError: If the value is nonnumeric, nonfinite,
            or smaller than ``minimum``.
    """
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PredictionConfigurationError(f"{path} must be numeric")
    number = float(value)
    if not (number >= minimum and number < float("inf")):
        raise PredictionConfigurationError(f"{path} must be >= {minimum}")
    return number


def _validate_augustus_extra_args(arguments: Sequence[Any]) -> None:
    """Reject extra AUGUSTUS arguments owned by the command builder.

    Args:
        arguments: User-supplied ``augustus.extra_args`` values.

    Raises:
        PredictionConfigurationError: If arguments are not strings or repeat
            an option emitted exactly once by :func:`build_augustus_command`.
    """
    if not isinstance(arguments, list) or not all(
        isinstance(argument, str) for argument in arguments
    ):
        raise PredictionConfigurationError(
            "augustus.extra_args must be a list of strings"
        )
    owned_options = {
        "--species", "--gff3", "--UTR", "--alternatives-from-evidence",
        "--alternatives-from-sampling", "--protein", "--hintsfile",
        "--extrinsicCfgFile",
    }
    duplicates = sorted({
        argument.split("=", 1)[0]
        for argument in arguments
        if argument.split("=", 1)[0] in owned_options
    })
    if duplicates:
        raise PredictionConfigurationError(
            "augustus.extra_args must not override stage-owned options: "
            + ", ".join(duplicates)
        )


class PredictionParseError(ValueError):
    """Indicate malformed or inconsistent AUGUSTUS or HMMER output."""


class StageCommandError(RuntimeError):
    """Describe one failed AUGUSTUS or HMMER subprocess."""

    def __init__(
        self,
        stage: str,
        command: Sequence[str],
        return_code: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> None:
        """Initialize command failure metadata.

        Args:
            stage: Pipeline substage name.
            command: Exact argument vector.
            return_code: Process return code.
            stdout_path: Captured stdout path.
            stderr_path: Captured stderr path.
        """
        super().__init__(
            f"{stage} exited {return_code}: {shlex.join(command)}; "
            f"stderr={stderr_path}"
        )
        self.stage = stage
        self.command = tuple(command)
        self.return_code = return_code
        self.stdout_path = stdout_path
        self.stderr_path = stderr_path


@dataclass(frozen=True)
class PredictionWorkUnit:
    """Describe one complete-record final-stage work unit."""

    record_key: str
    sample: str
    locus: str
    region_type: str
    source_fasta: Path
    source_record: str
    sequence_length: int
    input_fasta: Path
    hints_gff: Path
    hint_count: int
    candidates: tuple[dict[str, Any], ...]
    neighborhoods: tuple[dict[str, Any], ...]
    sequence: str = ""


@dataclass
class AugustusPrediction:
    """Represent one parsed AUGUSTUS transcript and its translated products."""

    prediction_id: str
    gene_id: str
    transcript_id: str
    protein_id: str
    original_augustus_gene_id: str
    original_augustus_transcript_id: str
    record_key: str
    sample: str
    locus: str
    region_type: str
    scaffold: str
    strand: str
    gene_start: int
    gene_end: int
    cds_parts: tuple[tuple[int, int, int], ...]
    exon_count: int
    intron_count: int
    protein: str
    cds_sequence: str
    start_codon_complete: bool
    stop_codon_complete: bool
    internal_stop_count: int
    prediction_mode: str
    source_fasta: Path
    source_record: str
    augustus_probability: float | None = None
    hint_support_percent: float | None = None
    supported_cds_exons: int | None = None
    total_cds_exons: int | None = None
    supported_cds_introns: int | None = None
    total_cds_introns: int | None = None
    fully_obeyed_hint_groups: int | None = None
    incompatible_hint_groups: int | None = None
    translation_flags: tuple[str, ...] = ()
    associated_candidate_ids: tuple[str, ...] = ()
    associated_neighborhood_ids: tuple[str, ...] = ()
    inside_selected_neighborhood: bool = False
    association_status: str = "unassociated"
    assigned_hd_type: str = "unclassified"
    assignment_reason: str = "not_classified"
    best_hd1_score: float | None = None
    best_hd1_evalue: float | None = None
    best_hd1_hmm_coverage: float | None = None
    best_hd2_score: float | None = None
    best_hd2_evalue: float | None = None
    best_hd2_hmm_coverage: float | None = None
    score_difference: float | None = None
    hd1_best_start: int | None = None
    hd1_best_end: int | None = None
    hd1_n_accepted_hits: int = 0
    hd2_best_start: int | None = None
    hd2_best_end: int | None = None
    hd2_n_accepted_hits: int = 0
    hd_classification_status: str = "unclassified"
    hd_best_hits_overlap: bool | None = None
    best_hd_start: int | None = None
    best_hd_end: int | None = None
    pre_hd_aa: int | None = None
    pre_hd_below_minimum: bool = False
    interpro_profile_summaries: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )
    interpro_homeodomain_raw: float = 0.0
    best_interpro_hd_bitscore: float | None = None
    best_interpro_hd_start: int | None = None
    best_interpro_hd_end: int | None = None
    best_interpro_hd_profile: str = ""
    nterm_profile_name: str = ""
    best_nterm_domain_bitscore: float | None = None
    best_nterm_domain_evalue: float | None = None
    best_nterm_start: int | None = None
    best_nterm_end: int | None = None
    nterm_n_accepted_hits: int = 0
    final_status: str = "not_collected"
    included_in_final_results: bool = False
    exclusion_reasons: tuple[str, ...] = ()
    classification_flags: tuple[str, ...] = ()
    selected_candidate_id: str = ""
    selected_model: bool = False
    original_sublocus: str = ""
    inferred_sublocus: str = ""
    reassigned_sublocus: bool = False

    @property
    def protein_length(self) -> int:
        """Return amino-acid length excluding a removed terminal stop."""
        return len(self.protein)

    @property
    def cds_length_nt(self) -> int:
        """Return translated coding nucleotide length."""
        return len(self.cds_sequence)


@dataclass
class HMMHit:
    """Represent one domain row from an HMMER domtblout file."""

    protein_id: str
    prediction_id: str
    record_key: str
    sample: str
    locus: str
    model_type: str
    model_name: str
    target_length: int
    full_sequence_evalue: float
    full_sequence_score: float
    full_sequence_bias: float
    domain_index: int
    domain_count: int
    conditional_domain_evalue: float
    independent_domain_evalue: float
    domain_score: float
    domain_bias: float
    hmm_start: int
    hmm_end: int
    alignment_start: int
    alignment_end: int
    envelope_start: int
    envelope_end: int
    hmm_length: int
    hmm_coverage: float
    target_coverage: float
    description: str
    qualifying: bool
    rejection_reasons: tuple[str, ...]


@dataclass
class CandidateModelSelection:
    """Represent one candidate/alternative eligibility and ranking decision."""

    sample: str
    locus: str
    record_key: str
    scaffold: str
    candidate_id: str
    candidate_strand: str
    candidate_core_start: int
    candidate_core_end: int
    candidate_expanded_start: int
    candidate_expanded_end: int
    original_sublocus: str = ""
    inferred_sublocus: str = ""
    augustus_gene_id: str = ""
    augustus_transcript_id: str = ""
    prediction_id: str = ""
    transcript_strand: str = ""
    transcript_start: int | None = None
    transcript_end: int | None = None
    augustus_probability: float | None = None
    eligible: bool = False
    rejection_reason: str = ""
    core_overlap_bp: int = 0
    expanded_overlap_bp: int = 0
    candidate_core_fraction_covered: float = 0.0
    candidate_expanded_fraction_covered: float = 0.0
    transcript_fraction_overlapping_candidate: float = 0.0
    hint_support_percent: float | None = None
    relative_hint_support: float | None = None
    protein_length_aa: int | None = None
    hd1_best_bitscore: float | None = None
    hd1_best_evalue: float | None = None
    hd1_best_start: int | None = None
    hd1_best_end: int | None = None
    hd1_n_accepted_hits: int = 0
    hd2_best_bitscore: float | None = None
    hd2_best_evalue: float | None = None
    hd2_best_start: int | None = None
    hd2_best_end: int | None = None
    hd2_n_accepted_hits: int = 0
    hd_bitscore_delta: float | None = None
    structural_hd_type: str = "unclassified"
    hd_classification_status: str = "unclassified"
    hd_best_hits_overlap: bool | None = None
    best_hd_start: int | None = None
    best_hd_end: int | None = None
    pre_hd_aa: int | None = None
    pre_hd_below_minimum: bool = False
    bart_hd_domain_bitscore: float = 0.0
    interpro_homeodomain_raw: float = 0.0
    interpro_homeodomain_relative: float = 0.0
    best_interpro_hd_bitscore: float | None = None
    best_interpro_hd_start: int | None = None
    best_interpro_hd_end: int | None = None
    best_interpro_hd_profile: str = ""
    n_terminal_metric_type: str = ""
    n_terminal_profile_name: str = ""
    n_terminal_raw: float = 0.0
    n_terminal_relative: float = 0.0
    protein_length_relative: float = 0.0
    weight_hint_support: float = 0.0
    weight_interpro_homeodomain: float = 0.0
    weight_n_terminal: float = 0.0
    weight_protein_length: float = 0.0
    interpro_profile_diagnostics: str = ""
    best_nterm_domain_bitscore: float | None = None
    best_nterm_domain_evalue: float | None = None
    best_nterm_start: int | None = None
    best_nterm_end: int | None = None
    nterm_n_accepted_hits: int = 0
    final_score: float | None = None
    reaches_left_core_boundary: bool = False
    reaches_right_core_boundary: bool = False
    uncovered_core_bp: int = 0
    uncovered_expanded_bp: int = 0
    selected_rank: int | None = None
    selected_final: bool = False
    selection_ambiguous: bool = False


@dataclass
class PredictionWorkUnitResult:
    """Contain all parsed and collected outputs for one record."""

    record_key: str
    status: str
    prediction_mode: str
    predictions: list[AugustusPrediction] = field(default_factory=list)
    hmm_hits: list[HMMHit] = field(default_factory=list)
    model_selections: list[CandidateModelSelection] = field(default_factory=list)
    alerts: list[dict[str, str]] = field(default_factory=list)
    commands: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    reused: bool = False


PREDICTION_COLUMNS = (
    "prediction_id", "gene_id", "transcript_id", "protein_id",
    "original_augustus_gene_id", "original_augustus_transcript_id",
    "record_key", "sample", "locus", "region_type", "scaffold", "strand",
    "gene_start_0based", "gene_end_0based_exclusive", "gene_start_1based",
    "gene_end_1based_inclusive", "gene_span_bp", "CDS_part_count",
    "intron_count", "protein_length", "CDS_length_nt", "start_codon_complete",
    "stop_codon_complete", "internal_stop_count", "prediction_mode",
    "source_fasta", "source_record", "translation_flags",
)
HMM_COLUMNS = (
    "protein_id", "prediction_id", "record_key", "sample", "locus",
    "model_type", "model_name", "target_length", "full_sequence_evalue",
    "full_sequence_score", "full_sequence_bias", "domain_index", "domain_count",
    "conditional_domain_evalue", "independent_domain_evalue", "domain_score",
    "domain_bias", "hmm_start", "hmm_end", "alignment_start", "alignment_end",
    "envelope_start", "envelope_end", "hmm_length", "hmm_coverage",
    "target_coverage", "description", "qualifying", "rejection_reasons",
)
MODEL_SELECTION_COLUMNS = (
    "sample", "locus", "original_sublocus", "inferred_sublocus",
    "record_key", "scaffold", "candidate_id",
    "candidate_strand", "candidate_core_start", "candidate_core_end",
    "candidate_expanded_start", "candidate_expanded_end",
    "augustus_gene_id", "gene_id", "transcript_id", "prediction_id",
    "transcript_strand", "transcript_start", "transcript_end",
    "augustus_probability", "eligible", "rejection_reason",
    "core_overlap_bp", "expanded_overlap_bp",
    "candidate_core_fraction_covered",
    "candidate_expanded_fraction_covered",
    "transcript_fraction_overlapping_candidate", "hint_support_percent",
    "relative_hint_support", "protein_length_aa",
    "hd1_best_bitscore", "hd1_best_evalue", "hd1_best_start",
    "hd1_best_end", "hd1_n_accepted_hits", "hd2_best_bitscore",
    "hd2_best_evalue", "hd2_best_start", "hd2_best_end",
    "hd2_n_accepted_hits", "hd_bitscore_delta", "structural_hd_type",
    "assigned_hd_type",
    "hd_classification_status", "hd_best_hits_overlap", "best_hd_start",
    "best_hd_end", "pre_hd_aa", "pre_hd_below_minimum",
    "bart_hd_domain_bitscore", "interpro_homeodomain_raw",
    "interpro_homeodomain_relative", "interpro_profile_diagnostics",
    "best_interpro_hd_bitscore", "best_interpro_hd_start",
    "best_interpro_hd_end", "best_interpro_hd_profile",
    "n_terminal_metric_type", "n_terminal_profile_name", "n_terminal_raw",
    "n_terminal_relative", "protein_length_relative",
    "weight_hint_support", "weight_interpro_homeodomain",
    "weight_n_terminal", "weight_protein_length",
    "best_nterm_domain_bitscore", "best_nterm_domain_evalue",
    "best_nterm_start", "best_nterm_end", "nterm_n_accepted_hits",
    "final_score",
    "reaches_left_core_boundary", "reaches_right_core_boundary",
    "uncovered_core_bp", "uncovered_expanded_bp", "selected_rank",
    "selected", "selection_ambiguous",
)
CLASSIFICATION_COLUMNS = (
    "protein_id", "prediction_id", "gene_id", "transcript_id", "record_key",
    "sample", "locus", "region_type", "scaffold", "strand", "gene_start",
    "gene_end", "protein_length", "internal_stop_count", "prediction_mode",
    "associated_candidate_ids", "associated_neighborhood_ids",
    "association_status", "best_hd1_score", "best_hd1_evalue",
    "best_hd1_hmm_coverage", "best_hd2_score", "best_hd2_evalue",
    "best_hd2_hmm_coverage", "score_difference", "assigned_hd_type",
    "assignment_reason", "final_status", "included_in_final_results",
    "exclusion_reasons", "classification_flags",
)
ALERT_COLUMNS = (
    "record_key", "sample", "locus", "alert_code", "severity", "message",
    "prediction_ids", "candidate_ids", "neighborhood_ids",
)


def strict_merge(template: Any, user: Any, path: str = "") -> Any:
    """Recursively merge configuration while rejecting unknown keys."""
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise PredictionConfigurationError(f"{path or 'config'} must be a mapping")
        if path == "hmmer.interpro_homeodomain.profiles":
            # Profile names are user-defined; each profile's fields are
            # validated strictly after the outer configuration merge.
            return dict(user)
        unknown = sorted(set(user) - set(template))
        if unknown:
            raise PredictionConfigurationError(
                f"{path or 'config'}: unknown keys: {', '.join(unknown)}"
            )
        return {
            key: strict_merge(value, user[key], f"{path}.{key}".strip("."))
            if key in user else value
            for key, value in template.items()
        }
    return user


def _optional_number(
    mapping: dict[str, Any], key: str, path: str,
    minimum: float | None = None, maximum: float | None = None,
) -> float | None:
    """Validate an optional finite numeric configuration value.

    Args:
        mapping: Mapping containing ``key``.
        key: Key to validate.
        path: Complete dotted path for error reporting.
        minimum: Optional inclusive lower bound.
        maximum: Optional inclusive upper bound.

    Returns:
        The value converted to ``float``, or ``None``.

    Raises:
        PredictionConfigurationError: If the value is invalid.
    """
    value = mapping.get(key)
    if value is None:
        return None
    value = _require_number(mapping, key, path, minimum)
    if maximum is not None and value > maximum:
        raise PredictionConfigurationError(f"{path} must be <= {maximum}")
    return value


def _validate_filter_mode(value: Any, path: str) -> str:
    """Validate and return an ``off|flag|require`` handling mode."""
    if value not in {"off", "flag", "require"}:
        raise PredictionConfigurationError(
            f"{path} must be one of: off, flag, require"
        )
    return str(value)


def _validate_profile_rule(rule: Any, path: str) -> None:
    """Validate one ranking-profile path and its domain acceptance rule.

    Args:
        rule: Profile configuration mapping.
        path: Complete dotted configuration path.

    Raises:
        PredictionConfigurationError: If fields, path, or thresholds are
            invalid.
    """
    if not isinstance(rule, dict):
        raise PredictionConfigurationError(f"{path} must be a mapping")
    fields = {"hmm", "threshold_mode", "maximum_domain_evalue"}
    unknown = sorted(set(rule) - fields)
    missing = sorted(fields - set(rule))
    if unknown or missing:
        details = []
        if unknown:
            details.append(f"unknown keys: {', '.join(unknown)}")
        if missing:
            details.append(f"missing keys: {', '.join(missing)}")
        raise PredictionConfigurationError(
            f"{path}: {'; '.join(details)}"
        )
    if not isinstance(rule["hmm"], str) or not rule["hmm"]:
        raise PredictionConfigurationError(f"{path}.hmm must be a path string")
    if rule["threshold_mode"] not in {"cut_ga", "evalue"}:
        raise PredictionConfigurationError(
            f"{path}.threshold_mode must be cut_ga or evalue"
        )
    rule["maximum_domain_evalue"] = _optional_number(
        rule, "maximum_domain_evalue", f"{path}.maximum_domain_evalue", 0.0,
    )
    if rule["threshold_mode"] == "evalue" and (
        rule["maximum_domain_evalue"] is None
        or rule["maximum_domain_evalue"] == 0
    ):
        raise PredictionConfigurationError(
            f"{path}.maximum_domain_evalue must be > 0 "
            "when threshold_mode=evalue"
        )


def _validate_ranking_hmm_config(config: dict[str, Any]) -> None:
    """Validate InterPro ranking profiles and Aa class-specific profiles."""
    interpro = config["hmmer"]["interpro_homeodomain"]
    profiles = interpro["profiles"]
    if not isinstance(profiles, dict) or not profiles:
        raise PredictionConfigurationError(
            "hmmer.interpro_homeodomain.profiles must be a non-empty mapping"
        )
    for name, rule in sorted(profiles.items()):
        if not isinstance(name, str) or not name:
            raise PredictionConfigurationError(
                "hmmer.interpro_homeodomain.profiles keys must be non-empty strings"
            )
        _validate_profile_rule(
            rule, f"hmmer.interpro_homeodomain.profiles.{name}"
        )
    if interpro["aggregation"] not in {"max", "mean"}:
        raise PredictionConfigurationError(
            "hmmer.interpro_homeodomain.aggregation must be max or mean"
        )
    aa_profiles = config["hmmer"]["aa_nterminal"]
    if set(aa_profiles) != {"HD1", "HD2"}:
        raise PredictionConfigurationError(
            "hmmer.aa_nterminal must contain exactly HD1 and HD2"
        )
    for hd_type in ("HD1", "HD2"):
        _validate_profile_rule(
            aa_profiles[hd_type], f"hmmer.aa_nterminal.{hd_type}"
        )


def resolve_config_path(value: str, config_path: Path) -> Path:
    """Resolve one environment- and home-expanded YAML-relative path."""
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = config_path.parent / expanded
    return expanded.resolve()


def load_config(path: Path) -> dict[str, Any]:
    """Load, resolve, and validate final-stage configuration.

    Args:
        path: YAML configuration path.

    Returns:
        Fully resolved configuration.

    Raises:
        PredictionConfigurationError: If the schema or values are invalid.
    """
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    try:
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise PredictionConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
    config = strict_merge(DEFAULT_CONFIG, user)
    paths = (
        ("pipeline", "output_root"),
        ("upstream", "hints_manifest"),
        ("augustus", "extrinsic_config"),
        ("hmmer", "hd1_model"),
        ("hmmer", "hd2_model"),
    )
    for section, key in paths:
        value = config[section][key]
        if not value:
            raise PredictionConfigurationError(f"{section}.{key} is required")
        config[section][key] = str(resolve_config_path(value, path))
    _validate_ranking_hmm_config(config)
    interpro_profiles = config["hmmer"]["interpro_homeodomain"]["profiles"]
    for name, rule in interpro_profiles.items():
        rule["hmm"] = str(resolve_config_path(rule["hmm"], path))
    for hd_type, rule in config["hmmer"]["aa_nterminal"].items():
        rule["hmm"] = str(resolve_config_path(rule["hmm"], path))
    for section in ("augustus", "hmmer"):
        value = config[section]["executable"]
        if value:
            config[section]["executable"] = str(resolve_config_path(value, path))
    for key in (
        "alternatives_from_evidence", "predict_utr", "zero_predictions_fatal",
    ):
        _require_boolean(config["augustus"], key, f"augustus.{key}")
    _validate_augustus_extra_args(config["augustus"]["extra_args"])
    _require_boolean(
        config["hmmer"], "run_models_in_parallel",
        "hmmer.run_models_in_parallel",
    )
    _require_boolean(
        config["hmmer"], "keep_raw_outputs", "hmmer.keep_raw_outputs"
    )
    for key in (
        "require_complete_start", "require_complete_stop",
    ):
        _require_boolean(config["final_collection"], key, f"final_collection.{key}")
    for key in (
        "fail_fast", "overwrite", "resume", "fail_stage_on_work_unit_failure",
    ):
        _require_boolean(config["execution"], key, f"execution.{key}")
    _require_boolean(
        config["upstream"], "verify_hashes", "upstream.verify_hashes"
    )
    for key in ("hash_outputs", "verify_existing_outputs_on_resume"):
        _require_boolean(config["provenance"], key, f"provenance.{key}")
    if config["augustus"]["records_without_hints"] not in {
        "skip", "run_ab_initio", "error"
    }:
        raise PredictionConfigurationError("Invalid augustus.records_without_hints")
    if not isinstance(config["hmmer"]["extra_args"], list) or not all(
        isinstance(argument, str) for argument in config["hmmer"]["extra_args"]
    ):
        raise PredictionConfigurationError(
            "hmmer.extra_args must be a list of strings"
        )
    for model in ("hd1", "hd2"):
        values = config["classification"][model]
        values["minimum_domain_score"] = _require_number(
            values, "minimum_domain_score",
            f"classification.{model}.minimum_domain_score", 0.0,
        )
        values["maximum_domain_evalue"] = _require_number(
            values, "maximum_domain_evalue",
            f"classification.{model}.maximum_domain_evalue", 0.0,
        )
        if values["maximum_domain_evalue"] == 0:
            raise PredictionConfigurationError(
                f"classification.{model}.maximum_domain_evalue must be > 0"
            )
        values["minimum_hmm_coverage"] = _require_number(
            values, "minimum_hmm_coverage",
            f"classification.{model}.minimum_hmm_coverage", 0.0,
        )
        if values["minimum_hmm_coverage"] > 1:
            raise PredictionConfigurationError(
                f"classification.{model}.minimum_hmm_coverage must be <= 1"
            )
    config["classification"]["ambiguity_margin"] = _require_number(
        config["classification"], "ambiguity_margin",
        "classification.ambiguity_margin", 0.0,
    )
    _require_integer(
        config["classification"], "minimum_pre_hd_aa",
        "classification.minimum_pre_hd_aa", 0,
    )
    for key in (
        "pre_hd_filter_mode", "ambiguous_filter_mode",
        "unclassified_filter_mode",
    ):
        config["classification"][key] = _validate_filter_mode(
            config["classification"][key], f"classification.{key}"
        )
    selection = config["candidate_selection"]
    _require_integer(
        selection, "minimum_overlap_bp",
        "candidate_selection.minimum_overlap_bp", 1,
    )
    for key in (
        "minimum_core_fraction_covered",
        "minimum_expanded_fraction_covered",
    ):
        selection[key] = _require_number(
            selection, key, f"candidate_selection.{key}", 0.0
        )
        if not 0.0 <= selection[key] <= 1.0:
            raise PredictionConfigurationError(
                f"candidate_selection.{key} must be between 0 and 1"
            )
    _require_integer(
        selection, "maximum_internal_stop_codons",
        "candidate_selection.maximum_internal_stop_codons", 0,
    )
    for locus in ("mat_Aa", "mat_Ab"):
        weights = selection["scoring_weights"][locus]
        for key in (
            "hint_support", "interpro_homeodomain", "n_terminal",
            "protein_length",
        ):
            weights[key] = _require_number(
                weights, key,
                f"candidate_selection.scoring_weights.{locus}.{key}", 0.0,
            )
        if not any(weights.values()):
            raise PredictionConfigurationError(
                f"candidate_selection.scoring_weights.{locus} must contain "
                "at least one positive weight"
            )
    final = config["final_collection"]
    if not isinstance(final["accepted_hd_types"], list) or not all(
        isinstance(value, str) for value in final["accepted_hd_types"]
    ):
        raise PredictionConfigurationError(
            "final_collection.accepted_hd_types must be a list of strings"
        )
    accepted = set(final["accepted_hd_types"])
    if not accepted <= {"HD1", "HD2"}:
        raise PredictionConfigurationError("accepted_hd_types may contain only HD1 and HD2")
    _require_integer(
        final, "minimum_protein_length_aa",
        "final_collection.minimum_protein_length_aa", 0,
    )
    _require_integer(
        final, "maximum_internal_stop_codons",
        "final_collection.maximum_internal_stop_codons", 0,
    )
    _require_integer(
        config["hmmer"], "cpu_per_model", "hmmer.cpu_per_model", 1
    )
    execution = config["execution"]
    for key in ("total_cpus", "maximum_parallel_work_units"):
        if execution[key] is not None:
            _require_integer(execution, key, f"execution.{key}", 1)
    level = config["logging"]["level"]
    if not isinstance(level, str) or level.upper() not in {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }:
        raise PredictionConfigurationError(
            "logging.level must be DEBUG, INFO, WARNING, ERROR, or CRITICAL"
        )
    return config


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the single final-stage entry point arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", default=None)
    resume.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--overwrite", action="store_true", default=None)
    parser.add_argument("--total-cpus", type=int)
    parser.add_argument("--max-parallel-work-units", type=int)
    parser.add_argument("--fail-fast", action="store_true", default=None)
    parser.add_argument("--log-level")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-records", type=int)
    return parser.parse_args(argv)


def apply_overrides(config: dict[str, Any], arguments: argparse.Namespace) -> None:
    """Apply development-only CLI execution overrides."""
    values = {
        "resume": arguments.resume,
        "overwrite": arguments.overwrite,
        "total_cpus": arguments.total_cpus,
        "maximum_parallel_work_units": arguments.max_parallel_work_units,
        "fail_fast": arguments.fail_fast,
    }
    for key, value in values.items():
        if value is not None:
            config["execution"][key] = value
    if arguments.log_level:
        config["logging"]["level"] = arguments.log_level.upper()


def configure_logging(root: Path, level: str, dry_run: bool) -> None:
    """Configure console and optional UTF-8 stage logging."""
    numeric = getattr(logging, level.upper(), None)
    if not isinstance(numeric, int):
        raise ValueError(f"Invalid logging level: {level}")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
        handlers=handlers,
        force=True,
    )


def resolve_executable(
    explicit: str | None,
    environment_variable: str,
    program: str,
    environ: dict[str, str] | None = None,
) -> Path:
    """Resolve a tool from YAML, its Conda environment, then ``PATH``.

    Args:
        explicit: Optional configured executable path.
        environment_variable: Variable naming the tool Conda environment.
        program: Executable basename.
        environ: Optional environment mapping for tests.

    Returns:
        Resolved executable path.

    Raises:
        FileNotFoundError: If no executable can be resolved.
    """
    env = os.environ if environ is None else environ
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    conda_root = env.get("CONDA_ROOT")
    conda_env = env.get(environment_variable)
    if conda_root and conda_env:
        candidates.append(Path(conda_root) / "envs" / conda_env / "bin" / program)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    found = shutil.which(program, path=env.get("PATH"))
    if found:
        return Path(found).resolve()
    raise FileNotFoundError(
        f"Cannot resolve {program}; checked explicit path, "
        f"${environment_variable}, and PATH"
    )


def executable_version(executable: Path, arguments: Sequence[str]) -> str:
    """Return the most informative version line from tool output."""
    result = subprocess.run(
        [str(executable), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    text = result.stdout or result.stderr
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("AUGUSTUS (") or "HMMER " in line:
            return line.lstrip("# ")
    return lines[0] if lines else "unknown"


def read_tsv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    """Read a UTF-8 TSV after validating required columns."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = sorted(set(required) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return list(reader)


def count_hints(path: Path) -> int:
    """Count valid non-comment hint features without changing the file."""
    count = 0
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"{path}:{number}: malformed hints GFF3")
            score = float(fields[5])
            if not 0 <= score <= 1:
                raise ValueError(f"{path}:{number}: hint score is not normalized")
            count += 1
    return count


def validate_single_record_fasta(
    path: Path, expected_id: str, expected_length: int
) -> str:
    """Validate and return the complete single-record genomic sequence."""
    records = list(iter_raw_fasta(path))
    if len(records) != 1:
        raise ValueError(f"Expected one complete FASTA record in {path}")
    _, header, sequence = records[0]
    if header.split()[0] != expected_id:
        raise ValueError(
            f"FASTA ID {header.split()[0]!r} differs from {expected_id!r}"
        )
    if len(sequence) != expected_length:
        raise ValueError(
            f"FASTA length {len(sequence)} differs from {expected_length}"
        )
    return sequence.upper()


def load_work_units(
    manifest: dict[str, Any], manifest_path: Path
) -> list[PredictionWorkUnit]:
    """Reconstruct complete-record work units from stage-03 provenance."""
    root = manifest_path.parent.parent
    units = []
    for entry in sorted(manifest.get("work_units", []), key=lambda row: row["work_unit_id"]):
        contig_path = root / entry["contig_manifest"]
        contig = load_contig_manifest(contig_path, entry["work_unit_id"])
        identity = contig["work_unit"]
        stage02 = contig["stages"]["02_candidates"]
        stage03 = contig["stages"]["03_hints"]
        if stage03.get("status") not in {"completed", "empty"}:
            raise ValueError(
                f"{entry['work_unit_id']}: stage 03 is not completed or empty"
            )
        source = Path(identity["source_fasta"])
        if not source.is_absolute():
            source = root / source
        source = source.resolve()
        wanted_index = int(identity.get("source_record_index", 1))
        sequence = ""
        for index, header, candidate_sequence in iter_raw_fasta(source):
            if index == wanted_index:
                if header.split()[0] != identity["source_record"]:
                    raise ValueError(
                        f"{source}: record {index} ID changed from "
                        f"{identity['source_record']!r} to {header.split()[0]!r}"
                    )
                sequence = candidate_sequence.upper()
                break
        if not sequence:
            raise ValueError(f"{source}: source record {wanted_index} is missing")
        observed_hash = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
        if observed_hash != identity["sequence_sha256"]:
            raise ValueError(
                f"{entry['work_unit_id']}: complete FASTA record hash changed"
            )
        # Stage-03 candidate metadata is the cross-stage contract.  It is
        # independent of optional GFF hints and must never be reconstructed
        # from genicpart features.
        candidates: list[dict[str, Any]] = []
        candidate_entry = stage03.get("outputs", {}).get("candidate_metadata")
        if int(stage03.get("candidate_count", 0)) and not candidate_entry:
            raise ValueError(
                f"{entry['work_unit_id']}: stage 03 has candidates but lacks "
                "the authoritative candidate_metadata output"
            )
        if candidate_entry:
            for row in read_tsv(
                root / candidate_entry["path"],
                (
                    "candidate_id", "record_key", "contig", "strand",
                    "core_start_0based", "core_end_0based_exclusive",
                    "expanded_start_0based", "expanded_end_0based_exclusive",
                    "candidate_score", "associated_parent_alignment_ids",
                    "supporting_alignment_count",
                    "original_sublocus", "inferred_sublocus",
                ),
            ):
                item = dict(row)
                item["scaffold"] = row["contig"]
                item["core_start"] = int(row["core_start_0based"])
                item["core_end"] = int(row["core_end_0based_exclusive"])
                item["expanded_start"] = int(row["expanded_start_0based"])
                item["expanded_end"] = int(row["expanded_end_0based_exclusive"])
                # Compatibility aliases are internal only; all selection uses
                # explicit core/expanded names below.
                item["start"] = item["core_start"]
                item["end"] = item["core_end"]
                item["selected"] = True
                candidates.append(item)
        neighborhoods: list[dict[str, Any]] = []
        selected_candidates: set[str] = set()
        neighborhood_entry = stage02.get("outputs", {}).get("neighborhoods")
        if neighborhood_entry:
            for row in read_tsv(
                root / neighborhood_entry["path"],
                (
                    "neighborhood_id", "record_key", "scaffold",
                    "start_0based", "end_0based_exclusive",
                    "candidate_ids", "selected",
                ),
            ):
                if row["selected"].lower() != "true":
                    continue
                item = dict(row)
                item["start"] = int(row["start_0based"])
                item["end"] = int(row["end_0based_exclusive"])
                item["candidate_id_set"] = set(
                    filter(None, row["candidate_ids"].split(";"))
                )
                selected_candidates.update(item["candidate_id_set"])
                neighborhoods.append(item)
        # Neighborhoods remain optional audit context. Candidate existence and
        # coordinates come exclusively from stage-03 metadata.
        hint_entry = stage03.get("outputs", {}).get("hints")
        hints_path = (
            (root / hint_entry["path"]).resolve()
            if hint_entry
            else contig_path.parent / "03_hints" / "hints.gff3"
        )
        hint_count = int(stage03.get("hint_count", 0))
        if hint_count and not hints_path.is_file():
            raise FileNotFoundError(f"Contig hints are missing: {hints_path}")
        prediction_dir = contig_path.parent / "04_prediction"
        units.append(PredictionWorkUnit(
            record_key=identity["work_unit_id"],
            sample=identity["sample"],
            locus=identity["locus"],
            region_type=identity["region_type"],
            source_fasta=source,
            source_record=identity["source_record"],
            sequence_length=int(identity["sequence_length"]),
            input_fasta=prediction_dir / ".input_record.fasta",
            hints_gff=hints_path,
            hint_count=hint_count,
            candidates=tuple(sorted(
                candidates,
                key=lambda item: (item["start"], item["end"], item["candidate_id"]),
            )),
            neighborhoods=tuple(sorted(
                neighborhoods,
                key=lambda item: (item["start"], item["end"], item["neighborhood_id"]),
            )),
            sequence=sequence,
        ))
    return sorted(units, key=lambda item: item.record_key)


COMPLEMENT = str.maketrans("ACGTRYMKBDHVN", "TGCAYRKMVHDBN")
BASES = "TCAG"
AAS = (
    "FFLLSSSSYY**CC*W" "LLLLPPPPHHQQRRRR" "IIIMTTTTNNKKSSRR"
    "VVVVAAAADDEEGGGG"
)
CODONS = {
    a + b + c: AAS[index]
    for index, (a, b, c) in enumerate(
        (a, b, c) for a in BASES for b in BASES for c in BASES
    )
}


def reverse_complement(sequence: str) -> str:
    """Return the uppercase reverse complement of an IUPAC DNA sequence."""
    return sequence.upper().translate(COMPLEMENT)[::-1]


def translate_cds(
    sequence: str,
    cds_parts: Sequence[tuple[int, int, int]],
    strand: str,
) -> tuple[str, str, int, tuple[str, ...]]:
    """Translate a phase-consistent multi-exon transcript.

    Complete CDS segments are ordered in transcript direction and concatenated.
    Only the first CDS phase establishes the initial offset; later phases are
    validated against cumulative coding-frame state without deleting bases.

    Args:
        sequence: Complete genomic FASTA record.
        cds_parts: Zero-based half-open CDS intervals with GFF phases.
        strand: Transcript strand.

    Returns:
        Coding nucleotides, protein without terminal stop, internal stop count,
        and translation flags.

    Raises:
        PredictionParseError: If coordinates, strand, or phases are invalid.
    """
    if not cds_parts:
        raise PredictionParseError("Transcript has no CDS parts")
    if strand not in {"+", "-"}:
        raise PredictionParseError(f"Invalid transcript strand: {strand}")
    ordered = sorted(cds_parts, key=lambda item: item[0], reverse=strand == "-")
    pieces = []
    cumulative = 0
    first_phase = ordered[0][2]
    for index, (start, end, phase) in enumerate(ordered):
        if not 0 <= start < end <= len(sequence) or phase not in {0, 1, 2}:
            raise PredictionParseError(
                f"Invalid CDS interval/phase: {start}, {end}, {phase}"
            )
        if index and phase != (3 - cumulative % 3) % 3:
            raise PredictionParseError(
                f"Inconsistent phase at CDS part {index + 1}: observed {phase}, "
                f"expected {(3 - cumulative % 3) % 3}"
            )
        piece = sequence[start:end]
        pieces.append(reverse_complement(piece) if strand == "-" else piece)
        cumulative += len(piece) - (first_phase if index == 0 else 0)
    nucleotide = "".join(pieces)[first_phase:]
    flags = []
    if len(nucleotide) % 3:
        flags.append("trailing_partial_codon")
    translated = "".join(
        CODONS.get(nucleotide[index:index + 3], "X")
        for index in range(0, len(nucleotide) - 2, 3)
    )
    terminal_stop = translated.endswith("*")
    protein = translated[:-1] if terminal_stop else translated
    return nucleotide, protein, protein.count("*"), tuple(flags)


def parse_gff_attributes(text: str) -> dict[str, str]:
    """Parse semicolon-delimited GFF3 attributes."""
    attributes = {}
    for token in filter(None, text.strip().strip(";").split(";")):
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        attributes[key] = value
    return attributes


def parse_augustus_evidence_comment(
    text: str, metrics: dict[str, int | float | None]
) -> bool:
    """Parse one AUGUSTUS transcript-evidence comment without fixed spacing.

    Args:
        text: Raw comment line, with or without the leading hash.
        metrics: Mutable transcript metric mapping.

    Returns:
        True when the comment contained a recognized evidence metric.
    """
    body = text.lstrip().lstrip("#").strip()
    percent = re.match(
        r"%\s*of\s+transcript\s+supported\s+by\s+hints\s*"
        r"\(\s*any\s+source\s*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
        body,
        re.IGNORECASE,
    )
    if percent:
        metrics["hint_support_percent"] = float(percent.group(1))
        return True
    ratio = re.match(
        r"CDS\s+(exons|introns)\s*:\s*(\d+)\s*/\s*(\d+)\s*$",
        body,
        re.IGNORECASE,
    )
    if ratio:
        stem = "cds_exons" if ratio.group(1).lower() == "exons" else "cds_introns"
        metrics[f"supported_{stem}"] = int(ratio.group(2))
        metrics[f"total_{stem}"] = int(ratio.group(3))
        return True
    count = re.match(
        r"(hint\s+groups\s+fully\s+obeyed|incompatible\s+hint\s+groups)"
        r"\s*:\s*(\d+)\s*$",
        body,
        re.IGNORECASE,
    )
    if count:
        key = (
            "fully_obeyed_hint_groups"
            if count.group(1).lower().startswith("hint")
            else "incompatible_hint_groups"
        )
        metrics[key] = int(count.group(2))
        return True
    return False


def parse_augustus_gff(
    path: Path,
    unit: PredictionWorkUnit,
    sequence: str,
    prediction_mode: str,
) -> list[AugustusPrediction]:
    """Parse AUGUSTUS gene/transcript/CDS output deterministically.

    Args:
        path: Raw AUGUSTUS GFF3 output.
        unit: Complete-record metadata.
        sequence: Complete genomic sequence.
        prediction_mode: ``hints`` or ``ab_initio``.

    Returns:
        Predictions sorted by genomic coordinates with stable rewritten IDs.

    Raises:
        PredictionParseError: If feature relationships or coordinates fail.
    """
    genes: dict[str, dict[str, Any]] = {}
    transcripts: dict[str, dict[str, Any]] = {}
    cds: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    exons: dict[str, int] = defaultdict(int)
    starts: set[str] = set()
    stops: set[str] = set()
    evidence: dict[str, dict[str, int | float | None]] = defaultdict(dict)
    current_transcript: str | None = None
    with path.open(encoding="utf-8") as handle:
        for number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            if raw.lstrip().startswith("#"):
                if current_transcript is not None:
                    parse_augustus_evidence_comment(
                        raw, evidence[current_transcript]
                    )
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise PredictionParseError(f"{path}:{number}: malformed GFF3")
            scaffold, _, feature, start_text, end_text, score_text, strand, phase, attr = fields
            if scaffold != unit.source_record:
                raise PredictionParseError(
                    f"{path}:{number}: scaffold {scaffold!r} differs from complete FASTA"
                )
            start, end = inclusive_to_half_open(int(start_text), int(end_text))
            if not 0 <= start < end <= unit.sequence_length:
                raise PredictionParseError(f"{path}:{number}: feature outside record")
            if strand not in {"+", "-", "."}:
                raise PredictionParseError(f"{path}:{number}: invalid strand")
            attrs = parse_gff_attributes(attr)
            if feature == "gene":
                identifier = attrs.get("ID")
                if not identifier:
                    raise PredictionParseError(f"{path}:{number}: gene lacks ID")
                genes[identifier] = {
                    "start": start, "end": end, "strand": strand,
                    "probability": None if score_text == "." else float(score_text),
                }
            elif feature in {"mRNA", "transcript"}:
                identifier = attrs.get("ID")
                parent = attrs.get("Parent", identifier or "")
                if not identifier:
                    raise PredictionParseError(f"{path}:{number}: transcript lacks ID")
                transcripts[identifier] = {
                    "gene": parent, "start": start, "end": end, "strand": strand,
                    "probability": None if score_text == "." else float(score_text),
                }
                current_transcript = identifier
            elif feature in {"CDS", "exon", "start_codon", "stop_codon"}:
                parents = attrs.get("Parent", "").split(",")
                if not parents or not parents[0]:
                    raise PredictionParseError(f"{path}:{number}: {feature} lacks Parent")
                for parent in parents:
                    if feature == "CDS":
                        parsed_phase = 0 if phase == "." else int(phase)
                        cds[parent].append((start, end, parsed_phase))
                    elif feature == "exon":
                        exons[parent] += 1
                    elif feature == "start_codon":
                        starts.add(parent)
                    else:
                        stops.add(parent)
    raw = []
    missing_cds = sorted(set(transcripts) - set(cds))
    if missing_cds:
        raise PredictionParseError(
            "AUGUSTUS transcripts lack CDS features: " + ", ".join(missing_cds)
        )
    for transcript_id in sorted(cds):
        parts = tuple(cds[transcript_id])
        tx = transcripts.get(transcript_id, {})
        gene_original = tx.get("gene", transcript_id.rsplit(".", 1)[0])
        gene = genes.get(gene_original, {})
        strand = tx.get("strand", gene.get("strand"))
        if strand not in {"+", "-"}:
            raise PredictionParseError(f"{transcript_id}: missing valid strand")
        gene_start = gene.get("start", min(item[0] for item in parts))
        gene_end = gene.get("end", max(item[1] for item in parts))
        nucleotide, protein, internal_stops, flags = translate_cds(
            sequence, parts, strand
        )
        transcript_evidence = evidence.get(transcript_id, {})
        raw.append((
            unit.source_record, gene_start, gene_end, strand, gene_original,
            transcript_id, parts, nucleotide, protein, internal_stops, flags,
            tx.get("probability", gene.get("probability")), transcript_evidence,
        ))
    raw.sort(key=lambda item: item[:6])
    predictions = []
    prefix = safe_identifier(unit.record_key)
    for index, item in enumerate(raw, 1):
        (
            scaffold, gene_start, gene_end, strand, original_gene, original_tx,
            parts, nucleotide, protein, internal_stops, flags, probability,
            transcript_evidence,
        ) = item
        gene_id = f"{prefix}.aug.gene.{index:03d}"
        transcript_id = f"{prefix}.aug.tx.{index:03d}"
        protein_id = f"{prefix}.aug.protein.{index:03d}"
        predictions.append(AugustusPrediction(
            prediction_id=protein_id,
            gene_id=gene_id,
            transcript_id=transcript_id,
            protein_id=protein_id,
            original_augustus_gene_id=original_gene,
            original_augustus_transcript_id=original_tx,
            record_key=unit.record_key,
            sample=unit.sample,
            locus=unit.locus,
            region_type=unit.region_type,
            scaffold=scaffold,
            strand=strand,
            gene_start=gene_start,
            gene_end=gene_end,
            cds_parts=tuple(parts),
            exon_count=exons.get(original_tx, len(parts)),
            intron_count=max(0, len(parts) - 1),
            protein=protein,
            cds_sequence=nucleotide,
            start_codon_complete=original_tx in starts,
            stop_codon_complete=original_tx in stops,
            internal_stop_count=internal_stops,
            prediction_mode=prediction_mode,
            source_fasta=unit.source_fasta,
            source_record=unit.source_record,
            augustus_probability=probability,
            hint_support_percent=transcript_evidence.get("hint_support_percent"),
            supported_cds_exons=transcript_evidence.get("supported_cds_exons"),
            total_cds_exons=transcript_evidence.get("total_cds_exons"),
            supported_cds_introns=transcript_evidence.get("supported_cds_introns"),
            total_cds_introns=transcript_evidence.get("total_cds_introns"),
            fully_obeyed_hint_groups=transcript_evidence.get("fully_obeyed_hint_groups"),
            incompatible_hint_groups=transcript_evidence.get("incompatible_hint_groups"),
            translation_flags=flags,
        ))
    return predictions


def parse_domtblout(
    path: Path,
    model_type: str,
    predictions: dict[str, AugustusPrediction],
    thresholds: dict[str, Any],
) -> list[HMMHit]:
    """Parse and qualify every HMMER domain hit.

    Args:
        path: HMMER ``--domtblout`` path.
        model_type: Structural ``HD1``/``HD2`` or dedicated Aa N-terminal
            model label.
        predictions: Predictions by protein ID.
        thresholds: Model-specific classification thresholds.

    Returns:
        Every parsed domain hit in deterministic order.
    """
    hits = []
    with path.open(encoding="utf-8") as handle:
        for number, raw in enumerate(handle, 1):
            if raw.startswith("#") or not raw.strip():
                continue
            fields = raw.split(maxsplit=22)
            if len(fields) < 22:
                raise PredictionParseError(f"{path}:{number}: malformed domtblout")
            protein_id = fields[0]
            prediction = predictions.get(protein_id)
            if prediction is None:
                raise PredictionParseError(
                    f"{path}:{number}: unknown protein {protein_id}"
                )
            target_length = int(fields[2])
            hmm_length = int(fields[5])
            hmm_start, hmm_end = int(fields[15]), int(fields[16])
            alignment_start, alignment_end = int(fields[17]), int(fields[18])
            envelope_start, envelope_end = int(fields[19]), int(fields[20])
            if not 1 <= hmm_start <= hmm_end <= hmm_length:
                raise PredictionParseError(f"{path}:{number}: invalid HMM coordinates")
            if not 1 <= alignment_start <= alignment_end <= target_length:
                raise PredictionParseError(f"{path}:{number}: invalid target coordinates")
            independent = float(fields[12])
            domain_score = float(fields[13])
            hmm_coverage = (hmm_end - hmm_start + 1) / hmm_length
            target_coverage = (alignment_end - alignment_start + 1) / target_length
            reasons = []
            if domain_score < float(thresholds["minimum_domain_score"]):
                reasons.append("domain_score_below_minimum")
            if independent > float(thresholds["maximum_domain_evalue"]):
                reasons.append("domain_evalue_above_maximum")
            if hmm_coverage < float(thresholds["minimum_hmm_coverage"]):
                reasons.append("hmm_coverage_below_minimum")
            hits.append(HMMHit(
                protein_id=protein_id,
                prediction_id=prediction.prediction_id,
                record_key=prediction.record_key,
                sample=prediction.sample,
                locus=prediction.locus,
                model_type=model_type,
                model_name=fields[3],
                target_length=target_length,
                full_sequence_evalue=float(fields[6]),
                full_sequence_score=float(fields[7]),
                full_sequence_bias=float(fields[8]),
                domain_index=int(fields[9]),
                domain_count=int(fields[10]),
                conditional_domain_evalue=float(fields[11]),
                independent_domain_evalue=independent,
                domain_score=domain_score,
                domain_bias=float(fields[14]),
                hmm_start=hmm_start,
                hmm_end=hmm_end,
                alignment_start=alignment_start,
                alignment_end=alignment_end,
                envelope_start=envelope_start,
                envelope_end=envelope_end,
                hmm_length=hmm_length,
                hmm_coverage=hmm_coverage,
                target_coverage=target_coverage,
                description=fields[22] if len(fields) > 22 else "",
                qualifying=not reasons,
                rejection_reasons=tuple(reasons),
            ))
    return sorted(
        hits,
        key=lambda item: (
            item.protein_id, item.model_type, item.domain_index,
            -item.domain_score, item.independent_domain_evalue,
        ),
    )


def best_qualifying_hit(hits: Sequence[HMMHit]) -> HMMHit | None:
    """Select one best qualifying domain using the required stable ordering."""
    qualifying = [item for item in hits if item.qualifying]
    if not qualifying:
        return None
    return min(
        qualifying,
        key=lambda item: (
            -item.domain_score,
            item.independent_domain_evalue,
            -item.hmm_coverage,
            -(item.alignment_end - item.alignment_start + 1),
            item.domain_index,
        ),
    )


def classify_prediction(
    prediction: AugustusPrediction,
    hits: Sequence[HMMHit],
    config: dict[str, Any],
) -> list[str]:
    """Assign HD1, HD2, ambiguous, or unclassified to one protein.

    Args:
        prediction: Prediction modified in place.
        hits: All HD1 and HD2 domains for its protein.
        config: Classification configuration.

    Returns:
        Non-fatal alert codes.
    """
    hd1_hits = [item for item in hits if item.model_type == "HD1"]
    hd2_hits = [item for item in hits if item.model_type == "HD2"]
    hd1 = best_qualifying_hit(hd1_hits)
    hd2 = best_qualifying_hit(hd2_hits)
    prediction.hd1_n_accepted_hits = sum(item.qualifying for item in hd1_hits)
    prediction.hd2_n_accepted_hits = sum(item.qualifying for item in hd2_hits)
    alerts = []
    if sum(item.qualifying for item in hd1_hits) > 1:
        alerts.append("multiple_HD1_domains")
    if sum(item.qualifying for item in hd2_hits) > 1:
        alerts.append("multiple_HD2_domains")
    if hd1:
        prediction.best_hd1_score = hd1.domain_score
        prediction.best_hd1_evalue = hd1.independent_domain_evalue
        prediction.best_hd1_hmm_coverage = hd1.hmm_coverage
        prediction.hd1_best_start = hd1.alignment_start
        prediction.hd1_best_end = hd1.alignment_end
    if hd2:
        prediction.best_hd2_score = hd2.domain_score
        prediction.best_hd2_evalue = hd2.independent_domain_evalue
        prediction.best_hd2_hmm_coverage = hd2.hmm_coverage
        prediction.hd2_best_start = hd2.alignment_start
        prediction.hd2_best_end = hd2.alignment_end
    if hd1 and hd2:
        prediction.hd_best_hits_overlap = not (
            hd1.alignment_end < hd2.alignment_start
            or hd2.alignment_end < hd1.alignment_start
        )
    if hd1 and not hd2:
        prediction.assigned_hd_type = "HD1"
        prediction.assignment_reason = "HD1_profile_only"
    elif hd2 and not hd1:
        prediction.assigned_hd_type = "HD2"
        prediction.assignment_reason = "HD2_profile_only"
    elif not hd1 and not hd2:
        prediction.assigned_hd_type = "unclassified"
        prediction.assignment_reason = "no_qualifying_profile_hit"
        prediction.hd_classification_status = "unclassified"
        if config["unclassified_filter_mode"] == "flag":
            alerts.append("unclassified_hd")
    else:
        difference = hd1.domain_score - hd2.domain_score
        prediction.score_difference = difference
        margin = float(config["ambiguity_margin"])
        if difference >= margin:
            prediction.assigned_hd_type = "HD1"
            prediction.assignment_reason = "HD1_score_margin"
        elif -difference >= margin:
            prediction.assigned_hd_type = "HD2"
            prediction.assignment_reason = "HD2_score_margin"
        else:
            prediction.assigned_hd_type = "ambiguous"
            prediction.assignment_reason = "ambiguous_hd1_hd2"
            prediction.hd_classification_status = "ambiguous"
            alerts.append("ambiguous_hd1_hd2")
    if prediction.assigned_hd_type in {"HD1", "HD2"}:
        prediction.hd_classification_status = "classified"
    structural_best = None
    if prediction.assigned_hd_type == "HD1":
        structural_best = hd1
    elif prediction.assigned_hd_type == "HD2":
        structural_best = hd2
    elif hd1 or hd2:
        structural_best = best_qualifying_hit([hit for hit in (hd1, hd2) if hit])
    if structural_best:
        prediction.best_hd_start = structural_best.alignment_start
        prediction.best_hd_end = structural_best.alignment_end
        prediction.pre_hd_aa = structural_best.alignment_start - 1
        prediction.pre_hd_below_minimum = (
            prediction.pre_hd_aa < int(config["minimum_pre_hd_aa"])
        )
        if (
            prediction.pre_hd_below_minimum
            and config["pre_hd_filter_mode"] == "flag"
        ):
            alerts.append("pre_hd_below_minimum")
    prediction.classification_flags = tuple(sorted(set(
        prediction.classification_flags + tuple(alerts)
    )))
    return alerts


def assign_aa_nterminal_diagnostics(
    prediction: AugustusPrediction,
    hits: Sequence[HMMHit],
    profile_name: str | None = None,
) -> None:
    """Attach the best class-appropriate Aa N-terminal domain to a protein.

    Aa HD1 alternatives use the configured Z-like/HD1-associated model and Aa
    HD2 alternatives use the Y-protein model. Ab alternatives deliberately do
    not use these profiles because their N-terminal metric uses the strongest
    accepted InterPro homeodomain boundary.

    Args:
        prediction: Structurally classified AUGUSTUS prediction, modified in
            place.
        hits: All structural and Aa N-terminal domain rows for the protein.
        profile_name: Configured profile name retained even when no hit passes.
    """
    if prediction.locus != "mat_Aa" or prediction.assigned_hd_type not in {
        "HD1", "HD2"
    }:
        return
    model_type = f"AA_NTERM_{prediction.assigned_hd_type}"
    prediction.nterm_profile_name = profile_name or model_type
    matching = [hit for hit in hits if hit.model_type == model_type]
    best = best_qualifying_hit(matching)
    prediction.nterm_n_accepted_hits = sum(hit.qualifying for hit in matching)
    if best is not None:
        prediction.best_nterm_domain_bitscore = best.domain_score
        prediction.best_nterm_domain_evalue = best.independent_domain_evalue
        prediction.best_nterm_start = best.alignment_start
        prediction.best_nterm_end = best.alignment_end


def bart_hd_domain_bitscore(prediction: AugustusPrediction) -> float:
    """Return the selected Bart structural profile's best domain bit score."""
    if prediction.assigned_hd_type == "HD1":
        return float(prediction.best_hd1_score or 0.0)
    if prediction.assigned_hd_type == "HD2":
        return float(prediction.best_hd2_score or 0.0)
    return 0.0


def assign_interpro_homeodomain_diagnostics(
    prediction: AugustusPrediction,
    hits: Sequence[HMMHit],
    aggregation: str,
    profile_names: Sequence[str] | None = None,
) -> None:
    """Summarize all InterPro homeodomain profiles for one alternative.

    Each profile contributes its single best accepted domain bit score, or
    zero when no domain passes that profile's configured threshold. The raw
    InterPro ranking metric is the configured maximum or arithmetic mean of
    those per-profile scores; domains are never summed.

    Args:
        prediction: AUGUSTUS alternative modified in place.
        hits: All parsed HMM domains for this protein.
        aggregation: ``max`` or ``mean`` across profile scores.
        profile_names: Configured profiles, including profiles with no hits.
    """
    grouped: dict[str, list[HMMHit]] = defaultdict(list)
    for hit in hits:
        if hit.model_type.startswith("INTERPRO:"):
            grouped[hit.model_type.removeprefix("INTERPRO:")].append(hit)
    prediction.best_interpro_hd_bitscore = None
    prediction.best_interpro_hd_start = None
    prediction.best_interpro_hd_end = None
    prediction.best_interpro_hd_profile = ""
    summaries: dict[str, dict[str, Any]] = {}
    profile_best_hits: list[HMMHit] = []
    for profile_name in sorted(set(profile_names or ()) | set(grouped)):
        profile_hits = grouped[profile_name]
        best = best_qualifying_hit(profile_hits)
        if best is not None:
            profile_best_hits.append(best)
        summaries[profile_name] = {
            "accepted_domain_count": sum(hit.qualifying for hit in profile_hits),
            "best_domain_bitscore": best.domain_score if best else 0.0,
            "best_domain_evalue": (
                best.independent_domain_evalue if best else None
            ),
            "best_domain_start": best.alignment_start if best else None,
            "best_domain_end": best.alignment_end if best else None,
        }
    prediction.interpro_profile_summaries = summaries
    # A physical boundary must come from one actual domain, never from the
    # max/mean component score that is used only for alternative ranking.
    overall_best = best_qualifying_hit(profile_best_hits)
    if overall_best is not None:
        prediction.best_interpro_hd_bitscore = overall_best.domain_score
        prediction.best_interpro_hd_start = overall_best.alignment_start
        prediction.best_interpro_hd_end = overall_best.alignment_end
        prediction.best_interpro_hd_profile = (
            overall_best.model_type.removeprefix("INTERPRO:")
        )
    scores = [
        float(summary["best_domain_bitscore"])
        for summary in summaries.values()
    ]
    if not scores:
        prediction.interpro_homeodomain_raw = 0.0
    elif aggregation == "mean":
        prediction.interpro_homeodomain_raw = sum(scores) / len(scores)
    else:
        prediction.interpro_homeodomain_raw = max(scores)


def interpro_profile_diagnostics(prediction: AugustusPrediction) -> str:
    """Render compact deterministic diagnostics for all InterPro profiles."""
    parts = []
    for name, summary in sorted(prediction.interpro_profile_summaries.items()):
        interval = (
            f"{summary['best_domain_start']}-{summary['best_domain_end']}"
            if summary["best_domain_start"] is not None else ""
        )
        parts.append(
            f"{name}:score={float(summary['best_domain_bitscore']):.6g},"
            f"evalue={summary['best_domain_evalue'] if summary['best_domain_evalue'] is not None else ''},"
            f"interval={interval},n={summary['accepted_domain_count']}"
        )
    return ";".join(parts)


def n_terminal_metric(
    prediction: AugustusPrediction, locus: str | None = None,
) -> tuple[str, float]:
    """Return the locus-specific raw N-terminal ranking metric.

    Aa uses the structural-class-appropriate N-terminal HMM domain bit score;
    Ab uses sequence length preceding the strongest accepted InterPro
    homeodomain domain.

    Args:
        prediction: Structurally classified AUGUSTUS prediction.

    Returns:
        Metric type and non-negative raw value.
    """
    effective_locus = locus or prediction.locus
    if effective_locus == "mat_Aa":
        return (
            "aa_nterminal_hmm_bitscore",
            float(prediction.best_nterm_domain_bitscore or 0.0),
        )
    if prediction.best_interpro_hd_start is None:
        return "pre_interpro_hd_unavailable", 0.0
    return (
        "pre_interpro_hd_aa",
        float(prediction.best_interpro_hd_start - 1),
    )


def _candidate_center_distance(
    prediction: AugustusPrediction, candidate: dict[str, Any]
) -> float:
    """Return absolute half-open interval center distance in genomic bases."""
    prediction_center = (prediction.gene_start + prediction.gene_end) / 2.0
    candidate_center = (
        candidate["expanded_start"] + candidate["expanded_end"]
    ) / 2.0
    return abs(prediction_center - candidate_center)


def _selection_rank_key(
    row: CandidateModelSelection, prediction: AugustusPrediction
) -> tuple[Any, ...]:
    """Return final score followed by the required stable tie-breakers."""
    return (
        -float(row.final_score or 0.0),
        -float(row.relative_hint_support or 0.0),
        -row.interpro_homeodomain_raw,
        -row.n_terminal_raw,
        -float(row.augustus_probability or 0.0),
        prediction.original_augustus_transcript_id,
    )


def _major_selection_metrics(row: CandidateModelSelection) -> tuple[Any, ...]:
    """Return evidence fields whose equality marks a biologically tied pair."""
    return (
        row.final_score,
        row.relative_hint_support,
        row.interpro_homeodomain_raw,
        row.n_terminal_raw,
        row.augustus_probability,
    )


def normalize_candidate_metrics(
    rows: Sequence[CandidateModelSelection], weights: dict[str, Any]
) -> None:
    """Normalize and score eligible sibling alternatives for one candidate.

    Hard-filtered alternatives are deliberately excluded from every maximum,
    so an ineligible long or high-scoring model cannot suppress valid siblings.
    InterPro and N-terminal quantities are normalized only within one candidate
    because their raw scales are not assumed comparable across genes.

    Args:
        rows: Eligible alternatives assigned uniquely to one candidate.
        weights: Four validated non-negative ranking weights, or the complete
            locus-keyed weight mapping. Accepting the latter keeps this helper
            safe for diagnostics and tests without changing runtime scoring.
    """
    if "mat_Aa" in weights or "mat_Ab" in weights:
        loci = {row.inferred_sublocus or row.locus for row in rows}
        if len(loci) != 1:
            raise ValueError(
                "Candidate-relative normalization requires one inferred "
                f"sublocus, got {sorted(loci)}"
            )
        weights = weights[next(iter(loci))]
    maxima = {
        "interpro": max(
            (row.interpro_homeodomain_raw for row in rows), default=0.0
        ),
        "nterm": max((row.n_terminal_raw for row in rows), default=0.0),
        "length": max(
            (float(row.protein_length_aa or 0) for row in rows), default=0.0
        ),
    }
    total_weight = sum(float(value) for value in weights.values())
    for row in rows:
        row.weight_hint_support = float(weights["hint_support"])
        row.weight_interpro_homeodomain = float(weights["interpro_homeodomain"])
        row.weight_n_terminal = float(weights["n_terminal"])
        row.weight_protein_length = float(weights["protein_length"])
        row.interpro_homeodomain_relative = (
            row.interpro_homeodomain_raw / maxima["interpro"]
            if maxima["interpro"] > 0 else 0.0
        )
        row.n_terminal_relative = (
            row.n_terminal_raw / maxima["nterm"]
            if maxima["nterm"] > 0 else 0.0
        )
        row.protein_length_relative = (
            float(row.protein_length_aa or 0) / maxima["length"]
            if maxima["length"] > 0 else 0.0
        )
        weighted_sum = (
            float(weights["hint_support"])
            * float(row.relative_hint_support or 0.0)
            + float(weights["interpro_homeodomain"])
            * row.interpro_homeodomain_relative
            + float(weights["n_terminal"]) * row.n_terminal_relative
            # Length has the smallest default weight because longer is not
            # inherently better; it is only a relative completeness signal.
            + float(weights["protein_length"]) * row.protein_length_relative
        )
        row.final_score = weighted_sum / total_weight


def select_candidate_models(
    predictions: Sequence[AugustusPrediction],
    unit: PredictionWorkUnit,
    config: dict[str, Any],
    classification_config: dict[str, Any] | None = None,
    final_collection_config: dict[str, Any] | None = None,
) -> list[CandidateModelSelection]:
    """Filter, uniquely assign, and rank AUGUSTUS models per candidate.

    Candidate identity comes only from the stage-03 metadata stored on
    ``unit``.  Wrong-strand models are rejected before any probability or
    evidence metric is considered.

    Args:
        predictions: Every parsed AUGUSTUS transcript alternative.
        unit: Record-local candidate contract and complete sequence metadata.
        config: Validated ``candidate_selection`` configuration.
        classification_config: Optional structural-domain handling modes.

    Returns:
        One diagnostic row per candidate/transcript pair plus an unresolved row
        for a candidate with no eligible transcript.
    """
    rows: list[CandidateModelSelection] = []
    row_prediction: dict[int, AugustusPrediction] = {}
    row_candidate: dict[int, dict[str, Any]] = {}
    for candidate in unit.candidates:
        inferred_sublocus = candidate.get("inferred_sublocus", unit.locus)
        original_sublocus = candidate.get("original_sublocus", unit.locus)
        core = (candidate["core_start"], candidate["core_end"])
        expanded = (candidate["expanded_start"], candidate["expanded_end"])
        for prediction in predictions:
            transcript = (prediction.gene_start, prediction.gene_end)
            core_overlap = overlap_length(transcript, core, inclusive=False)
            expanded_overlap = overlap_length(
                transcript, expanded, inclusive=False
            )
            transcript_length = prediction.gene_end - prediction.gene_start
            reasons = []
            if prediction.scaffold != candidate["scaffold"]:
                reasons.append("scaffold_mismatch")
            if prediction.strand != candidate["strand"]:
                reasons.append("wrong_strand")
            if expanded_overlap < int(config["minimum_overlap_bp"]):
                reasons.append("insufficient_candidate_overlap")
            core_fraction = core_overlap / (core[1] - core[0])
            expanded_fraction = expanded_overlap / (expanded[1] - expanded[0])
            if core_fraction < float(config["minimum_core_fraction_covered"]):
                reasons.append("core_overlap_below_minimum")
            if expanded_fraction < float(
                config["minimum_expanded_fraction_covered"]
            ):
                reasons.append("expanded_overlap_below_minimum")
            if not prediction.protein or not prediction.cds_sequence:
                reasons.append("invalid_translated_cds")
            if prediction.internal_stop_count > int(
                config["maximum_internal_stop_codons"]
            ):
                reasons.append("unacceptable_internal_stop")
            if classification_config:
                if (
                    prediction.assigned_hd_type == "unclassified"
                    and classification_config["unclassified_filter_mode"] == "require"
                ):
                    reasons.append("unclassified_hd")
                if (
                    prediction.assigned_hd_type == "ambiguous"
                    and classification_config["ambiguous_filter_mode"] == "require"
                ):
                    reasons.append("ambiguous_hd")
                if (
                    prediction.pre_hd_below_minimum
                    and classification_config["pre_hd_filter_mode"] == "require"
                ):
                    reasons.append("pre_hd_below_minimum")
            if final_collection_config:
                if prediction.assigned_hd_type not in set(
                    final_collection_config["accepted_hd_types"]
                ):
                    reasons.append("hd_type_not_accepted")
                if prediction.protein_length < int(
                    final_collection_config["minimum_protein_length_aa"]
                ):
                    reasons.append("protein_below_minimum_length")
                if prediction.internal_stop_count > int(
                    final_collection_config["maximum_internal_stop_codons"]
                ):
                    reasons.append("too_many_internal_stops")
                if (
                    final_collection_config["require_complete_start"]
                    and not prediction.start_codon_complete
                ):
                    reasons.append("incomplete_start")
                if (
                    final_collection_config["require_complete_stop"]
                    and not prediction.stop_codon_complete
                ):
                    reasons.append("incomplete_stop")
            relative_support = (
                prediction.hint_support_percent / 100.0
                if prediction.hint_support_percent is not None else 0.0
            )
            nterm_type, nterm_raw = n_terminal_metric(
                prediction, inferred_sublocus
            )
            row = CandidateModelSelection(
                sample=unit.sample,
                locus=inferred_sublocus,
                original_sublocus=original_sublocus,
                inferred_sublocus=inferred_sublocus,
                record_key=unit.record_key,
                scaffold=candidate["scaffold"],
                candidate_id=candidate["candidate_id"],
                candidate_strand=candidate["strand"],
                candidate_core_start=core[0],
                candidate_core_end=core[1],
                candidate_expanded_start=expanded[0],
                candidate_expanded_end=expanded[1],
                augustus_gene_id=prediction.original_augustus_gene_id,
                augustus_transcript_id=prediction.original_augustus_transcript_id,
                prediction_id=prediction.prediction_id,
                transcript_strand=prediction.strand,
                transcript_start=prediction.gene_start,
                transcript_end=prediction.gene_end,
                augustus_probability=prediction.augustus_probability,
                eligible=not reasons,
                rejection_reason=";".join(reasons),
                core_overlap_bp=core_overlap,
                expanded_overlap_bp=expanded_overlap,
                candidate_core_fraction_covered=core_fraction,
                candidate_expanded_fraction_covered=expanded_fraction,
                transcript_fraction_overlapping_candidate=(
                    expanded_overlap / transcript_length
                ),
                hint_support_percent=prediction.hint_support_percent,
                relative_hint_support=relative_support,
                protein_length_aa=prediction.protein_length,
                hd1_best_bitscore=prediction.best_hd1_score,
                hd1_best_evalue=prediction.best_hd1_evalue,
                hd1_best_start=prediction.hd1_best_start,
                hd1_best_end=prediction.hd1_best_end,
                hd1_n_accepted_hits=prediction.hd1_n_accepted_hits,
                hd2_best_bitscore=prediction.best_hd2_score,
                hd2_best_evalue=prediction.best_hd2_evalue,
                hd2_best_start=prediction.hd2_best_start,
                hd2_best_end=prediction.hd2_best_end,
                hd2_n_accepted_hits=prediction.hd2_n_accepted_hits,
                hd_bitscore_delta=prediction.score_difference,
                structural_hd_type=prediction.assigned_hd_type,
                hd_classification_status=prediction.hd_classification_status,
                hd_best_hits_overlap=prediction.hd_best_hits_overlap,
                best_hd_start=prediction.best_hd_start,
                best_hd_end=prediction.best_hd_end,
                pre_hd_aa=prediction.pre_hd_aa,
                pre_hd_below_minimum=prediction.pre_hd_below_minimum,
                bart_hd_domain_bitscore=bart_hd_domain_bitscore(prediction),
                interpro_homeodomain_raw=prediction.interpro_homeodomain_raw,
                best_interpro_hd_bitscore=(
                    prediction.best_interpro_hd_bitscore
                ),
                best_interpro_hd_start=prediction.best_interpro_hd_start,
                best_interpro_hd_end=prediction.best_interpro_hd_end,
                best_interpro_hd_profile=prediction.best_interpro_hd_profile,
                interpro_profile_diagnostics=(
                    interpro_profile_diagnostics(prediction)
                ),
                n_terminal_metric_type=nterm_type,
                n_terminal_profile_name=prediction.nterm_profile_name,
                n_terminal_raw=nterm_raw,
                best_nterm_domain_bitscore=prediction.best_nterm_domain_bitscore,
                best_nterm_domain_evalue=prediction.best_nterm_domain_evalue,
                best_nterm_start=prediction.best_nterm_start,
                best_nterm_end=prediction.best_nterm_end,
                nterm_n_accepted_hits=prediction.nterm_n_accepted_hits,
                reaches_left_core_boundary=(
                    prediction.gene_start <= core[0] < prediction.gene_end
                ),
                reaches_right_core_boundary=(
                    prediction.gene_start < core[1] <= prediction.gene_end
                ),
                uncovered_core_bp=(core[1] - core[0]) - core_overlap,
                uncovered_expanded_bp=(
                    (expanded[1] - expanded[0]) - expanded_overlap
                ),
            )
            rows.append(row)
            row_prediction[id(row)] = prediction
            row_candidate[id(row)] = candidate

    # One transcript may overlap several candidates, but it is assigned to at
    # most one. Maximum core/expanded overlap and center distance resolve this
    # deterministically before per-candidate ranking.
    for prediction in predictions:
        compatible = [
            row for row in rows
            if row.prediction_id == prediction.prediction_id and row.eligible
        ]
        if len(compatible) > 1:
            compatible.sort(key=lambda row: (
                -row.core_overlap_bp,
                -row.expanded_overlap_bp,
                _candidate_center_distance(
                    prediction, row_candidate[id(row)]
                ),
                row.candidate_id,
            ))
            for row in compatible[1:]:
                row.eligible = False
                row.rejection_reason = "assigned_to_other_candidate"

    for candidate in unit.candidates:
        candidate_rows = [
            row for row in rows
            if row.candidate_id == candidate["candidate_id"] and row.eligible
        ]
        # Only eligible, uniquely assigned siblings define candidate-relative
        # maxima; rejected alternatives cannot distort the four-term score.
        inferred_sublocus = candidate.get("inferred_sublocus", unit.locus)
        normalize_candidate_metrics(
            candidate_rows, config["scoring_weights"][inferred_sublocus]
        )
        candidate_rows.sort(
            key=lambda row: _selection_rank_key(
                row, row_prediction[id(row)]
            )
        )
        for rank, row in enumerate(candidate_rows, 1):
            row.selected_rank = rank
        if candidate_rows:
            winner = candidate_rows[0]
            winner.selected_final = True
            prediction = row_prediction[id(winner)]
            prediction.selected_candidate_id = winner.candidate_id
            prediction.locus = winner.inferred_sublocus
            prediction.original_sublocus = winner.original_sublocus
            prediction.inferred_sublocus = winner.inferred_sublocus
            prediction.reassigned_sublocus = (
                winner.original_sublocus != winner.inferred_sublocus
            )
            prediction.selected_model = True
            prediction.associated_candidate_ids = (winner.candidate_id,)
            prediction.association_status = "selected_for_candidate"
            ambiguous = (
                len(candidate_rows) > 1
                and _major_selection_metrics(candidate_rows[0])
                == _major_selection_metrics(candidate_rows[1])
            )
            if ambiguous:
                candidate_rows[0].selection_ambiguous = True
                candidate_rows[1].selection_ambiguous = True
        else:
            rows.append(CandidateModelSelection(
                sample=unit.sample,
                locus=inferred_sublocus,
                original_sublocus=candidate.get("original_sublocus", unit.locus),
                inferred_sublocus=inferred_sublocus,
                record_key=unit.record_key,
                scaffold=candidate["scaffold"],
                candidate_id=candidate["candidate_id"],
                candidate_strand=candidate["strand"],
                candidate_core_start=candidate["core_start"],
                candidate_core_end=candidate["core_end"],
                candidate_expanded_start=candidate["expanded_start"],
                candidate_expanded_end=candidate["expanded_end"],
                rejection_reason="no_eligible_augustus_transcript",
            ))
    return sorted(rows, key=lambda row: (
        row.candidate_id,
        row.selected_rank is None,
        row.selected_rank or 0,
        row.augustus_transcript_id,
    ))


def collect_prediction(
    prediction: AugustusPrediction, config: dict[str, Any]
) -> None:
    """Apply auditable final HD collection rules to one prediction."""
    reasons = []
    if not prediction.selected_model:
        reasons.append("not_selected_for_candidate")
    accepted_types = set(config["accepted_hd_types"])
    type_ok = prediction.assigned_hd_type in accepted_types
    if not type_ok:
        reasons.append("hd_type_not_accepted")
    if prediction.protein_length < int(config["minimum_protein_length_aa"]):
        reasons.append("protein_below_minimum_length")
    if prediction.internal_stop_count > int(config["maximum_internal_stop_codons"]):
        reasons.append("too_many_internal_stops")
    if config["require_complete_start"] and not prediction.start_codon_complete:
        reasons.append("incomplete_start")
    if config["require_complete_stop"] and not prediction.stop_codon_complete:
        reasons.append("incomplete_stop")
    prediction.exclusion_reasons = tuple(reasons)
    prediction.included_in_final_results = not reasons
    flags = list(prediction.classification_flags)
    if not prediction.start_codon_complete:
        flags.append("incomplete_start")
    if not prediction.stop_codon_complete:
        flags.append("incomplete_stop")
    if prediction.internal_stop_count:
        flags.append("internal_stop")
    prediction.classification_flags = tuple(sorted(set(flags)))
    if prediction.included_in_final_results:
        prediction.final_status = f"final_{prediction.assigned_hd_type}"
    elif "protein_below_minimum_length" in reasons:
        prediction.final_status = "rejected_short_protein"
    elif "too_many_internal_stops" in reasons:
        prediction.final_status = "rejected_internal_stop"
    elif "outside_selected_region" in reasons:
        prediction.final_status = "outside_selected_region"
    elif prediction.assigned_hd_type == "ambiguous":
        prediction.final_status = "ambiguous_HD"
    elif prediction.assigned_hd_type == "unclassified":
        prediction.final_status = "unclassified_HD"
    else:
        prediction.final_status = "non_HD_augustus_prediction"


def make_alert(
    unit: PredictionWorkUnit,
    code: str,
    message: str,
    prediction_ids: Iterable[str] = (),
    candidate_ids: Iterable[str] = (),
    neighborhood_ids: Iterable[str] = (),
) -> dict[str, str]:
    """Create one deterministic non-fatal pipeline alert row."""
    return {
        "record_key": unit.record_key,
        "sample": unit.sample,
        "locus": unit.locus,
        "alert_code": code,
        "severity": "WARNING",
        "message": message,
        "prediction_ids": ",".join(sorted(prediction_ids)),
        "candidate_ids": ",".join(sorted(candidate_ids)),
        "neighborhood_ids": ",".join(sorted(neighborhood_ids)),
    }


def build_record_alerts(
    unit: PredictionWorkUnit,
    predictions: Sequence[AugustusPrediction],
    hits: Sequence[HMMHit],
) -> list[dict[str, str]]:
    """Build all non-fatal record- and prediction-level audit alerts."""
    alerts = []
    if not predictions:
        return [make_alert(
            unit, "no_augustus_predictions", "AUGUSTUS produced no genes."
        )]
    final = [item for item in predictions if item.included_in_final_results]
    hd1 = [item for item in final if item.assigned_hd_type == "HD1"]
    hd2 = [item for item in final if item.assigned_hd_type == "HD2"]
    if not any(
        item.assigned_hd_type in {"HD1", "HD2", "ambiguous"}
        for item in predictions
    ):
        alerts.append(make_alert(
            unit, "no_HD_hits", "No protein had a qualifying HD profile."
        ))
    if hd1 and not hd2:
        alerts.append(make_alert(
            unit, "only_HD1_detected",
            "Only final HD1 predictions were detected.",
        ))
    if hd2 and not hd1:
        alerts.append(make_alert(
            unit, "only_HD2_detected",
            "Only final HD2 predictions were detected.",
        ))
    if len(hd1) > 1:
        alerts.append(make_alert(
            unit, "multiple_HD1_predictions",
            "Multiple final HD1 genes were retained.",
            [item.prediction_id for item in hd1],
        ))
    if len(hd2) > 1:
        alerts.append(make_alert(
            unit, "multiple_HD2_predictions",
            "Multiple final HD2 genes were retained.",
            [item.prediction_id for item in hd2],
        ))
    if len(final) > 2:
        alerts.append(make_alert(
            unit, "more_than_two_final_HD",
            "More than two final HD genes were retained.",
            [item.prediction_id for item in final],
        ))
    for prediction in predictions:
        for code in prediction.classification_flags:
            alerts.append(make_alert(
                unit, code, f"{prediction.prediction_id}: {code}",
                [prediction.prediction_id],
            ))
        if prediction.association_status in {
            "outside_selected_neighborhood", "unassociated"
        }:
            alerts.append(make_alert(
                unit, "prediction_outside_selected_neighborhood",
                f"{prediction.prediction_id} lies outside selected neighborhoods.",
                [prediction.prediction_id],
            ))
        if len(prediction.associated_candidate_ids) > 1:
            alerts.append(make_alert(
                unit, "prediction_spans_several_candidates",
                f"{prediction.prediction_id} overlaps several candidates.",
                [prediction.prediction_id], prediction.associated_candidate_ids,
            ))
    qualifying_by_protein = defaultdict(int)
    for hit in hits:
        if hit.model_type in {"HD1", "HD2"}:
            qualifying_by_protein[hit.protein_id] += int(hit.qualifying)
    for protein_id, count in qualifying_by_protein.items():
        if count > 1:
            alerts.append(make_alert(
                unit, "multiple_homeodomains",
                f"{protein_id} has {count} qualifying domains.", [protein_id],
            ))
    for neighborhood in unit.neighborhoods:
        if not any(
            item.included_in_final_results
            and neighborhood["start"] <= item.gene_start
            and item.gene_end <= neighborhood["end"]
            for item in predictions
        ):
            alerts.append(make_alert(
                unit, "selected_neighborhood_without_final_HD",
                f"{neighborhood['neighborhood_id']} has no final HD prediction.",
                neighborhood_ids=[neighborhood["neighborhood_id"]],
            ))
    unique = {tuple(row[column] for column in ALERT_COLUMNS): row for row in alerts}
    return [unique[key] for key in sorted(unique)]


def bool_arg(value: bool) -> str:
    """Return lowercase AUGUSTUS boolean syntax."""
    return str(bool(value)).lower()


def build_augustus_command(
    executable: Path,
    unit: PredictionWorkUnit,
    input_fasta: Path,
    hints_gff: Path,
    extrinsic: Path,
    config: dict[str, Any],
    use_hints: bool,
) -> list[str]:
    """Build the verified AUGUSTUS 3.5.0 complete-record command."""
    command = [
        str(executable),
        f"--species={config['species']}",
        "--gff3=on",
        f"--UTR={'on' if config['predict_utr'] else 'off'}",
        f"--alternatives-from-evidence={bool_arg(config['alternatives_from_evidence'])}",
        "--alternatives-from-sampling=true",
        "--protein=on",
    ]
    if use_hints:
        command.extend((
            f"--hintsfile={hints_gff}",
            f"--extrinsicCfgFile={extrinsic}",
        ))
    command.extend(map(str, config["extra_args"]))
    command.append(str(input_fasta))
    return command


def build_hmmer_command(
    executable: Path,
    model: Path,
    proteins: Path,
    domtblout: Path,
    config: dict[str, Any],
    threshold_mode: str | None = None,
) -> list[str]:
    """Build one batched HMMER search over every work-unit protein.

    Args:
        executable: Resolved ``hmmsearch`` executable.
        model: One Bart, InterPro, or Aa N-terminal HMM path.
        proteins: Work-unit alternative-protein FASTA.
        domtblout: Machine-readable domain output path.
        config: Validated HMMER execution configuration.
        threshold_mode: Optional ranking-profile threshold mode. ``cut_ga``
            adds the HMMER model cutoff; E-value acceptance is applied after
            parsing.

    Returns:
        Exact command argument vector.
    """
    command = [
        str(executable),
        "--cpu", str(config["cpu_per_model"]),
        "--noali",
        "--domtblout", str(domtblout),
    ]
    if threshold_mode == "cut_ga":
        command.append("--cut_ga")
    command.extend(map(str, config["extra_args"]))
    command.extend((str(model), str(proteins)))
    return command


def _ranking_profile_thresholds(rule: dict[str, Any]) -> dict[str, float]:
    """Translate one ranking-profile rule into domtblout acceptance limits."""
    return {
        "minimum_domain_score": 0.0,
        "maximum_domain_evalue": (
            float("inf") if rule["threshold_mode"] == "cut_ga"
            else float(rule["maximum_domain_evalue"])
        ),
        "minimum_hmm_coverage": 0.0,
    }


def run_hmmer_panel(
    directory: Path,
    proteins_path: Path,
    predictions: Sequence[AugustusPrediction],
    config: dict[str, Any],
    hmmsearch_executable: Path,
) -> tuple[list[dict[str, Any]], list[HMMHit]]:
    """Run Bart, InterPro, and locus-appropriate N-terminal HMM searches.

    Every search receives the single FASTA containing all AUGUSTUS alternatives
    for this work unit. At most two searches run concurrently, matching the
    stage CPU accounting. Raw files live in a temporary directory by default
    and are retained under ``hmmer_raw`` only when explicitly requested.

    Args:
        directory: Isolated stage-04 work-unit directory.
        proteins_path: Alternative-protein FASTA.
        predictions: Parsed AUGUSTUS alternatives.
        config: Complete validated stage configuration.
        hmmsearch_executable: Resolved executable.

    Returns:
        Command metadata and every parsed structural/ranking domain row.

    Raises:
        StageCommandError: If any HMMER command fails.
        PredictionParseError: If any domtblout is malformed.
    """
    keep_raw = bool(config["hmmer"]["keep_raw_outputs"])
    temporary: tempfile.TemporaryDirectory[str] | None = None
    if keep_raw:
        raw_root = directory / "hmmer_raw"
        if raw_root.exists():
            shutil.rmtree(raw_root)
        raw_root.mkdir(parents=True)
    else:
        temporary = tempfile.TemporaryDirectory(prefix=".hmmer-", dir=directory)
        raw_root = Path(temporary.name)
    prediction_map = {item.protein_id: item for item in predictions}
    tasks: list[tuple[str, Path, dict[str, Any], str | None]] = [
        (
            "HD1", Path(config["hmmer"]["hd1_model"]),
            config["classification"]["hd1"], None,
        ),
        (
            "HD2", Path(config["hmmer"]["hd2_model"]),
            config["classification"]["hd2"], None,
        ),
    ]
    for profile_name, rule in sorted(
        config["hmmer"]["interpro_homeodomain"]["profiles"].items()
    ):
        tasks.append((
            f"INTERPRO:{profile_name}", Path(rule["hmm"]),
            _ranking_profile_thresholds(rule), rule["threshold_mode"],
        ))
    if predictions and predictions[0].locus == "mat_Aa":
        for hd_type in ("HD1", "HD2"):
            rule = config["hmmer"]["aa_nterminal"][hd_type]
            tasks.append((
                f"AA_NTERM_{hd_type}",
                Path(rule["hmm"]),
                _ranking_profile_thresholds(rule),
                rule["threshold_mode"],
            ))

    def run_one(
        task: tuple[str, Path, dict[str, Any], str | None]
    ) -> tuple[dict[str, Any], list[HMMHit]]:
        """Execute and parse one profile against the shared protein FASTA."""
        label, model, thresholds, threshold_mode = task
        safe_label = safe_identifier(label.lower().replace(":", "_"))
        domtbl = raw_root / f"{safe_label}.domtblout"
        command = build_hmmer_command(
            hmmsearch_executable, model, proteins_path, domtbl,
            config["hmmer"], threshold_mode,
        )
        metadata = run_command(
            label.lower(), command,
            raw_root / f"{safe_label}.stdout.log",
            raw_root / f"{safe_label}.stderr.log",
            None,
        )
        return metadata, parse_domtblout(
            domtbl, label, prediction_map, thresholds
        )

    try:
        if config["hmmer"]["run_models_in_parallel"] and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(2, len(tasks))) as executor:
                parsed = list(executor.map(run_one, tasks))
        else:
            parsed = [run_one(task) for task in tasks]
        commands = [item[0] for item in parsed]
        all_hits = sorted(
            (hit for _, hits in parsed for hit in hits),
            key=lambda hit: (hit.protein_id, hit.model_type, hit.domain_index),
        )
        return commands, all_hits
    finally:
        if temporary is not None:
            temporary.cleanup()


def run_command(
    stage: str,
    command: Sequence[str],
    stdout_path: Path,
    stderr_path: Path,
    command_path: Path | None,
    environment: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run one external tool and return exact command metadata."""
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("%s command: %s", stage, shlex.join(command))
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        result = subprocess.run(
            list(command), stdout=stdout, stderr=stderr, check=False,
            env=environment,
        )
    if stage == "augustus":
        # AUGUSTUS emits its GFF3 on stdout. Preserve that machine-readable
        # stream unchanged, and also append it to the single diagnostic log so
        # the requested log contains both process streams without another file.
        with stderr_path.open("a", encoding="utf-8") as combined, stdout_path.open(
            encoding="utf-8"
        ) as augustus_stdout:
            combined.write("\n# --- AUGUSTUS stdout (also augustus.gff3) ---\n")
            shutil.copyfileobj(augustus_stdout, combined)
    payload = {
        "stage": stage,
        "command": list(command),
        "return_code": result.returncode,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "environment": {
            "AUGUSTUS_CONFIG_PATH": (environment or {}).get("AUGUSTUS_CONFIG_PATH")
        } if stage == "augustus" else {},
        "completed_at": utc_timestamp(),
    }
    if result.returncode:
        raise StageCommandError(
            stage, command, result.returncode, stdout_path, stderr_path
        )
    return payload


def render_fasta(records: Iterable[tuple[str, str]]) -> str:
    """Render deterministic wrapped FASTA records."""
    lines = []
    for header, sequence in records:
        lines.append(f">{header}")
        lines.extend(sequence[index:index + 80] for index in range(0, len(sequence), 80))
    return "\n".join(lines) + ("\n" if lines else "")


def fasta_header(prediction: AugustusPrediction) -> str:
    """Build the traceable final-stage FASTA header for one prediction."""
    return " ".join((
        prediction.protein_id,
        "source=augustus",
        f"sample={prediction.sample}",
        f"locus={prediction.locus}",
        f"original_sublocus={prediction.original_sublocus or prediction.locus}",
        f"inferred_sublocus={prediction.inferred_sublocus or prediction.locus}",
        f"reassigned={str(prediction.reassigned_sublocus).lower()}",
        f"contig={prediction.scaffold}",
        f"work_unit_id={prediction.record_key}",
        f"hd_type={prediction.assigned_hd_type}",
        f"strand={prediction.strand}",
        f"gene_id={prediction.gene_id}",
        f"transcript_id={prediction.transcript_id}",
        f"record_key={prediction.record_key}",
        "candidate_ids=" + (";".join(prediction.associated_candidate_ids) or "."),
        "neighborhood_ids=" + (";".join(prediction.associated_neighborhood_ids) or "."),
    ))


def prediction_row(prediction: AugustusPrediction) -> dict[str, Any]:
    """Convert one prediction to the complete audit table schema."""
    start_1, end_1 = half_open_to_inclusive(
        prediction.gene_start, prediction.gene_end
    )
    return {
        "prediction_id": prediction.prediction_id,
        "gene_id": prediction.gene_id,
        "transcript_id": prediction.transcript_id,
        "protein_id": prediction.protein_id,
        "original_augustus_gene_id": prediction.original_augustus_gene_id,
        "original_augustus_transcript_id": prediction.original_augustus_transcript_id,
        "record_key": prediction.record_key,
        "sample": prediction.sample,
        "locus": prediction.locus,
        "region_type": prediction.region_type,
        "scaffold": prediction.scaffold,
        "strand": prediction.strand,
        "gene_start_0based": prediction.gene_start,
        "gene_end_0based_exclusive": prediction.gene_end,
        "gene_start_1based": start_1,
        "gene_end_1based_inclusive": end_1,
        "gene_span_bp": prediction.gene_end - prediction.gene_start,
        "CDS_part_count": len(prediction.cds_parts),
        "intron_count": prediction.intron_count,
        "protein_length": prediction.protein_length,
        "CDS_length_nt": prediction.cds_length_nt,
        "start_codon_complete": str(prediction.start_codon_complete).lower(),
        "stop_codon_complete": str(prediction.stop_codon_complete).lower(),
        "internal_stop_count": prediction.internal_stop_count,
        "prediction_mode": prediction.prediction_mode,
        "source_fasta": str(prediction.source_fasta),
        "source_record": prediction.source_record,
        "translation_flags": ",".join(prediction.translation_flags),
    }


def classification_row(prediction: AugustusPrediction) -> dict[str, Any]:
    """Convert one classified protein to its public table schema."""
    return {
        "protein_id": prediction.protein_id,
        "prediction_id": prediction.prediction_id,
        "gene_id": prediction.gene_id,
        "transcript_id": prediction.transcript_id,
        "record_key": prediction.record_key,
        "sample": prediction.sample,
        "locus": prediction.locus,
        "region_type": prediction.region_type,
        "scaffold": prediction.scaffold,
        "strand": prediction.strand,
        "gene_start": prediction.gene_start + 1,
        "gene_end": prediction.gene_end,
        "protein_length": prediction.protein_length,
        "internal_stop_count": prediction.internal_stop_count,
        "prediction_mode": prediction.prediction_mode,
        "associated_candidate_ids": ",".join(prediction.associated_candidate_ids),
        "associated_neighborhood_ids": ",".join(prediction.associated_neighborhood_ids),
        "association_status": prediction.association_status,
        "best_hd1_score": prediction.best_hd1_score,
        "best_hd1_evalue": prediction.best_hd1_evalue,
        "best_hd1_hmm_coverage": prediction.best_hd1_hmm_coverage,
        "best_hd2_score": prediction.best_hd2_score,
        "best_hd2_evalue": prediction.best_hd2_evalue,
        "best_hd2_hmm_coverage": prediction.best_hd2_hmm_coverage,
        "score_difference": prediction.score_difference,
        "assigned_hd_type": prediction.assigned_hd_type,
        "assignment_reason": prediction.assignment_reason,
        "final_status": prediction.final_status,
        "included_in_final_results": str(prediction.included_in_final_results).lower(),
        "exclusion_reasons": ",".join(prediction.exclusion_reasons),
        "classification_flags": ",".join(prediction.classification_flags),
    }


def hmm_row(hit: HMMHit) -> dict[str, Any]:
    """Convert one HMM domain hit to a TSV-ready mapping."""
    row = asdict(hit)
    row["qualifying"] = str(hit.qualifying).lower()
    row["rejection_reasons"] = ",".join(hit.rejection_reasons)
    return row


def model_selection_row(selection: CandidateModelSelection) -> dict[str, Any]:
    """Convert one candidate-alternative decision to a TSV-ready mapping."""
    values = asdict(selection)
    values["transcript_id"] = selection.augustus_transcript_id
    values["gene_id"] = selection.augustus_gene_id
    values["selected"] = selection.selected_final
    values["assigned_hd_type"] = selection.structural_hd_type
    row = {column: values.get(column) for column in MODEL_SELECTION_COLUMNS}
    for key in (
        "eligible", "reaches_left_core_boundary",
        "reaches_right_core_boundary", "selected",
        "selection_ambiguous", "pre_hd_below_minimum",
    ):
        row[key] = str(row[key]).lower()
    return row


def render_prediction_gff(
    predictions: Sequence[AugustusPrediction], final_only: bool = False
) -> str:
    """Render rewritten deterministic gene, mRNA, and CDS features."""
    lines = ["##gff-version 3"]
    for prediction in predictions:
        if final_only and not prediction.included_in_final_results:
            continue
        start, end = half_open_to_inclusive(prediction.gene_start, prediction.gene_end)
        gene_attrs = (
            f"ID={prediction.gene_id};hd_type={prediction.assigned_hd_type};"
            f"final_status={prediction.final_status};record_key={prediction.record_key}"
        )
        lines.append(
            f"{prediction.scaffold}\tAUGUSTUS\tgene\t{start}\t{end}\t.\t"
            f"{prediction.strand}\t.\t{gene_attrs}"
        )
        lines.append(
            f"{prediction.scaffold}\tAUGUSTUS\tmRNA\t{start}\t{end}\t.\t"
            f"{prediction.strand}\t.\tID={prediction.transcript_id};"
            f"Parent={prediction.gene_id}"
        )
        ordered = sorted(prediction.cds_parts, key=lambda item: item[0])
        for index, (part_start, part_end, phase) in enumerate(ordered, 1):
            cds_start, cds_end = half_open_to_inclusive(part_start, part_end)
            lines.append(
                f"{prediction.scaffold}\tAUGUSTUS\tCDS\t{cds_start}\t"
                f"{cds_end}\t.\t{prediction.strand}\t{phase}\t"
                f"ID={prediction.transcript_id}.cds.{index};"
                f"Parent={prediction.transcript_id}"
            )
    return "\n".join(lines) + "\n"


def record_dir(root: Path, unit: PredictionWorkUnit) -> Path:
    """Return one isolated final-stage work directory."""
    return PipelinePaths(root).contig(
        unit.sample, unit.locus, unit.record_key
    ).prediction_dir


def write_parsed_record_outputs(
    directory: Path, result: PredictionWorkUnitResult
) -> None:
    """Atomically write all per-record parsed and final products."""
    predictions = result.predictions
    final = [item for item in predictions if item.included_in_final_results]
    outputs = {
        "proteins.faa": render_fasta(
            (fasta_header(item), item.protein) for item in predictions
        ),
        "cds.fna": render_fasta(
            (fasta_header(item), item.cds_sequence) for item in predictions
        ),
        "final_HD.faa": render_fasta(
            (fasta_header(item), item.protein) for item in final
        ),
        "proteins.selected.faa": render_fasta(
            (fasta_header(item), item.protein)
            for item in predictions if item.selected_model
        ),
        "augustus.alternatives.gff3": render_prediction_gff(predictions),
        "augustus.selected.gff3": render_prediction_gff(
            [item for item in predictions if item.selected_model]
        ),
        "final_HD.gff3": render_prediction_gff(final, True),
    }
    for filename, text in outputs.items():
        path = directory / filename
        if text:
            atomic_write_text(path, text)
        else:
            path.unlink(missing_ok=True)
    tables = {
        "candidate_model_ranking.tsv": (
            MODEL_SELECTION_COLUMNS,
            [model_selection_row(item) for item in result.model_selections if item.eligible],
        ),
        "candidate_model_rejections.tsv": (
            MODEL_SELECTION_COLUMNS,
            [model_selection_row(item) for item in result.model_selections if not item.eligible],
        ),
    }
    for filename, (columns, rows) in tables.items():
        # Empty tables remain explicit schema-bearing stage products. This is
        # important for skipped/no-prediction records and downstream auditing.
        atomic_write_tsv(directory / filename, columns, rows)


def process_work_unit(
    unit: PredictionWorkUnit,
    root: Path,
    config: dict[str, Any],
    augustus_executable: Path,
    hmmsearch_executable: Path,
    augustus_config_path: Path,
) -> PredictionWorkUnitResult:
    """Run sequential record-local prediction, HMMER, and collection stages."""
    directory = record_dir(root, unit)
    directory.mkdir(parents=True, exist_ok=True)
    input_copy = directory / ".input_record.fasta"
    sequence_text = unit.sequence
    if not sequence_text and unit.input_fasta.is_file():
        source_records = list(iter_raw_fasta(unit.input_fasta))
        if len(source_records) != 1:
            raise ValueError(
                f"Prediction work-unit FASTA must contain one record: {unit.input_fasta}"
            )
        sequence_text = source_records[0][2].upper()
    atomic_write_text(
        input_copy,
        f">{unit.source_record}\n"
        + "\n".join(
            sequence_text[offset : offset + 80]
            for offset in range(0, len(sequence_text), 80)
        )
        + "\n",
    )
    sequence = validate_single_record_fasta(
        input_copy, unit.source_record, unit.sequence_length
    )
    no_hints_policy = config["augustus"]["records_without_hints"]
    if not unit.hint_count and no_hints_policy == "skip":
        model_selections = select_candidate_models(
            [], unit, config["candidate_selection"]
        )
        result = PredictionWorkUnitResult(
            unit.record_key,
            "skipped_no_hints",
            "skipped",
            model_selections=model_selections,
            alerts=[
                make_alert(
                    unit,
                    "candidate_unresolved",
                    f"{row.candidate_id} was not evaluated because the record "
                    "has no emitted hints and records_without_hints=skip.",
                    candidate_ids=[row.candidate_id],
                )
                for row in model_selections
            ],
        )
        input_copy.unlink(missing_ok=True)
        write_parsed_record_outputs(directory, result)
        return result
    if not unit.hint_count and no_hints_policy == "error":
        input_copy.unlink(missing_ok=True)
        return PredictionWorkUnitResult(
            unit.record_key, "failed_collection", "none",
            error="Record has no hints and records_without_hints=error",
        )
    use_hints = bool(unit.hint_count)
    prediction_mode = "hints" if use_hints else "ab_initio"
    augustus_command = build_augustus_command(
        augustus_executable, unit, input_copy, unit.hints_gff,
        Path(config["augustus"]["extrinsic_config"]), config["augustus"], use_hints,
    )
    environment = os.environ.copy()
    environment["AUGUSTUS_CONFIG_PATH"] = str(augustus_config_path)
    try:
        command_meta = run_command(
            "augustus", augustus_command,
            directory / "augustus.gff3",
            directory / "augustus.log",
            None,
            environment,
        )
        predictions = parse_augustus_gff(
            directory / "augustus.gff3", unit, sequence, prediction_mode
        )
    except Exception as exc:
        input_copy.unlink(missing_ok=True)
        return PredictionWorkUnitResult(
            unit.record_key, "failed_augustus", prediction_mode,
            commands=[locals().get("command_meta", {"command": augustus_command})],
            error=f"{type(exc).__name__}: {exc}",
        )
    if not predictions:
        result = PredictionWorkUnitResult(
            unit.record_key, "no_augustus_predictions", prediction_mode,
            model_selections=select_candidate_models(
                [], unit, config["candidate_selection"]
            ),
            alerts=[make_alert(
                unit, "no_augustus_predictions", "AUGUSTUS produced no genes."
            )],
            commands=[command_meta],
        )
        input_copy.unlink(missing_ok=True)
        if config["augustus"]["zero_predictions_fatal"]:
            result.status = "failed_augustus"
            result.error = "AUGUSTUS produced no predictions"
        write_parsed_record_outputs(directory, result)
        return result
    proteins_path = directory / "proteins.faa"
    atomic_write_text(proteins_path, render_fasta(
        (item.protein_id, item.protein) for item in predictions
    ))
    try:
        hmmer_commands, hits = run_hmmer_panel(
            directory, proteins_path, predictions, config,
            hmmsearch_executable,
        )
    except Exception as exc:
        input_copy.unlink(missing_ok=True)
        return PredictionWorkUnitResult(
            unit.record_key, "failed_hmmer", prediction_mode,
            predictions=predictions, commands=[command_meta],
            error=f"{type(exc).__name__}: {exc}",
        )
    try:
        by_protein: dict[str, list[HMMHit]] = defaultdict(list)
        for hit in hits:
            by_protein[hit.protein_id].append(hit)
        for prediction in predictions:
            classify_prediction(
                prediction, by_protein[prediction.protein_id],
                config["classification"],
            )
            interpro_config = config["hmmer"]["interpro_homeodomain"]
            assign_interpro_homeodomain_diagnostics(
                prediction,
                by_protein[prediction.protein_id],
                interpro_config["aggregation"],
                tuple(interpro_config["profiles"]),
            )
            assign_aa_nterminal_diagnostics(
                prediction,
                by_protein[prediction.protein_id],
                (
                    Path(
                        config["hmmer"]["aa_nterminal"]
                        [prediction.assigned_hd_type]["hmm"]
                    ).stem
                    if prediction.assigned_hd_type in {"HD1", "HD2"}
                    else None
                ),
            )
        model_selections = select_candidate_models(
            predictions, unit, config["candidate_selection"],
            config["classification"],
            config["final_collection"],
        )
        for prediction in predictions:
            collect_prediction(prediction, config["final_collection"])
        alerts = build_record_alerts(unit, predictions, hits)
        for row in model_selections:
            if row.rejection_reason == "no_eligible_augustus_transcript":
                alerts.append(make_alert(
                    unit,
                    "candidate_unresolved",
                    f"{row.candidate_id} has no eligible AUGUSTUS transcript.",
                    candidate_ids=[row.candidate_id],
                ))
            elif row.selection_ambiguous and row.selected_rank == 1:
                alerts.append(make_alert(
                    unit,
                    "candidate_model_selection_ambiguous",
                    f"{row.candidate_id} has tied leading AUGUSTUS alternatives.",
                    candidate_ids=[row.candidate_id],
                ))
    except Exception as exc:
        input_copy.unlink(missing_ok=True)
        return PredictionWorkUnitResult(
            unit.record_key, "failed_collection", prediction_mode,
            predictions=predictions, hmm_hits=hits,
            commands=[command_meta, *locals().get("hmmer_commands", [])],
            error=f"{type(exc).__name__}: {exc}",
        )
    status = (
        "completed" if any(item.included_in_final_results for item in predictions)
        else "completed_no_final_hd"
    )
    result = PredictionWorkUnitResult(
        record_key=unit.record_key,
        status=status,
        prediction_mode=prediction_mode,
        predictions=predictions,
        hmm_hits=hits,
        model_selections=model_selections,
        alerts=alerts,
        commands=[command_meta, *hmmer_commands],
    )
    write_parsed_record_outputs(directory, result)
    input_copy.unlink(missing_ok=True)
    return result


def result_payload(result: PredictionWorkUnitResult) -> dict[str, Any]:
    """Serialize one work-unit result for safe resume."""
    predictions = []
    for item in result.predictions:
        row = asdict(item)
        row["source_fasta"] = str(item.source_fasta)
        predictions.append(row)
    return {
        "status": result.status,
        "prediction_mode": result.prediction_mode,
        "predictions": predictions,
        # Full domain rows are transient; compact summaries live on each
        # prediction and in candidate_model_ranking.tsv.
        "hmm_hits": [],
        "model_selections": [asdict(item) for item in result.model_selections],
        "alerts": result.alerts,
        "commands": result.commands,
        "error": result.error,
    }


def restore_result(record_key: str, payload: dict[str, Any]) -> PredictionWorkUnitResult:
    """Restore a validated per-record result from the contig manifest."""
    data = payload["result"]
    predictions = []
    for item in data["predictions"]:
        item["source_fasta"] = Path(item["source_fasta"])
        for key in (
            "cds_parts", "translation_flags", "associated_candidate_ids",
            "associated_neighborhood_ids", "exclusion_reasons",
            "classification_flags",
        ):
            item[key] = tuple(
                tuple(value) if key == "cds_parts" else value
                for value in item[key]
            )
        predictions.append(AugustusPrediction(**item))
    hits = []
    for item in data["hmm_hits"]:
        item["rejection_reasons"] = tuple(item["rejection_reasons"])
        hits.append(HMMHit(**item))
    model_selections = [
        CandidateModelSelection(**item)
        for item in data.get("model_selections", [])
    ]
    return PredictionWorkUnitResult(
        record_key=record_key,
        status=data["status"],
        prediction_mode=data["prediction_mode"],
        predictions=predictions,
        hmm_hits=hits,
        model_selections=model_selections,
        alerts=list(data["alerts"]),
        commands=list(data["commands"]),
        error=data.get("error"),
        reused=True,
    )


def relevant_signature(
    unit: PredictionWorkUnit,
    upstream_hash: str,
    config: dict[str, Any],
    augustus_executable: Path,
    augustus_version: str,
    hmmsearch_executable: Path,
    hmmsearch_version: str,
) -> dict[str, str]:
    """Calculate all independent resume-invalidation signatures."""
    return {
        "sequence_sha256": (
            hashlib.sha256(unit.sequence.encode("utf-8")).hexdigest()
            if unit.sequence
            else sha256_file(unit.input_fasta)
        ),
        "hints_sha256": (
            sha256_file(unit.hints_gff) if unit.hints_gff.is_file() else "no_hints"
        ),
        "association_input_sha256": configuration_hash({
            "candidates": unit.candidates,
            "neighborhoods": unit.neighborhoods,
        }),
        "extrinsic_config_sha256": sha256_file(Path(config["augustus"]["extrinsic_config"])),
        "hd1_hmm_sha256": sha256_file(Path(config["hmmer"]["hd1_model"])),
        "hd2_hmm_sha256": sha256_file(Path(config["hmmer"]["hd2_model"])),
        "interpro_homeodomain_hmms_sha256": configuration_hash({
            name: sha256_file(Path(rule["hmm"]))
            for name, rule in sorted(
                config["hmmer"]["interpro_homeodomain"]["profiles"].items()
            )
        }),
        "aa_nterminal_hmms_sha256": configuration_hash({
            hd_type: sha256_file(Path(rule["hmm"]))
            for hd_type, rule in sorted(
                config["hmmer"]["aa_nterminal"].items()
            )
        }),
        "augustus_version": augustus_version,
        "hmmsearch_version": hmmsearch_version,
        "settings_sha256": configuration_hash({
            "augustus": config["augustus"],
            "hmmer": config["hmmer"],
            "classification": config["classification"],
            "candidate_selection": config["candidate_selection"],
            "final_collection": config["final_collection"],
            "augustus_executable": str(augustus_executable),
            "augustus_version": augustus_version,
            "hmmsearch_executable": str(hmmsearch_executable),
            "hmmsearch_version": hmmsearch_version,
        }),
    }


def write_status(
    root: Path,
    unit: PredictionWorkUnit,
    result: PredictionWorkUnitResult,
    signatures: dict[str, str],
    hash_outputs: bool,
) -> list[Path]:
    """Atomically update the sole per-contig manifest after prediction."""
    directory = record_dir(root, unit)
    expected_names = (
        "augustus.gff3", "augustus.log", "augustus.alternatives.gff3",
        "augustus.selected.gff3", "proteins.faa", "proteins.selected.faa", "cds.fna",
        "candidate_model_ranking.tsv", "candidate_model_rejections.tsv",
        "final_HD.faa", "final_HD.gff3",
    )
    required = [directory / name for name in expected_names if (directory / name).is_file()]
    outputs = {
        path.name: {
            "path": relative_path(path, root),
            "sha256": sha256_file(path) if hash_outputs else None,
            "size_bytes": path.stat().st_size,
        }
        for path in required
    }
    manifest_path = directory.parent / "contig_manifest.json"
    identity = load_contig_manifest(manifest_path, unit.record_key)["work_unit"]
    final = [item for item in result.predictions if item.included_in_final_results]
    section = {
        "status": result.status,
        "config_sha256": signatures["settings_sha256"],
        "input_signature": configuration_hash(signatures),
        "signatures": signatures,
        "completed_at": utc_timestamp(),
        "augustus_version": signatures.get("augustus_version"),
        "hmmer_version": signatures.get("hmmsearch_version"),
        "augustus_gene_count": len(result.predictions),
        "augustus_protein_count": len(result.predictions),
        "candidate_count": len(unit.candidates),
        "selected_candidate_model_count": sum(
            item.selected_final for item in result.model_selections
        ),
        "unresolved_candidate_count": sum(
            item.rejection_reason == "no_eligible_augustus_transcript"
            for item in result.model_selections
        ),
        "HD1_count": sum(item.assigned_hd_type == "HD1" for item in result.predictions),
        "HD2_count": sum(item.assigned_hd_type == "HD2" for item in result.predictions),
        "ambiguous_HD_count": sum(
            item.assigned_hd_type == "ambiguous" for item in result.predictions
        ),
        "unclassified_HD_count": sum(
            item.assigned_hd_type == "unclassified" for item in result.predictions
        ),
        "final_HD1_count": sum(item.assigned_hd_type == "HD1" for item in final),
        "final_HD2_count": sum(item.assigned_hd_type == "HD2" for item in final),
        "final_HD_count": len(final),
        "outputs": outputs,
        "commands": {
            item.get("stage", f"command_{index}"): item
            for index, item in enumerate(result.commands, 1)
        },
        "cached_result": result_payload(result),
        "error": result.error,
    }
    update_contig_manifest(
        manifest_path, identity, STAGE_NAME, section, result.alerts
    )
    return required


def resume_valid(
    path: Path,
    root: Path,
    signatures: dict[str, str],
    verify_hashes: bool,
) -> bool:
    """Validate complete per-record state before reuse."""
    reusable = {
        "completed", "completed_no_final_hd", "skipped_no_hints",
        "no_augustus_predictions",
    }
    try:
        payload = load_contig_manifest(path)
        section = payload["stages"][STAGE_NAME]
        if section.get("status") not in reusable:
            return False
        if section.get("signatures") != signatures or "cached_result" not in section:
            return False
        if verify_hashes:
            for entry in section.get("outputs", {}).values():
                output = root / entry["path"]
                if not output.is_file() or (
                    entry.get("sha256") and sha256_file(output) != entry["sha256"]
                ):
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


SAMPLE_SUMMARY_COLUMNS = (
    "sample", "contig_count_total", "mat_Aa_contig_count",
    "mat_Ab_contig_count", "unknown_locus_contig_count",
    "miniprot_alignment_count_total", "passing_miniprot_alignment_count",
    "mat_Aa_passing_miniprot_alignment_count",
    "mat_Ab_passing_miniprot_alignment_count", "contigs_with_no_miniprot_hit",
    "gene_candidate_count", "mat_Aa_gene_candidate_count",
    "mat_Ab_gene_candidate_count", "candidate_neighborhood_count",
    "mat_Aa_candidate_neighborhood_count",
    "mat_Ab_candidate_neighborhood_count", "selected_neighborhood_count",
    "mat_Aa_selected_neighborhood_count", "mat_Ab_selected_neighborhood_count",
    "hint_count", "hint_group_count", "contigs_with_no_hints",
    "augustus_gene_prediction_count", "augustus_protein_prediction_count",
    "mat_Aa_augustus_gene_prediction_count",
    "mat_Ab_augustus_gene_prediction_count",
    "augustus_predictions_overlapping_selected_candidates",
    "augustus_predictions_inside_selected_neighborhoods",
    "augustus_predictions_unassociated", "classified_HD1_count",
    "classified_HD2_count", "classified_ambiguous_count",
    "classified_unclassified_count", "mat_Aa_classified_HD1_count",
    "mat_Aa_classified_HD2_count", "mat_Ab_classified_HD1_count",
    "mat_Ab_classified_HD2_count", "final_HD1_count", "final_HD2_count",
    "final_HD_count_total", "mat_Aa_final_HD1_count", "mat_Aa_final_HD2_count",
    "mat_Aa_final_HD_count", "mat_Ab_final_HD1_count",
    "mat_Ab_final_HD2_count", "mat_Ab_final_HD_count",
    "candidate_to_augustus_difference", "candidate_to_final_HD_difference",
    "augustus_to_final_HD_difference", "completed_contig_count",
    "empty_contig_count", "skipped_contig_count", "failed_contig_count",
    "multiple_HD1_flag", "multiple_HD2_flag", "more_than_two_final_HD_flag",
    "no_final_HD_flag", "sample_has_failures", "alert_codes",
    "final_gene_ids", "final_protein_ids",
)

CONTIG_SUMMARY_COLUMNS = (
    "work_unit_id", "sample", "locus", "contig_id", "contig_key",
    "region_type", "sequence_length", "stage_01_status",
    "miniprot_alignment_count_total", "passing_miniprot_alignment_count",
    "stage_02_status", "gene_candidate_count",
    "candidate_neighborhood_count", "selected_neighborhood_count",
    "selection_policy", "stage_03_status", "hint_count", "hint_group_count",
    "stage_04_status", "augustus_gene_prediction_count",
    "augustus_protein_prediction_count", "classified_HD1_count",
    "classified_HD2_count", "classified_ambiguous_count",
    "classified_unclassified_count", "final_HD1_count", "final_HD2_count",
    "final_HD_count", "candidate_to_augustus_difference",
    "candidate_to_final_HD_difference", "alert_codes", "error",
)


def aggregate_outputs(
    root: Path,
    units: dict[str, PredictionWorkUnit],
    results: Sequence[PredictionWorkUnitResult],
) -> list[Path]:
    """Write deterministic sample-centric summaries and final products.

    Args:
        root: Authoritative pipeline root.
        units: Work units keyed by stable ID.
        results: Completed, skipped, and failed record results.

    Returns:
        Global output paths required by the stage manifest.
    """
    pipeline_paths = PipelinePaths(root)
    predictions = sorted(
        (prediction for result in results for prediction in result.predictions),
        key=lambda item: (
            item.sample, item.locus, item.scaffold, item.gene_start,
            item.gene_end, item.strand, item.prediction_id,
        ),
    )
    final_predictions = [
        item for item in predictions if item.included_in_final_results
    ]
    model_selections = sorted(
        (row for result in results for row in result.model_selections),
        key=lambda row: (
            row.sample, row.locus, row.record_key, row.candidate_id,
            row.selected_rank is None, row.selected_rank or 0,
            row.augustus_transcript_id,
        ),
    )
    ranked_models = [item for item in model_selections if item.eligible]
    rejected_models = [item for item in model_selections if not item.eligible]
    ranking_path = pipeline_paths.summaries / "candidate_model_ranking.tsv"
    atomic_write_tsv(
        ranking_path,
        MODEL_SELECTION_COLUMNS,
        [model_selection_row(item) for item in ranked_models],
    )
    rejection_path = pipeline_paths.summaries / "candidate_model_rejections.tsv"
    atomic_write_tsv(
        rejection_path,
        MODEL_SELECTION_COLUMNS,
        [model_selection_row(item) for item in rejected_models],
    )
    prediction_by_id = {item.prediction_id: item for item in predictions}
    ambiguity_columns = (
        "sample", "locus", "record_key", "candidate_id",
        "rank_1_transcript", "rank_2_transcript", "rank_1_coordinates",
        "rank_2_coordinates", "rank_1_protein", "rank_2_protein", "reason",
    )
    ambiguity_rows = []
    grouped_ambiguous: dict[tuple[str, str], list[CandidateModelSelection]] = defaultdict(list)
    for row in model_selections:
        if row.selection_ambiguous and row.selected_rank in {1, 2}:
            grouped_ambiguous[(row.record_key, row.candidate_id)].append(row)
    for key in sorted(grouped_ambiguous):
        pair = sorted(grouped_ambiguous[key], key=lambda row: row.selected_rank or 99)
        if len(pair) < 2:
            continue
        first, second = pair[:2]
        first_prediction = prediction_by_id[first.prediction_id]
        second_prediction = prediction_by_id[second.prediction_id]
        ambiguity_rows.append({
            "sample": first.sample,
            "locus": first.locus,
            "record_key": first.record_key,
            "candidate_id": first.candidate_id,
            "rank_1_transcript": first.augustus_transcript_id,
            "rank_2_transcript": second.augustus_transcript_id,
            "rank_1_coordinates": f"{first.transcript_start + 1}-{first.transcript_end}",
            "rank_2_coordinates": f"{second.transcript_start + 1}-{second.transcript_end}",
            "rank_1_protein": first_prediction.protein,
            "rank_2_protein": second_prediction.protein,
            "reason": "identical_major_evidence_metrics",
        })
    ambiguity_path = pipeline_paths.summaries / "ambiguous_candidate_models.tsv"
    atomic_write_tsv(ambiguity_path, ambiguity_columns, ambiguity_rows)
    result_by_key = {result.record_key: result for result in results}
    contig_rows: list[dict[str, Any]] = []
    contig_manifests: dict[str, dict[str, Any]] = {}
    all_alerts: list[dict[str, Any]] = []
    for key in sorted(units):
        unit = units[key]
        manifest_path = record_dir(root, unit).parent / "contig_manifest.json"
        manifest = load_contig_manifest(manifest_path, key)
        contig_manifests[key] = manifest
        stages = manifest["stages"]
        stage01 = stages["01_miniprot"]
        stage02 = stages["02_candidates"]
        stage03 = stages["03_hints"]
        stage04 = stages["04_prediction"]
        alerts = manifest.get("alerts", [])
        all_alerts.extend(alerts)
        # Stage 03 owns the authoritative, post-expansion candidate contract.
        # Stage-02 counts are retained only as upstream audit information.
        candidates = int(stage03.get("candidate_count", len(unit.candidates)))
        augustus = int(stage04.get("augustus_gene_count", 0))
        final_count = int(stage04.get("final_HD_count", 0))
        errors = [
            str(stage.get("error")) for stage in stages.values() if stage.get("error")
        ]
        contig_rows.append({
            "work_unit_id": key,
            "sample": unit.sample,
            "locus": unit.locus,
            "contig_id": unit.source_record,
            "contig_key": key,
            "region_type": unit.region_type,
            "sequence_length": unit.sequence_length,
            "stage_01_status": stage01["status"],
            "miniprot_alignment_count_total": stage01.get("alignment_count_total", 0),
            "passing_miniprot_alignment_count": stage01.get("alignment_count_passing", 0),
            "stage_02_status": stage02["status"],
            "gene_candidate_count": candidates,
            "candidate_neighborhood_count": stage02.get("neighborhood_count", 0),
            "selected_neighborhood_count": stage02.get("selected_neighborhood_count", 0),
            "selection_policy": stage02.get("selection_policy") or "",
            "stage_03_status": stage03["status"],
            "hint_count": stage03.get("hint_count", 0),
            "hint_group_count": stage03.get("hint_group_count", 0),
            "stage_04_status": stage04["status"],
            "augustus_gene_prediction_count": augustus,
            "augustus_protein_prediction_count": stage04.get("augustus_protein_count", 0),
            "classified_HD1_count": stage04.get("HD1_count", 0),
            "classified_HD2_count": stage04.get("HD2_count", 0),
            "classified_ambiguous_count": stage04.get("ambiguous_HD_count", 0),
            "classified_unclassified_count": stage04.get("unclassified_HD_count", 0),
            "final_HD1_count": stage04.get("final_HD1_count", 0),
            "final_HD2_count": stage04.get("final_HD2_count", 0),
            "final_HD_count": final_count,
            "candidate_to_augustus_difference": augustus - candidates,
            "candidate_to_final_HD_difference": final_count - candidates,
            "alert_codes": semicolon_join(
                str(alert.get("alert_code", "")) for alert in alerts
            ),
            "error": "; ".join(errors),
        })
    atomic_write_tsv(
        pipeline_paths.summaries / "contig_summary.tsv",
        CONTIG_SUMMARY_COLUMNS,
        contig_rows,
    )

    sample_rows: list[dict[str, Any]] = []
    sample_names = sorted({unit.sample for unit in units.values()})
    for sample in sample_names:
        rows = [row for row in contig_rows if row["sample"] == sample]
        sample_predictions = [item for item in predictions if item.sample == sample]
        sample_final = [item for item in final_predictions if item.sample == sample]

        def total(column: str, locus: str | None = None) -> int:
            """Sum a contig-summary column, optionally for one locus."""
            return sum(
                int(row[column]) for row in rows
                if locus is None or row["locus"] == locus
            )

        def classified(label: str, locus: str | None = None) -> int:
            """Count predictions with one HD assignment."""
            return sum(
                item.assigned_hd_type == label
                for item in sample_predictions
                if locus is None or item.locus == locus
            )

        def final_type(label: str, locus: str | None = None) -> int:
            """Count retained predictions with one HD assignment."""
            return sum(
                item.assigned_hd_type == label
                for item in sample_final
                if locus is None or item.locus == locus
            )

        candidate_count = total("gene_candidate_count")
        augustus_count = total("augustus_gene_prediction_count")
        final_count = len(sample_final)
        alert_codes = semicolon_join(
            row["alert_codes"] for row in rows if row["alert_codes"]
        )
        row = {
            "sample": sample,
            "contig_count_total": len(rows),
            "mat_Aa_contig_count": sum(item["locus"] == "mat_Aa" for item in rows),
            "mat_Ab_contig_count": sum(item["locus"] == "mat_Ab" for item in rows),
            "unknown_locus_contig_count": sum(
                item["locus"] not in {"mat_Aa", "mat_Ab"} for item in rows
            ),
            "miniprot_alignment_count_total": total("miniprot_alignment_count_total"),
            "passing_miniprot_alignment_count": total("passing_miniprot_alignment_count"),
            "mat_Aa_passing_miniprot_alignment_count": total("passing_miniprot_alignment_count", "mat_Aa"),
            "mat_Ab_passing_miniprot_alignment_count": total("passing_miniprot_alignment_count", "mat_Ab"),
            "contigs_with_no_miniprot_hit": sum(item["stage_01_status"] == "no_hit" for item in rows),
            "gene_candidate_count": candidate_count,
            "mat_Aa_gene_candidate_count": total("gene_candidate_count", "mat_Aa"),
            "mat_Ab_gene_candidate_count": total("gene_candidate_count", "mat_Ab"),
            "candidate_neighborhood_count": total("candidate_neighborhood_count"),
            "mat_Aa_candidate_neighborhood_count": total("candidate_neighborhood_count", "mat_Aa"),
            "mat_Ab_candidate_neighborhood_count": total("candidate_neighborhood_count", "mat_Ab"),
            "selected_neighborhood_count": total("selected_neighborhood_count"),
            "mat_Aa_selected_neighborhood_count": total("selected_neighborhood_count", "mat_Aa"),
            "mat_Ab_selected_neighborhood_count": total("selected_neighborhood_count", "mat_Ab"),
            "hint_count": total("hint_count"),
            "hint_group_count": total("hint_group_count"),
            "contigs_with_no_hints": sum(int(item["hint_count"]) == 0 for item in rows),
            "augustus_gene_prediction_count": augustus_count,
            "augustus_protein_prediction_count": total("augustus_protein_prediction_count"),
            "mat_Aa_augustus_gene_prediction_count": total("augustus_gene_prediction_count", "mat_Aa"),
            "mat_Ab_augustus_gene_prediction_count": total("augustus_gene_prediction_count", "mat_Ab"),
            "augustus_predictions_overlapping_selected_candidates": sum(bool(item.associated_candidate_ids) for item in sample_predictions),
            "augustus_predictions_inside_selected_neighborhoods": sum(item.inside_selected_neighborhood for item in sample_predictions),
            "augustus_predictions_unassociated": sum(item.association_status == "unassociated" for item in sample_predictions),
            "classified_HD1_count": classified("HD1"),
            "classified_HD2_count": classified("HD2"),
            "classified_ambiguous_count": classified("ambiguous"),
            "classified_unclassified_count": classified("unclassified"),
            "mat_Aa_classified_HD1_count": classified("HD1", "mat_Aa"),
            "mat_Aa_classified_HD2_count": classified("HD2", "mat_Aa"),
            "mat_Ab_classified_HD1_count": classified("HD1", "mat_Ab"),
            "mat_Ab_classified_HD2_count": classified("HD2", "mat_Ab"),
            "final_HD1_count": final_type("HD1"),
            "final_HD2_count": final_type("HD2"),
            "final_HD_count_total": final_count,
            "mat_Aa_final_HD1_count": final_type("HD1", "mat_Aa"),
            "mat_Aa_final_HD2_count": final_type("HD2", "mat_Aa"),
            "mat_Aa_final_HD_count": sum(item.locus == "mat_Aa" for item in sample_final),
            "mat_Ab_final_HD1_count": final_type("HD1", "mat_Ab"),
            "mat_Ab_final_HD2_count": final_type("HD2", "mat_Ab"),
            "mat_Ab_final_HD_count": sum(item.locus == "mat_Ab" for item in sample_final),
            "candidate_to_augustus_difference": augustus_count - candidate_count,
            "candidate_to_final_HD_difference": final_count - candidate_count,
            "augustus_to_final_HD_difference": final_count - augustus_count,
            "completed_contig_count": sum(item["stage_04_status"] in {"completed", "completed_no_final_hd"} for item in rows),
            "empty_contig_count": sum(item["stage_04_status"] == "no_augustus_predictions" for item in rows),
            "skipped_contig_count": sum(str(item["stage_04_status"]).startswith("skipped") for item in rows),
            "failed_contig_count": sum(bool(item["error"]) for item in rows),
            "multiple_HD1_flag": final_type("HD1") > 1,
            "multiple_HD2_flag": final_type("HD2") > 1,
            "more_than_two_final_HD_flag": final_count > 2,
            "no_final_HD_flag": final_count == 0,
            "sample_has_failures": any(bool(item["error"]) for item in rows),
            "alert_codes": alert_codes,
            "final_gene_ids": semicolon_join(item.gene_id for item in sample_final),
            "final_protein_ids": semicolon_join(item.protein_id for item in sample_final),
        }
        sample_rows.append(row)
    atomic_write_tsv(
        pipeline_paths.summaries / "sample_summary.tsv",
        SAMPLE_SUMMARY_COLUMNS,
        sample_rows,
    )

    atomic_write_tsv(
        pipeline_paths.summaries / "final_hd_predictions.tsv",
        CLASSIFICATION_COLUMNS,
        [classification_row(item) for item in final_predictions],
    )
    alert_columns = (
        "sample", "locus", "contig_key", "stage", "alert_code",
        "severity", "message", "related_ids",
    )
    alert_rows = []
    for alert in all_alerts:
        key = str(alert.get("record_key", ""))
        unit = units.get(key)
        alert_rows.append({
            "sample": alert.get("sample", unit.sample if unit else ""),
            "locus": alert.get("locus", unit.locus if unit else ""),
            "contig_key": key,
            "stage": alert.get("stage", "pipeline"),
            "alert_code": alert.get("alert_code", ""),
            "severity": alert.get("severity", "INFO"),
            "message": alert.get("message", ""),
            "related_ids": semicolon_join(
                str(alert.get(name, ""))
                for name in ("prediction_ids", "candidate_ids", "neighborhood_ids")
            ),
        })
    alert_rows.sort(key=lambda row: tuple(str(row[column]) for column in alert_columns))
    atomic_write_tsv(pipeline_paths.summaries / "alerts.tsv", alert_columns, alert_rows)
    status_columns = ("work_unit_id", "sample", "locus", "contig_key", "status", "reason")
    skipped_rows = [{
        "work_unit_id": result.record_key,
        "sample": units[result.record_key].sample,
        "locus": units[result.record_key].locus,
        "contig_key": result.record_key,
        "status": result.status,
        "reason": "records_without_hints=skip",
    } for result in results if result.status == "skipped_no_hints"]
    atomic_write_tsv(
        pipeline_paths.summaries / "skipped_work_units.tsv",
        status_columns,
        skipped_rows,
    )
    failure_columns = (*status_columns[:-1], "error")
    failure_rows = [{
        "work_unit_id": result.record_key,
        "sample": units[result.record_key].sample,
        "locus": units[result.record_key].locus,
        "contig_key": result.record_key,
        "status": result.status,
        "error": result.error or "",
    } for result in results if result.status.startswith("failed")]
    atomic_write_tsv(
        pipeline_paths.summaries / "failed_work_units.tsv",
        failure_columns,
        failure_rows,
    )

    final_outputs = {
        "final_HD1.faa": render_fasta(
            (fasta_header(item), item.protein)
            for item in final_predictions if item.assigned_hd_type == "HD1"
        ),
        "final_HD2.faa": render_fasta(
            (fasta_header(item), item.protein)
            for item in final_predictions if item.assigned_hd_type == "HD2"
        ),
        "HD_review.faa": render_fasta(
            (fasta_header(item), item.protein)
            for item in predictions
            if item.assigned_hd_type in {"ambiguous", "unclassified"}
        ),
        "final_HD_all.faa": render_fasta(
            (fasta_header(item), item.protein) for item in final_predictions
        ),
        "final_HD_all_cds.fna": render_fasta(
            (fasta_header(item), item.cds_sequence) for item in final_predictions
        ),
        "final_HD_genes.gff3": render_prediction_gff(final_predictions, True),
    }
    for filename, text in final_outputs.items():
        atomic_write_text(pipeline_paths.final / filename, text)
    return sorted(
        [
            pipeline_paths.summaries / "sample_summary.tsv",
            pipeline_paths.summaries / "contig_summary.tsv",
            pipeline_paths.summaries / "final_hd_predictions.tsv",
            pipeline_paths.summaries / "alerts.tsv",
            pipeline_paths.summaries / "skipped_work_units.tsv",
            pipeline_paths.summaries / "failed_work_units.tsv",
            ranking_path,
            rejection_path,
            ambiguity_path,
        ]
        + [pipeline_paths.final / name for name in final_outputs],
        key=str,
    )


def validate_runtime_inputs(
    config: dict[str, Any],
    augustus_config_path: Path,
    require_augustus_species: bool = True,
) -> None:
    """Validate assets needed by the selected set of work units.

    Args:
        config: Resolved final-stage configuration.
        augustus_config_path: Installed AUGUSTUS configuration root.
        require_augustus_species: Require the configured species when at least
            one work unit will actually invoke AUGUSTUS.
    """
    if require_augustus_species and not augustus_config_path.is_dir():
        raise FileNotFoundError(
            f"AUGUSTUS_CONFIG_PATH does not exist: {augustus_config_path}"
        )
    species = augustus_config_path / "species" / config["augustus"]["species"]
    if require_augustus_species and not species.is_dir():
        raise FileNotFoundError(f"AUGUSTUS species directory missing: {species}")
    for path in (
        Path(config["augustus"]["extrinsic_config"]),
        Path(config["hmmer"]["hd1_model"]),
        Path(config["hmmer"]["hd2_model"]),
        *(
            Path(rule["hmm"])
            for rule in config["hmmer"]["interpro_homeodomain"]["profiles"].values()
        ),
        *(Path(rule["hmm"]) for rule in config["hmmer"]["aa_nterminal"].values()),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required model/config file missing: {path}")


def run_stage(config_path: Path, arguments: argparse.Namespace) -> int:
    """Orchestrate the complete final computational stage."""
    started = utc_timestamp()
    config = load_config(config_path)
    apply_overrides(config, arguments)
    pipeline_paths = PipelinePaths.from_configured_root(
        Path(config["pipeline"]["output_root"])
    )
    root = pipeline_paths.root
    configure_logging(root, config["logging"]["level"], arguments.dry_run)
    upstream_path = Path(config["upstream"]["hints_manifest"])
    upstream = validate_upstream_manifest(
        upstream_path, "03_hints", SCHEMA_VERSION, "completed",
        config["upstream"]["verify_hashes"], False,
    )
    units = load_work_units(upstream, upstream_path)
    if arguments.limit_records is not None:
        if arguments.limit_records < 1:
            raise ValueError("--limit-records must be positive")
        units = units[:arguments.limit_records]
    augustus_executable = resolve_executable(
        config["augustus"]["executable"],
        config["augustus"]["environment_variable"], "augustus",
    )
    hmmsearch_executable = resolve_executable(
        config["hmmer"]["executable"],
        config["hmmer"]["environment_variable"], "hmmsearch",
    )
    augustus_version = executable_version(augustus_executable, ["--version"])
    hmmsearch_version = executable_version(hmmsearch_executable, ["-h"])
    augustus_config_path = Path(os.environ.get("AUGUSTUS_CONFIG_PATH", ""))
    will_run_augustus = any(
        unit.hint_count
        or config["augustus"]["records_without_hints"] == "run_ab_initio"
        for unit in units
    )
    validate_runtime_inputs(config, augustus_config_path, will_run_augustus)
    runnable_units = [
        unit for unit in units
        if unit.hint_count
        or config["augustus"]["records_without_hints"] == "run_ab_initio"
    ]
    hmmer_demand = int(config["hmmer"]["cpu_per_model"]) * (
        2 if config["hmmer"]["run_models_in_parallel"] else 1
    )
    # AUGUSTUS is invoked single-threaded; only HMMER contributes additional
    # per-unit CPU demand.
    per_unit_cpus = max(hmmer_demand, 1) if runnable_units else 1
    allocation = resolve_cpu_allocation(
        config["execution"]["total_cpus"], per_unit_cpus,
        config["execution"]["maximum_parallel_work_units"], len(units),
    )
    LOGGER.info("Validated upstream manifest: %s", upstream_path)
    LOGGER.info("AUGUSTUS: %s (%s)", augustus_executable, augustus_version)
    LOGGER.info("hmmsearch: %s (%s)", hmmsearch_executable, hmmsearch_version)
    LOGGER.info(
        "Records=%d total_cpus=%d per_unit_cpus=%d parallel_units=%d",
        len(units), allocation.total_cpus, per_unit_cpus,
        allocation.maximum_parallel_work_units,
    )
    if runnable_units:
        representative = runnable_units[0]
        LOGGER.info("Representative AUGUSTUS command: %s", shlex.join(
            build_augustus_command(
                augustus_executable, representative, representative.input_fasta,
                representative.hints_gff,
                Path(config["augustus"]["extrinsic_config"]),
                config["augustus"], bool(representative.hint_count),
            )
        ))
    if arguments.dry_run:
        for unit in units:
            planned_mode = (
                "hints" if unit.hint_count
                else config["augustus"]["records_without_hints"]
            )
            LOGGER.info(
                "PLAN record_key=%s sample=%s locus=%s hints=%d mode=%s fasta=%s",
                unit.record_key, unit.sample, unit.locus, unit.hint_count,
                planned_mode, unit.input_fasta,
            )
        if runnable_units:
            proteins = record_dir(root, runnable_units[0]) / "proteins.faa"
            for label, model_key in (("HD1", "hd1_model"), ("HD2", "hd2_model")):
                LOGGER.info("Representative %s command: %s", label, shlex.join(
                    build_hmmer_command(
                        hmmsearch_executable,
                        Path(config["hmmer"][model_key]),
                        proteins,
                        record_dir(root, runnable_units[0])
                        / f".{label.lower()}.domtblout",
                        config["hmmer"],
                    )
                ))
            for name, rule in sorted(
                config["hmmer"]["interpro_homeodomain"]["profiles"].items()
            ):
                LOGGER.info(
                    "Representative InterPro %s command: %s", name,
                    shlex.join(build_hmmer_command(
                        hmmsearch_executable,
                        Path(rule["hmm"]),
                        proteins,
                        record_dir(root, runnable_units[0])
                        / f".interpro_{safe_identifier(name)}.domtblout",
                        config["hmmer"],
                        rule["threshold_mode"],
                    )),
                )
            if runnable_units[0].locus == "mat_Aa":
                for hd_type, rule in sorted(
                    config["hmmer"]["aa_nterminal"].items()
                ):
                    LOGGER.info(
                        "Representative Aa N-terminal %s command: %s",
                        hd_type,
                        shlex.join(build_hmmer_command(
                            hmmsearch_executable,
                            Path(rule["hmm"]),
                            proteins,
                            record_dir(root, runnable_units[0])
                            / f".aa_nterm_{hd_type.lower()}.domtblout",
                            config["hmmer"],
                            rule["threshold_mode"],
                        )),
                    )
        LOGGER.info(
            "Dry run: runnable=%d skipped_no_hints=%d",
            sum(
                bool(item.hint_count)
                or config["augustus"]["records_without_hints"] == "run_ab_initio"
                for item in units
            ),
            sum(
                not item.hint_count
                and config["augustus"]["records_without_hints"] == "skip"
                for item in units
            ),
        )
        return 0
    root.mkdir(parents=True, exist_ok=True)
    resolved_config = pipeline_paths.resolved_config
    write_resolved_config(config, resolved_config, STAGE_NAME)
    upstream_hash = sha256_file(upstream_path)
    results = []
    pending = []
    signatures_by_key = {}
    for unit in units:
        signatures = relevant_signature(
            unit, upstream_hash, config, augustus_executable, augustus_version,
            hmmsearch_executable, hmmsearch_version,
        )
        signatures_by_key[unit.record_key] = signatures
        status_path = record_dir(root, unit).parent / "contig_manifest.json"
        if config["execution"]["resume"] and resume_valid(
            status_path, root, signatures,
            config["provenance"]["verify_existing_outputs_on_resume"],
        ):
            section = load_contig_manifest(status_path, unit.record_key)["stages"][STAGE_NAME]
            results.append(restore_result(
                unit.record_key, {"result": section["cached_result"]}
            ))
        else:
            pending.append(unit)

    def _worker(unit: PredictionWorkUnit) -> PredictionWorkUnitResult:
        """Run one complete record sequentially through dependent substages."""
        return process_work_unit(
            unit, root, config, augustus_executable, hmmsearch_executable,
            augustus_config_path,
        )

    successes, failures = execute_parallel(
        pending, _worker, allocation.maximum_parallel_work_units,
        config["execution"]["fail_fast"],
    )
    results.extend(result for _, result in successes)
    for failure in failures:
        results.append(PredictionWorkUnitResult(
            failure.item.record_key, "failed_collection", "unknown",
            error=f"{type(failure.exception).__name__}: {failure.exception}",
        ))
    completed = {item.record_key for item in results}
    for unit in units:
        if unit.record_key not in completed:
            results.append(PredictionWorkUnitResult(
                unit.record_key, "failed_collection", "unknown",
                error="Cancelled by fail-fast execution",
            ))
    results.sort(key=lambda item: item.record_key)
    units_by_key = {item.record_key: item for item in units}
    record_paths = []
    for result in results:
        if not result.reused:
            directory = record_dir(root, units_by_key[result.record_key])
            if result.predictions and not (directory / "candidate_model_ranking.tsv").is_file():
                write_parsed_record_outputs(directory, result)
            record_paths.extend(write_status(
                root, units_by_key[result.record_key], result,
                signatures_by_key[result.record_key],
                config["provenance"]["hash_outputs"],
            ))
    required = aggregate_outputs(root, units_by_key, results)
    required.append(resolved_config)
    output_entries = [
        asdict(file_provenance(path, root, config["provenance"]["hash_outputs"]))
        for path in sorted(set(required), key=str)
    ]
    all_predictions = [item for result in results for item in result.predictions]
    final = [item for item in all_predictions if item.included_in_final_results]
    failed = [item for item in results if item.status.startswith("failed_")]
    summary = {
        "upstream_records": len(units),
        "records_completed": sum(item.status == "completed" for item in results),
        "records_completed_no_final_hd": sum(
            item.status == "completed_no_final_hd" for item in results
        ),
        "records_skipped_no_hints": sum(
            item.status == "skipped_no_hints" for item in results
        ),
        "records_no_augustus_predictions": sum(
            item.status == "no_augustus_predictions" for item in results
        ),
        "records_failed": len(failed),
        "augustus_predictions": len(all_predictions),
        "proteins_with_HD1": sum(
            item.assigned_hd_type == "HD1" for item in all_predictions
        ),
        "proteins_with_HD2": sum(
            item.assigned_hd_type == "HD2" for item in all_predictions
        ),
        "proteins_ambiguous": sum(
            item.assigned_hd_type == "ambiguous" for item in all_predictions
        ),
        "proteins_unclassified": sum(
            item.assigned_hd_type == "unclassified" for item in all_predictions
        ),
        "final_HD1_predictions": sum(
            item.assigned_hd_type == "HD1" for item in final
        ),
        "final_HD2_predictions": sum(
            item.assigned_hd_type == "HD2" for item in final
        ),
        "final_HD_predictions_total": len(final),
        "alerts": sum(len(item.alerts) for item in results),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "stage": STAGE_NAME,
        "stage_version": STAGE_VERSION,
        "status": (
            "failed"
            if failed and config["execution"]["fail_stage_on_work_unit_failure"]
            else "completed"
        ),
        "started_at": started,
        "completed_at": utc_timestamp(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "upstream": {
            "stage": "03_hints",
            "manifest_path": relative_path(upstream_path, root),
            "manifest_sha256": upstream_hash,
            "verified": True,
        },
        "config": {
            "source_path": str(config_path),
            "source_sha256": sha256_file(config_path),
            "resolved_path": relative_path(resolved_config, root),
            "resolved_sha256": sha256_file(resolved_config),
        },
        "software": {
            "python": platform.python_version(),
            "augustus": augustus_version,
            "augustus_executable": str(augustus_executable),
            "hmmsearch": hmmsearch_version,
            "hmmsearch_executable": str(hmmsearch_executable),
            "git_commit": git_commit(SCRIPT_PATH.parents[3]),
        },
        "models": {
            "augustus_species": config["augustus"]["species"],
            "extrinsic_config": asdict(file_provenance(
                Path(config["augustus"]["extrinsic_config"]), root, True
            )),
            "hd1_hmm": asdict(file_provenance(
                Path(config["hmmer"]["hd1_model"]), root, True
            )),
            "hd2_hmm": asdict(file_provenance(
                Path(config["hmmer"]["hd2_model"]), root, True
            )),
        },
        "execution": {
            "total_cpus": allocation.total_cpus,
            "per_unit_cpus": per_unit_cpus,
            "parallel_work_units": allocation.maximum_parallel_work_units,
            "cpu_source": allocation.cpu_source,
        },
        "summary": summary,
        "outputs": {"root": str(root), "required_files": output_entries},
        "work_units": [{
            "work_unit_id": item.record_key,
            "sample": units_by_key[item.record_key].sample,
            "locus": units_by_key[item.record_key].locus,
            "contig_key": item.record_key,
            "status": item.status,
            "contig_manifest": relative_path(
                record_dir(root, units_by_key[item.record_key]).parent
                / "contig_manifest.json",
                root,
            ),
            "error": item.error,
        } for item in results],
    }
    manifest["work_unit_count"] = len(units)
    manifest["completed_count"] = (
        summary["records_completed"] + summary["records_completed_no_final_hd"]
    )
    manifest["empty_count"] = (
        summary["records_skipped_no_hints"]
        + summary["records_no_augustus_predictions"]
    )
    manifest["failed_count"] = summary["records_failed"]
    atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), manifest)
    stage_payloads = {
        stage: json.loads(
            pipeline_paths.stage_manifest(stage).read_text(encoding="utf-8")
        )
        for stage in ("01_miniprot", "02_candidates", "03_hints", STAGE_NAME)
    }
    pipeline_manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "status": manifest["status"],
        "output_root": str(root),
        "completed_at": utc_timestamp(),
        "configurations": {
            stage: payload.get("config", {})
            for stage, payload in stage_payloads.items()
        },
        "software": {
            stage: payload.get("software", {})
            for stage, payload in stage_payloads.items()
        },
        "models": manifest["models"],
        "stage_manifests": {
            stage: relative_path(pipeline_paths.stage_manifest(stage), root)
            for stage in ("01_miniprot", "02_candidates", "03_hints", STAGE_NAME)
        },
        "sample_count": len({unit.sample for unit in units}),
        "contig_count": len(units),
        "final_HD1_count": summary["final_HD1_predictions"],
        "final_HD2_count": summary["final_HD2_predictions"],
        "final_HD_count_total": summary["final_HD_predictions_total"],
        "summaries": {
            path.stem: relative_path(path, root)
            for path in sorted(pipeline_paths.summaries.glob("*.tsv"), key=str)
        },
        "final_outputs": {
            path.name: relative_path(path, root)
            for path in sorted(pipeline_paths.final.glob("*"), key=str)
            if path.is_file()
        },
    }
    atomic_write_json(pipeline_paths.pipeline_manifest, pipeline_manifest)
    LOGGER.info("Final-stage summary: %s", summary)
    if failed and config["execution"]["fail_stage_on_work_unit_failure"]:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the final stage and translate setup failures to exit code two."""
    try:
        arguments = parse_cli(argv)
        return run_stage(arguments.config.resolve(), arguments)
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Final prediction stage failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
