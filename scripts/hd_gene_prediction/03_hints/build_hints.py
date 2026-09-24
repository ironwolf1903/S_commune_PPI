#!/usr/bin/env python3
"""Generate score-binned AUGUSTUS hints for complete genomic records.

Stage ``03_hints`` validates the authoritative stage-02 manifest and writes
four source-``P`` evidence types into each existing per-contig ``hints.gff3``:

* ``CDSpart`` traces every exact native CDS child from configurable all/top-N
  ranked parent miniprot alignments, inherits its normalized score, and
  preserves GFF3 column-8 phase without coordinate-based inference.
* Optional ``intron`` hints span exact gaps between consecutive emitted CDS
  children from the same selected parent and retain that parent's group.
* Optional ``genicpart`` uses either one full-score expanded interval or a
  full-score core plus a fraction-scored expanded interval.
* ``irpart`` completely partitions reliable space left after neighboring
  expansion requests compete. Short ambiguous gaps remain unconstrained;
  only outer, neighborless ``irpart`` uses a fixed requested size.

Authoritative candidate metadata is written independently of every optional
hint type. All accepted candidate members remain available to discovery and
support provenance; one deterministically ranked parent alignment supplies
both terminal query coordinates. All/top-N selection limits structural hints
only and does not alter the representative boundary rule.
``irpart`` is deliberately weaker evidence than ``genicpart`` in the AUGUSTUS
extrinsic configuration: candidate occupancy is directly supported by grouped
protein alignments, whereas intergenic status is inferred from the sequence
beside that evidence. The stage never reruns selection or external tools.

All stage-internal intervals are zero-based half-open ``[start, end)``. Stage-02
candidate boundaries already use this convention. GFF3 output is converted at
the final rendering boundary to one-based inclusive ``start+1 .. end``.
Stage-01 query coordinates are also zero-based half-open, so missing N-terminal
residues equal ``query_start`` and missing C-terminal residues equal
``query_length-query_end``. Genomic midpoint partitioning assigns an odd
interval's central base to the left partition. Every generated interval is
clipped to ``[0, sequence_length)`` before conversion to GFF3.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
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
from hd_gene_prediction.common.intervals import (  # noqa: E402
    half_open_to_inclusive,
    inclusive_to_half_open,
)
from hd_gene_prediction.common.models import (  # noqa: E402
    HintGroup,
    HintWorkUnitResult,
    ProteinHint,
)
from hd_gene_prediction.common.augustus_extrinsic import (  # noqa: E402
    normalize_score_class_config,
)
from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    atomic_write_tsv,
    configuration_hash,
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

LOGGER = logging.getLogger("hd_gene_prediction.03_hints")
STAGE_NAME = "03_hints"
STAGE_VERSION = "4.0"

# AUGUSTUS and the generated extrinsic configuration intentionally use one
# protein-evidence source.  These are implementation contracts, not user
# experiments, so they do not belong in YAML.
HINT_SOURCE = "P"
CDSPART_FEATURE_TYPE = "CDSpart"

DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": {"output_root": None},
    "upstream": {"candidates_manifest": None, "verify_hashes": True},
    "storage": {
        "write_hints_table": False,
    },
    "hints": {
        "score": {
            "missing_score_policy": "error",
            "default_score": None,
        },
        "priority_bins": [
            {"minimum_score": 0.00, "maximum_score": 0.30, "priority": 1},
            {"minimum_score": 0.30, "maximum_score": 0.50, "priority": 2},
            {"minimum_score": 0.50, "maximum_score": 0.60, "priority": 3},
            {"minimum_score": 0.60, "maximum_score": 0.80, "priority": 4},
            {"minimum_score": 0.80, "maximum_score": 0.90, "priority": 5},
            {"minimum_score": 0.90, "maximum_score": 1.00, "priority": 6},
        ],
    },
    "phase_handling": {
        "preserve_miniprot_cds_phase": True,
        "missing_or_invalid_phase_policy": "dot",
        "preserve_phase_for_frameshifted_alignments": True,
    },
    "candidate_structure_hints": {
        "alignments": {
            "enabled": True,
            "use": "all",
        },
        "alignment_aggregation": {
            "passing_alignments_only": True,
            "minimum_evidence_score": 0.50,
            "minimum_query_coverage": 0.20,
            "minimum_identity": None,
        },
        "adaptive_expansion": {
            "enabled": True,
            "terminal_estimation": {
                "representative_weights": {
                    "identity": 0.5,
                    "query_coverage": 0.5,
                },
            },
            "base_boundary_uncertainty_bp": 30,
            "dynamic_intron_allowance": {
                "shape": 2.0,
                "maximum_bp": 500,
            },
            "maximum_expansion_bp": 1500,
        },
        "genicpart": {
            "enabled": True,
            "mode": "expanded_only",
            "expanded_score_fraction": 0.5,
        },
        "intron": {
            "enabled": False,
            "score_policy": "parent_alignment",
            "fixed_score": None,
        },
        "irpart": {
            "enabled": True,
            "minimum_reliable_intergenic_gap_bp": 100,
            "emit_outer_irpart": True,
            "outer_intergenic_hint_size_bp": 100,
            "minimum_hint_length_bp": 20,
        },
    },
    "extrinsic_score_classes": {
        "thresholds": [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95],
        "mapping": {"minimum_score": 0.0, "exponent": 0.5},
        "hint_types": {
            "CDSpart": {
                "minimum_log10_multiplier": 2.0,
                "maximum_log10_multiplier": 12.0,
            },
            "intron": {
                "minimum_log10_multiplier": 0.0,
                "maximum_log10_multiplier": 8.0,
            },
            "genicpart": {
                "minimum_log10_multiplier": 1.0,
                "maximum_log10_multiplier": 8.0,
            },
            "irpart": {
                "minimum_log10_multiplier": 0.0,
                "maximum_log10_multiplier": 3.0,
            },
        },
    },
    "execution": {
        "total_cpus": None,
        "maximum_parallel_work_units": None,
        "fail_fast": False,
        "overwrite": False,
        "resume": True,
    },
    "logging": {"level": "INFO"},
    "provenance": {
        "hash_outputs": True,
        "verify_existing_outputs_on_resume": True,
    },
}

# Every schema leaf is classified explicitly. Adding a default without adding
# it here makes the automated schema audit fail instead of creating another
# accepted-but-ineffective option.
METADATA_ONLY_CONFIG_PATHS = frozenset({
    # Consumed by scripts/generate_augustus_extrinsic_cfg.py rather than the
    # per-contig hint transformer.
    "extrinsic_score_classes.thresholds",
    "extrinsic_score_classes.mapping.minimum_score",
    "extrinsic_score_classes.mapping.exponent",
    "extrinsic_score_classes.hint_types.CDSpart.minimum_log10_multiplier",
    "extrinsic_score_classes.hint_types.CDSpart.maximum_log10_multiplier",
    "extrinsic_score_classes.hint_types.intron.minimum_log10_multiplier",
    "extrinsic_score_classes.hint_types.intron.maximum_log10_multiplier",
    "extrinsic_score_classes.hint_types.genicpart.minimum_log10_multiplier",
    "extrinsic_score_classes.hint_types.genicpart.maximum_log10_multiplier",
    "extrinsic_score_classes.hint_types.irpart.minimum_log10_multiplier",
    "extrinsic_score_classes.hint_types.irpart.maximum_log10_multiplier",
})
RUNTIME_CONFIG_PATHS = frozenset({
    "pipeline.output_root",
    "upstream.candidates_manifest",
    "upstream.verify_hashes",
    "storage.write_hints_table",
    "hints.score.missing_score_policy",
    "hints.score.default_score",
    "hints.priority_bins",
    "phase_handling.preserve_miniprot_cds_phase",
    "phase_handling.missing_or_invalid_phase_policy",
    "phase_handling.preserve_phase_for_frameshifted_alignments",
    "candidate_structure_hints.alignments.enabled",
    "candidate_structure_hints.alignments.use",
    "candidate_structure_hints.alignment_aggregation.passing_alignments_only",
    "candidate_structure_hints.alignment_aggregation.minimum_evidence_score",
    "candidate_structure_hints.alignment_aggregation.minimum_query_coverage",
    "candidate_structure_hints.alignment_aggregation.minimum_identity",
    "candidate_structure_hints.adaptive_expansion.enabled",
    "candidate_structure_hints.adaptive_expansion.terminal_estimation."
    "representative_weights.identity",
    "candidate_structure_hints.adaptive_expansion.terminal_estimation."
    "representative_weights.query_coverage",
    "candidate_structure_hints.adaptive_expansion.base_boundary_uncertainty_bp",
    "candidate_structure_hints.adaptive_expansion.dynamic_intron_allowance.shape",
    "candidate_structure_hints.adaptive_expansion.dynamic_intron_allowance.maximum_bp",
    "candidate_structure_hints.adaptive_expansion.maximum_expansion_bp",
    "candidate_structure_hints.genicpart.enabled",
    "candidate_structure_hints.genicpart.mode",
    "candidate_structure_hints.genicpart.expanded_score_fraction",
    "candidate_structure_hints.intron.enabled",
    "candidate_structure_hints.intron.score_policy",
    "candidate_structure_hints.intron.fixed_score",
    "candidate_structure_hints.irpart.enabled",
    "candidate_structure_hints.irpart.minimum_reliable_intergenic_gap_bp",
    "candidate_structure_hints.irpart.emit_outer_irpart",
    "candidate_structure_hints.irpart.outer_intergenic_hint_size_bp",
    "candidate_structure_hints.irpart.minimum_hint_length_bp",
    "execution.total_cpus",
    "execution.maximum_parallel_work_units",
    "execution.fail_fast",
    "execution.overwrite",
    "execution.resume",
    "logging.level",
    "provenance.hash_outputs",
    "provenance.verify_existing_outputs_on_resume",
})
OPTIONAL_CONFIG_TYPES: dict[str, tuple[type[Any], ...]] = {
    "pipeline.output_root": (str,),
    "upstream.candidates_manifest": (str,),
    "hints.score.default_score": (int, float),
    "candidate_structure_hints.alignment_aggregation.minimum_identity": (int, float),
    "candidate_structure_hints.intron.fixed_score": (int, float),
    "execution.total_cpus": (int,),
    "execution.maximum_parallel_work_units": (int,),
}
UNION_CONFIG_TYPES: dict[str, tuple[type[Any], ...]] = {
    # Semantic validation below narrows this union to exactly "all" or a
    # positive integer. Declaring the union here prevents the string default
    # from making valid YAML integers fail the structural schema audit.
    "candidate_structure_hints.alignments.use": (str, int),
}

HINT_COLUMNS = (
    "hint_id", "group_id", "alignment_id", "candidate_id",
    "neighborhood_id", "record_key", "sample", "locus", "scaffold",
    "feature_type", "start_0based", "end_0based_exclusive", "start_1based",
    "end_1based_inclusive", "strand", "score", "priority", "source",
    "selected", "phase", "extra_attributes",
)

STATISTIC_KEYS = (
    "cdspart_hint_count",
    "genicpart_hint_count",
    "irpart_hint_count",
    "intron_hint_count",
    "selected_parent_alignment_count",
    "filtered_parent_alignment_count",
    "candidate_count",
    "supporting_alignment_count",
    "candidate_genicpart_count",
    "n_terminal_expansion_count",
    "c_terminal_expansion_count",
    "total_additional_request_beyond_core_bp",
    "total_allocated_additional_bp",
    "expansions_clipped_by_contig_edge",
    "expansions_reduced_by_neighbor_competition",
    "reliable_internal_intergenic_gap_count",
    "ambiguous_short_gap_count",
    "internal_irpart_count",
    "outer_irpart_count",
    "irpart_bp",
    "omitted_short_hints",
    "candidates_lacking_reliable_terminal_alignment_evidence",
    "total_native_miniprot_cds_features",
    "phase_0_count",
    "phase_1_count",
    "phase_2_count",
    "missing_phase_count",
    "invalid_phase_count",
    "frameshift_associated_cdspart_count",
    "cdspart_dot_phase_count",
)

DIAGNOSTIC_COLUMNS = (
    "sample", "locus", "original_sublocus", "inferred_sublocus",
    "contig", "record_key", "candidate_id", "strand",
    "core_start_0based", "core_end_0based_exclusive", "core_start_1based",
    "core_end_1based_inclusive", "expanded_start_0based",
    "expanded_end_0based_exclusive", "expanded_start_1based",
    "expanded_end_1based_inclusive", "candidate_score",
    "associated_parent_alignment_ids", "supporting_alignment_count",
    "reliable_alignment_count", "distinct_query_count",
    "minimum_reliable_query_start_0based",
    "maximum_reliable_query_end_exclusive", "query_length_used",
    "n_terminal_query_id", "n_terminal_alignment_id",
    "c_terminal_query_id", "c_terminal_alignment_id",
    "representative_query_id", "representative_alignment_id",
    "representative_identity", "representative_query_coverage",
    "representative_composite_score", "representative_genomic_start_0based",
    "representative_genomic_end_0based_exclusive",
    "query_length_aa", "query_start_0based", "query_end_0based_exclusive",
    "missing_n_aa", "missing_c_aa",
    "missing_n_fraction", "missing_c_fraction",
    "n_missing_coding_bp", "c_missing_coding_bp",
    "n_dynamic_intron_allowance_bp", "c_dynamic_intron_allowance_bp",
    "n_projection_uncapped_bp", "c_projection_uncapped_bp",
    "n_projection_capped_bp", "c_projection_capped_bp",
    "n_representative_anchor_0based", "c_representative_anchor_0based",
    "n_predicted_boundary_0based", "c_predicted_boundary_0based",
    "n_core_boundary_0based", "c_core_boundary_0based",
    "n_additional_request_beyond_core_bp",
    "c_additional_request_beyond_core_bp",
    "n_allocated_additional_bp", "c_allocated_additional_bp",
    "n_final_boundary_0based", "c_final_boundary_0based",
    "n_projection_capped", "c_projection_capped",
    "n_contig_edge_clipped", "c_contig_edge_clipped",
    "left_neighbor_candidate_id",
    "right_neighbor_candidate_id", "left_original_gap_bp",
    "right_original_gap_bp", "left_final_gap_bp", "right_final_gap_bp",
    "left_gap_status", "right_gap_status", "n_terminal_clipping_reason",
    "c_terminal_clipping_reason",
    "native_cds_feature_count", "phase_0_count", "phase_1_count",
    "phase_2_count", "missing_phase_count", "invalid_phase_count",
    "frameshift_associated_cdspart_count", "cdspart_dot_phase_count",
    "alignment_ids_used", "query_ids_used",
    "left_neighbor_id", "right_neighbor_id", "gap_facing_side",
    "gap_facing_request_bp", "allocated_gap_facing_bp",
    "clipping_or_competition_reason",
)

ALIGNMENT_RANKING_COLUMNS = (
    "sample", "locus", "contig", "record_key", "candidate_id",
    "parent_alignment_id", "rank", "selected_for_hints",
    "identity", "query_coverage", "frameshifts", "internal_stops",
    "aligned_aa_length", "configured_alignments_use",
    "number_of_available_parent_alignments",
    "number_of_selected_parent_alignments",
    # Compatibility aliases retained for existing audit consumers.
    "selected_rank", "selected_for_structural_hints", "frameshift_count",
    "internal_stop_count", "aligned_amino_acid_length",
    "alignment_score", "exclusion_reason",
    "emitted_cdspart_hints", "emitted_intron_hints",
)


class HintConfigurationError(ValueError):
    """Indicate an invalid stage-03 configuration."""


@dataclass(frozen=True)
class _NativeCdsFeature:
    """Preserve one exact CDS child from the native miniprot GFF3.

    Coordinates are normalized to the stage-internal zero-based half-open
    convention. ``phase`` is retained verbatim from GFF3 column 8 so policy
    can distinguish a valid ``0``/``1``/``2``, a missing ``.``, and malformed
    input without attempting coordinate-based reconstruction.
    """

    parent_id: str
    feature_id: str
    scaffold: str
    start: int
    end: int
    strand: str
    phase: str
    line_number: int


@dataclass
class _AlignmentEvidence:
    """Hold stage-01 alignment and terminal-query evidence."""

    alignment_id: str
    record_key: str
    scaffold: str
    strand: str
    evidence_score: float | None
    cds_intervals: tuple[tuple[int, int], ...]
    query_id: str
    query_start: int
    query_end: int
    query_length: int
    query_coverage: float
    identity: float | None
    filter_status: str
    aligned_query_aa: int = 0
    alignment_score: float | None = None
    frameshifts: int = 0
    stop_codons: int = 0
    raw_attributes: str = ""
    cds_features: tuple[_NativeCdsFeature, ...] = ()


@dataclass
class _RankedAlignment:
    """Track deterministic parent-alignment selection and emitted features."""

    candidate_id: str
    alignment: _AlignmentEvidence
    rank: int | None
    selected: bool
    configured_alignments_use: str | int
    number_of_available_parent_alignments: int
    number_of_selected_parent_alignments: int
    exclusion_reasons: tuple[str, ...] = ()
    emitted_cdspart_hints: int = 0
    emitted_intron_hints: int = 0


@dataclass(frozen=True)
class _UpstreamData:
    """Contain validated, joined stage-01 and stage-02 table content."""

    records: dict[str, dict[str, str]]
    stage02_status: dict[str, str]
    candidates: dict[str, dict[str, str]]
    candidate_members: dict[str, tuple[str, ...]]
    selected_candidate_neighborhood: dict[str, str]
    alignments: dict[str, _AlignmentEvidence]
    input_paths: dict[str, Path]


@dataclass(frozen=True)
class _TerminalEstimate:
    """Describe one query-specific missing-terminal estimate."""

    missing_aa: int
    query_id: str
    alignment_id: str
    query_position: int
    query_length: int
    support_count: int


@dataclass
class _CandidatePlan:
    """Hold validated core evidence and mutable allocated terminal expansions.

    Genomic coordinates are zero-based half-open. Query coordinates loaded
    from stage 01 use the same convention.
    """

    candidate_id: str
    neighborhood_id: str
    scaffold: str
    start: int
    end: int
    strand: str
    score: float
    original_sublocus: str
    inferred_sublocus: str
    reliable_alignment_count: int = 0
    distinct_query_count: int = 0
    reliable_alignment_ids: tuple[str, ...] = ()
    reliable_query_ids: tuple[str, ...] = ()
    minimum_query_start: int | None = None
    maximum_query_end: int | None = None
    n_estimate: _TerminalEstimate | None = None
    c_estimate: _TerminalEstimate | None = None
    representative_alignment_id: str = ""
    representative_query_id: str = ""
    representative_identity: float | None = None
    representative_query_coverage: float = 0.0
    representative_composite_score: float = 0.0
    representative_genomic_start: int | None = None
    representative_genomic_end: int | None = None
    query_length_aa: int = 0
    query_start: int = 0
    query_end: int = 0
    missing_n_fraction: float = 0.0
    missing_c_fraction: float = 0.0
    n_missing_coding_bp: int = 0
    c_missing_coding_bp: int = 0
    n_dynamic_intron_allowance_bp: float = 0.0
    c_dynamic_intron_allowance_bp: float = 0.0
    n_projection_uncapped_bp: float = 0.0
    c_projection_uncapped_bp: float = 0.0
    n_projection_capped_bp: int = 0
    c_projection_capped_bp: int = 0
    n_representative_anchor: int | None = None
    c_representative_anchor: int | None = None
    n_predicted_boundary: int | None = None
    c_predicted_boundary: int | None = None
    n_additional_request_bp: int = 0
    c_additional_request_bp: int = 0
    n_allocated_additional_bp: int = 0
    c_allocated_additional_bp: int = 0
    n_reason: str = ""
    c_reason: str = ""
    left_neighbor: str = ""
    right_neighbor: str = ""
    left_original_gap: int | None = None
    right_original_gap: int | None = None
    left_final_gap: int | None = None
    right_final_gap: int | None = None
    left_gap_status: str = "outer"
    right_gap_status: str = "outer"


def _require_bool(mapping: dict[str, Any], key: str, path: str) -> None:
    """Require one configuration value to be Boolean."""
    if not isinstance(mapping[key], bool):
        raise HintConfigurationError(f"{path} must be true or false")


def _require_int(
    mapping: dict[str, Any], key: str, minimum: int, path: str
) -> None:
    """Require one configuration value to be an integer at least ``minimum``."""
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise HintConfigurationError(f"{path} must be an integer >= {minimum}")


def _validate_candidate_structure_config(config: dict[str, Any]) -> None:
    """Validate independently configurable evidence and candidate expansion.

    Args:
        config: Mutable ``candidate_structure_hints`` configuration.

    Raises:
        HintConfigurationError: If a type, range, source, or mandatory safety
            contract is invalid.
    """
    alignments = config["alignments"]
    _require_bool(
        alignments, "enabled", "candidate_structure_hints.alignments.enabled"
    )
    use = alignments["use"]
    if use != "all" and (
        isinstance(use, bool) or not isinstance(use, int) or use < 1
    ):
        raise HintConfigurationError(
            "candidate_structure_hints.alignments.use must be 'all' or an "
            "integer >= 1"
        )
    aggregation = config["alignment_aggregation"]
    _require_bool(
        aggregation,
        "passing_alignments_only",
        "candidate_structure_hints.alignment_aggregation.passing_alignments_only",
    )
    for key in ("minimum_evidence_score", "minimum_query_coverage"):
        value = float(aggregation[key])
        if not 0.0 <= value <= 1.0:
            raise HintConfigurationError(f"alignment_aggregation.{key} must be 0-1")
        aggregation[key] = value
    if aggregation["minimum_identity"] is not None:
        aggregation["minimum_identity"] = float(aggregation["minimum_identity"])
        if not 0.0 <= aggregation["minimum_identity"] <= 1.0:
            raise HintConfigurationError(
                "alignment_aggregation.minimum_identity must be null or 0-1"
            )
    expansion = config["adaptive_expansion"]
    _require_bool(
        expansion, "enabled", "candidate_structure_hints.adaptive_expansion.enabled"
    )
    weights = expansion["terminal_estimation"]["representative_weights"]
    for key in ("identity", "query_coverage"):
        value = weights[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
        ):
            raise HintConfigurationError(
                "candidate_structure_hints.adaptive_expansion.terminal_estimation."
                f"representative_weights.{key} must be a number >= 0"
            )
        weights[key] = float(value)
    if not math.isclose(
        weights["identity"] + weights["query_coverage"],
        1.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise HintConfigurationError(
            "candidate_structure_hints.adaptive_expansion.terminal_estimation."
            "representative_weights must sum to 1.0"
        )
    for key, minimum in {
        "base_boundary_uncertainty_bp": 0,
        "maximum_expansion_bp": 1,
    }.items():
        _require_int(
            expansion, key, minimum,
            f"candidate_structure_hints.adaptive_expansion.{key}",
        )
    dynamic = expansion["dynamic_intron_allowance"]
    shape = dynamic["shape"]
    if isinstance(shape, bool) or not isinstance(shape, (int, float)) or shape <= 0:
        raise HintConfigurationError(
            "candidate_structure_hints.adaptive_expansion."
            "dynamic_intron_allowance.shape must be a number > 0"
        )
    dynamic["shape"] = float(shape)
    _require_int(
        dynamic, "maximum_bp", 0,
        "candidate_structure_hints.adaptive_expansion."
        "dynamic_intron_allowance.maximum_bp",
    )
    genicpart = config["genicpart"]
    _require_bool(
        genicpart, "enabled", "candidate_structure_hints.genicpart.enabled"
    )
    if genicpart["mode"] not in {"expanded_only", "core_and_expanded"}:
        raise HintConfigurationError(
            "candidate_structure_hints.genicpart.mode must be expanded_only "
            "or core_and_expanded"
        )
    fraction = float(genicpart["expanded_score_fraction"])
    if not 0.0 <= fraction <= 1.0:
        raise HintConfigurationError(
            "candidate_structure_hints.genicpart.expanded_score_fraction "
            "must be between 0 and 1"
        )
    genicpart["expanded_score_fraction"] = fraction
    intron_hints = config["intron"]
    _require_bool(
        intron_hints,
        "enabled",
        "candidate_structure_hints.intron.enabled",
    )
    if intron_hints["score_policy"] not in {
        "parent_alignment", "adjacent_minimum", "fixed"
    }:
        raise HintConfigurationError(
            "candidate_structure_hints.intron.score_policy must be "
            "parent_alignment, adjacent_minimum, or fixed"
        )
    fixed_score = intron_hints["fixed_score"]
    if fixed_score is None:
        if intron_hints["score_policy"] == "fixed":
            raise HintConfigurationError(
                "candidate_structure_hints.intron.fixed_score is required "
                "when score_policy=fixed"
            )
    else:
        intron_hints["fixed_score"] = float(fixed_score)
        if not 0.0 <= intron_hints["fixed_score"] <= 1.0:
            raise HintConfigurationError(
                "candidate_structure_hints.intron.fixed_score must be null "
                "or between 0 and 1"
            )
    intergenic = config["irpart"]
    for key in ("enabled", "emit_outer_irpart"):
        _require_bool(intergenic, key, f"candidate_structure_hints.irpart.{key}")
    for key, minimum in {
        "minimum_reliable_intergenic_gap_bp": 1,
        "outer_intergenic_hint_size_bp": 1,
        "minimum_hint_length_bp": 1,
    }.items():
        _require_int(intergenic, key, minimum, f"candidate_structure_hints.irpart.{key}")
    if intergenic["minimum_hint_length_bp"] > intergenic["outer_intergenic_hint_size_bp"]:
        raise HintConfigurationError("intergenic.minimum_hint_length_bp exceeds outer size")
    if intergenic["minimum_reliable_intergenic_gap_bp"] < 2 * intergenic["minimum_hint_length_bp"]:
        raise HintConfigurationError("minimum reliable intergenic gap must fit two minimum hints")


def _validate_phase_config(config: dict[str, Any]) -> None:
    """Validate native miniprot CDS phase-preservation policy."""
    for key in (
        "preserve_miniprot_cds_phase",
        "preserve_phase_for_frameshifted_alignments",
    ):
        _require_bool(config, key, f"phase_handling.{key}")
    if config["missing_or_invalid_phase_policy"] not in {"dot", "error", "skip"}:
        raise HintConfigurationError(
            "phase_handling.missing_or_invalid_phase_policy must be dot, error, or skip"
        )


@dataclass(frozen=True)
class ConfigurationSchemaAudit:
    """Contain one complete recursive configuration-schema comparison.

    ``default_only_keys`` are supported optional values supplied by defaults,
    not load errors. Metadata-only paths are deliberate declarative storage or
    provenance contracts. Every other category identifies schema drift.

    Attributes:
        unknown_yaml_keys: User paths absent from the schema.
        default_only_keys: Defaulted schema paths omitted from user YAML.
        type_mismatches: Aggregated path-specific YAML type errors.
        obsolete_keys: Recognized deprecated paths and their migrations.
        unused_schema_keys: Schema paths lacking runtime or metadata ownership.
        runtime_keys_missing_schema: Declared runtime paths absent from defaults.
        metadata_only_keys: Deliberately declarative cross-stage policy paths.
    """

    unknown_yaml_keys: tuple[str, ...] = ()
    default_only_keys: tuple[str, ...] = ()
    type_mismatches: tuple[str, ...] = ()
    obsolete_keys: tuple[str, ...] = ()
    unused_schema_keys: tuple[str, ...] = ()
    runtime_keys_missing_schema: tuple[str, ...] = ()
    metadata_only_keys: tuple[str, ...] = ()

    def blocking_messages(self) -> tuple[str, ...]:
        """Return all errors that prevent strict configuration loading."""
        return tuple(
            [f"unknown YAML key: {path}" for path in self.unknown_yaml_keys]
            + list(self.type_mismatches)
            + [f"unused schema key: {path}" for path in self.unused_schema_keys]
            + [
                f"runtime config lookup missing schema entry: {path}"
                for path in self.runtime_keys_missing_schema
            ]
        )

    def raise_for_errors(self) -> None:
        """Raise one aggregated diagnostic when blocking mismatches exist."""
        messages = self.blocking_messages()
        if messages:
            raise HintConfigurationError(
                "Configuration schema mismatch:\n"
                + "\n".join(f"- {message}" for message in messages)
            )


def _schema_leaf_paths(value: Any, path: str = "") -> set[str]:
    """Return dot-delimited schema leaf paths, treating lists as one field."""
    if isinstance(value, dict):
        paths: set[str] = set()
        for key, child in value.items():
            child_path = f"{path}.{key}".strip(".")
            paths.update(_schema_leaf_paths(child, child_path))
        return paths
    return {path}


def _schema_type_name(value: Any) -> str:
    """Return a concise human-readable configuration type name."""
    if value is None:
        return "any or null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "number"
    if isinstance(value, dict):
        return "mapping"
    if isinstance(value, list):
        return "list"
    return type(value).__name__


def _schema_types_compatible(
    schema_value: Any, user_value: Any, path: str,
) -> bool:
    """Return whether a YAML value matches its default-schema value type."""
    union_types = UNION_CONFIG_TYPES.get(path)
    if union_types is not None:
        return (
            isinstance(user_value, union_types)
            and not isinstance(user_value, bool)
        )
    if schema_value is None:
        if user_value is None:
            return True
        expected = OPTIONAL_CONFIG_TYPES.get(path)
        return expected is None or (
            isinstance(user_value, expected)
            and not isinstance(user_value, bool)
        )
    if isinstance(schema_value, bool):
        return isinstance(user_value, bool)
    if isinstance(schema_value, int):
        return isinstance(user_value, int) and not isinstance(user_value, bool)
    if isinstance(schema_value, float):
        return (
            isinstance(user_value, (int, float))
            and not isinstance(user_value, bool)
        )
    return isinstance(user_value, type(schema_value))


def audit_configuration_schema(
    user: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> ConfigurationSchemaAudit:
    """Recursively audit YAML shape, types, migrations, and runtime coverage.

    Args:
        user: Parsed user YAML mapping.
        schema: Optional schema/default tree; defaults to ``DEFAULT_CONFIG``.

    Returns:
        Aggregated schema audit including non-blocking default-only metadata.
    """
    selected_schema = DEFAULT_CONFIG if schema is None else schema
    unknown: list[str] = []
    default_only: list[str] = []
    type_mismatches: list[str] = []
    obsolete: list[str] = []

    obsolete_paths: dict[str, str] = {}

    def compare(schema_value: Any, user_value: Any, path: str) -> None:
        """Collect every structural difference without failing early."""
        if isinstance(schema_value, dict):
            if not isinstance(user_value, dict):
                type_mismatches.append(
                    f"type mismatch: {path or 'config'} expected mapping, "
                    f"got {_schema_type_name(user_value)}"
                )
                return
            for key in sorted(set(user_value) - set(schema_value)):
                unknown_path = f"{path}.{key}".strip(".")
                if unknown_path in obsolete_paths:
                    obsolete.append(
                        f"{unknown_path} -> {obsolete_paths[unknown_path]}"
                    )
                else:
                    unknown.append(unknown_path)
            for key in sorted(set(schema_value) - set(user_value)):
                missing_path = f"{path}.{key}".strip(".")
                default_only.extend(
                    sorted(_schema_leaf_paths(schema_value[key], missing_path))
                )
            for key in sorted(set(schema_value) & set(user_value)):
                compare(
                    schema_value[key], user_value[key],
                    f"{path}.{key}".strip("."),
                )
            return
        if not _schema_types_compatible(schema_value, user_value, path):
            optional_types = OPTIONAL_CONFIG_TYPES.get(path, ())
            union_types = UNION_CONFIG_TYPES.get(path, ())
            expected_name = (
                " or ".join(item.__name__ for item in union_types)
                if union_types
                else
                " or ".join(item.__name__ for item in optional_types) + " or null"
                if schema_value is None and optional_types
                else _schema_type_name(schema_value)
            )
            type_mismatches.append(
                f"type mismatch: {path} expected "
                f"{expected_name}, got "
                f"{_schema_type_name(user_value)}"
            )
            return
        if (
            isinstance(schema_value, list)
            and schema_value
            and isinstance(user_value, list)
        ):
            item_schema = schema_value[0]
            for index, item in enumerate(user_value):
                compare(item_schema, item, f"{path}[{index}]")

    compare(selected_schema, user, "")
    schema_paths = _schema_leaf_paths(selected_schema)
    unused = schema_paths - RUNTIME_CONFIG_PATHS - METADATA_ONLY_CONFIG_PATHS
    runtime_missing = RUNTIME_CONFIG_PATHS - schema_paths
    return ConfigurationSchemaAudit(
        unknown_yaml_keys=tuple(sorted(unknown)),
        default_only_keys=tuple(sorted(set(default_only))),
        type_mismatches=tuple(sorted(type_mismatches)),
        obsolete_keys=tuple(sorted(obsolete)),
        unused_schema_keys=tuple(sorted(unused)),
        runtime_keys_missing_schema=tuple(sorted(runtime_missing)),
        metadata_only_keys=tuple(sorted(METADATA_ONLY_CONFIG_PATHS)),
    )


def strict_merge(template: Any, user: Any, path: str = "") -> Any:
    """Merge configuration recursively while rejecting unknown keys.

    Args:
        template: Default schema value.
        user: User-provided value.
        path: Dot-delimited error location.

    Returns:
        Strictly merged value.

    Raises:
        HintConfigurationError: If a mapping type or key is invalid.
    """
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise HintConfigurationError(f"{path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            raise HintConfigurationError(
                f"{path or 'config'}: unknown keys: {', '.join(unknown)}"
            )
        return {
            key: strict_merge(value, user[key], f"{path}.{key}".strip("."))
            if key in user else value
            for key, value in template.items()
        }
    return user


def resolve_config_path(value: str, config_path: Path) -> Path:
    """Resolve a configured path relative to its YAML file.

    Args:
        value: Configured path with optional environment or home tokens.
        config_path: Source YAML path.

    Returns:
        Absolute normalized path.
    """
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = config_path.parent / expanded
    return expanded.resolve()


def _validate_general_config(config: dict[str, Any]) -> None:
    """Validate execution, logging, provenance, and storage configuration."""
    _require_bool(
        config["storage"], "write_hints_table", "storage.write_hints_table"
    )
    execution = config["execution"]
    for key in ("total_cpus", "maximum_parallel_work_units"):
        if execution[key] is not None:
            _require_int(execution, key, 1, f"execution.{key}")
    for key in ("fail_fast", "overwrite", "resume"):
        _require_bool(execution, key, f"execution.{key}")
    level = config["logging"]["level"]
    if not isinstance(getattr(logging, level.upper(), None), int):
        raise HintConfigurationError(f"logging.level is invalid: {level!r}")
    for key in ("hash_outputs", "verify_existing_outputs_on_resume"):
        _require_bool(config["provenance"], key, f"provenance.{key}")


def load_hint_config(path: Path) -> dict[str, Any]:
    """Load, resolve, and validate the stage-03 YAML configuration.

    Args:
        path: Configuration path.

    Returns:
        Fully resolved configuration.

    Raises:
        FileNotFoundError: If the configuration is missing.
        HintConfigurationError: If YAML or a configured value is invalid.
    """
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    try:
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise HintConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(user, dict):
        raise HintConfigurationError("Top-level configuration must be a mapping")
    schema_audit = audit_configuration_schema(user)
    schema_audit.raise_for_errors()
    config = strict_merge(DEFAULT_CONFIG, user)
    _validate_general_config(config)
    for section, key in (
        ("pipeline", "output_root"),
        ("upstream", "candidates_manifest"),
    ):
        value = config[section][key]
        if not value:
            raise HintConfigurationError(f"{section}.{key} is required")
        config[section][key] = str(resolve_config_path(value, path))
    hints = config["hints"]
    score = hints["score"]
    allowed = {"error", "use_default", "skip_alignment"}
    if score["missing_score_policy"] not in allowed:
        raise HintConfigurationError(
            "hints.score.missing_score_policy must be error, use_default, "
            "or skip_alignment"
        )
    if score["default_score"] is not None:
        score["default_score"] = float(score["default_score"])
        if not 0.0 <= score["default_score"] <= 1.0:
            raise HintConfigurationError(
                "hints.score.default_score lies outside the configured range"
            )
    if score["missing_score_policy"] == "use_default":
        if score["default_score"] is None:
            raise HintConfigurationError(
                "hints.score.default_score is required with use_default"
            )
    bins = hints["priority_bins"]
    if not isinstance(bins, list) or not bins:
        raise HintConfigurationError("hints.priority_bins must be a nonempty list")
    expected_keys = {"minimum_score", "maximum_score", "priority"}
    normalized_bins = []
    for index, item in enumerate(bins):
        if not isinstance(item, dict) or set(item) != expected_keys:
            raise HintConfigurationError(
                f"hints.priority_bins[{index}] must contain exactly "
                "minimum_score, maximum_score, and priority"
            )
        minimum = float(item["minimum_score"])
        maximum = float(item["maximum_score"])
        raw_priority = item["priority"]
        if isinstance(raw_priority, bool) or not isinstance(raw_priority, int):
            raise HintConfigurationError(
                f"hints.priority_bins[{index}].priority must be a positive integer"
            )
        priority = raw_priority
        if not 0.0 <= minimum < maximum <= 1.0:
            raise HintConfigurationError(
                f"hints.priority_bins[{index}] must satisfy "
                "0 <= minimum_score < maximum_score <= 1"
            )
        if priority < 1:
            raise HintConfigurationError(
                f"hints.priority_bins[{index}].priority must be a positive integer"
            )
        normalized_bins.append({
            "minimum_score": minimum,
            "maximum_score": maximum,
            "priority": priority,
        })
    if normalized_bins != sorted(
        normalized_bins,
        key=lambda item: (item["minimum_score"], item["maximum_score"]),
    ):
        raise HintConfigurationError("hints.priority_bins must be sorted by score")
    if not math.isclose(
        normalized_bins[0]["minimum_score"], 0.0, abs_tol=1e-12
    ) or not math.isclose(
        normalized_bins[-1]["maximum_score"], 1.0, abs_tol=1e-12
    ):
        raise HintConfigurationError(
            "hints.priority_bins must cover the complete normalized range 0-1"
        )
    for index, (left, right) in enumerate(
        zip(normalized_bins, normalized_bins[1:])
    ):
        if not math.isclose(
            left["maximum_score"], right["minimum_score"], abs_tol=1e-12
        ):
            raise HintConfigurationError(
                f"hints.priority_bins[{index}] and [{index + 1}] overlap "
                "or leave a gap"
            )
    hints["priority_bins"] = normalized_bins
    _validate_candidate_structure_config(config["candidate_structure_hints"])
    _validate_phase_config(config["phase_handling"])
    try:
        config["extrinsic_score_classes"] = normalize_score_class_config(
            config["extrinsic_score_classes"]
        )
    except ValueError as exc:
        raise HintConfigurationError(str(exc)) from exc
    return config


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse stage-03 command-line arguments.

    Args:
        argv: Optional argument sequence for tests.

    Returns:
        Parsed command-line namespace.
    """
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
    return parser.parse_args(argv)


def apply_overrides(config: dict[str, Any], arguments: argparse.Namespace) -> None:
    """Apply explicit CLI execution overrides in place.

    Args:
        config: Resolved stage configuration.
        arguments: Parsed CLI namespace.
    """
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


def configure_logging(stage_root: Path, level: str, dry_run: bool) -> None:
    """Configure console and optional stage-file logging.

    Args:
        stage_root: Stage output root.
        level: Standard logging level name.
        dry_run: Avoid filesystem writes when true.

    Raises:
        ValueError: If the logging level is invalid.
    """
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


def read_tsv(path: Path, required_columns: Iterable[str]) -> list[dict[str, str]]:
    """Read and validate a UTF-8 TSV table.

    Args:
        path: Table path.
        required_columns: Columns that must appear in the header.

    Returns:
        Source-order row dictionaries.

    Raises:
        ValueError: If required columns are missing.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = set(reader.fieldnames or ())
        missing = sorted(set(required_columns) - columns)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return list(reader)


def parse_cds_intervals(value: str, context: str) -> tuple[tuple[int, int], ...]:
    """Parse stage-01 inclusive CDS blocks into half-open intervals.

    Args:
        value: Comma-separated ``start-end`` blocks from stage 01.
        context: Alignment identifier used in diagnostics.

    Returns:
        Deterministically sorted 0-based half-open intervals.

    Raises:
        ValueError: If a block is malformed or invalid.
    """
    intervals = []
    for token in filter(None, value.split(",")):
        try:
            start_text, end_text = token.split("-", 1)
            interval = inclusive_to_half_open(int(start_text), int(end_text))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{context}: malformed stage-01 CDS interval {token!r}"
            ) from exc
        intervals.append(interval)
    return tuple(sorted(intervals))


def _optional_score(value: str, alignment_id: str) -> float | None:
    """Parse an optional evidence score without applying policy."""
    if value == "":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(
            f"{alignment_id}: invalid evidence_score {value!r}"
        ) from exc


def _parse_gff_attributes(value: str) -> dict[str, str]:
    """Parse a GFF3 attribute column without changing stored values.

    Args:
        value: Raw ninth-column GFF3 attribute text.

    Returns:
        Attribute names mapped to their unmodified encoded values.

    Raises:
        ValueError: If a non-empty attribute lacks ``=`` or a key.
    """
    attributes: dict[str, str] = {}
    if value == ".":
        return attributes
    for token in filter(None, value.split(";")):
        key, separator, attribute_value = token.partition("=")
        if not separator or not key:
            raise ValueError(f"Malformed GFF3 attribute {token!r}")
        attributes[key] = attribute_value
    return attributes


def _native_parent_id(alignment: _AlignmentEvidence) -> str:
    """Return the native miniprot transcript ID recorded by stage 01.

    Args:
        alignment: Parsed stage-01 alignment table row.

    Returns:
        Native GFF3 transcript identifier.

    Raises:
        ValueError: If the preserved parent attributes have no ``ID``.
    """
    parent_id = _parse_gff_attributes(alignment.raw_attributes).get("ID", "")
    if not parent_id:
        raise ValueError(
            f"{alignment.alignment_id}: raw_attributes lacks native transcript ID"
        )
    return parent_id


def _attach_native_cds_features(
    gff_path: Path,
    record_alignments: Sequence[_AlignmentEvidence],
) -> None:
    """Join exact native miniprot CDS children to stage-01 table rows.

    The native GFF3 coordinates are converted once from one-based inclusive to
    zero-based half-open. Column 8 is retained verbatim. Each alignment's child
    coordinate multiset, scaffold, and strand must match the already validated
    stage-01 table, preventing an accidental join to a different transcript.

    Args:
        gff_path: Preserved stage-01 native miniprot GFF3 path.
        record_alignments: Mutable alignments belonging to the same record.

    Raises:
        FileNotFoundError: If the native miniprot GFF3 is absent.
        ValueError: If GFF3 syntax or parent/child associations are inconsistent.
    """
    if not gff_path.is_file():
        raise FileNotFoundError(f"Native miniprot GFF3 not found: {gff_path}")
    by_parent: dict[str, list[_NativeCdsFeature]] = defaultdict(list)
    with gff_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            stripped = raw_line.rstrip("\n")
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split("\t")
            if len(fields) != 9:
                raise ValueError(
                    f"{gff_path}:{line_number}: expected 9 GFF3 columns"
                )
            if fields[2] != "CDS":
                continue
            attributes = _parse_gff_attributes(fields[8])
            parent_value = attributes.get("Parent", "")
            if not parent_value:
                raise ValueError(
                    f"{gff_path}:{line_number}: native CDS lacks Parent"
                )
            try:
                start, end = inclusive_to_half_open(
                    int(fields[3]), int(fields[4])
                )
            except ValueError as exc:
                raise ValueError(
                    f"{gff_path}:{line_number}: invalid CDS coordinates"
                ) from exc
            for parent_id in parent_value.split(","):
                if not parent_id:
                    raise ValueError(
                        f"{gff_path}:{line_number}: empty CDS Parent value"
                    )
                by_parent[parent_id].append(_NativeCdsFeature(
                    parent_id=parent_id,
                    feature_id=attributes.get("ID", ""),
                    scaffold=fields[0],
                    start=start,
                    end=end,
                    strand=fields[6],
                    phase=fields[7],
                    line_number=line_number,
                ))
    seen_parents: dict[str, str] = {}
    for alignment in sorted(record_alignments, key=lambda item: item.alignment_id):
        parent_id = _native_parent_id(alignment)
        previous = seen_parents.setdefault(parent_id, alignment.alignment_id)
        if previous != alignment.alignment_id:
            raise ValueError(
                f"Native transcript {parent_id!r} maps to both {previous} and "
                f"{alignment.alignment_id}"
            )
        children = tuple(sorted(
            by_parent.get(parent_id, ()),
            key=lambda item: (
                item.start, item.end, item.strand, item.feature_id,
                item.line_number,
            ),
        ))
        if not children:
            raise ValueError(
                f"{alignment.alignment_id}: native transcript {parent_id!r} "
                "has no CDS children"
            )
        for child in children:
            if child.scaffold != alignment.scaffold:
                raise ValueError(
                    f"{alignment.alignment_id}: native CDS at line "
                    f"{child.line_number} has scaffold {child.scaffold!r}, "
                    f"expected {alignment.scaffold!r}"
                )
            if child.strand != alignment.strand:
                raise ValueError(
                    f"{alignment.alignment_id}: native CDS at line "
                    f"{child.line_number} has strand {child.strand!r}, "
                    f"expected {alignment.strand!r}"
                )
        native_intervals = tuple(sorted((item.start, item.end) for item in children))
        if native_intervals != tuple(sorted(alignment.cds_intervals)):
            raise ValueError(
                f"{alignment.alignment_id}: native CDS coordinates "
                f"{native_intervals!r} disagree with stage-01 table "
                f"{alignment.cds_intervals!r}"
            )
        alignment.cds_features = children


def load_upstream_data(
    manifest: dict[str, Any], manifest_path: Path, verify_hashes: bool
) -> _UpstreamData:
    """Load and validate all stage-03 upstream relationships.

    Args:
        manifest: Validated stage-02 manifest.
        manifest_path: Stage-02 manifest path.
        verify_hashes: Verify hashes on stage-02 input references.

    Returns:
        Joined deterministic upstream data.

    Raises:
        ValueError: If tables contain inconsistent references or duplicates.
    """
    root = manifest_path.parent.parent
    paths: dict[str, Path] = {"stage02_manifest": manifest_path}
    records: dict[str, dict[str, str]] = {}
    statuses: dict[str, str] = {}
    candidates: dict[str, dict[str, str]] = {}
    candidate_members: dict[str, tuple[str, ...]] = {}
    selected_candidate_neighborhood: dict[str, str] = {}
    alignments: dict[str, _AlignmentEvidence] = {}
    for entry in sorted(manifest.get("work_units", []), key=lambda row: row["work_unit_id"]):
        contig_path = root / entry["contig_manifest"]
        contig = load_contig_manifest(contig_path, entry["work_unit_id"])
        identity = contig["work_unit"]
        stage01 = contig["stages"]["01_miniprot"]
        stage02 = contig["stages"]["02_candidates"]
        if stage02.get("status") not in {"completed", "empty"}:
            raise ValueError(
                f"{entry['work_unit_id']}: stage 02 is not complete or empty"
            )
        source = Path(identity["source_fasta"])
        if not source.is_absolute():
            source = root / source
        record_key = identity["work_unit_id"]
        records[record_key] = {
            "record_key": record_key,
            "work_unit_id": record_key,
            "sample": identity["sample"],
            "locus": identity["locus"],
            "source_fasta": str(source.resolve()),
            "original_id": identity["contig_id"],
            "source_record": identity["source_record"],
            "source_record_index": str(identity.get("source_record_index", 1)),
            "region_type": identity["region_type"],
            "sequence_length": str(identity["sequence_length"]),
            "sequence_sha256": identity["sequence_sha256"],
        }
        statuses[record_key] = stage02["status"]
        candidate_entry = stage02.get("outputs", {}).get("candidates")
        if candidate_entry:
            candidate_path = root / candidate_entry["path"]
            for row in read_tsv(
                candidate_path,
                (
                    "candidate_id",
                    "record_key",
                    "scaffold",
                    "alignment_ids",
                    "start_0based",
                    "end_0based_exclusive",
                    "strand",
                    "best_evidence_score",
                    "original_sublocus",
                    "inferred_sublocus",
                    "reassigned",
                ),
            ):
                candidate_id = row["candidate_id"]
                if candidate_id in candidates:
                    raise ValueError(f"Duplicate candidate_id: {candidate_id}")
                candidates[candidate_id] = row
                candidate_members[candidate_id] = tuple(
                    filter(None, row["alignment_ids"].split(";"))
                )
        neighborhood_entry = stage02.get("outputs", {}).get("neighborhoods")
        if neighborhood_entry:
            neighborhood_path = root / neighborhood_entry["path"]
            for row in read_tsv(
                neighborhood_path,
                ("neighborhood_id", "record_key", "candidate_ids", "selected"),
            ):
                if row["selected"].lower() != "true":
                    continue
                for candidate_id in filter(None, row["candidate_ids"].split(";")):
                    if candidate_id in selected_candidate_neighborhood:
                        raise ValueError(
                            f"Candidate {candidate_id} occurs in multiple selected neighborhoods"
                        )
                    selected_candidate_neighborhood[candidate_id] = row["neighborhood_id"]
        alignment_entry = stage01.get("outputs", {}).get("alignments")
        if alignment_entry:
            alignment_path = root / alignment_entry["path"]
            record_alignments: list[_AlignmentEvidence] = []
            for row in read_tsv(
                alignment_path,
                (
                    "alignment_id", "work_unit_id", "scaffold", "strand",
                    "evidence_score", "cds_intervals", "filter_status",
                    "query_id", "query_start", "query_end", "query_length",
                    "query_coverage", "identity", "aligned_query_aa",
                    "alignment_score", "frameshifts",
                    "stop_codons", "raw_attributes",
                ),
            ):
                alignment_id = row["alignment_id"]
                if alignment_id in alignments:
                    raise ValueError(f"Duplicate alignment_id: {alignment_id}")
                alignment = _AlignmentEvidence(
                    alignment_id=alignment_id,
                    record_key=row["work_unit_id"],
                    scaffold=row["scaffold"],
                    strand=row["strand"],
                    evidence_score=_optional_score(row["evidence_score"], alignment_id),
                    cds_intervals=parse_cds_intervals(row["cds_intervals"], alignment_id),
                    query_id=row["query_id"],
                    query_start=int(row["query_start"]),
                    query_end=int(row["query_end"]),
                    query_length=int(row["query_length"]),
                    query_coverage=float(row["query_coverage"]),
                    identity=(float(row["identity"]) if row["identity"] else None),
                    filter_status=row["filter_status"],
                    aligned_query_aa=int(row["aligned_query_aa"]),
                    alignment_score=(
                        float(row["alignment_score"])
                        if row["alignment_score"] else None
                    ),
                    frameshifts=int(row["frameshifts"] or 0),
                    stop_codons=int(row["stop_codons"] or 0),
                    raw_attributes=row["raw_attributes"],
                )
                alignments[alignment_id] = alignment
                record_alignments.append(alignment)
            if record_alignments:
                native_gff_entry = stage01.get("outputs", {}).get("miniprot_gff")
                if not native_gff_entry:
                    raise ValueError(
                        f"{record_key}: stage-01 manifest lacks miniprot_gff "
                        "required for native CDS phase preservation"
                    )
                native_gff_path = root / native_gff_entry["path"]
                _attach_native_cds_features(native_gff_path, record_alignments)
                paths[f"native_miniprot_gff:{record_key}"] = native_gff_path
    return _UpstreamData(
        records=records,
        stage02_status=statuses,
        candidates=candidates,
        candidate_members=candidate_members,
        selected_candidate_neighborhood=selected_candidate_neighborhood,
        alignments=alignments,
        input_paths=paths,
    )


def gff_safe(value: str) -> str:
    """Return a deterministic token safe for AUGUSTUS GFF attributes.

    Args:
        value: Original identifier.

    Returns:
        Identifier containing only letters, digits, dots, underscores, or hyphens.
    """
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return safe or "unnamed"


def make_alert(
    record: dict[str, str], code: str, message: str,
    candidate_id: str = "", alignment_id: str = "",
) -> dict[str, str]:
    """Create one deterministic non-fatal hint audit alert.

    Args:
        record: FASTA-record metadata row.
        code: Stable alert code.
        message: Human-readable explanation.
        candidate_id: Related candidate, if any.
        alignment_id: Related alignment, if any.

    Returns:
        TSV-ready alert row.
    """
    return {
        "record_key": record["record_key"],
        "sample": record["sample"],
        "locus": record["locus"],
        "source_record": record["original_id"],
        "source_record_index": int(record.get("source_record_index", 1)),
        "scaffold": record["original_id"],
        "alert_code": code,
        "severity": "INFO",
        "message": message,
        "candidate_id": candidate_id,
        "alignment_id": alignment_id,
    }


def resolve_evidence_score(
    alignment: _AlignmentEvidence,
    score_config: dict[str, Any],
) -> tuple[float | None, str | None]:
    """Validate an upstream score and apply only the configured missing policy.

    Args:
        alignment: Source alignment evidence.
        score_config: Resolved ``hints.score`` configuration.

    Returns:
        Score or ``None`` when skipped, plus an optional alert code.

    Raises:
        ValueError: If a required score is absent or outside the allowed range.
    """
    score = alignment.evidence_score
    alert = None
    if score is None:
        policy = score_config["missing_score_policy"]
        if policy == "error":
            raise ValueError(
                f"{alignment.alignment_id}: missing required evidence_score"
            )
        if policy == "skip_alignment":
            return None, "alignment_skipped_missing_score"
        score = float(score_config["default_score"])
        alert = "default_evidence_score_used"
    if not 0.0 <= score <= 1.0:
        raise ValueError(
            f"{alignment.alignment_id}: evidence_score must remain on the 0-1 scale"
        )
    return score, alert


def _parent_alignment_rank_key(
    alignment: _AlignmentEvidence,
) -> tuple[Any, ...]:
    """Return the deterministic biological ranking key for one parent.

    Complete parent alignments rank by biological damage first, then identity,
    coverage, aligned length, optional alignment score, and stable parent ID.
    """
    identity = alignment.identity if alignment.identity is not None else -1.0
    alignment_score = (
        alignment.alignment_score
        if alignment.alignment_score is not None else float("-inf")
    )
    return (
        alignment.stop_codons,
        alignment.frameshifts,
        -identity,
        -alignment.query_coverage,
        -alignment.aligned_query_aa,
        -alignment_score,
        alignment.alignment_id,
    )


def rank_parent_alignments(
    candidate_id: str,
    candidate_strand: str,
    alignments: Sequence[_AlignmentEvidence],
    selection_config: dict[str, Any],
) -> list[_RankedAlignment]:
    """Rank complete parent alignments and select all or the configured top N.

    Args:
        candidate_id: Owning stage-02 candidate identifier.
        candidate_strand: Candidate consensus strand.
        alignments: All candidate-member parent alignments.
        selection_config: Validated ``alignments`` configuration.

    Returns:
        One audit record per parent, with deterministic ranks and selection.
    """
    eligible = sorted(alignments, key=lambda item: item.alignment_id)
    wrong_strand = [item.alignment_id for item in eligible if item.strand != candidate_strand]
    if wrong_strand:
        raise ValueError(
            f"{candidate_id}: parent alignments disagree with candidate strand: "
            + ", ".join(wrong_strand)
        )
    limit = selection_config["use"]
    available_count = len(eligible)
    selected_count = (
        available_count
        if selection_config["enabled"] and limit == "all"
        else min(available_count, limit)
        if selection_config["enabled"]
        else 0
    )
    ranked = []
    for rank, alignment in enumerate(sorted(eligible, key=_parent_alignment_rank_key), 1):
        selected = rank <= selected_count
        ranked.append(_RankedAlignment(
            candidate_id=candidate_id,
            alignment=alignment,
            rank=rank,
            selected=selected,
            configured_alignments_use=limit,
            number_of_available_parent_alignments=available_count,
            number_of_selected_parent_alignments=selected_count,
            exclusion_reasons=(
                () if selected else
                (("cdspart_disabled",) if not selection_config["enabled"] else ("outside_top_n",))
            ),
        ))
    return ranked


def _intron_score(
    policy: str,
    parent_score: float,
    left_score: float,
    right_score: float,
    fixed_score: float | None,
) -> float:
    """Resolve one optional intron hint score from its configured policy."""
    if policy == "parent_alignment":
        return parent_score
    if policy == "adjacent_minimum":
        return min(left_score, right_score)
    if policy == "fixed":
        if fixed_score is None:
            raise ValueError("fixed intron score policy requires fixed_score")
        return fixed_score
    raise ValueError(f"Unsupported intron score policy: {policy!r}")


def _derive_parent_introns(
    cdspart_hints: Sequence[ProteinHint],
    parent_score: float,
    intron_config: dict[str, Any],
    priority_bins: Sequence[dict[str, Any]],
) -> list[ProteinHint]:
    """Derive exact genomic gaps between consecutive CDS children.

    CDS children are sorted in genomic coordinate order on both strands. In
    zero-based half-open coordinates, the 1-based inclusive intron from
    ``left_CDS_end + 1`` through ``right_CDS_start - 1`` is ``[left.end,
    right.start)``. Empty or negative gaps are omitted.

    Args:
        cdspart_hints: Emitted CDS children from one selected parent group.
        parent_score: Normalized parent-alignment confidence score.
        intron_config: Validated optional intron-hint configuration.
        priority_bins: Existing AUGUSTUS priority bins.

    Returns:
        Deterministically ordered introns in the same parent group.
    """
    if not intron_config["enabled"] or len(cdspart_hints) < 2:
        return []
    children = sorted(
        cdspart_hints,
        key=lambda item: (item.start, item.end, item.hint_id),
    )
    introns = []
    for index, (left, right) in enumerate(zip(children, children[1:]), 1):
        start = left.end
        end = right.start
        if start >= end:
            continue
        score = _intron_score(
            intron_config["score_policy"],
            parent_score,
            left.score,
            right.score,
            intron_config["fixed_score"],
        )
        introns.append(ProteinHint(
            hint_id="",
            group_id=left.group_id,
            alignment_id=left.alignment_id,
            candidate_id=left.candidate_id,
            neighborhood_id=left.neighborhood_id,
            record_key=left.record_key,
            sample=left.sample,
            locus=left.locus,
            scaffold=left.scaffold,
            feature_type="intron",
            start=start,
            end=end,
            strand=left.strand,
            score=score,
            priority=priority_for_score(score, priority_bins),
            source=left.source,
            selected=True,
            phase=".",
            extra_attributes=(
                ("derived_from_parent_alignment", left.alignment_id),
                ("adjacent_cdspart_index", str(index)),
                ("score_policy", intron_config["score_policy"]),
            ),
        ))
    return introns


def _alignment_ranking_row(
    record: dict[str, str], ranked: _RankedAlignment
) -> dict[str, Any]:
    """Convert one parent selection audit record to the public TSV schema."""
    alignment = ranked.alignment
    return {
        "sample": record["sample"],
        "locus": record["locus"],
        "contig": record["original_id"],
        "record_key": record["record_key"],
        "candidate_id": ranked.candidate_id,
        "parent_alignment_id": alignment.alignment_id,
        "rank": ranked.rank if ranked.rank is not None else "",
        "selected_for_hints": str(ranked.selected).lower(),
        "identity": (
            "" if alignment.identity is None
            else format(alignment.identity, ".12g")
        ),
        "query_coverage": format(alignment.query_coverage, ".12g"),
        "frameshifts": alignment.frameshifts,
        "internal_stops": alignment.stop_codons,
        "aligned_aa_length": alignment.aligned_query_aa,
        "configured_alignments_use": ranked.configured_alignments_use,
        "number_of_available_parent_alignments": (
            ranked.number_of_available_parent_alignments
        ),
        "number_of_selected_parent_alignments": (
            ranked.number_of_selected_parent_alignments
        ),
        "selected_rank": ranked.rank if ranked.rank is not None else "",
        "selected_for_structural_hints": str(ranked.selected).lower(),
        "frameshift_count": alignment.frameshifts,
        "internal_stop_count": alignment.stop_codons,
        "aligned_amino_acid_length": alignment.aligned_query_aa,
        "alignment_score": (
            "" if alignment.alignment_score is None
            else format(alignment.alignment_score, ".12g")
        ),
        "exclusion_reason": ";".join(ranked.exclusion_reasons),
        "emitted_cdspart_hints": ranked.emitted_cdspart_hints,
        "emitted_intron_hints": ranked.emitted_intron_hints,
    }


def priority_for_score(score: float, bins: Sequence[dict[str, Any]]) -> int:
    """Map one normalized evidence score to exactly one configured priority.

    All bins are half-open except the final bin, whose maximum is inclusive.

    Args:
        score: Validated normalized evidence score.
        bins: Sorted, gap-free priority-bin configuration.

    Returns:
        Positive AUGUSTUS priority.

    Raises:
        ValueError: If zero or multiple bins contain the score.
    """
    matches = [
        item
        for index, item in enumerate(bins)
        if item["minimum_score"] <= score
        and (
            score < item["maximum_score"]
            or (
                index == len(bins) - 1
                and score <= item["maximum_score"]
            )
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Evidence score {score} maps to {len(matches)} priority bins"
        )
    priority = matches[0]["priority"]
    if not isinstance(priority, int) or priority < 1:
        raise ValueError(f"Invalid mapped hint priority: {priority!r}")
    return priority


def _hint_sort_key(hint: ProteinHint) -> tuple[Any, ...]:
    """Return the stable coordinate-first ordering key for every hint type."""
    return (
        hint.scaffold, hint.start, hint.end, hint.strand, hint.alignment_id,
        hint.candidate_id, hint.neighborhood_id, hint.feature_type, hint.group_id,
        hint.phase, hint.extra_attributes,
    )


def _deduplication_key(hint: ProteinHint) -> tuple[Any, ...]:
    """Return the exact fields allowed by the duplicate-removal contract."""
    return (
        hint.record_key, hint.scaffold, hint.start, hint.end, hint.strand,
        hint.feature_type, hint.score, hint.group_id, hint.priority,
        hint.phase, hint.extra_attributes,
    )


def build_hint_groups(hints: Sequence[ProteinHint]) -> list[HintGroup]:
    """Summarize distinct features by stable evidence group.

    Args:
        hints: Deterministically identified hints.

    Returns:
        Group summaries sorted by group ID.

    Raises:
        ValueError: If a group mixes parent alignment, candidate, or strand.
    """
    grouped: dict[str, list[ProteinHint]] = defaultdict(list)
    for hint in hints:
        grouped[hint.group_id].append(hint)
    summaries = []
    for group_id in sorted(grouped):
        members = sorted(grouped[group_id], key=_hint_sort_key)
        signature = {
            (item.alignment_id, item.candidate_id, item.strand)
            for item in members
        }
        if len(signature) != 1:
            raise ValueError(f"Hint group {group_id} mixes logical alignments")
        first = members[0]
        starts_1 = [half_open_to_inclusive(item.start, item.end)[0] for item in members]
        ends_1 = [half_open_to_inclusive(item.start, item.end)[1] for item in members]
        summaries.append(HintGroup(
            group_id=group_id,
            alignment_id=first.alignment_id,
            candidate_id=first.candidate_id,
            segment_count=len(members),
            minimum_start=min(starts_1),
            maximum_end=max(ends_1),
            strand=first.strand,
            evidence_score=max(item.score for item in members),
        ))
    return summaries


def _empty_statistics() -> dict[str, int]:
    """Return independent zero-valued audit counters for one work unit."""
    return {key: 0 for key in STATISTIC_KEYS}


PHASE_STATISTIC_KEYS = (
    "total_native_miniprot_cds_features",
    "phase_0_count",
    "phase_1_count",
    "phase_2_count",
    "missing_phase_count",
    "invalid_phase_count",
    "frameshift_associated_cdspart_count",
    "cdspart_dot_phase_count",
)


def _resolve_native_cds_phase(
    feature: _NativeCdsFeature,
    alignment: _AlignmentEvidence,
    phase_config: dict[str, Any],
    statistics: dict[str, int],
) -> str | None:
    """Apply configured missing-phase policy without inferring a frame.

    Args:
        feature: Exact native miniprot CDS child.
        alignment: Parent alignment, including frameshift metadata.
        phase_config: Validated ``phase_handling`` configuration.
        statistics: Candidate-local counters updated in place.

    Returns:
        ``0``, ``1``, ``2``, or ``.`` for an emitted CDSpart; ``None`` when
        the configured policy skips this child.

    Raises:
        ValueError: If policy is ``error`` and phase is missing or invalid.
    """
    statistics["total_native_miniprot_cds_features"] += 1
    raw_phase = feature.phase
    if raw_phase in {"", "."}:
        statistics["missing_phase_count"] += 1
        phase_problem = "missing"
    elif raw_phase not in {"0", "1", "2"}:
        statistics["invalid_phase_count"] += 1
        phase_problem = "invalid"
    else:
        phase_problem = ""

    if phase_problem:
        policy = phase_config["missing_or_invalid_phase_policy"]
        message = (
            f"{alignment.alignment_id}: native CDS line {feature.line_number} "
            f"has {phase_problem} phase {raw_phase!r}"
        )
        if policy == "error":
            raise ValueError(message)
        if policy == "skip":
            return None
        resolved = "."
    elif not phase_config["preserve_miniprot_cds_phase"]:
        resolved = "."
    elif (
        alignment.frameshifts > 0
        and not phase_config["preserve_phase_for_frameshifted_alignments"]
    ):
        resolved = "."
    else:
        # Native phase is transcript-aware already, including minus-strand CDS.
        resolved = raw_phase

    if alignment.frameshifts > 0:
        statistics["frameshift_associated_cdspart_count"] += 1
    if resolved == ".":
        statistics["cdspart_dot_phase_count"] += 1
    else:
        statistics[f"phase_{resolved}_count"] += 1
    return resolved


def validate_hint_phases(hints: Sequence[ProteinHint]) -> None:
    """Validate feature-specific phase and interval invariants before output.

    Args:
        hints: Final hints in stage-internal zero-based half-open coordinates.

    Raises:
        ValueError: If a coding phase is invalid, a non-coding hint has phase,
        or an interval/strand is malformed.
    """
    for hint in hints:
        if hint.start < 0 or hint.start >= hint.end:
            raise ValueError(
                f"{hint.hint_id or hint.group_id}: invalid interval "
                f"[{hint.start}, {hint.end})"
            )
        if hint.strand not in {"+", "-"}:
            raise ValueError(
                f"{hint.hint_id or hint.group_id}: invalid strand {hint.strand!r}"
            )
        if hint.feature_type == "CDSpart":
            if hint.phase not in {"0", "1", "2", "."}:
                raise ValueError(
                    f"{hint.hint_id or hint.group_id}: invalid CDSpart phase "
                    f"{hint.phase!r}"
                )
        elif hint.phase != ".":
            raise ValueError(
                f"{hint.hint_id or hint.group_id}: {hint.feature_type} must "
                "use phase '.'"
            )


def _parse_candidate_plan(
    candidate: dict[str, str],
    neighborhood_id: str,
    sequence_length: int,
) -> _CandidatePlan:
    """Validate one stage-02 candidate and initialize its adaptive plan.

    Stage 02 records candidate coordinates as zero-based half-open. No
    conversion occurs here; conversion to GFF3 is deferred until rendering.

    Args:
        candidate: Recorded stage-02 candidate row.
        neighborhood_id: Owning selected neighborhood.
        sequence_length: Complete contig length in base pairs.

    Returns:
        Mutable candidate expansion plan.

    Raises:
        ValueError: If coordinates, strand, or representative score are invalid.
    """
    candidate_id = candidate["candidate_id"]
    try:
        start = int(candidate["start_0based"])
        end = int(candidate["end_0based_exclusive"])
        score = float(candidate["best_evidence_score"])
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"{candidate_id}: invalid candidate coordinates or evidence score"
        ) from exc
    if not 0 <= start < end <= sequence_length:
        raise ValueError(
            f"{candidate_id}: candidate interval [{start}, {end}) exceeds "
            f"record length {sequence_length}"
        )
    strand = candidate.get("strand", "")
    if strand not in {"+", "-"}:
        raise ValueError(
            f"{candidate_id}: candidate strand must be '+' or '-', got {strand!r}"
        )
    if not 0.0 <= score <= 1.0:
        raise ValueError(
            f"{candidate_id}: best_evidence_score must remain on the 0-1 scale"
        )
    return _CandidatePlan(
        candidate_id=candidate_id,
        neighborhood_id=neighborhood_id,
        scaffold=candidate["scaffold"],
        start=start,
        end=end,
        strand=strand,
        score=score,
        original_sublocus=candidate.get("original_sublocus", candidate.get("locus", "")),
        inferred_sublocus=candidate.get("inferred_sublocus", candidate.get("locus", "")),
    )


def _alignment_is_reliable(
    alignment: _AlignmentEvidence, config: dict[str, Any]
) -> bool:
    """Return whether an assigned alignment may estimate terminal boundaries."""
    if config["passing_alignments_only"] and alignment.filter_status != "PASS":
        return False
    if alignment.evidence_score is None:
        return False
    if alignment.evidence_score < config["minimum_evidence_score"]:
        return False
    if alignment.query_coverage < config["minimum_query_coverage"]:
        return False
    minimum_identity = config["minimum_identity"]
    if (
        minimum_identity is not None
        and alignment.identity is not None
        and alignment.identity < minimum_identity
    ):
        return False
    if (
        alignment.query_length < 1
        or not 0 <= alignment.query_start <= alignment.query_end
        <= alignment.query_length
    ):
        raise ValueError(
            f"{alignment.alignment_id}: invalid zero-based half-open query "
            f"interval [{alignment.query_start}, {alignment.query_end}) for "
            f"length {alignment.query_length}"
        )
    return True


def dynamic_intron_fraction(missing_fraction: float, shape: float) -> float:
    """Return the normalized saturating-exponential uncertainty fraction.

    ``(1-exp(-k*x))/(1-exp(-k))`` maps missing query fraction ``x`` from
    exactly zero to exactly one while remaining monotonic for positive ``k``.
    """
    if not 0.0 <= missing_fraction <= 1.0:
        raise ValueError("missing_fraction must lie in [0, 1]")
    if shape <= 0:
        raise ValueError("shape must be positive")
    if missing_fraction == 0.0:
        return 0.0
    if missing_fraction == 1.0:
        return 1.0
    return (1.0 - math.exp(-shape * missing_fraction)) / (
        1.0 - math.exp(-shape)
    )


def _representative_terminal_alignment(
    alignments: Sequence[_AlignmentEvidence],
    weights: dict[str, float],
) -> _AlignmentEvidence:
    """Choose one deterministic parent alignment for both terminal requests.

    Complete parent alignments, never CDS children, are ranked by fewer stops,
    fewer frameshifts, higher weighted identity/coverage composite, longer
    aligned query, higher alignment score, and stable alignment ID.
    """
    return min(alignments, key=lambda item: (
        item.stop_codons,
        item.frameshifts,
        -_representative_composite_score(item, weights),
        -item.aligned_query_aa,
        -(item.alignment_score if item.alignment_score is not None else float("-inf")),
        item.alignment_id,
    ))


def _representative_composite_score(
    alignment: _AlignmentEvidence,
    weights: dict[str, float],
) -> float:
    """Return the configured identity/coverage score for one parent.

    Missing identity is conservatively treated as zero. Reliability filters
    run before this function and may independently require identity.
    """
    identity = alignment.identity if alignment.identity is not None else 0.0
    return (
        weights["identity"] * identity
        + weights["query_coverage"] * alignment.query_coverage
    )


def _representative_genomic_span(
    alignment: _AlignmentEvidence,
    plan: _CandidatePlan,
) -> tuple[int, int]:
    """Return the exact half-open CDS span used as projection anchors."""
    if alignment.scaffold != plan.scaffold:
        raise ValueError(
            f"{alignment.alignment_id}: scaffold {alignment.scaffold!r} "
            f"differs from candidate scaffold {plan.scaffold!r}"
        )
    if alignment.strand != plan.strand:
        raise ValueError(
            f"{alignment.alignment_id}: strand {alignment.strand!r} differs "
            f"from candidate strand {plan.strand!r}"
        )
    if not alignment.cds_intervals:
        raise ValueError(
            f"{alignment.alignment_id}: representative alignment has no CDS intervals"
        )
    invalid = [
        (start, end) for start, end in alignment.cds_intervals
        if start < 0 or start >= end
    ]
    if invalid:
        raise ValueError(
            f"{alignment.alignment_id}: invalid representative CDS interval(s): "
            f"{invalid}"
        )
    return (
        min(start for start, _ in alignment.cds_intervals),
        max(end for _, end in alignment.cds_intervals),
    )


def _terminal_direction(strand: str, terminal: str) -> int:
    """Return -1 for genomic-left projection and +1 for genomic-right."""
    if strand not in {"+", "-"} or terminal not in {"N", "C"}:
        raise ValueError(f"Invalid strand/terminal: {strand!r}/{terminal!r}")
    if strand == "+":
        return -1 if terminal == "N" else 1
    return 1 if terminal == "N" else -1


def _terminal_core_boundary(plan: _CandidatePlan, terminal: str) -> int:
    """Return the Stage-02 core boundary facing one biological terminus."""
    return plan.start if _terminal_direction(plan.strand, terminal) < 0 else plan.end


def _set_terminal_projection(
    plan: _CandidatePlan,
    terminal: str,
    missing_aa: int,
    expansion: dict[str, Any],
) -> None:
    """Project one terminus from its representative CDS boundary.

    The projection distance is capped relative to the representative anchor.
    Only the portion lying outside the Stage-02 core becomes an allocation
    request for contig clipping or neighbor competition.
    """
    prefix = terminal.lower()
    missing_fraction = missing_aa / plan.query_length_aa
    missing_coding_bp = missing_aa * 3
    dynamic = expansion["dynamic_intron_allowance"]
    intron_allowance = dynamic["maximum_bp"] * dynamic_intron_fraction(
        missing_fraction, dynamic["shape"]
    )
    uncapped = (
        missing_coding_bp
        + expansion["base_boundary_uncertainty_bp"]
        + intron_allowance
    )
    capped = min(math.ceil(uncapped), expansion["maximum_expansion_bp"])
    direction = _terminal_direction(plan.strand, terminal)
    anchor = (
        plan.representative_genomic_start
        if direction < 0 else plan.representative_genomic_end
    )
    if anchor is None:
        raise ValueError(f"{plan.candidate_id}: missing representative anchor")
    predicted = anchor + direction * capped
    core_boundary = _terminal_core_boundary(plan, terminal)
    additional = (
        max(0, core_boundary - predicted)
        if direction < 0
        else max(0, predicted - core_boundary)
    )
    setattr(plan, f"missing_{prefix}_fraction", missing_fraction)
    setattr(plan, f"{prefix}_missing_coding_bp", missing_coding_bp)
    setattr(plan, f"{prefix}_dynamic_intron_allowance_bp", intron_allowance)
    setattr(plan, f"{prefix}_projection_uncapped_bp", uncapped)
    setattr(plan, f"{prefix}_projection_capped_bp", capped)
    setattr(plan, f"{prefix}_representative_anchor", anchor)
    setattr(plan, f"{prefix}_predicted_boundary", predicted)
    setattr(plan, f"{prefix}_additional_request_bp", additional)


def _aggregate_terminal_evidence(
    plan: _CandidatePlan,
    alignments: Sequence[_AlignmentEvidence],
    aggregation: dict[str, Any],
    expansion: dict[str, Any],
) -> None:
    """Use one best parent alignment to calculate independent N/C expansion.

    All reliable alignments remain in support provenance, but only the
    deterministic representative supplies query coordinates. Stage-01 query
    intervals are zero-based half-open internally, so missing N residues equal
    ``query_start`` and missing C residues equal ``query_length-query_end``.
    """
    reliable = [
        item for item in alignments if _alignment_is_reliable(item, aggregation)
    ]
    if not reliable:
        plan.n_reason = plan.c_reason = "no_reliable_terminal_alignment_evidence"
        return
    used_alignments = sorted(reliable, key=lambda item: item.alignment_id)
    plan.reliable_alignment_ids = tuple(sorted(
        item.alignment_id for item in used_alignments
    ))
    plan.reliable_query_ids = tuple(sorted({item.query_id for item in used_alignments}))
    plan.reliable_alignment_count = len(plan.reliable_alignment_ids)
    plan.distinct_query_count = len(plan.reliable_query_ids)
    if not used_alignments:
        plan.n_reason = plan.c_reason = "insufficient_query_alignment_support"
        return
    plan.minimum_query_start = min(
        item.query_start for item in used_alignments
    )
    plan.maximum_query_end = max(item.query_end for item in used_alignments)
    weights = expansion["terminal_estimation"]["representative_weights"]
    representative = _representative_terminal_alignment(used_alignments, weights)
    plan.representative_alignment_id = representative.alignment_id
    plan.representative_query_id = representative.query_id
    plan.representative_identity = representative.identity
    plan.representative_query_coverage = representative.query_coverage
    plan.representative_composite_score = _representative_composite_score(
        representative, weights
    )
    (
        plan.representative_genomic_start,
        plan.representative_genomic_end,
    ) = _representative_genomic_span(representative, plan)
    plan.query_length_aa = representative.query_length
    plan.query_start = representative.query_start
    plan.query_end = representative.query_end
    missing_n = representative.query_start
    missing_c = representative.query_length - representative.query_end
    plan.n_estimate = _TerminalEstimate(
        missing_n, representative.query_id, representative.alignment_id,
        representative.query_start, representative.query_length, 1,
    )
    plan.c_estimate = _TerminalEstimate(
        missing_c, representative.query_id, representative.alignment_id,
        representative.query_end, representative.query_length, 1,
    )
    if not expansion["enabled"]:
        return
    _set_terminal_projection(plan, "N", missing_n, expansion)
    _set_terminal_projection(plan, "C", missing_c, expansion)


def _terminal_for_side(plan: _CandidatePlan, side: str) -> str:
    """Map a genomic side to biological N or C according to strand."""
    if side not in {"left", "right"}:
        raise ValueError(f"Invalid genomic side: {side!r}")
    if plan.strand == "+":
        return "N" if side == "left" else "C"
    if plan.strand == "-":
        return "C" if side == "left" else "N"
    raise ValueError(
        f"{plan.candidate_id}: strand must be '+' or '-', got {plan.strand!r}"
    )


def _terminal_value(plan: _CandidatePlan, terminal: str, value: str) -> int:
    """Return beyond-core request or allocation for one biological terminus."""
    fields = {
        "requested": f"{terminal.lower()}_additional_request_bp",
        "allocated": f"{terminal.lower()}_allocated_additional_bp",
    }
    try:
        return int(getattr(plan, fields[value]))
    except KeyError as exc:
        raise ValueError(f"Unknown terminal expansion value: {value!r}") from exc


def _set_terminal_allocation(
    plan: _CandidatePlan, terminal: str, amount: int, reason: str = ""
) -> None:
    """Record one allocated biological terminal expansion and reason."""
    setattr(plan, f"{terminal.lower()}_allocated_additional_bp", amount)
    setattr(plan, f"{terminal.lower()}_reason", reason)


def _genomic_side_value(
    plan: _CandidatePlan, side: str, value: str,
) -> int:
    """Return a request or allocation for one strand-aware genomic side."""
    return _terminal_value(plan, _terminal_for_side(plan, side), value)


def _query_length_used(plan: _CandidatePlan) -> str:
    """Format the representative parent query length used at both termini."""
    estimates = [
        estimate for estimate in (plan.n_estimate, plan.c_estimate)
        if estimate is not None
    ]
    if not estimates:
        return ""
    lengths = {estimate.query_length for estimate in estimates}
    if len(lengths) == 1:
        return str(next(iter(lengths)))
    return ";".join(
        f"{terminal}:{estimate.query_id}:{estimate.query_length}"
        for terminal, estimate in (
            ("N", plan.n_estimate), ("C", plan.c_estimate)
        )
        if estimate is not None
    )


def _log_terminal_plan(plan: _CandidatePlan) -> None:
    """Log one concise strand-aware terminal calculation per candidate."""
    LOGGER.debug(
        "candidate=%s strand=%s min_qstart=%s max_qend=%s qlen=%s "
        "missing_N=%s missing_C=%s N_request=%s C_request=%s "
        "genomic_left_additional=%s genomic_right_additional=%s",
        plan.candidate_id,
        plan.strand,
        (
            plan.minimum_query_start + 1
            if plan.minimum_query_start is not None else "NA"
        ),
        plan.maximum_query_end if plan.maximum_query_end is not None else "NA",
        _query_length_used(plan) or "NA",
        plan.n_estimate.missing_aa if plan.n_estimate else "NA",
        plan.c_estimate.missing_aa if plan.c_estimate else "NA",
        plan.n_additional_request_bp,
        plan.c_additional_request_bp,
        _genomic_side_value(plan, "left", "requested"),
        _genomic_side_value(plan, "right", "requested"),
    )


def _gap_facing_diagnostics(
    plan: _CandidatePlan,
) -> tuple[str, int | str, int | str, str]:
    """Summarize only sides facing internal candidate gaps.

    Endpoint candidates produce one numeric request/allocation. A middle
    candidate faces two independent gaps, represented deterministically as
    ``left:<value>;right:<value>`` so its outer-facing sides never enter these
    diagnostics or the corresponding competition.
    """
    sides = []
    if plan.left_neighbor:
        sides.append("left")
    if plan.right_neighbor:
        sides.append("right")
    if not sides:
        return "", "", "", ""
    requests = {
        side: _genomic_side_value(plan, side, "requested") for side in sides
    }
    allocations = {
        side: _genomic_side_value(plan, side, "allocated") for side in sides
    }
    reasons = {
        side: getattr(
            plan, f"{_terminal_for_side(plan, side).lower()}_reason"
        )
        for side in sides
    }
    if len(sides) == 1:
        side = sides[0]
        return side, requests[side], allocations[side], reasons[side]
    return (
        ";".join(sides),
        ";".join(f"{side}:{requests[side]}" for side in sides),
        ";".join(f"{side}:{allocations[side]}" for side in sides),
        ";".join(
            f"{side}:{reasons[side]}" for side in sides if reasons[side]
        ),
    )


def _allocate_competing_expansions(
    plans: list[_CandidatePlan], sequence_length: int, minimum_gap: int,
    statistics: dict[str, int],
) -> None:
    """Allocate outer and competing internal expansion requests.

    Internal available space is ``max(0, raw_gap-minimum_gap)``. When requests
    exceed it, the left request receives the floor of its exact proportional
    share and the deterministic remainder goes to the right request.
    """
    if not plans:
        return
    first = plans[0]
    terminal = _terminal_for_side(first, "left")
    request = _terminal_value(first, terminal, "requested")
    allocation = min(request, first.start)
    _set_terminal_allocation(
        first, terminal, allocation,
        "contig_edge" if allocation < request else "",
    )
    if allocation < request:
        statistics["expansions_clipped_by_contig_edge"] += 1
    last = plans[-1]
    terminal = _terminal_for_side(last, "right")
    request = _terminal_value(last, terminal, "requested")
    allocation = min(request, sequence_length - last.end)
    _set_terminal_allocation(
        last, terminal, allocation,
        "contig_edge" if allocation < request else "",
    )
    if allocation < request:
        statistics["expansions_clipped_by_contig_edge"] += 1

    for left, right in zip(plans, plans[1:]):
        left.right_neighbor = right.candidate_id
        right.left_neighbor = left.candidate_id
        raw_gap = right.start - left.end
        left.right_original_gap = right.left_original_gap = raw_gap
        available = max(0, raw_gap - minimum_gap)
        left_terminal = _terminal_for_side(left, "right")
        right_terminal = _terminal_for_side(right, "left")
        left_request = _terminal_value(left, left_terminal, "requested")
        right_request = _terminal_value(right, right_terminal, "requested")
        total = left_request + right_request
        if total <= available:
            left_allocation, right_allocation = left_request, right_request
        elif total and available:
            left_allocation = available * left_request // total
            right_allocation = available - left_allocation
        else:
            left_allocation = right_allocation = 0
        left_reduced = left_allocation < left_request
        right_reduced = right_allocation < right_request
        _set_terminal_allocation(
            left, left_terminal, left_allocation,
            "neighbor_competition" if left_reduced else "",
        )
        _set_terminal_allocation(
            right, right_terminal, right_allocation,
            "neighbor_competition" if right_reduced else "",
        )
        statistics["expansions_reduced_by_neighbor_competition"] += (
            int(left_reduced) + int(right_reduced)
        )
        final_gap = raw_gap - left_allocation - right_allocation
        left.right_final_gap = right.left_final_gap = final_gap
        if final_gap < minimum_gap:
            status = "ambiguous_short_gap"
            statistics["ambiguous_short_gap_count"] += 1
        else:
            status = "reliable_intergenic_gap"
            statistics["reliable_internal_intergenic_gap_count"] += 1
        left.right_gap_status = right.left_gap_status = status


def _subtract_intervals(
    start: int, end: int, forbidden: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Subtract forbidden half-open intervals into deterministic fragments."""
    pieces = [(start, end)]
    for blocked_start, blocked_end in sorted(forbidden):
        next_pieces = []
        for piece_start, piece_end in pieces:
            if blocked_end <= piece_start or blocked_start >= piece_end:
                next_pieces.append((piece_start, piece_end))
                continue
            if piece_start < blocked_start:
                next_pieces.append((piece_start, blocked_start))
            if blocked_end < piece_end:
                next_pieces.append((blocked_end, piece_end))
        pieces = next_pieces
    return [(left, right) for left, right in pieces if left < right]


def _structure_hint(
    record: dict[str, str],
    candidate: _CandidatePlan,
    feature_type: str,
    start: int,
    end: int,
    group_suffix: str,
    source: str,
    bins: Sequence[dict[str, Any]],
    score: float | None = None,
    extra_attributes: Sequence[tuple[str, Any]] = (),
) -> ProteinHint:
    """Create one candidate-derived hint with stable group and priority.

    Args:
        record: Complete-record metadata.
        candidate: Adjacent or owning candidate.
        feature_type: ``genicpart`` or ``irpart``.
        start: Zero-based included start.
        end: Zero-based excluded end.
        group_suffix: Stable candidate-relative group suffix.
        source: Existing AUGUSTUS evidence source, always ``P`` in production.
        bins: Shared normalized score-to-priority bins.

    Returns:
        Candidate-derived hint with stable feature-specific attributes.
    """
    # Candidate-level structure evidence inherits the adjacent candidate score;
    # it is never averaged across candidates with unequal support.
    selected_score = candidate.score if score is None else score
    return ProteinHint(
        hint_id="",
        group_id=gff_safe(
            f"{record['record_key']}.{candidate.candidate_id}.{group_suffix}"
        ),
        alignment_id="",
        candidate_id=candidate.candidate_id,
        neighborhood_id=candidate.neighborhood_id,
        record_key=record["record_key"],
        sample=record["sample"],
        locus=candidate.inferred_sublocus,
        scaffold=candidate.scaffold,
        feature_type=feature_type,
        start=start,
        end=end,
        strand=candidate.strand,
        score=selected_score,
        priority=priority_for_score(selected_score, bins),
        source=source,
        selected=True,
        extra_attributes=tuple(
            (key, str(value)) for key, value in extra_attributes if value != ""
        ),
    )


def generate_candidate_structure_hints(
    record: dict[str, str],
    selected_candidates: Sequence[dict[str, str]],
    selected_candidate_neighborhood: dict[str, str],
    candidate_alignments: dict[str, Sequence[_AlignmentEvidence]],
    cdspart_hints: Sequence[ProteinHint],
    config: dict[str, Any],
) -> tuple[list[ProteinHint], dict[str, int], list[dict[str, Any]]]:
    """Derive optional hints and authoritative metadata from candidates.

    Competing internal terminal expansions reserve the configured reliable
    intergenic minimum and divide remaining expansion space proportionally.
    Reliable leftover intervals are split into touching half-open partitions;
    for odd lengths the central base belongs to the left partition.

    Args:
        record: Complete-record metadata, including sequence length.
        selected_candidates: Stage-02 rows belonging to selected neighborhoods.
        selected_candidate_neighborhood: Candidate-to-neighborhood mapping.
        candidate_alignments: Assigned stage-01 alignments by candidate ID.
        cdspart_hints: Existing alignment-derived ``CDSpart`` features.
        config: Fully validated stage-03 configuration.

    Returns:
        Generated structural hints, audit counters, and candidate diagnostics.

    Raises:
        ValueError: If candidate coordinates, scores, strands, or scaffolds are
            inconsistent.
    """
    statistics = _empty_statistics()
    structure_config = config["candidate_structure_hints"]
    sequence_length = int(record["sequence_length"])
    plans = [
        _parse_candidate_plan(
            candidate,
            selected_candidate_neighborhood[candidate["candidate_id"]],
            sequence_length,
        )
        for candidate in selected_candidates
    ]
    # Candidate order is independent of upstream table order and strand.
    plans.sort(
        key=lambda item: (
            item.start,
            item.end,
            item.strand,
            item.candidate_id,
        )
    )
    for candidate in plans:
        if candidate.scaffold != record["original_id"]:
            raise ValueError(
                f"{candidate.candidate_id}: candidate scaffold "
                f"{candidate.scaffold!r} differs from {record['original_id']!r}"
            )
    statistics["candidate_count"] = len(plans)
    aggregation = structure_config["alignment_aggregation"]
    expansion = structure_config["adaptive_expansion"]
    for plan in plans:
        assigned = candidate_alignments.get(plan.candidate_id, ())
        _aggregate_terminal_evidence(plan, assigned, aggregation, expansion)
        _log_terminal_plan(plan)
        statistics["supporting_alignment_count"] += plan.reliable_alignment_count
        if not plan.reliable_alignment_count or plan.n_estimate is None:
            statistics[
                "candidates_lacking_reliable_terminal_alignment_evidence"
            ] += 1
    intergenic = structure_config["irpart"]
    _allocate_competing_expansions(
        plans,
        sequence_length,
        intergenic["minimum_reliable_intergenic_gap_bp"],
        statistics,
    )
    statistics["total_additional_request_beyond_core_bp"] = sum(
        plan.n_additional_request_bp + plan.c_additional_request_bp
        for plan in plans
    )
    statistics["total_allocated_additional_bp"] = sum(
        plan.n_allocated_additional_bp + plan.c_allocated_additional_bp
        for plan in plans
    )
    generated: list[ProteinHint] = []
    bins = config["hints"]["priority_bins"]
    source = HINT_SOURCE
    genicpart_config = structure_config["genicpart"]
    expanded_intervals: list[tuple[int, int]] = []
    for plan in plans:
        left_terminal = _terminal_for_side(plan, "left")
        right_terminal = _terminal_for_side(plan, "right")
        left_allocated = _terminal_value(plan, left_terminal, "allocated")
        right_allocated = _terminal_value(plan, right_terminal, "allocated")
        expanded_start = plan.start - left_allocated
        expanded_end = plan.end + right_allocated
        expanded_intervals.append((expanded_start, expanded_end))
        for terminal in ("N", "C"):
            if _terminal_value(plan, terminal, "allocated"):
                statistics[f"{terminal.lower()}_terminal_expansion_count"] += 1
        n_estimate = plan.n_estimate
        c_estimate = plan.c_estimate
        common_attributes = (
                ("final_candidate_interval", "true"),
                ("n_projection_capped_bp", plan.n_projection_capped_bp),
                ("c_projection_capped_bp", plan.c_projection_capped_bp),
                (
                    "n_additional_request_beyond_core_bp",
                    plan.n_additional_request_bp,
                ),
                (
                    "c_additional_request_beyond_core_bp",
                    plan.c_additional_request_bp,
                ),
                ("n_allocated_additional_bp", plan.n_allocated_additional_bp),
                ("c_allocated_additional_bp", plan.c_allocated_additional_bp),
                ("missing_n_aa", n_estimate.missing_aa if n_estimate else 0),
                ("missing_c_aa", c_estimate.missing_aa if c_estimate else 0),
                ("candidate_score", format(plan.score, ".12g")),
                ("n_supporting_query", n_estimate.query_id if n_estimate else ""),
                ("c_supporting_query", c_estimate.query_id if c_estimate else ""),
                ("n_supporting_alignment", n_estimate.alignment_id if n_estimate else ""),
                ("c_supporting_alignment", c_estimate.alignment_id if c_estimate else ""),
                ("n_clipping_reason", plan.n_reason),
                ("c_clipping_reason", plan.c_reason),
        )
        if genicpart_config["enabled"]:
            if genicpart_config["mode"] == "expanded_only":
                generated.append(_structure_hint(
                    record, plan, "genicpart", expanded_start, expanded_end,
                    "genicpart.expanded", source, bins,
                    extra_attributes=common_attributes,
                ))
                statistics["candidate_genicpart_count"] += 1
            else:
                generated.append(_structure_hint(
                    record, plan, "genicpart", plan.start, plan.end,
                    "genicpart.core", source, bins,
                    extra_attributes=(("candidate_interval", "core"),),
                ))
                generated.append(_structure_hint(
                    record, plan, "genicpart", expanded_start, expanded_end,
                    "genicpart.expanded", source, bins,
                    score=plan.score * genicpart_config["expanded_score_fraction"],
                    extra_attributes=common_attributes,
                ))
                statistics["candidate_genicpart_count"] += 2

    candidate_intervals = [(item.start, item.end) for item in plans]
    cdspart_intervals = [
        (item.start, item.end) for item in cdspart_hints
        if item.feature_type == "CDSpart"
    ]
    forbidden = candidate_intervals + expanded_intervals + cdspart_intervals
    minimum_hint = intergenic["minimum_hint_length_bp"]

    def add_irpart(
        owner: _CandidatePlan, start: int, end: int, suffix: str, kind: str
    ) -> None:
        """Subtract incompatible evidence and retain valid contiguous pieces."""
        pieces = _subtract_intervals(start, end, forbidden)
        retained = [piece for piece in pieces if piece[1] - piece[0] >= minimum_hint]
        statistics["omitted_short_hints"] += len(pieces) - len(retained)
        if not pieces:
            statistics["omitted_short_hints"] += 1
        for index, (piece_start, piece_end) in enumerate(retained, 1):
            generated.append(_structure_hint(
                record, owner, "irpart", piece_start, piece_end,
                f"{suffix}.part{index:02d}", source, bins,
            ))
            statistics[f"{kind}_irpart_count"] += 1
            statistics["irpart_bp"] += piece_end - piece_start

    if intergenic["enabled"]:
        minimum_gap = intergenic["minimum_reliable_intergenic_gap_bp"]
        for left, right in zip(plans, plans[1:]):
            if left.right_gap_status != "reliable_intergenic_gap":
                continue
            gap_start = left.end + _terminal_value(
                left, _terminal_for_side(left, "right"), "allocated"
            )
            gap_end = right.start - _terminal_value(
                right, _terminal_for_side(right, "left"), "allocated"
            )
            if gap_end - gap_start < minimum_gap:
                raise ValueError("Allocated reliable gap is shorter than its threshold")
            # The ceiling half assigns an odd interval's central base left.
            boundary = gap_start + (gap_end - gap_start + 1) // 2
            add_irpart(
                left, gap_start, boundary,
                f"irpart.internal.right.to.{right.candidate_id}", "internal",
            )
            add_irpart(
                right, boundary, gap_end,
                f"irpart.internal.left.from.{left.candidate_id}", "internal",
            )
        if intergenic["emit_outer_irpart"] and plans:
            outer_size = intergenic["outer_intergenic_hint_size_bp"]
            first = plans[0]
            left_boundary = first.start - _terminal_value(
                first, _terminal_for_side(first, "left"), "allocated"
            )
            add_irpart(
                first, max(0, left_boundary - outer_size), left_boundary,
                "irpart.outer.left", "outer",
            )
            last = plans[-1]
            right_boundary = last.end + _terminal_value(
                last, _terminal_for_side(last, "right"), "allocated"
            )
            add_irpart(
                last, right_boundary, min(sequence_length, right_boundary + outer_size),
                "irpart.outer.right", "outer",
            )

    diagnostics = []
    for plan, (expanded_start, expanded_end) in zip(plans, expanded_intervals):
        start_1, end_1 = half_open_to_inclusive(plan.start, plan.end)
        expanded_start_1, expanded_end_1 = half_open_to_inclusive(
            expanded_start, expanded_end
        )
        (
            gap_facing_side,
            gap_facing_request,
            allocated_gap_facing,
            gap_reason,
        ) = _gap_facing_diagnostics(plan)
        length_used = _query_length_used(plan)
        diagnostics.append({
            "sample": record["sample"], "locus": plan.inferred_sublocus,
            "original_sublocus": plan.original_sublocus,
            "inferred_sublocus": plan.inferred_sublocus,
            "contig": plan.scaffold, "record_key": record["record_key"],
            "candidate_id": plan.candidate_id, "strand": plan.strand,
            "core_start_0based": plan.start,
            "core_end_0based_exclusive": plan.end,
            "core_start_1based": start_1, "core_end_1based_inclusive": end_1,
            "expanded_start_0based": expanded_start,
            "expanded_end_0based_exclusive": expanded_end,
            "expanded_start_1based": expanded_start_1,
            "expanded_end_1based_inclusive": expanded_end_1,
            "candidate_score": plan.score,
            "associated_parent_alignment_ids": ";".join(
                item.alignment_id
                for item in sorted(
                    candidate_alignments.get(plan.candidate_id, ()),
                    key=lambda item: item.alignment_id,
                )
            ),
            "supporting_alignment_count": len(
                candidate_alignments.get(plan.candidate_id, ())
            ),
            "reliable_alignment_count": plan.reliable_alignment_count,
            "distinct_query_count": plan.distinct_query_count,
            "minimum_reliable_query_start_0based": plan.minimum_query_start,
            "maximum_reliable_query_end_exclusive": plan.maximum_query_end,
            "query_length_used": length_used,
            "n_terminal_query_id": plan.n_estimate.query_id if plan.n_estimate else "",
            "n_terminal_alignment_id": plan.n_estimate.alignment_id if plan.n_estimate else "",
            "c_terminal_query_id": plan.c_estimate.query_id if plan.c_estimate else "",
            "c_terminal_alignment_id": plan.c_estimate.alignment_id if plan.c_estimate else "",
            "representative_query_id": plan.representative_query_id,
            "representative_alignment_id": plan.representative_alignment_id,
            "representative_identity": plan.representative_identity,
            "representative_query_coverage": plan.representative_query_coverage,
            "representative_composite_score": (
                plan.representative_composite_score
            ),
            "representative_genomic_start_0based": (
                plan.representative_genomic_start
            ),
            "representative_genomic_end_0based_exclusive": (
                plan.representative_genomic_end
            ),
            "query_length_aa": plan.query_length_aa,
            "query_start_0based": (
                plan.query_start if plan.query_length_aa else ""
            ),
            "query_end_0based_exclusive": (
                plan.query_end if plan.query_length_aa else ""
            ),
            "missing_n_aa": (
                plan.n_estimate.missing_aa if plan.n_estimate else ""
            ),
            "missing_c_aa": (
                plan.c_estimate.missing_aa if plan.c_estimate else ""
            ),
            "missing_n_fraction": plan.missing_n_fraction,
            "missing_c_fraction": plan.missing_c_fraction,
            "n_missing_coding_bp": plan.n_missing_coding_bp,
            "c_missing_coding_bp": plan.c_missing_coding_bp,
            "n_dynamic_intron_allowance_bp": plan.n_dynamic_intron_allowance_bp,
            "c_dynamic_intron_allowance_bp": plan.c_dynamic_intron_allowance_bp,
            "n_projection_uncapped_bp": plan.n_projection_uncapped_bp,
            "c_projection_uncapped_bp": plan.c_projection_uncapped_bp,
            "n_projection_capped_bp": plan.n_projection_capped_bp,
            "c_projection_capped_bp": plan.c_projection_capped_bp,
            "n_representative_anchor_0based": plan.n_representative_anchor,
            "c_representative_anchor_0based": plan.c_representative_anchor,
            "n_predicted_boundary_0based": plan.n_predicted_boundary,
            "c_predicted_boundary_0based": plan.c_predicted_boundary,
            "n_core_boundary_0based": _terminal_core_boundary(plan, "N"),
            "c_core_boundary_0based": _terminal_core_boundary(plan, "C"),
            "n_additional_request_beyond_core_bp": (
                plan.n_additional_request_bp
            ),
            "c_additional_request_beyond_core_bp": (
                plan.c_additional_request_bp
            ),
            "n_allocated_additional_bp": plan.n_allocated_additional_bp,
            "c_allocated_additional_bp": plan.c_allocated_additional_bp,
            "n_final_boundary_0based": (
                expanded_start if _terminal_direction(plan.strand, "N") < 0
                else expanded_end
            ),
            "c_final_boundary_0based": (
                expanded_start if _terminal_direction(plan.strand, "C") < 0
                else expanded_end
            ),
            "n_projection_capped": str(
                plan.n_projection_uncapped_bp > plan.n_projection_capped_bp
            ).lower(),
            "c_projection_capped": str(
                plan.c_projection_uncapped_bp > plan.c_projection_capped_bp
            ).lower(),
            "n_contig_edge_clipped": str(plan.n_reason == "contig_edge").lower(),
            "c_contig_edge_clipped": str(plan.c_reason == "contig_edge").lower(),
            "left_neighbor_candidate_id": plan.left_neighbor,
            "right_neighbor_candidate_id": plan.right_neighbor,
            "left_original_gap_bp": plan.left_original_gap,
            "right_original_gap_bp": plan.right_original_gap,
            "left_final_gap_bp": plan.left_final_gap,
            "right_final_gap_bp": plan.right_final_gap,
            "left_gap_status": plan.left_gap_status,
            "right_gap_status": plan.right_gap_status,
            "n_terminal_clipping_reason": plan.n_reason,
            "c_terminal_clipping_reason": plan.c_reason,
            "alignment_ids_used": ";".join(plan.reliable_alignment_ids),
            "query_ids_used": ";".join(plan.reliable_query_ids),
            "left_neighbor_id": plan.left_neighbor,
            "right_neighbor_id": plan.right_neighbor,
            "gap_facing_side": gap_facing_side,
            "gap_facing_request_bp": gap_facing_request,
            "allocated_gap_facing_bp": allocated_gap_facing,
            "clipping_or_competition_reason": gap_reason,
        })
    return generated, statistics, diagnostics


def process_record(
    record: dict[str, str],
    stage02_status: str,
    candidates: dict[str, dict[str, str]],
    candidate_members: dict[str, tuple[str, ...]],
    selected_candidate_neighborhood: dict[str, str],
    alignments: dict[str, _AlignmentEvidence],
    config: dict[str, Any],
) -> HintWorkUnitResult:
    """Generate distinct hints for one complete FASTA record.

    Args:
        record: FASTA metadata row.
        stage02_status: Validated upstream work-unit status.
        candidates: All upstream candidates by ID.
        candidate_members: Candidate-to-alignment relationships.
        selected_candidate_neighborhood: Selected candidate-to-neighborhood map.
        alignments: Assigned stage-01 parent evidence by ID. All members remain
            available as support provenance; one ranked parent controls both
            terminal requests, while top-N controls structural hints.
        config: Resolved stage configuration.

    Returns:
        Completed or successful empty work-unit result.

    Raises:
        ValueError: If upstream relationships, coordinates, strands, or scores
            are inconsistent.
    """
    record_key = record["record_key"]
    selected_ids = sorted(
        candidate_id
        for candidate_id in selected_candidate_neighborhood
        if candidates[candidate_id]["record_key"] == record_key
    )
    if stage02_status == "empty":
        if selected_ids:
            raise ValueError(
                f"{record_key}: empty stage-02 unit has selected candidates"
            )
        return HintWorkUnitResult(record_key, "empty")
    if stage02_status != "completed":
        raise ValueError(
            f"{record_key}: unsupported stage-02 work-unit status {stage02_status!r}"
        )
    if not selected_ids:
        return HintWorkUnitResult(
            record_key,
            "empty",
            alerts=[make_alert(
                record, "no_selected_candidates",
                "Stage 02 selected no candidates for this record.",
            )],
        )
    sequence_length = int(record["sequence_length"])
    if sequence_length < 1:
        raise ValueError(f"{record_key}: sequence_length must be positive")
    hint_config = config["hints"]
    alerts: list[dict[str, str]] = []
    provisional: list[ProteinHint] = []
    alignment_rankings: list[_RankedAlignment] = []
    phase_statistics_by_candidate: dict[str, dict[str, int]] = defaultdict(
        _empty_statistics
    )
    assigned_by_candidate: dict[str, list[_AlignmentEvidence]] = defaultdict(list)
    seen_alignments: set[str] = set()
    for candidate_id in selected_ids:
        candidate = candidates[candidate_id]
        if candidate["scaffold"] != record["original_id"]:
            raise ValueError(
                f"{candidate_id}: candidate scaffold {candidate['scaffold']!r} "
                f"does not match FASTA ID {record['original_id']!r}"
            )
        alignment_ids = candidate_members.get(candidate_id, ())
        if not alignment_ids:
            raise ValueError(f"{candidate_id}: selected candidate has no alignments")
        neighborhood_id = selected_candidate_neighborhood[candidate_id]
        candidate_strand = candidate.get("strand", "")
        if candidate_strand not in {"+", "-"}:
            raise ValueError(
                f"{candidate_id}: candidate strand must be '+' or '-', got "
                f"{candidate_strand!r}"
            )
        for alignment_id in alignment_ids:
            if alignment_id in seen_alignments:
                raise ValueError(
                    f"{alignment_id}: alignment belongs to multiple selected candidates"
                )
            seen_alignments.add(alignment_id)
            alignment = alignments.get(alignment_id)
            if alignment is None:
                raise ValueError(
                    f"{candidate_id}: missing member alignment {alignment_id}"
                )
            if alignment.record_key != record_key:
                raise ValueError(f"{alignment_id}: crosses FASTA-record boundaries")
            if alignment.scaffold != record["original_id"]:
                raise ValueError(
                    f"{alignment_id}: scaffold {alignment.scaffold!r} does not "
                    f"match FASTA ID {record['original_id']!r}"
                )
            if alignment.strand not in {"+", "-"}:
                raise ValueError(
                    f"{alignment_id}: strand must be '+' or '-', got "
                    f"{alignment.strand!r}"
                )
            assigned_by_candidate[candidate_id].append(alignment)

        # Ranking is a structural-hint decision only. Every member above stays
        # assigned for terminal estimation regardless of top-N selection.
        candidate_rankings = rank_parent_alignments(
            candidate_id,
            candidate_strand,
            assigned_by_candidate[candidate_id],
            config["candidate_structure_hints"]["alignments"],
        )
        alignment_rankings.extend(candidate_rankings)
        for ranked in candidate_rankings:
            if (
                not ranked.selected
                or not config["candidate_structure_hints"]["alignments"]["enabled"]
            ):
                continue
            alignment = ranked.alignment
            alignment_id = alignment.alignment_id
            score, score_alert = resolve_evidence_score(
                alignment, hint_config["score"]
            )
            if score_alert:
                alerts.append(make_alert(
                    record, score_alert,
                    f"Applied missing-score policy to {alignment_id}.",
                    candidate_id, alignment_id,
                ))
            if score is None:
                continue
            if not alignment.cds_features:
                raise ValueError(
                    f"{alignment_id}: native miniprot CDS children were not "
                    "loaded; stage 03 cannot preserve reading-frame provenance"
                )
            group_id = gff_safe(f"{record_key}.{alignment_id}")
            native_parent_id = _native_parent_id(alignment)
            parent_cdsparts: list[ProteinHint] = []
            for feature in alignment.cds_features:
                start, end = feature.start, feature.end
                if not 0 <= start < end <= sequence_length:
                    raise ValueError(
                        f"{alignment_id}: CDS interval [{start}, {end}) exceeds "
                        f"record length {sequence_length}"
                    )
                if feature.scaffold != alignment.scaffold:
                    raise ValueError(
                        f"{alignment_id}: CDSpart scaffold differs from its "
                        "native CDS child"
                    )
                if feature.strand != alignment.strand:
                    raise ValueError(
                        f"{alignment_id}: CDSpart strand differs from its "
                        "native CDS child"
                    )
                resolved_phase = _resolve_native_cds_phase(
                    feature,
                    alignment,
                    config["phase_handling"],
                    phase_statistics_by_candidate[candidate_id],
                )
                if resolved_phase is None:
                    continue
                attributes = (
                    ("native_parent_id", native_parent_id),
                    ("native_cds_line", str(feature.line_number)),
                    ("query_id", alignment.query_id),
                    ("native_cds_phase", feature.phase or "."),
                    ("source_strand", feature.strand),
                    ("frameshifts", str(alignment.frameshifts)),
                    ("stop_codons", str(alignment.stop_codons)),
                    (
                        "frameshifted_alignment",
                        str(alignment.frameshifts > 0).lower(),
                    ),
                )
                if feature.feature_id:
                    attributes = (
                        ("original_cds_id", feature.feature_id),
                    ) + attributes
                parent_cdsparts.append(ProteinHint(
                    hint_id="",
                    group_id=group_id,
                    alignment_id=alignment_id,
                    candidate_id=candidate_id,
                    neighborhood_id=neighborhood_id,
                    record_key=record_key,
                    sample=record["sample"],
                    locus=candidates[candidate_id].get(
                        "inferred_sublocus", record["locus"]
                    ),
                    scaffold=alignment.scaffold,
                    feature_type=CDSPART_FEATURE_TYPE,
                    start=start,
                    end=end,
                    strand=alignment.strand,
                    score=score,
                    priority=priority_for_score(
                        score, hint_config["priority_bins"]
                    ),
                    source=HINT_SOURCE,
                    selected=True,
                    phase=resolved_phase,
                    extra_attributes=attributes,
                ))
            ranked.emitted_cdspart_hints = len(parent_cdsparts)
            provisional.extend(parent_cdsparts)
            if config["candidate_structure_hints"]["intron"]["enabled"]:
                parent_introns = _derive_parent_introns(
                    parent_cdsparts,
                    score,
                    config["candidate_structure_hints"]["intron"],
                    hint_config["priority_bins"],
                )
                ranked.emitted_intron_hints = len(parent_introns)
                provisional.extend(parent_introns)

    # Candidate-level evidence is appended only after parent selection. The
    # expansion calculation still receives every candidate member alignment.
    structure_hints, statistics, diagnostics = generate_candidate_structure_hints(
        record,
        [candidates[candidate_id] for candidate_id in selected_ids],
        selected_candidate_neighborhood,
        assigned_by_candidate,
        provisional,
        config,
    )
    for candidate_id in selected_ids:
        candidate_statistics = phase_statistics_by_candidate[candidate_id]
        for key in PHASE_STATISTIC_KEYS:
            statistics[key] += candidate_statistics[key]
    for row in diagnostics:
        candidate_statistics = phase_statistics_by_candidate[row["candidate_id"]]
        for key in PHASE_STATISTIC_KEYS:
            diagnostic_key = (
                "native_cds_feature_count"
                if key == "total_native_miniprot_cds_features"
                else key
            )
            row[diagnostic_key] = candidate_statistics[key]
    provisional.extend(structure_hints)
    distinct: dict[tuple[Any, ...], ProteinHint] = {}
    for hint in sorted(provisional, key=_hint_sort_key):
        distinct.setdefault(_deduplication_key(hint), hint)
    duplicate_count = len(provisional) - len(distinct)
    if duplicate_count:
        alerts.append(make_alert(
            record, "exact_duplicate_hints_removed",
            f"Removed {duplicate_count} exact duplicate hint(s).",
        ))
    hints = []
    for index, hint in enumerate(sorted(distinct.values(), key=_hint_sort_key), 1):
        hints.append(ProteinHint(
            **(asdict(hint) | {
                "hint_id": f"{gff_safe(record_key)}.hint.{index:06d}"
            })
        ))
    validate_hint_phases(hints)
    statistics["cdspart_hint_count"] = sum(
        item.feature_type == "CDSpart" for item in hints
    )
    statistics["genicpart_hint_count"] = sum(
        item.feature_type == "genicpart" for item in hints
    )
    statistics["irpart_hint_count"] = sum(
        item.feature_type == "irpart" for item in hints
    )
    statistics["intron_hint_count"] = sum(
        item.feature_type == "intron" for item in hints
    )
    statistics["selected_parent_alignment_count"] = sum(
        ranked.selected for ranked in alignment_rankings
    )
    statistics["filtered_parent_alignment_count"] = sum(
        not ranked.selected for ranked in alignment_rankings
    )
    ranking_rows = [
        _alignment_ranking_row(record, ranked)
        for ranked in sorted(
            alignment_rankings,
            key=lambda item: (
                item.candidate_id,
                item.rank is None,
                item.rank if item.rank is not None else 0,
                item.alignment.alignment_id,
            ),
        )
    ]
    if not hints:
        if not any(item["alert_code"] == "alignment_has_no_cds_parts" for item in alerts):
            alerts.append(make_alert(
                record, "no_usable_alignment_parts",
                "No selected alignment yielded a usable CDSpart hint.",
            ))
        return HintWorkUnitResult(
            record_key, "empty", alerts=alerts, statistics=statistics,
            diagnostics=diagnostics, alignment_rankings=ranking_rows,
        )
    return HintWorkUnitResult(
        record_key,
        "completed",
        hints,
        build_hint_groups(hints),
        alerts,
        statistics=statistics,
        diagnostics=diagnostics,
        alignment_rankings=ranking_rows,
    )


def hint_row(hint: ProteinHint) -> dict[str, Any]:
    """Convert one internal hint to the public coordinate-explicit TSV schema.

    Args:
        hint: Protein hint.

    Returns:
        TSV-ready row.
    """
    start_1, end_1 = half_open_to_inclusive(hint.start, hint.end)
    return {
        "hint_id": hint.hint_id,
        "group_id": hint.group_id,
        "alignment_id": hint.alignment_id,
        "candidate_id": hint.candidate_id,
        "neighborhood_id": hint.neighborhood_id,
        "record_key": hint.record_key,
        "sample": hint.sample,
        "locus": hint.locus,
        "scaffold": hint.scaffold,
        "feature_type": hint.feature_type,
        "start_0based": hint.start,
        "end_0based_exclusive": hint.end,
        "start_1based": start_1,
        "end_1based_inclusive": end_1,
        "strand": hint.strand,
        "score": hint.score,
        "priority": hint.priority,
        "source": hint.source,
        "selected": str(hint.selected).lower(),
        "phase": hint.phase,
        "extra_attributes": ";".join(
            f"{key}={value}" for key, value in hint.extra_attributes
        ),
    }


def gff_escape(value: Any) -> str:
    """Escape reserved delimiters in a GFF3 attribute value.

    Args:
        value: Attribute value.

    Returns:
        Percent-escaped text.
    """
    return (
        str(value).replace("%", "%25").replace(";", "%3B")
        .replace("=", "%3D").replace(",", "%2C")
        .replace("\t", "%09").replace("\n", "%0A")
    )


def render_hints_gff(hints: Sequence[ProteinHint]) -> str:
    """Render deterministic AUGUSTUS-compatible source-``P`` hints GFF3.

    Native miniprot phase is written unchanged for each exact ``CDSpart`` CDS
    child after applying the explicit missing/invalid policy. Phase is ``.``
    for optional ``intron`` and candidate-derived ``genicpart``/``irpart``.
    Internal half-open coordinates convert here to GFF3 one-based inclusive.

    Args:
        hints: Ordered protein hints.

    Returns:
        Complete GFF3 text including its version header.
    """
    validate_hint_phases(hints)
    lines = ["##gff-version 3"]
    for hint in sorted(hints, key=_hint_sort_key):
        start, end = half_open_to_inclusive(hint.start, hint.end)
        attributes = [
            f"src={gff_escape(hint.source)}",
            f"grp={gff_escape(hint.group_id)}",
            f"pri={hint.priority}",
        ]
        if hint.feature_type != "CDSpart":
            attributes.insert(0, f"ID={gff_escape(hint.hint_id)}")
        if hint.alignment_id:
            attributes.append(
                f"alignment_id={gff_escape(hint.alignment_id)}"
            )
        if hint.candidate_id:
            attributes.append(f"candidate_id={gff_escape(hint.candidate_id)}")
        if hint.neighborhood_id:
            attributes.append(
                f"neighborhood_id={gff_escape(hint.neighborhood_id)}"
            )
        attributes.extend(
            f"{gff_escape(key)}={gff_escape(value)}"
            for key, value in hint.extra_attributes
        )
        lines.append(
            f"{hint.scaffold}\t{hint.source}\t{hint.feature_type}\t"
            f"{start}\t{end}\t{format(hint.score, '.12g')}\t"
            f"{hint.strand}\t{hint.phase}\t{';'.join(attributes)}"
        )
    return "\n".join(lines) + "\n"


def per_record_dir(root: Path, record: dict[str, str]) -> Path:
    """Return the isolated stage-03 directory for one FASTA record.

    Args:
        root: Stage output root.
        record: FASTA metadata row.

    Returns:
        Record-specific directory path.
    """
    return PipelinePaths(root).contig(
        record["sample"], record["locus"], record["record_key"]
    ).hints_dir


def record_signature(
    record_key: str,
    data: _UpstreamData,
) -> str:
    """Hash selected relationships and evidence for one record.

    Args:
        record_key: Source record key.
        data: Validated upstream data.

    Returns:
        Canonical SHA-256 signature.
    """
    candidate_ids = sorted(
        candidate_id
        for candidate_id, neighborhood_id in data.selected_candidate_neighborhood.items()
        if data.candidates[candidate_id]["record_key"] == record_key
    )
    rows = []
    for candidate_id in candidate_ids:
        candidate = data.candidates[candidate_id]
        for alignment_id in data.candidate_members.get(candidate_id, ()):
            alignment = data.alignments.get(alignment_id)
            rows.append((
                candidate_id,
                data.selected_candidate_neighborhood[candidate_id],
                candidate.get("start_0based"),
                candidate.get("end_0based_exclusive"),
                candidate.get("strand"),
                candidate.get("best_evidence_score"),
                alignment_id,
                None if alignment is None else alignment.scaffold,
                None if alignment is None else alignment.strand,
                None if alignment is None else alignment.evidence_score,
                None if alignment is None else alignment.cds_intervals,
                None if alignment is None else alignment.query_id,
                None if alignment is None else alignment.query_start,
                None if alignment is None else alignment.query_end,
                None if alignment is None else alignment.query_length,
                None if alignment is None else alignment.query_coverage,
                None if alignment is None else alignment.identity,
                None if alignment is None else alignment.aligned_query_aa,
                None if alignment is None else alignment.alignment_score,
                None if alignment is None else alignment.filter_status,
                None if alignment is None else alignment.frameshifts,
                None if alignment is None else alignment.stop_codons,
                None if alignment is None else alignment.raw_attributes,
                None if alignment is None else tuple(
                    (
                        feature.parent_id, feature.feature_id,
                        feature.scaffold, feature.start, feature.end,
                        feature.strand, feature.phase, feature.line_number,
                    )
                    for feature in alignment.cds_features
                ),
            ))
    return configuration_hash({"record_key": record_key, "selected_evidence": rows})


def write_record_outputs(
    root: Path,
    record: dict[str, str],
    result: HintWorkUnitResult,
    upstream_hash: str,
    config_hash: str,
    signature: str,
    hash_outputs: bool,
    write_hints_table: bool = False,
) -> list[Path]:
    """Atomically write one record's hint outputs and status files.

    Args:
        root: Stage output root.
        record: FASTA metadata row.
        result: Work-unit result.
        upstream_hash: Stage-02 manifest SHA-256.
        config_hash: Relevant hint-configuration hash.
        signature: Record-local selected-evidence signature.
        hash_outputs: Record output hashes when true.
        write_hints_table: Write the optional coordinate-explicit TSV when true.

    Returns:
        Record outputs that downstream stages must be able to validate.
    """
    directory = per_record_dir(root, record)
    gff_path = directory / "hints.gff3"
    hints_path = directory / "hints.tsv"
    diagnostics_path = directory / "candidate_metadata.tsv"
    ranking_path = directory / "alignment_hint_ranking.tsv"
    if result.hints:
        atomic_write_text(gff_path, render_hints_gff(result.hints))
        if write_hints_table:
            atomic_write_tsv(
                hints_path, HINT_COLUMNS, [hint_row(item) for item in result.hints]
            )
        else:
            hints_path.unlink(missing_ok=True)
    else:
        gff_path.unlink(missing_ok=True)
        hints_path.unlink(missing_ok=True)
    if result.diagnostics:
        atomic_write_tsv(
            diagnostics_path, DIAGNOSTIC_COLUMNS, result.diagnostics
        )
    else:
        diagnostics_path.unlink(missing_ok=True)
    if result.alignment_rankings:
        atomic_write_tsv(
            ranking_path,
            ALIGNMENT_RANKING_COLUMNS,
            result.alignment_rankings,
        )
    else:
        ranking_path.unlink(missing_ok=True)
    primary_outputs = [
        path
        for path in (gff_path, hints_path, diagnostics_path, ranking_path)
        if path.is_file()
    ]
    outputs = {
        path.stem: {
            "path": relative_path(path, root),
            "sha256": sha256_file(path) if hash_outputs else None,
            "size_bytes": path.stat().st_size,
        }
        for path in primary_outputs
    }
    identity = {
        "work_unit_id": record["record_key"],
        "sample": record["sample"],
        "locus": record["locus"],
        "source_fasta": relative_path(Path(record["source_fasta"]), root),
        "source_record": record["original_id"],
        "source_record_index": int(record.get("source_record_index", 1)),
        "contig_id": record["original_id"],
        "contig_key": record["record_key"],
        "region_type": record["region_type"],
        "sequence_length": int(record["sequence_length"]),
        "sequence_sha256": record["sequence_sha256"],
    }
    update_contig_manifest(
        directory.parent / "contig_manifest.json",
        identity,
        STAGE_NAME,
        {
            "status": result.status,
            "upstream_manifest_sha256": upstream_hash,
            "config_sha256": config_hash,
            "input_signature": signature,
            "completed_at": utc_timestamp(),
            "hint_count": len(result.hints),
            "hint_group_count": len(result.hint_groups),
            **{
                key: int(result.statistics.get(key, 0))
                for key in STATISTIC_KEYS
            },
            "outputs": outputs,
            "error": result.error,
        },
        result.alerts,
    )
    return primary_outputs


def resume_valid(
    status_path: Path,
    root: Path,
    upstream_hash: str,
    config_hash: str,
    signature: str,
    verify_hashes: bool,
) -> bool:
    """Validate whether one record may be safely reused.

    Args:
        status_path: Record status JSON path.
        root: Stage output root.
        upstream_hash: Current stage-02 manifest hash.
        config_hash: Current relevant configuration hash.
        signature: Current selected-evidence signature.
        verify_hashes: Verify recorded output hashes.

    Returns:
        True only when all resume conditions hold.
    """
    try:
        payload = load_contig_manifest(status_path)
        section = payload["stages"][STAGE_NAME]
        if section.get("status") not in {"completed", "empty"}:
            return False
        if section.get("config_sha256") != config_hash:
            return False
        if section.get("input_signature") != signature:
            return False
        if verify_hashes:
            for entry in section.get("outputs", {}).values():
                path = root / entry["path"]
                if not path.is_file() or (
                    entry.get("sha256") and sha256_file(path) != entry["sha256"]
                ):
                    return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def run_stage(config_path: Path, arguments: argparse.Namespace) -> int:
    """Validate stage 02, generate hints, and write the final manifest.

    Args:
        config_path: Stage-03 YAML path.
        arguments: Parsed CLI namespace.

    Returns:
        Zero without failed records, otherwise one.
    """
    started = utc_timestamp()
    config = load_hint_config(config_path)
    apply_overrides(config, arguments)
    pipeline_paths = PipelinePaths.from_configured_root(
        Path(config["pipeline"]["output_root"])
    )
    root = pipeline_paths.root
    configure_logging(root, config["logging"]["level"], arguments.dry_run)
    upstream_path = Path(config["upstream"]["candidates_manifest"])
    upstream = validate_upstream_manifest(
        upstream_path,
        expected_stage="02_candidates",
        expected_schema_version=SCHEMA_VERSION,
        required_status="completed",
        verify_hashes=config["upstream"]["verify_hashes"],
        allow_failed_work_units=False,
    )
    data = load_upstream_data(
        upstream, upstream_path, config["upstream"]["verify_hashes"]
    )
    allocation = resolve_cpu_allocation(
        config["execution"]["total_cpus"],
        1,
        config["execution"]["maximum_parallel_work_units"],
        len(data.records),
    )
    LOGGER.info("Validated upstream manifest: %s", upstream_path)
    LOGGER.info(
        "Records=%d selected_candidates=%d parallel_units=%d",
        len(data.records),
        len(data.selected_candidate_neighborhood),
        allocation.maximum_parallel_work_units,
    )
    LOGGER.info("Hint rules: %s", config["hints"])
    LOGGER.info(
        "Candidate structure hint rules: %s",
        config["candidate_structure_hints"],
    )
    if arguments.dry_run:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    resolved_config_path = pipeline_paths.resolved_config
    write_resolved_config(config, resolved_config_path, STAGE_NAME)
    upstream_hash = sha256_file(upstream_path)
    relevant_hash = configuration_hash({
        "hints": config["hints"],
        "phase_handling": config["phase_handling"],
        "candidate_structure_hints": config["candidate_structure_hints"],
    })
    results: list[HintWorkUnitResult] = []
    pending = []
    for record_key in sorted(data.records):
        signature = record_signature(record_key, data)
        status_path = (
            per_record_dir(root, data.records[record_key]).parent
            / "contig_manifest.json"
        )
        if (
            config["execution"]["resume"]
            and not config["execution"]["overwrite"]
            and resume_valid(
                status_path,
                root,
                upstream_hash,
                relevant_hash,
                signature,
                config["provenance"]["verify_existing_outputs_on_resume"],
            )
        ):
            result = process_record(
                data.records[record_key],
                data.stage02_status[record_key],
                data.candidates,
                data.candidate_members,
                data.selected_candidate_neighborhood,
                data.alignments,
                config,
            )
            result.reused = True
            results.append(result)
        else:
            pending.append(record_key)

    def _worker(record_key: str) -> HintWorkUnitResult:
        """Process one complete record without writing shared files."""
        return process_record(
            data.records[record_key],
            data.stage02_status[record_key],
            data.candidates,
            data.candidate_members,
            data.selected_candidate_neighborhood,
            data.alignments,
            config,
        )

    successes, failures = execute_parallel(
        pending,
        _worker,
        allocation.maximum_parallel_work_units,
        config["execution"]["fail_fast"],
    )
    results.extend(result for _, result in successes)
    for failure in failures:
        results.append(HintWorkUnitResult(
            failure.item,
            "failed",
            error=f"{type(failure.exception).__name__}: {failure.exception}",
        ))
        LOGGER.exception(
            "Hint work unit failed: record_key=%s", failure.item,
            exc_info=(
                type(failure.exception), failure.exception,
                failure.exception.__traceback__,
            ),
        )
    completed = {result.record_key for result in results}
    for record_key in sorted(set(data.records) - completed):
        results.append(HintWorkUnitResult(
            record_key, "failed", error="Cancelled by fail-fast execution"
        ))
    results.sort(key=lambda item: item.record_key)
    record_output_paths: list[Path] = []
    for result in results:
        if not result.reused:
            record_output_paths.extend(write_record_outputs(
                root,
                data.records[result.record_key],
                result,
                upstream_hash,
                relevant_hash,
                record_signature(result.record_key, data),
                config["provenance"]["hash_outputs"],
                config["storage"]["write_hints_table"],
            ))
    global_diagnostics = pipeline_paths.summaries / "candidate_metadata.tsv"
    diagnostic_rows = [
        row for result in results for row in result.diagnostics
    ]
    atomic_write_tsv(global_diagnostics, DIAGNOSTIC_COLUMNS, diagnostic_rows)
    expansion_audit = pipeline_paths.summaries / "adaptive_expansion_audit.tsv"
    atomic_write_tsv(expansion_audit, DIAGNOSTIC_COLUMNS, diagnostic_rows)
    global_rankings = pipeline_paths.summaries / "alignment_hint_ranking.tsv"
    ranking_rows = [
        row for result in results for row in result.alignment_rankings
    ]
    atomic_write_tsv(global_rankings, ALIGNMENT_RANKING_COLUMNS, ranking_rows)
    output_entries: list[dict[str, Any]] = []
    for output_path in (global_diagnostics, expansion_audit, global_rankings):
        output_entries.append({
            "path": relative_path(output_path, root),
            "sha256": (
                sha256_file(output_path)
                if config["provenance"]["hash_outputs"] else None
            ),
            "size_bytes": output_path.stat().st_size,
        })
    work_entries = [{
        "work_unit_id": result.record_key,
        "sample": data.records[result.record_key]["sample"],
        "locus": data.records[result.record_key]["locus"],
        "contig_key": result.record_key,
        "status": result.status,
        "contig_manifest": relative_path(
            per_record_dir(root, data.records[result.record_key]).parent
            / "contig_manifest.json",
            root,
        ),
        "error": result.error,
    } for result in results]
    summary = {
        "upstream_work_units": len(data.records),
        "work_units_completed": sum(item.status == "completed" for item in results),
        "work_units_empty": sum(item.status == "empty" for item in results),
        "work_units_failed": sum(item.status == "failed" for item in results),
        "selected_candidates": len(data.selected_candidate_neighborhood),
        "hint_count": sum(len(item.hints) for item in results),
        "hint_group_count": sum(len(item.hint_groups) for item in results),
        **{
            key: sum(int(item.statistics.get(key, 0)) for item in results)
            for key in STATISTIC_KEYS
        },
        "empty_record_count": sum(item.status == "empty" for item in results),
        "alert_count": sum(len(item.alerts) for item in results),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "stage": STAGE_NAME,
        "stage_version": STAGE_VERSION,
        "status": "completed" if not summary["work_units_failed"] else "failed",
        "started_at": started,
        "completed_at": utc_timestamp(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "upstream": {
            "stage": "02_candidates",
            "manifest_path": relative_path(upstream_path, root),
            "manifest_sha256": upstream_hash,
            "verified": True,
            "hash_verification": config["upstream"]["verify_hashes"],
        },
        "config": {
            "source_path": str(config_path),
            "resolved_path": "run_config.resolved.yaml",
            "source_sha256": sha256_file(config_path),
            "resolved_sha256": sha256_file(resolved_config_path),
            "relevant_sha256": relevant_hash,
        },
        "software": {
            "python": sys.version.split()[0],
            "git_commit": git_commit(SCRIPT_PATH.parents[3]),
        },
        "inputs": {"upstream_manifest_sha256": upstream_hash},
        "outputs": {"root": str(root), "required_files": output_entries},
        "summary": summary,
        "work_unit_count": len(data.records),
        "completed_count": summary["work_units_completed"],
        "empty_count": summary["work_units_empty"],
        "failed_count": summary["work_units_failed"],
        "work_units": work_entries,
    }
    atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), manifest)
    LOGGER.info("Stage summary: %s", summary)
    return 1 if summary["work_units_failed"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run stage 03 and translate setup failures into process exit codes.

    Args:
        argv: Optional test argument sequence.

    Returns:
        Zero for success, one for recorded unit failures, or two for setup failure.
    """
    try:
        arguments = parse_cli(argv)
        return run_stage(arguments.config.resolve(), arguments)
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Hint stage failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
