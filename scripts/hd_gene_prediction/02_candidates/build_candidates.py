#!/usr/bin/env python3
"""Build HD gene candidates and record-local candidate neighborhoods.

Stage ``02_candidates`` validates the authoritative stage-01 manifest, reads
only its declared FASTA-record and passing-alignment tables, groups alignments
into constrained probable gene loci, groups candidates into constrained local
neighborhoods, and applies record-local full-scaffold selection. It never runs
miniprot, AUGUSTUS, or HMMER and never creates windows or sequence files.
Internal intervals are 0-based half-open; GFF3 output is 1-based inclusive.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

SCRIPT_PATH = Path(__file__).resolve()
SRC_ROOT = SCRIPT_PATH.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hd_gene_prediction.common.execution import (  # noqa: E402
    execute_parallel,
    resolve_cpu_allocation,
)
from hd_gene_prediction.common.config import (  # noqa: E402
    ConfigurationError,
    load_merged_config,
    resolve_path,
    write_resolved_config,
)
from hd_gene_prediction.common.intervals import (  # noqa: E402
    half_open_to_inclusive,
    inclusive_to_half_open,
    overlap_fraction,
    overlap_length,
)
from hd_gene_prediction.common.logging import configure_stage_logging  # noqa: E402
from hd_gene_prediction.common.models import (  # noqa: E402
    CandidateMember,
    CandidateNeighborhood,
    CandidateSelectionResult,
    CandidateWorkUnitResult,
    GeneCandidate,
    MiniprotAlignment,
    NeighborhoodMember,
)
from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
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

LOGGER = logging.getLogger("hd_gene_prediction.02_candidates")
STAGE_NAME = "02_candidates"
STAGE_VERSION = "3.4"

DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": {"output_root": None},
    "upstream": {"miniprot_manifest": None},
    "candidate_grouping": {
        "minimum_overlap_bp": 1,
        "minimum_overlap_fraction": 0.0,
        "maximum_gap_bp": 100,
        "maximum_candidate_span_bp": 15000,
        "maximum_distinct_queries": None,
        "maximum_single_alignment_expansion_bp": 5000,
        "fragmented_alignment_rescue": {
            "enabled": True,
            "maximum_gap_bp": 400,
            "maximum_candidate_span_bp": 5000,
            "minimum_query_midpoint_separation": 0.2,
            "allowed_query_signatures": ["AaHD1"],
        },
    },
    "candidate_neighborhoods": {
        "maximum_candidate_distance_bp": 3000,
        "maximum_neighborhood_span_bp": 30000,
        "maximum_candidates_per_neighborhood": 8,
    },
    "full_scaffold_selection": {
        "enabled": True,
        "policies": {"mat_Aa": "leftmost", "mat_Ab": "rightmost"},
        "unknown_locus_policy": "keep_all",
        "unknown_region_type_policy": "keep_all",
        "maximum_expected_neighborhoods": 2,
        "on_excess_neighborhoods": "apply_policy_and_alert",
    },
    "sublocus_reassignment": {"enabled": True},
    "execution": {
        "total_cpus": None,
        "maximum_parallel_work_units": None,
        "fail_fast": False,
        "overwrite": False,
        "resume": True,
    },
    "logging": {"level": "INFO"},
}

GENE_COLUMNS = (
    "candidate_id", "record_key", "work_unit_id", "sample", "locus",
    "original_sublocus", "inferred_sublocus", "reassigned",
    "source_fasta", "source_record", "scaffold", "region_type", "strand",
    "start_0based", "end_0based_exclusive", "start_1based",
    "end_1based_inclusive", "span_bp", "alignment_count", "alignment_ids",
    "fragment_component_alignment_ids",
    "distinct_query_count", "query_ids", "best_alignment_id",
    "best_evidence_score", "maximum_query_coverage", "maximum_identity",
    "maximum_aligned_query_aa", "minimum_frameshifts", "minimum_stop_codons",
    "candidate_flags",
)
NEIGHBORHOOD_COLUMNS = (
    "neighborhood_id", "record_key", "work_unit_id", "sample", "locus",
    "original_sublocus", "inferred_sublocus", "reassigned",
    "source_fasta", "source_record", "scaffold", "region_type",
    "strand_summary", "start_0based", "end_0based_exclusive", "start_1based",
    "end_1based_inclusive", "span_bp", "candidate_count", "candidate_ids",
    "distinct_query_ids", "best_evidence_score", "selected", "selection_policy",
    "selection_reason", "neighborhood_flags",
)
SUBLOCUS_REASSIGNMENT_COLUMNS = (
    "sample", "scaffold", "candidate_id", "neighborhood_id",
    "original_sublocus", "inferred_sublocus", "reassigned",
    "aa_query_count", "ab_query_count", "aa_query_ids", "ab_query_ids",
    "outgroup_query_count", "outgroup_query_ids", "warning",
)


class CandidateConfigurationError(ConfigurationError):
    """Indicate an invalid stage-02 configuration."""


def load_candidate_config(path: Path) -> dict[str, Any]:
    """Load, resolve, and validate stage-02 YAML configuration.

    Args:
        path: Candidate configuration path.

    Returns:
        Fully resolved configuration.

    Raises:
        FileNotFoundError: If the configuration is absent.
        CandidateConfigurationError: If YAML or values are invalid.
    """
    try:
        config = load_merged_config(path, DEFAULT_CONFIG)
    except ConfigurationError as exc:
        raise CandidateConfigurationError(str(exc)) from exc
    path = path.expanduser().resolve()
    for key_path in (("pipeline", "output_root"), ("upstream", "miniprot_manifest")):
        section, key = key_path
        if not config[section][key]:
            raise CandidateConfigurationError(f"{section}.{key} is required")
        config[section][key] = str(resolve_path(config[section][key], path))
    grouping = config["candidate_grouping"]
    for key, minimum in (
        ("minimum_overlap_bp", 0),
        ("maximum_gap_bp", 0),
        ("maximum_candidate_span_bp", 1),
        ("maximum_single_alignment_expansion_bp", 0),
    ):
        value = grouping[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise CandidateConfigurationError(
                f"candidate_grouping.{key} must be an integer >= {minimum}"
            )
    maximum_distinct_queries = grouping["maximum_distinct_queries"]
    if maximum_distinct_queries is not None and (
        isinstance(maximum_distinct_queries, bool)
        or not isinstance(maximum_distinct_queries, int)
        or maximum_distinct_queries < 1
    ):
        raise CandidateConfigurationError(
            "candidate_grouping.maximum_distinct_queries must be null or an "
            "integer >= 1"
        )
    overlap_fraction_value = grouping["minimum_overlap_fraction"]
    if (
        isinstance(overlap_fraction_value, bool)
        or not isinstance(overlap_fraction_value, (int, float))
        or not 0 <= float(overlap_fraction_value) <= 1
    ):
        raise CandidateConfigurationError(
            "candidate_grouping.minimum_overlap_fraction must be in [0, 1]"
        )
    rescue = grouping["fragmented_alignment_rescue"]
    if not isinstance(rescue["enabled"], bool):
        raise CandidateConfigurationError(
            "candidate_grouping.fragmented_alignment_rescue.enabled must be "
            "true or false"
        )
    for key, minimum in (
        ("maximum_gap_bp", 0),
        ("maximum_candidate_span_bp", 1),
    ):
        value = rescue[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise CandidateConfigurationError(
                "candidate_grouping.fragmented_alignment_rescue."
                f"{key} must be an integer >= {minimum}"
            )
    separation = rescue["minimum_query_midpoint_separation"]
    if (
        isinstance(separation, bool)
        or not isinstance(separation, (int, float))
        or not 0 <= float(separation) <= 1
    ):
        raise CandidateConfigurationError(
            "candidate_grouping.fragmented_alignment_rescue."
            "minimum_query_midpoint_separation must be in [0, 1]"
        )
    allowed_signatures = rescue["allowed_query_signatures"]
    valid_signatures = {"AaHD1", "AaHD2", "AbHD1", "AbHD2"}
    if (
        not isinstance(allowed_signatures, list)
        or not allowed_signatures
        or any(item not in valid_signatures for item in allowed_signatures)
        or len(set(allowed_signatures)) != len(allowed_signatures)
    ):
        raise CandidateConfigurationError(
            "candidate_grouping.fragmented_alignment_rescue."
            "allowed_query_signatures must be a nonempty unique list drawn "
            "from AaHD1, AaHD2, AbHD1, and AbHD2"
        )
    neighborhoods = config["candidate_neighborhoods"]
    for key, minimum in (
        ("maximum_candidate_distance_bp", 0),
        ("maximum_neighborhood_span_bp", 1),
        ("maximum_candidates_per_neighborhood", 1),
    ):
        value = neighborhoods[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise CandidateConfigurationError(
                f"candidate_neighborhoods.{key} must be an integer >= {minimum}"
            )
    policies = config["full_scaffold_selection"]["policies"]
    for locus, policy in policies.items():
        if policy not in {"leftmost", "rightmost", "keep_all", "error"}:
            raise CandidateConfigurationError(f"Invalid policy for {locus}: {policy}")
    if config["full_scaffold_selection"]["on_excess_neighborhoods"] not in {
        "keep_all_and_alert", "apply_policy_and_alert"
    }:
        raise CandidateConfigurationError("Invalid on_excess_neighborhoods policy")
    selection = config["full_scaffold_selection"]
    for key in ("unknown_locus_policy", "unknown_region_type_policy"):
        if selection[key] not in {"leftmost", "rightmost", "keep_all", "error"}:
            raise CandidateConfigurationError(
                f"Invalid full_scaffold_selection.{key}: {selection[key]}"
            )
    maximum_expected = selection["maximum_expected_neighborhoods"]
    if (
        isinstance(maximum_expected, bool)
        or not isinstance(maximum_expected, int)
        or maximum_expected < 1
    ):
        raise CandidateConfigurationError(
            "full_scaffold_selection.maximum_expected_neighborhoods must be >= 1"
        )
    if not isinstance(selection["enabled"], bool):
        raise CandidateConfigurationError(
            "full_scaffold_selection.enabled must be true or false"
        )
    if not isinstance(config["sublocus_reassignment"]["enabled"], bool):
        raise CandidateConfigurationError(
            "sublocus_reassignment.enabled must be true or false"
        )
    for key in ("fail_fast", "overwrite", "resume"):
        if not isinstance(config["execution"][key], bool):
            raise CandidateConfigurationError(
                f"execution.{key} must be true or false"
            )
    for key in ("total_cpus", "maximum_parallel_work_units"):
        value = config["execution"][key]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise CandidateConfigurationError(
                f"execution.{key} must be null or an integer >= 1"
            )
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise CandidateConfigurationError(f"Invalid logging.level: {level!r}")
    return config


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse stage-02 command-line arguments.

    Args:
        argv: Optional argument sequence.

    Returns:
        Parsed namespace.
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
        config: Resolved configuration.
        arguments: Parsed CLI namespace.
    """
    mappings = {
        "resume": arguments.resume,
        "overwrite": arguments.overwrite,
        "total_cpus": arguments.total_cpus,
        "maximum_parallel_work_units": arguments.max_parallel_work_units,
        "fail_fast": arguments.fail_fast,
    }
    for key, value in mappings.items():
        if value is not None:
            config["execution"][key] = value
    if arguments.log_level:
        config["logging"]["level"] = arguments.log_level.upper()


def read_tsv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 TSV into row dictionaries.

    Args:
        path: Table path.

    Returns:
        Rows in source order.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_upstream_alignments(
    path: Path,
    upstream_root: Path | None = None,
    require_all_passing: bool = True,
) -> dict[str, list[MiniprotAlignment]]:
    """Load only passing stage-01 alignments, grouped by record key.

    Args:
        path: Manifest-declared passing alignment table.
        upstream_root: Root used to resolve any stage-relative provenance path.

    Returns:
        Deterministically sorted alignment lists by work-unit ID.

    Raises:
        ValueError: If required evidence fields are absent or non-passing rows occur.
    """
    grouped: dict[str, list[MiniprotAlignment]] = defaultdict(list)
    for row in read_tsv(path):
        if row.get("filter_status") != "PASS":
            if require_all_passing:
                raise ValueError(
                    "Non-passing alignment in passing table: "
                    f"{row.get('alignment_id')}"
                )
            continue
        if "evidence_score" not in row or row["evidence_score"] == "":
            raise ValueError("Stage-01 passing table lacks normalized evidence_score")
        optional_int = lambda key: int(row[key]) if row.get(key, "") else None
        optional_float = lambda key: float(row[key]) if row.get(key, "") else None
        source_fasta = Path(row["source_fasta"])
        if not source_fasta.is_absolute() and upstream_root is not None:
            source_fasta = (upstream_root / source_fasta).resolve()
        alignment = MiniprotAlignment(
            alignment_id=row["alignment_id"],
            work_unit_id=row["work_unit_id"],
            sample=row["sample"],
            locus=row["locus"],
            source_fasta=source_fasta,
            source_record=row["source_record"],
            scaffold=row["scaffold"],
            query_id=row["query_id"],
            target_start=int(row["target_start"]),
            target_end=int(row["target_end"]),
            strand=row["strand"],
            query_start=int(row["query_start"]),
            query_end=int(row["query_end"]),
            query_length=int(row["query_length"]),
            aligned_query_aa=int(row["aligned_query_aa"]),
            matches=optional_int("matches"),
            mismatches=optional_int("mismatches"),
            identity=optional_float("identity"),
            query_coverage=float(row["query_coverage"]),
            alignment_score=optional_float("alignment_score"),
            mapping_quality=optional_int("mapping_quality"),
            frameshifts=optional_int("frameshifts"),
            stop_codons=optional_int("stop_codons"),
            intron_count=optional_int("intron_count"),
            maximum_intron_bp=optional_int("maximum_intron_bp"),
            raw_attributes=row.get("raw_attributes", ""),
            raw_line=row.get("raw_line", ""),
            relative_alignment_score=float(row.get("relative_alignment_score", 0.0)),
            evidence_score=float(row["evidence_score"]),
            cds_intervals=tuple(
                tuple(int(value) for value in token.split("-", 1))
                for token in row.get("cds_intervals", "").split(",")
                if token
            ),
            filter_status="PASS",
        )
        if not 0 <= alignment.evidence_score <= 1:
            raise ValueError(f"Evidence score outside [0,1]: {alignment.alignment_id}")
        grouped[alignment.work_unit_id].append(alignment)
    for alignments in grouped.values():
        alignments.sort(key=alignment_sort_key)
    return dict(grouped)


def alignment_sort_key(alignment: MiniprotAlignment) -> tuple[Any, ...]:
    """Return the canonical deterministic ordering key for alignments.

    Args:
        alignment: Stage-01 alignment.

    Returns:
        Scaffold, zero-based interval, strand, query, and ID tuple.
    """
    start, end = inclusive_to_half_open(alignment.target_start, alignment.target_end)
    return (alignment.scaffold, start, end, alignment.strand,
            alignment.query_id, alignment.alignment_id)


def alignment_interval(alignment: MiniprotAlignment) -> tuple[int, int]:
    """Return one alignment as a 0-based half-open genomic interval.

    Args:
        alignment: Alignment with 1-based inclusive stage-01 coordinates.

    Returns:
        Zero-based half-open interval.
    """
    return inclusive_to_half_open(alignment.target_start, alignment.target_end)


def interval_gap(first: tuple[int, int], second: tuple[int, int]) -> int:
    """Return nonnegative distance between 0-based half-open intervals.

    Args:
        first: First half-open interval.
        second: Second half-open interval.

    Returns:
        Zero for overlapping/touching intervals, otherwise intervening bases.
    """
    return max(0, max(first[0], second[0]) - min(first[1], second[1]))


def query_signature(query_id: str) -> str | None:
    """Return an Ext-aware Aa/Ab plus HD1/HD2 query signature."""

    sublocus = re.match(r"^(?:Ext)?(Aa|Ab)(?:\d|_)", query_id)
    hd_type = re.search(r"(?:^|_)HD([12])(?:[._]|$)", query_id)
    if sublocus is None or hd_type is None:
        return None
    return f"{sublocus.group(1)}HD{hd_type.group(1)}"


def _group_query_signature(
    members: Sequence[MiniprotAlignment],
) -> str | None:
    signatures = {query_signature(item.query_id) for item in members}
    if None in signatures or len(signatures) != 1:
        return None
    return next(iter(signatures))


def _query_midpoint_fraction(alignment: MiniprotAlignment) -> float:
    return (
        (alignment.query_start + alignment.query_end)
        / (2.0 * alignment.query_length)
    )


def can_rescue_fragmented_groups(
    first: Sequence[MiniprotAlignment],
    second: Sequence[MiniprotAlignment],
    grouping: dict[str, Any],
) -> bool:
    """Recognize two ordered pieces of one divergent AaHD1 alignment.

    The ordinary candidate rule remains deliberately local.  This rescue is
    applied only after ordinary groups have been formed, and requires the two
    groups to agree on an explicitly allowed biological query signature and to
    cover different query portions in the strand-correct order.  Genomic
    distance alone can therefore never merge neighboring HD genes.
    """

    rescue = grouping.get("fragmented_alignment_rescue", {})
    if not rescue.get("enabled", False) or not first or not second:
        return False
    if first[0].scaffold != second[0].scaffold or first[0].strand != second[0].strand:
        return False
    signature = _group_query_signature(first)
    if (
        signature is None
        or signature != _group_query_signature(second)
        or signature not in rescue["allowed_query_signatures"]
    ):
        return False
    first_intervals = [alignment_interval(item) for item in first]
    second_intervals = [alignment_interval(item) for item in second]
    first_span = (
        min(start for start, _ in first_intervals),
        max(end for _, end in first_intervals),
    )
    second_span = (
        min(start for start, _ in second_intervals),
        max(end for _, end in second_intervals),
    )
    gap = interval_gap(first_span, second_span)
    if not grouping["maximum_gap_bp"] < gap <= rescue["maximum_gap_bp"]:
        return False
    combined_start = min(first_span[0], second_span[0])
    combined_end = max(first_span[1], second_span[1])
    if combined_end - combined_start > min(
        grouping["maximum_candidate_span_bp"],
        rescue["maximum_candidate_span_bp"],
    ):
        return False
    first_midpoint = statistics.median(
        _query_midpoint_fraction(item) for item in first
    )
    second_midpoint = statistics.median(
        _query_midpoint_fraction(item) for item in second
    )
    genomic_direction = 1 if first_span[0] <= second_span[0] else -1
    strand_direction = 1 if first[0].strand == "+" else -1
    oriented_separation = (
        (second_midpoint - first_midpoint)
        * genomic_direction
        * strand_direction
    )
    return oriented_separation >= float(
        rescue["minimum_query_midpoint_separation"]
    )


def rescue_fragmented_alignment_groups(
    groups: Sequence[Sequence[MiniprotAlignment]],
    grouping: dict[str, Any],
) -> list[
    tuple[list[MiniprotAlignment], tuple[tuple[str, ...], ...]]
]:
    """Merge only adjacent ordinary groups and retain exact component IDs.

    The retained component membership is later consumed by Stage 03.  It lets
    the hint selector keep evidence from both rescued pieces without ever
    treating the pieces as one Miniprot parent alignment or one AUGUSTUS hint
    group.
    """

    by_scaffold_strand: dict[
        tuple[str, str], list[list[MiniprotAlignment]]
    ] = defaultdict(list)
    for members in groups:
        copied = list(members)
        by_scaffold_strand[(copied[0].scaffold, copied[0].strand)].append(copied)
    rescued_groups: list[
        tuple[list[MiniprotAlignment], tuple[tuple[str, ...], ...]]
    ] = []

    def component_ids(
        components: Sequence[Sequence[MiniprotAlignment]],
    ) -> tuple[tuple[str, ...], ...]:
        """Serialize original ordinary groups only when a rescue occurred."""

        if len(components) < 2:
            return ()
        return tuple(
            tuple(item.alignment_id for item in sorted(part, key=alignment_sort_key))
            for part in components
        )

    for key in sorted(by_scaffold_strand):
        ordered = sorted(
            by_scaffold_strand[key],
            key=lambda members: (
                min(alignment_interval(item)[0] for item in members),
                max(alignment_interval(item)[1] for item in members),
                tuple(item.alignment_id for item in members),
            ),
        )
        current = ordered[0]
        current_components = [list(current)]
        for following in ordered[1:]:
            if can_rescue_fragmented_groups(current, following, grouping):
                current_components.append(list(following))
                current.extend(following)
                current.sort(key=alignment_sort_key)
            else:
                rescued_groups.append((
                    current, component_ids(current_components)
                ))
                current = following
                current_components = [list(current)]
        rescued_groups.append((current, component_ids(current_components)))
    return rescued_groups


def can_add_alignment(
    members: Sequence[MiniprotAlignment],
    alignment: MiniprotAlignment,
    config: dict[str, Any],
) -> tuple[bool, str | None]:
    """Test proximity plus every hard anti-bridging candidate constraint.

    Args:
        members: Current candidate members.
        alignment: Proposed new member.
        config: Candidate-grouping settings.

    Returns:
        Compatibility flag and constraint code when rejected.
    """
    if not members:
        return True, None
    if any(item.scaffold != alignment.scaffold for item in members):
        return False, "different_scaffold"
    if any(item.strand != alignment.strand for item in members):
        return False, "different_strand"
    interval = alignment_interval(alignment)
    member_intervals = [alignment_interval(item) for item in members]
    nearest_gap = min(interval_gap(interval, existing) for existing in member_intervals)
    overlaps = [
        existing for existing in member_intervals
        if overlap_length(interval, existing, inclusive=False) > 0
    ]
    if overlaps:
        maximum_overlap = max(
            overlap_length(interval, item, inclusive=False) for item in overlaps
        )
        if maximum_overlap < config["minimum_overlap_bp"]:
            return False, "insufficient_overlap_bp"
        maximum_fraction = max(
            overlap_fraction(interval, item, "shorter", inclusive=False)
            for item in overlaps
        )
        if maximum_fraction < config["minimum_overlap_fraction"]:
            return False, "insufficient_overlap_fraction"
    elif nearest_gap > config["maximum_gap_bp"]:
        return False, "gap_above_maximum"
    old_start = min(item[0] for item in member_intervals)
    old_end = max(item[1] for item in member_intervals)
    new_start = min(old_start, interval[0])
    new_end = max(old_end, interval[1])
    if new_end - new_start > config["maximum_candidate_span_bp"]:
        return False, "maximum_candidate_span"
    expansion = (new_end - new_start) - (old_end - old_start)
    if expansion > config["maximum_single_alignment_expansion_bp"]:
        return False, "maximum_single_alignment_expansion"
    queries = {item.query_id for item in members} | {alignment.query_id}
    maximum_distinct_queries = config["maximum_distinct_queries"]
    if (
        maximum_distinct_queries is not None
        and len(queries) > maximum_distinct_queries
    ):
        return False, "maximum_distinct_queries"
    return True, None


def best_alignment(
    members: Sequence[MiniprotAlignment],
) -> MiniprotAlignment:
    """Choose the strongest alignment with fixed deterministic tie-breakers.

    Args:
        members: Nonempty candidate members.
    Returns:
        Highest evidence, coverage, identity, and aligned-length member, with
        alignment ID as the final ascending tie-breaker.
    """
    def rank(item: MiniprotAlignment) -> tuple[Any, ...]:
        """Build the stable evidence/coverage/identity/length ranking."""
        return (
            -item.evidence_score,
            -item.query_coverage,
            -(item.identity if item.identity is not None else -1.0),
            -item.aligned_query_aa,
            item.alignment_id,
        )

    return sorted(members, key=rank)[0]


def build_gene_candidates(
    record: dict[str, str],
    alignments: Sequence[MiniprotAlignment],
    config: dict[str, Any],
) -> tuple[list[GeneCandidate], list[CandidateMember], list[dict[str, Any]]]:
    """Build constrained record/scaffold-local gene candidates.

    A deterministic greedy constrained-component sweep is used. Proximity can
    propose membership, but every addition must satisfy span, expansion,
    distinct-query, strand, record, and scaffold constraints. Thus transitive
    A–B–C bridging cannot violate a hard bound; the rejected alignment begins
    another candidate and is never discarded. The distinct-query constraint is
    applied only when configured; it is normally disabled because reference
    library size is not evidence for an additional genomic locus.

    Args:
        record: Stage-01 FASTA-record row.
        alignments: Passing alignments for exactly this record.
        config: Candidate-grouping settings.

    Returns:
        Candidates, membership rows, and non-fatal split alerts.
    """
    groups: list[list[MiniprotAlignment]] = []
    alerts: list[dict[str, Any]] = []
    for alignment in sorted(alignments, key=alignment_sort_key):
        compatible: list[tuple[int, int]] = []
        constrained_rejection = False
        for index, members in enumerate(groups):
            allowed, reason = can_add_alignment(members, alignment, config)
            if allowed:
                span_start = min(alignment_interval(item)[0] for item in members)
                span_end = max(alignment_interval(item)[1] for item in members)
                gap = interval_gap(
                    (span_start, span_end), alignment_interval(alignment)
                )
                compatible.append((gap, index))
            elif reason in {
                "maximum_candidate_span", "maximum_single_alignment_expansion",
                "maximum_distinct_queries",
            }:
                constrained_rejection = True
        if compatible:
            _, selected_index = min(compatible)
            groups[selected_index].append(alignment)
        else:
            groups.append([alignment])
            if constrained_rejection:
                alerts.append(make_alert(
                    record, alignment.scaffold, "candidate_component_split", "INFO",
                    "A proximate component was split to preserve hard candidate constraints."
                ))
    provisional = []
    for members, fragment_components in rescue_fragmented_alignment_groups(
        groups, config
    ):
        members.sort(key=alignment_sort_key)
        starts_ends = [alignment_interval(item) for item in members]
        provisional.append((
            members[0].scaffold,
            min(item[0] for item in starts_ends),
            max(item[1] for item in starts_ends),
            members[0].strand,
            tuple(item.alignment_id for item in members),
            members,
            fragment_components,
        ))
    provisional.sort(key=lambda item: item[:5])
    candidates: list[GeneCandidate] = []
    memberships: list[CandidateMember] = []
    for index, (
        scaffold, start, end, strand, _, members, fragment_components
    ) in enumerate(provisional, 1):
        candidate_id = f"{record['record_key']}.cand.{index:03d}"
        strongest = best_alignment(members)
        identities = [item.identity for item in members if item.identity is not None]
        frameshifts = [item.frameshifts for item in members if item.frameshifts is not None]
        stops = [item.stop_codons for item in members if item.stop_codons is not None]
        queries = tuple(sorted({item.query_id for item in members}))
        flags = ["fragment_gap_rescued"] if fragment_components else []
        if end - start > config["maximum_candidate_span_bp"]:
            flags.append("broad_candidate")
        maximum_distinct_queries = config["maximum_distinct_queries"]
        if (
            maximum_distinct_queries is not None
            and len(queries) > maximum_distinct_queries
        ):
            flags.append("many_distinct_queries")
        candidate = GeneCandidate(
            candidate_id, record["record_key"], record["record_key"],
            record["sample"], record["locus"], Path(record["source_fasta"]),
            record["original_id"], scaffold, record["region_type"], strand,
            start, end, end - start, tuple(item.alignment_id for item in members),
            queries, len(members), len(queries), strongest.alignment_id,
            strongest.evidence_score, max(item.query_coverage for item in members),
            max(identities) if identities else None,
            max(item.aligned_query_aa for item in members),
            min(frameshifts) if frameshifts else None,
            min(stops) if stops else None, tuple(flags),
            fragment_components=fragment_components,
        )
        candidates.append(candidate)
        for flag in flags:
            if flag == "fragment_gap_rescued":
                alerts.append(make_alert(
                    record, scaffold, flag, "INFO",
                    f"Candidate {candidate_id} joined strand-ordered AaHD1 "
                    "query fragments across the configured rescue gap.",
                    related_candidate_ids=(candidate_id,),
                ))
                continue
            alerts.append(make_alert(
                record, scaffold, flag, "WARNING",
                f"Candidate {candidate_id} exceeds configured {flag} guidance.",
                related_candidate_ids=(candidate_id,),
            ))
        for order, member in enumerate(members, 1):
            member_start, member_end = alignment_interval(member)
            memberships.append(CandidateMember(
                candidate_id, member.alignment_id, order, member.query_id,
                member_start, member_end, member.strand, member.evidence_score,
                member.identity, member.query_coverage, member.aligned_query_aa,
                member.frameshifts, member.stop_codons,
            ))
    return candidates, memberships, alerts


def strand_summary(strands: Iterable[str]) -> str:
    """Summarize one or multiple strands deterministically.

    Args:
        strands: Strand symbols.

    Returns:
        One strand, ``mixed``, or ``unknown``.
    """
    values = sorted(set(strands))
    if len(values) == 1:
        return values[0]
    return "mixed" if values else "unknown"


def build_neighborhoods(
    record: dict[str, str],
    candidates: Sequence[GeneCandidate],
    config: dict[str, Any],
) -> tuple[list[CandidateNeighborhood], list[NeighborhoodMember], list[dict[str, Any]]]:
    """Group candidates with constrained, non-window genomic proximity.

    Args:
        record: Stage-01 record row.
        candidates: Record-local candidates.
        config: Neighborhood settings.

    Returns:
        Neighborhoods, memberships, and alerts.
    """
    groups: list[list[GeneCandidate]] = []
    alerts: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: (
        item.scaffold, item.start, item.end, item.strand, item.candidate_id
    )):
        possible = []
        constrained = False
        for index, members in enumerate(groups):
            if any(item.scaffold != candidate.scaffold for item in members):
                continue
            start = min(item.start for item in members)
            end = max(item.end for item in members)
            gap = interval_gap((start, end), (candidate.start, candidate.end))
            new_span = max(end, candidate.end) - min(start, candidate.start)
            if gap > config["maximum_candidate_distance_bp"]:
                continue
            exceeds_span = new_span > config["maximum_neighborhood_span_bp"]
            exceeds_count = (
                len(members) + 1 > config["maximum_candidates_per_neighborhood"]
            )
            if exceeds_span or exceeds_count:
                constrained = True
                continue
            possible.append((gap, index))
        if possible:
            _, index = min(possible)
            groups[index].append(candidate)
        else:
            groups.append([candidate])
            if constrained:
                alerts.append(make_alert(
                    record, candidate.scaffold, "broad_neighborhood", "INFO",
                    "A proximate neighborhood was split to preserve configured bounds."
                ))
    provisional = []
    for members in groups:
        members.sort(key=lambda item: (item.start, item.end, item.candidate_id))
        provisional.append((members[0].scaffold, min(item.start for item in members),
                            max(item.end for item in members),
                            tuple(item.candidate_id for item in members), members))
    provisional.sort(key=lambda item: item[:4])
    neighborhoods = []
    memberships = []
    for index, (scaffold, start, end, _, members) in enumerate(provisional, 1):
        neighborhood_id = f"{record['record_key']}.nbhd.{index:03d}"
        strands = strand_summary(item.strand for item in members)
        flags = ("mixed_strand_neighborhood",) if strands == "mixed" else ()
        if flags:
            alerts.append(make_alert(
                record, scaffold, "mixed_strand_neighborhood", "INFO",
                "Neighborhood contains candidates on both strands.",
                related_candidate_ids=tuple(item.candidate_id for item in members),
            ))
        queries = tuple(sorted({query for item in members for query in item.query_ids}))
        neighborhood = CandidateNeighborhood(
            neighborhood_id, record["record_key"], record["record_key"],
            record["sample"], record["locus"], Path(record["source_fasta"]),
            record["original_id"], scaffold, record["region_type"], strands,
            start, end, end - start, tuple(item.candidate_id for item in members),
            len(members), queries, max(item.best_evidence_score for item in members),
            neighborhood_flags=flags,
        )
        neighborhoods.append(neighborhood)
        for order, member in enumerate(members, 1):
            memberships.append(NeighborhoodMember(
                neighborhood_id, member.candidate_id, order, member.start,
                member.end, member.strand, member.best_evidence_score,
            ))
    return neighborhoods, memberships, alerts


def make_alert(
    record: dict[str, str],
    scaffold: str,
    code: str,
    severity: str,
    message: str,
    related_candidate_ids: tuple[str, ...] = (),
    related_neighborhood_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Create one stable candidate alert row.

    Args:
        record: Record metadata row.
        scaffold: Related scaffold.
        code: Machine-readable alert code.
        severity: Informational severity.
        message: Human-readable explanation.
        related_candidate_ids: Related candidate IDs.
        related_neighborhood_ids: Related neighborhood IDs.

    Returns:
        Alert table row.
    """
    return {
        "record_key": record["record_key"], "sample": record["sample"],
        "locus": record["locus"], "source_record": record["original_id"],
        "scaffold": scaffold, "alert_code": code, "severity": severity,
        "message": message, "related_candidate_ids": ",".join(related_candidate_ids),
        "related_neighborhood_ids": ",".join(related_neighborhood_ids),
    }


def select_neighborhoods(
    record: dict[str, str],
    neighborhoods: Sequence[CandidateNeighborhood],
    config: dict[str, Any],
) -> CandidateSelectionResult:
    """Apply safe record-local region-type and locus selection rules.

    Args:
        record: Record metadata.
        neighborhoods: Record-local neighborhoods, possibly empty.
        config: Full-scaffold selection settings.

    Returns:
        Selected IDs, applied policy, and alerts.

    Raises:
        ValueError: If an explicitly configured ``error`` policy is reached.
    """
    if not neighborhoods:
        return CandidateSelectionResult((), "empty", ())
    alerts: list[dict[str, Any]] = []
    region_type = record["region_type"]
    if region_type == "clipped" or not config["enabled"]:
        policy = "keep_all_clipped" if region_type == "clipped" else "keep_all_disabled"
    elif region_type == "unknown":
        policy = config["unknown_region_type_policy"]
        alerts.append(make_alert(
            record, neighborhoods[0].scaffold, "unknown_region_type", "WARNING",
            "Unknown region type; retaining neighborhoods using the configured safe policy."
        ))
    elif region_type == "full_scaffold":
        policy = config["policies"].get(record["locus"], config["unknown_locus_policy"])
        if record["locus"] not in config["policies"]:
            alerts.append(make_alert(
                record, neighborhoods[0].scaffold, "unknown_locus", "WARNING",
                "Unknown locus; using configured fallback selection."
            ))
    else:
        policy = config["unknown_region_type_policy"]
    excess = len(neighborhoods) > config["maximum_expected_neighborhoods"]
    if excess:
        alerts.append(make_alert(
            record, neighborhoods[0].scaffold, "excess_neighborhoods", "WARNING",
            f"Found {len(neighborhoods)} neighborhoods; expected at most "
            f"{config['maximum_expected_neighborhoods']}.",
            related_neighborhood_ids=tuple(item.neighborhood_id for item in neighborhoods),
        ))
        if config["on_excess_neighborhoods"] == "keep_all_and_alert":
            policy = "keep_all"
    if policy in {"keep_all", "keep_all_clipped", "keep_all_disabled"}:
        selected = tuple(item.neighborhood_id for item in neighborhoods)
    elif policy in {"leftmost", "rightmost"}:
        # Normally one FASTA record has one scaffold. Grouping here as well
        # prevents an anomalous multi-scaffold record from suppressing evidence
        # on a different scaffold.
        by_scaffold: dict[str, list[CandidateNeighborhood]] = defaultdict(list)
        for neighborhood in neighborhoods:
            by_scaffold[neighborhood.scaffold].append(neighborhood)
        chosen = []
        for scaffold in sorted(by_scaffold):
            members = by_scaffold[scaffold]
            if policy == "leftmost":
                selected_member = min(
                    members,
                    key=lambda item: (item.start, item.end, item.neighborhood_id),
                )
            else:
                selected_member = max(
                    members,
                    key=lambda item: (item.end, item.start, item.neighborhood_id),
                )
            chosen.append(selected_member.neighborhood_id)
        selected = tuple(chosen)
    elif policy == "error":
        raise ValueError(f"Selection policy error for record {record['record_key']}")
    else:
        raise ValueError(f"Unsupported selection policy: {policy}")
    return CandidateSelectionResult(selected, policy, tuple(alerts))


def classify_selected_neighborhood_sublocus(
    record: dict[str, str], neighborhood: CandidateNeighborhood,
    candidates_by_id: dict[str, GeneCandidate], enabled: bool,
) -> list[dict[str, Any]]:
    """Assign one selected neighborhood using unique Schizophyllum queries.

    Query IDs beginning with ``Aa``, ``Ab``, ``ExtAa``, or ``ExtAb`` vote for
    their named sublocus. All other query classes are retained as outgroup
    diagnostics but cannot influence the result. Equal votes preserve the
    original extraction sublocus.
    """
    query_ids = set(neighborhood.distinct_query_ids)
    aa_ids = sorted(
        item for item in query_ids if re.match(r"^(?:Ext)?Aa(?:\d|_)", item)
    )
    ab_ids = sorted(
        item for item in query_ids if re.match(r"^(?:Ext)?Ab(?:\d|_)", item)
    )
    outgroups = sorted(query_ids - set(aa_ids) - set(ab_ids))
    original = record["locus"]
    warning_parts = ["outgroup_support_present"] if outgroups else []
    if not enabled:
        inferred = original
        warning_parts.append("sublocus_reassignment_disabled")
    elif len(aa_ids) > len(ab_ids):
        inferred = "mat_Aa"
    elif len(ab_ids) > len(aa_ids):
        inferred = "mat_Ab"
    else:
        inferred = original
        warning_parts.append(
            "no_schizophyllum_support_original_retained"
            if not aa_ids and not ab_ids
            else "ambiguous_equal_support_original_retained"
        )
    reassigned = inferred != original
    neighborhood.original_sublocus = original
    neighborhood.inferred_sublocus = inferred
    neighborhood.reassigned = reassigned
    rows: list[dict[str, Any]] = []
    for candidate_id in neighborhood.candidate_ids:
        candidate = candidates_by_id[candidate_id]
        candidate.original_sublocus = original
        candidate.inferred_sublocus = inferred
        candidate.reassigned = reassigned
        rows.append({
            "sample": record["sample"], "scaffold": neighborhood.scaffold,
            "candidate_id": candidate_id,
            "neighborhood_id": neighborhood.neighborhood_id,
            "original_sublocus": original, "inferred_sublocus": inferred,
            "reassigned": str(reassigned).lower(),
            "aa_query_count": len(aa_ids), "ab_query_count": len(ab_ids),
            "aa_query_ids": ";".join(aa_ids), "ab_query_ids": ";".join(ab_ids),
            "outgroup_query_count": len(outgroups),
            "outgroup_query_ids": ";".join(outgroups),
            "warning": ";".join(warning_parts),
        })
    return rows


def process_record(
    record: dict[str, str],
    alignments: Sequence[MiniprotAlignment],
    config: dict[str, Any],
) -> CandidateWorkUnitResult:
    """Build and select all candidate structures for one FASTA record.

    Args:
        record: Stage-01 record metadata row.
        alignments: Passing alignments belonging only to this record.
        config: Resolved stage-02 configuration.

    Returns:
        Complete, empty, or failed-independent result.
    """
    if not alignments:
        alerts = [make_alert(
            record, record["original_id"], "no_passing_alignments", "INFO",
            "Record has no passing stage-01 alignments."
        )]
        return CandidateWorkUnitResult(record["record_key"], "empty", alerts=alerts)
    candidates, candidate_members, alerts = build_gene_candidates(
        record, alignments, config["candidate_grouping"]
    )
    input_alignment_ids = sorted(item.alignment_id for item in alignments)
    member_alignment_ids = sorted(item.alignment_id for item in candidate_members)
    if member_alignment_ids != input_alignment_ids:
        raise RuntimeError(
            f"Candidate membership lost or duplicated passing alignments for "
            f"{record['record_key']}"
        )
    if not candidates:
        alerts.append(make_alert(
            record, record["original_id"], "no_candidates", "INFO",
            "No valid candidates were produced."
        ))
        return CandidateWorkUnitResult(record["record_key"], "empty", alerts=alerts)
    neighborhoods, neighborhood_members, neighborhood_alerts = build_neighborhoods(
        record, candidates, config["candidate_neighborhoods"]
    )
    candidate_ids = sorted(item.candidate_id for item in candidates)
    neighborhood_candidate_ids = sorted(
        item.candidate_id for item in neighborhood_members
    )
    if neighborhood_candidate_ids != candidate_ids:
        raise RuntimeError(
            f"Neighborhood membership lost or duplicated candidates for "
            f"{record['record_key']}"
        )
    alerts.extend(neighborhood_alerts)
    selection = select_neighborhoods(
        record, neighborhoods, config["full_scaffold_selection"]
    )
    alerts.extend(selection.alerts)
    selected_ids = set(selection.selected_neighborhood_ids)
    candidates_by_id = {item.candidate_id: item for item in candidates}
    reassignments: list[dict[str, Any]] = []
    for neighborhood in neighborhoods:
        neighborhood.selected = neighborhood.neighborhood_id in selected_ids
        neighborhood.selection_policy = selection.policy
        neighborhood.selection_reason = (
            f"selected_by_{selection.policy}" if neighborhood.selected
            else f"not_selected_by_{selection.policy}"
        )
        if neighborhood.selected:
            reassignments.extend(classify_selected_neighborhood_sublocus(
                record, neighborhood, candidates_by_id,
                config.get("sublocus_reassignment", {}).get("enabled", True),
            ))
        else:
            neighborhood.original_sublocus = record["locus"]
            neighborhood.inferred_sublocus = record["locus"]
            for candidate_id in neighborhood.candidate_ids:
                candidates_by_id[candidate_id].original_sublocus = record["locus"]
                candidates_by_id[candidate_id].inferred_sublocus = record["locus"]
    return CandidateWorkUnitResult(
        record["record_key"], "completed", candidates, candidate_members,
        neighborhoods, neighborhood_members, alerts,
        sublocus_reassignments=reassignments,
    )


def gene_row(candidate: GeneCandidate, root: Path) -> dict[str, Any]:
    """Convert one candidate to the public table schema.

    Args:
        candidate: Candidate model.
        root: Stage root for path relativization.

    Returns:
        TSV-ready row.
    """
    start_1, end_1 = half_open_to_inclusive(candidate.start, candidate.end)
    return {
        "candidate_id": candidate.candidate_id, "record_key": candidate.record_key,
        "work_unit_id": candidate.work_unit_id, "sample": candidate.sample,
        "locus": candidate.inferred_sublocus or candidate.locus,
        "original_sublocus": candidate.original_sublocus or candidate.locus,
        "inferred_sublocus": candidate.inferred_sublocus or candidate.locus,
        "reassigned": str(candidate.reassigned).lower(),
        "source_fasta": relative_path(candidate.source_fasta, root),
        "source_record": candidate.source_record, "scaffold": candidate.scaffold,
        "region_type": candidate.region_type, "strand": candidate.strand,
        "start_0based": candidate.start, "end_0based_exclusive": candidate.end,
        "start_1based": start_1, "end_1based_inclusive": end_1,
        "span_bp": candidate.span_bp, "alignment_count": candidate.alignment_count,
        "alignment_ids": ";".join(candidate.alignment_ids),
        "fragment_component_alignment_ids": (
            json.dumps(candidate.fragment_components, separators=(",", ":"))
            if candidate.fragment_components else ""
        ),
        "distinct_query_count": candidate.distinct_query_count,
        "query_ids": ",".join(candidate.query_ids),
        "best_alignment_id": candidate.best_alignment_id,
        "best_evidence_score": candidate.best_evidence_score,
        "maximum_query_coverage": candidate.maximum_query_coverage,
        "maximum_identity": candidate.maximum_identity,
        "maximum_aligned_query_aa": candidate.maximum_aligned_query_aa,
        "minimum_frameshifts": candidate.minimum_frameshifts,
        "minimum_stop_codons": candidate.minimum_stop_codons,
        "candidate_flags": ",".join(candidate.candidate_flags),
    }


def neighborhood_row(neighborhood: CandidateNeighborhood, root: Path) -> dict[str, Any]:
    """Convert one neighborhood to the public table schema.

    Args:
        neighborhood: Neighborhood model.
        root: Stage root for path relativization.

    Returns:
        TSV-ready row.
    """
    start_1, end_1 = half_open_to_inclusive(neighborhood.start, neighborhood.end)
    return {
        "neighborhood_id": neighborhood.neighborhood_id,
        "record_key": neighborhood.record_key, "work_unit_id": neighborhood.work_unit_id,
        "sample": neighborhood.sample,
        "locus": neighborhood.inferred_sublocus or neighborhood.locus,
        "original_sublocus": neighborhood.original_sublocus or neighborhood.locus,
        "inferred_sublocus": neighborhood.inferred_sublocus or neighborhood.locus,
        "reassigned": str(neighborhood.reassigned).lower(),
        "source_fasta": relative_path(neighborhood.source_fasta, root),
        "source_record": neighborhood.source_record, "scaffold": neighborhood.scaffold,
        "region_type": neighborhood.region_type, "strand_summary": neighborhood.strand_summary,
        "start_0based": neighborhood.start, "end_0based_exclusive": neighborhood.end,
        "start_1based": start_1, "end_1based_inclusive": end_1,
        "span_bp": neighborhood.span_bp, "candidate_count": neighborhood.candidate_count,
        "candidate_ids": ";".join(neighborhood.candidate_ids),
        "distinct_query_ids": ";".join(neighborhood.distinct_query_ids),
        "best_evidence_score": neighborhood.best_evidence_score,
        "selected": str(neighborhood.selected).lower(),
        "selection_policy": neighborhood.selection_policy,
        "selection_reason": neighborhood.selection_reason,
        "neighborhood_flags": ",".join(neighborhood.neighborhood_flags),
    }


def per_record_dir(root: Path, record: dict[str, str]) -> Path:
    """Return one record's isolated stage-02 directory.

    Args:
        root: Stage root.
        record: Record metadata row.

    Returns:
        Record directory path.
    """
    return PipelinePaths(root).contig(
        record["sample"], record["locus"], record["record_key"]
    ).candidates_dir


def write_record_outputs(
    root: Path,
    record: dict[str, str],
    result: CandidateWorkUnitResult,
    upstream_hash: str,
    config_hash: str,
    alignment_signature: str,
    hash_outputs: bool,
) -> None:
    """Write all required record outputs and atomic resumable status.

    Args:
        root: Stage root.
        record: Record metadata.
        result: Record result.
        upstream_hash: Upstream manifest SHA-256.
        config_hash: Relevant stage-02 configuration hash.
        alignment_signature: Hash of this record's upstream alignment rows.
        hash_outputs: Record per-output hashes when true.
    """
    directory = per_record_dir(root, record)
    directory.mkdir(parents=True, exist_ok=True)
    genes = [gene_row(item, root) for item in result.candidates]
    neighborhoods = [neighborhood_row(item, root) for item in result.neighborhoods]
    files = {
        "candidates.tsv": (GENE_COLUMNS, genes),
        "neighborhoods.tsv": (NEIGHBORHOOD_COLUMNS, neighborhoods),
        "sublocus_reassignment.tsv": (
            SUBLOCUS_REASSIGNMENT_COLUMNS, result.sublocus_reassignments
        ),
    }
    for filename, (columns, rows) in files.items():
        path = directory / filename
        if rows:
            atomic_write_tsv(path, columns, rows)
        else:
            path.unlink(missing_ok=True)
    output_paths = [directory / filename for filename in files]
    outputs = {
        Path(path).stem: {
            "path": relative_path(path, root),
            "sha256": sha256_file(path) if hash_outputs else None,
            "size_bytes": path.stat().st_size,
        }
        for path in output_paths
        if path.is_file()
    }
    selection_policy = next(
        (item.selection_policy for item in result.neighborhoods),
        "empty_no_candidates",
    )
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
            "completed_at": utc_timestamp(),
            "config_sha256": config_hash,
            "input_signature": alignment_signature,
            "upstream_manifest_sha256": upstream_hash,
            "candidate_count": len(result.candidates),
            "neighborhood_count": len(result.neighborhoods),
            "selected_neighborhood_count": sum(
                item.selected for item in result.neighborhoods
            ),
            "selection_policy": selection_policy,
            "outputs": outputs,
            "error": result.error,
        },
        result.alerts,
    )


def alignment_signature(alignments: Sequence[MiniprotAlignment]) -> str:
    """Hash the immutable upstream evidence for one record.

    Args:
        alignments: Record-local passing alignments.

    Returns:
        Canonical SHA-256 signature.
    """
    rows = [
        (item.alignment_id, item.scaffold, item.target_start, item.target_end,
         item.strand, item.query_id, item.evidence_score)
        for item in sorted(alignments, key=alignment_sort_key)
    ]
    return configuration_hash({"alignments": rows})


def resume_valid(
    status_path: Path,
    root: Path,
    upstream_hash: str,
    config_hash: str,
    signature: str,
    verify_hashes: bool,
) -> bool:
    """Validate all conditions for safe record-level reuse.

    Args:
        status_path: Status JSON path.
        root: Stage root.
        upstream_hash: Current upstream manifest hash.
        config_hash: Current grouping/selection configuration hash.
        signature: Current record alignment signature.
        verify_hashes: Verify recorded output hashes.

    Returns:
        True only for complete reusable state.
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


def load_sample_centric_upstream(
    manifest: dict[str, Any],
    manifest_path: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, list[MiniprotAlignment]]]:
    """Load stage-01 record identities and passing per-contig alignments.

    Args:
        manifest: Validated global stage-01 manifest.
        manifest_path: Its authoritative path.

    Returns:
        Record metadata and passing alignments keyed by work-unit ID.

    Raises:
        ValueError: If a work-unit declaration or contig state is inconsistent.
    """
    pipeline_root = manifest_path.parent.parent
    records: dict[str, dict[str, str]] = {}
    grouped: dict[str, list[MiniprotAlignment]] = {}
    for entry in sorted(manifest.get("work_units", []), key=lambda item: item["work_unit_id"]):
        # The global Stage-01 manifest is authoritative for biological
        # eligibility. Skip no-hit/rejected-only records before touching their
        # optional per-contig files, which storage cleanup may have removed.
        entry_status = entry.get("status")
        if entry_status == "no_hit" or (
            isinstance(entry_status, str)
            and (
                entry_status.startswith("failed")
                or entry_status in {"error", "interrupted", "incomplete"}
            )
        ):
            continue
        if entry_status != "completed":
            raise ValueError(
                f"{entry['work_unit_id']}: stage 01 is not reusable: "
                f"{entry_status!r}"
            )
        manifest_file = pipeline_root / entry["contig_manifest"]
        contig = load_contig_manifest(manifest_file, entry["work_unit_id"])
        identity = contig["work_unit"]
        stage = contig["stages"]["01_miniprot"]
        if stage.get("status") != "completed":
            raise ValueError(
                f"{entry['work_unit_id']}: stage 01 is not reusable: "
                f"{stage.get('status')!r}"
            )
        source = Path(identity["source_fasta"])
        if not source.is_absolute():
            source = pipeline_root / source
        record = {
            "record_key": identity["work_unit_id"],
            "work_unit_id": identity["work_unit_id"],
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
        records[identity["work_unit_id"]] = record
        alignment_entry = stage.get("outputs", {}).get("alignments")
        if alignment_entry:
            alignment_path = pipeline_root / alignment_entry["path"]
            loaded = load_upstream_alignments(
                alignment_path, pipeline_root, require_all_passing=False
            )
            grouped[identity["work_unit_id"]] = loaded.get(
                identity["work_unit_id"], []
            )
        else:
            grouped[identity["work_unit_id"]] = []
    return records, grouped


def run_stage(config_path: Path, arguments: argparse.Namespace) -> int:
    """Validate upstream state, process records, and write the final manifest.

    Args:
        config_path: Candidate YAML path.
        arguments: Parsed CLI arguments.

    Returns:
        Zero without failed records, otherwise one.
    """
    started = utc_timestamp()
    config = load_candidate_config(config_path)
    apply_overrides(config, arguments)
    pipeline_paths = PipelinePaths.from_configured_root(
        Path(config["pipeline"]["output_root"])
    )
    root = pipeline_paths.root
    configure_stage_logging(
        root,
        STAGE_NAME,
        config["logging"]["level"],
        dry_run=arguments.dry_run,
    )
    upstream_path = Path(config["upstream"]["miniprot_manifest"])
    upstream = validate_upstream_manifest(
        upstream_path,
        "01_miniprot",
        SCHEMA_VERSION,
        "completed",
        True,
        False,
    )
    records, grouped = load_sample_centric_upstream(upstream, upstream_path)
    allocation = resolve_cpu_allocation(
        config["execution"]["total_cpus"], 1,
        config["execution"]["maximum_parallel_work_units"], len(records),
    )
    LOGGER.info("Validated upstream manifest: %s", upstream_path)
    LOGGER.info("Records=%d passing_alignments=%d parallel_units=%d",
                len(records), sum(map(len, grouped.values())),
                allocation.maximum_parallel_work_units)
    LOGGER.info("Candidate rules: %s", config["candidate_grouping"])
    LOGGER.info("Neighborhood rules: %s", config["candidate_neighborhoods"])
    LOGGER.info("Selection rules: %s", config["full_scaffold_selection"])
    if arguments.dry_run:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    write_resolved_config(config, pipeline_paths.resolved_config, STAGE_NAME)
    upstream_hash = sha256_file(upstream_path)
    relevant_hash = configuration_hash({
        "stage_version": STAGE_VERSION,
        "candidate_grouping": config["candidate_grouping"],
        "candidate_neighborhoods": config["candidate_neighborhoods"],
        "full_scaffold_selection": config["full_scaffold_selection"],
        "sublocus_reassignment": config["sublocus_reassignment"],
    })
    results = []
    pending = []
    for key in sorted(records):
        signature = alignment_signature(grouped.get(key, []))
        status_path = per_record_dir(root, records[key]).parent / "contig_manifest.json"
        if config["execution"]["resume"] and resume_valid(
            status_path, root, upstream_hash, relevant_hash, signature,
            True,
        ):
            result = process_record(records[key], grouped.get(key, []), config)
            result.reused = True
            results.append(result)
        else:
            pending.append(key)
    worker = lambda key: process_record(records[key], grouped.get(key, []), config)
    successes, failures = execute_parallel(
        pending, worker, allocation.maximum_parallel_work_units,
        config["execution"]["fail_fast"],
    )
    results.extend(result for _, result in successes)
    for failure in failures:
        error = f"{type(failure.exception).__name__}: {failure.exception}"
        results.append(
            CandidateWorkUnitResult(failure.item, "failed", error=error)
        )
    completed = {result.record_key for result in results}
    for key in sorted(set(records) - completed):
        results.append(CandidateWorkUnitResult(
            key, "failed", error="Cancelled by fail-fast execution"
        ))
    results.sort(key=lambda item: item.record_key)
    for result in results:
        if not result.reused:
            write_record_outputs(
                root, records[result.record_key], result, upstream_hash,
                relevant_hash, alignment_signature(grouped.get(result.record_key, [])),
                True,
            )
    reassignment_path = pipeline_paths.summaries / "sublocus_reassignment.tsv"
    reassignment_rows = sorted(
        (row for result in results for row in result.sublocus_reassignments),
        key=lambda row: (
            row["sample"], row["scaffold"], row["neighborhood_id"],
            row["candidate_id"],
        ),
    )
    atomic_write_tsv(
        reassignment_path, SUBLOCUS_REASSIGNMENT_COLUMNS, reassignment_rows
    )
    output_entries: list[dict[str, Any]] = [{
        "path": relative_path(reassignment_path, root),
        "sha256": sha256_file(reassignment_path),
        "size_bytes": reassignment_path.stat().st_size,
    }]
    work_entries = [{
        "work_unit_id": result.record_key,
        "sample": records[result.record_key]["sample"],
        "locus": records[result.record_key]["locus"],
        "contig_key": result.record_key,
        "status": result.status,
        "contig_manifest": relative_path(
            per_record_dir(root, records[result.record_key]).parent
            / "contig_manifest.json",
            root,
        ),
        "error": result.error,
    } for result in results]
    summary = {
        "upstream_work_units": len(records),
        "work_units_completed": sum(item.status == "completed" for item in results),
        "work_units_empty": sum(item.status == "empty" for item in results),
        "work_units_failed": sum(item.status == "failed" for item in results),
        "passing_alignments_loaded": sum(map(len, grouped.values())),
        "gene_candidates": sum(len(item.candidates) for item in results),
        "candidate_neighborhoods": sum(len(item.neighborhoods) for item in results),
        "selected_neighborhoods": sum(
            sum(value.selected for value in item.neighborhoods) for item in results
        ),
        "unselected_neighborhoods": sum(
            sum(not value.selected for value in item.neighborhoods)
            for item in results
        ),
        "alerts": sum(len(item.alerts) for item in results),
        "reassigned_candidates": sum(
            row["reassigned"] == "true" for row in reassignment_rows
        ),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "stage": STAGE_NAME,
        "stage_version": STAGE_VERSION,
        "status": "completed" if not summary["work_units_failed"] else "failed",
        "started_at": started, "completed_at": utc_timestamp(), "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "upstream": {
            "stage": "01_miniprot", "manifest_path": relative_path(upstream_path, root),
            "manifest_sha256": upstream_hash, "verified": True,
            "hash_verification": True,
        },
        "config": {
            "source_path": str(config_path),
            "resolved_path": relative_path(pipeline_paths.resolved_config, root),
            "sha256": sha256_file(config_path),
        },
        "software": {
            "python": sys.version.split()[0],
            "git_commit": git_commit(SCRIPT_PATH.parents[3]),
        },
        "inputs": {"upstream_manifest_sha256": upstream_hash},
        "outputs": {"root": str(root), "required_files": output_entries},
        "summary": summary,
        "work_unit_count": len(records),
        "completed_count": summary["work_units_completed"],
        "empty_count": summary["work_units_empty"],
        "failed_count": summary["work_units_failed"],
        "work_units": work_entries,
    }
    atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), manifest)
    LOGGER.info("Stage summary: %s", summary)
    return 1 if summary["work_units_failed"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run stage 02 and translate failures into process exit codes.

    Args:
        argv: Optional test argument sequence.

    Returns:
        Zero for success, one for recorded unit failures, two for setup failure.
    """
    try:
        arguments = parse_cli(argv)
        return run_stage(arguments.config.resolve(), arguments)
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Candidate stage failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
