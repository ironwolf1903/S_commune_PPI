#!/usr/bin/env python3
"""Generate minimal structural AUGUSTUS hints from selected Miniprot evidence.

Stage 03 consumes the authoritative Stage-02 candidate manifest.  It does not
rescore loci or expand candidate boundaries.  For every selected candidate it
uses a configurable fixed or adaptive identity/coverage ranking for its corrected sublocus
and emits only
exact ``CDSpart`` blocks, optional exact ``intron`` gaps, and optional
strictly validated ``start`` and ``stop`` codons.  All internal coordinates
are zero-based, half-open; GFF3 conversion happens only in
:mod:`augustus_hints`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

SCRIPT_PATH = Path(__file__).resolve()
STAGE_DIR = SCRIPT_PATH.parent
SRC_ROOT = SCRIPT_PATH.parents[2]
for import_path in (STAGE_DIR, SRC_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from augustus_hints import (  # noqa: E402
    AlignmentEvidence,
    AugustusHint,
    CdsBlock,
    build_alignment_hints,
    hint_sort_key,
    render_hints_gff,
)
from selection import HintSelection  # noqa: E402
from qc_summary import (  # noqa: E402
    CANDIDATE_EVIDENCE_QC_COLUMNS,
    LOCUS_EVIDENCE_SUMMARY_COLUMNS,
    build_candidate_evidence_rows,
    build_locus_evidence_summary,
    plot_candidate_evidence_qc,
)
from hd_gene_prediction.common.config import (  # noqa: E402
    ConfigurationError,
    load_merged_config,
    resolve_path,
    write_resolved_config,
)
from hd_gene_prediction.common.execution import (  # noqa: E402
    execute_parallel,
    resolve_cpu_allocation,
)
from hd_gene_prediction.common.fasta import iter_raw_fasta  # noqa: E402
from hd_gene_prediction.common.logging import configure_stage_logging  # noqa: E402
from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    atomic_write_tsv,
    configuration_hash,
    git_commit,
    load_contig_manifest,
    relative_path,
    sha256_file,
    update_contig_manifest,
    utc_timestamp,
    validate_upstream_manifest,
)
from hd_gene_prediction.common.paths import (  # noqa: E402
    LAYOUT_VERSION,
    SCHEMA_VERSION,
    PipelinePaths,
)

LOGGER = logging.getLogger("hd_gene_prediction.03_hints")
STAGE_NAME = "03_hints"
STAGE_VERSION = "6.7"

DEFAULT_ADAPTIVE_BINS = [
    {
        "name": "high",
        "minimum_identity": 0.90,
        "minimum_query_coverage": 0.95,
        "maximum_parents": 1,
    },
    {
        "name": "medium",
        "minimum_identity": 0.70,
        "minimum_query_coverage": 0.85,
        "maximum_parents": 2,
    },
    {
        "name": "moderate",
        "minimum_identity": 0.50,
        "minimum_query_coverage": 0.70,
        "maximum_parents": 3,
    },
    {
        "name": "fallback",
        "minimum_identity": 0.0,
        "minimum_query_coverage": 0.0,
        "maximum_parents": 5,
    },
]

DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": {"output_root": None},
    "upstream": {"candidates_manifest": None},
    "hints": {
        "selection": {
            "mat_Aa": {
                "mode": "fixed_top_n",
                "top_n": 5,
                "identity_weight": 0.5,
                "coverage_weight": 0.5,
                "adaptive_bins": [dict(item) for item in DEFAULT_ADAPTIVE_BINS],
            },
            "mat_Ab": {
                "mode": "fixed_top_n",
                "top_n": 5,
                "identity_weight": 0.5,
                "coverage_weight": 0.5,
                "adaptive_bins": [dict(item) for item in DEFAULT_ADAPTIVE_BINS],
            },
        },
        "introns": True,
        "minimum_intron_length_bp": 40,
        "start_codon": {"enabled": False},
        "stop_codon": {"enabled": False},
        "flank_evidence": {
            "enabled": False,
            "maximum_distance_rank": 1,
            "maximum_distance_from_candidate_bp": 75000,
            "introns": True,
            "minimum_intron_length_bp": 40,
            "start_codon": {"enabled": True},
            "stop_codon": {"enabled": True},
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
}

HINT_COLUMNS = (
    "hint_id", "group_id", "alignment_id", "query_id", "candidate_id",
    "neighborhood_id", "record_key", "sample", "locus", "scaffold",
    "feature_type", "start_0based", "end_0based_exclusive", "start_1based",
    "end_1based_inclusive", "strand", "score", "source", "phase",
    "evidence_role",
)
CANDIDATE_METADATA_COLUMNS = (
    "sample", "locus", "original_sublocus", "inferred_sublocus",
    "reassigned", "contig", "record_key", "candidate_id",
    "neighborhood_id", "strand", "core_start_0based",
    "core_end_0based_exclusive", "expanded_start_0based",
    "expanded_end_0based_exclusive", "candidate_score",
    "associated_parent_alignment_ids", "supporting_alignment_count",
    "selected_parent_alignment_ids", "selected_parent_alignment_count",
)
ALIGNMENT_RANKING_COLUMNS = (
    "sample", "locus", "contig", "record_key", "candidate_id",
    "neighborhood_id", "parent_alignment_id", "query_id", "rank",
    "selected_for_hints", "evidence_score", "identity", "query_coverage",
    "selection_score", "selection_mode", "selection_bin",
    "selection_parent_limit", "selection_top_n",
    "frameshifts", "internal_stops", "aligned_aa_length", "alignment_score",
    "strand", "cds_intervals", "exclusion_reason",
    "emitted_cdspart_hints", "emitted_intron_hints", "emitted_start_hint",
    "emitted_stop_hint",
)
START_DIAGNOSTIC_COLUMNS = (
    "sample", "locus", "contig", "record_key", "candidate_id",
    "neighborhood_id", "alignment_id", "query_id", "strand", "emitted",
    "reason", "genomic_codon",
)
STOP_DIAGNOSTIC_COLUMNS = START_DIAGNOSTIC_COLUMNS
FLANK_RANKING_COLUMNS = (
    "sample", "locus", "contig", "record_key", "query_id", "flank_side",
    "distance_rank", "alignment_id", "selected_for_hints",
    "nearest_candidate_id", "neighborhood_id", "distance_to_candidate_bp",
    "identity", "query_coverage", "aligned_aa_length", "evidence_score",
    "frameshifts", "internal_stops", "strand", "cds_intervals",
    "exclusion_reason", "emitted_cdspart_hints", "emitted_intron_hints",
    "emitted_start_hint", "emitted_stop_hint",
)


class HintConfigurationError(ConfigurationError):
    """Indicate an invalid Stage-03 configuration."""


@dataclass(frozen=True)
class NativeCdsFeature:
    """One exact native Miniprot CDS child in internal coordinates."""

    parent_id: str
    feature_id: str
    scaffold: str
    start: int
    end: int
    strand: str
    phase: str
    line_number: int


@dataclass(frozen=True)
class NativeStopFeature:
    """One explicit native Miniprot stop-codon child."""

    parent_id: str
    scaffold: str
    start: int
    end: int
    strand: str
    line_number: int


@dataclass
class AlignmentRecord:
    """Stage-01 parent alignment plus exact native structural children."""

    alignment_id: str
    record_key: str
    scaffold: str
    strand: str
    evidence_score: float
    query_id: str
    query_start: int
    query_end: int
    query_length: int
    query_coverage: float
    identity: float | None
    aligned_query_aa: int
    alignment_score: float | None
    frameshifts: int
    stop_codons: int
    filter_status: str
    raw_attributes: str
    cds_intervals: tuple[tuple[int, int], ...]
    target_start: int = 0
    target_end: int = 0
    cds_features: tuple[NativeCdsFeature, ...] = ()
    stop_codon_feature: NativeStopFeature | None = None


@dataclass(frozen=True)
class UpstreamData:
    """Validated Stage-01/02 evidence needed by the hint stage."""

    records: dict[str, dict[str, str]]
    sequences: dict[str, str]
    stage02_status: dict[str, str]
    candidates: dict[str, dict[str, str]]
    candidate_members: dict[str, tuple[str, ...]]
    selected_candidate_neighborhood: dict[str, str]
    alignments: dict[str, AlignmentRecord]
    reference_proteins: dict[str, str]
    flank_alignments: dict[str, AlignmentRecord]
    flank_proteins: dict[str, str]
    flank_metadata: dict[str, dict[str, Any]]
    stage01_manifest_path: Path


@dataclass
class HintWorkUnitResult:
    """Record-local minimal evidence and diagnostics."""

    record_key: str
    status: str
    hints: list[AugustusHint] = field(default_factory=list)
    candidate_metadata: list[dict[str, Any]] = field(default_factory=list)
    alignment_rankings: list[dict[str, Any]] = field(default_factory=list)
    start_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    stop_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    flank_rankings: list[dict[str, Any]] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    reused: bool = False

    @property
    def statistics(self) -> dict[str, int]:
        """Return compact counts for manifests and logging."""

        return {
            "hint_count": len(self.hints),
            "hint_group_count": len({item.group_id for item in self.hints}),
            "cdspart_hint_count": sum(
                item.feature_type == "CDSpart" for item in self.hints
            ),
            "intron_hint_count": sum(
                item.feature_type == "intron" for item in self.hints
            ),
            "start_hint_count": sum(
                item.feature_type == "start" for item in self.hints
            ),
            "stop_hint_count": sum(
                item.feature_type == "stop" for item in self.hints
            ),
            "flank_hint_count": sum(
                item.evidence_role == "flank" for item in self.hints
            ),
            "selected_flank_alignment_count": sum(
                row["selected_for_hints"] == "true"
                for row in self.flank_rankings
            ),
            "candidate_count": len(self.candidate_metadata),
            "selected_parent_alignment_count": sum(
                row["selected_for_hints"] == "true"
                for row in self.alignment_rankings
            ),
            "filtered_parent_alignment_count": sum(
                row["selected_for_hints"] == "false"
                for row in self.alignment_rankings
            ),
        }


def load_hint_config(path: Path) -> dict[str, Any]:
    """Load the deliberately small Stage-03 configuration."""

    try:
        config = load_merged_config(path, DEFAULT_CONFIG)
    except ConfigurationError as exc:
        raise HintConfigurationError(str(exc)) from exc
    config_path = path.expanduser().resolve()
    for locus, rule in config["hints"]["selection"].items():
        try:
            HintSelection(**rule)
        except ValueError as exc:
            raise HintConfigurationError(f"hints.selection.{locus}: {exc}") from exc
    for section, key in (
        ("pipeline", "output_root"),
        ("upstream", "candidates_manifest"),
    ):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise HintConfigurationError(f"{section}.{key} is required")
        config[section][key] = str(resolve_path(value, config_path))
    for path_text, value in (
        ("hints.introns", config["hints"]["introns"]),
        ("hints.start_codon.enabled", config["hints"]["start_codon"]["enabled"]),
        ("hints.stop_codon.enabled", config["hints"]["stop_codon"]["enabled"]),
        ("hints.flank_evidence.enabled", config["hints"]["flank_evidence"]["enabled"]),
        ("hints.flank_evidence.introns", config["hints"]["flank_evidence"]["introns"]),
        ("hints.flank_evidence.start_codon.enabled", config["hints"]["flank_evidence"]["start_codon"]["enabled"]),
        ("hints.flank_evidence.stop_codon.enabled", config["hints"]["flank_evidence"]["stop_codon"]["enabled"]),
        ("execution.fail_fast", config["execution"]["fail_fast"]),
        ("execution.overwrite", config["execution"]["overwrite"]),
        ("execution.resume", config["execution"]["resume"]),
    ):
        if not isinstance(value, bool):
            raise HintConfigurationError(f"{path_text} must be true or false")
    minimum_intron_length = config["hints"]["minimum_intron_length_bp"]
    if (
        isinstance(minimum_intron_length, bool)
        or not isinstance(minimum_intron_length, int)
        or minimum_intron_length < 1
    ):
        raise HintConfigurationError(
            "hints.minimum_intron_length_bp must be a positive integer"
        )
    flank = config["hints"]["flank_evidence"]
    for key in (
        "maximum_distance_rank", "maximum_distance_from_candidate_bp",
        "minimum_intron_length_bp",
    ):
        value = flank[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise HintConfigurationError(
                f"hints.flank_evidence.{key} must be a positive integer"
            )
    for key in ("total_cpus", "maximum_parallel_work_units"):
        value = config["execution"][key]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise HintConfigurationError(f"execution.{key} must be a positive integer")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise HintConfigurationError(f"Invalid logging.level: {level!r}")
    return config


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse Stage-03 command-line arguments."""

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
    """Apply only explicit operational command-line overrides."""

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
    if arguments.log_level is not None:
        config["logging"]["level"] = arguments.log_level


def read_tsv(path: Path, required_columns: Iterable[str]) -> list[dict[str, str]]:
    """Read a TSV after validating its required header columns."""

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = sorted(set(required_columns) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return list(reader)


def parse_cds_intervals(value: str, context: str) -> tuple[tuple[int, int], ...]:
    """Parse Stage-01 one-based inclusive CDS strings into internal intervals."""

    intervals: list[tuple[int, int]] = []
    for token in filter(None, value.split(",")):
        try:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text) - 1, int(end_text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context}: malformed CDS interval {token!r}") from exc
        if start < 0 or end <= start:
            raise ValueError(f"{context}: invalid CDS interval {token!r}")
        intervals.append((start, end))
    return tuple(sorted(intervals))


def parse_gff_attributes(value: str) -> dict[str, str]:
    """Parse the small attribute subset needed to join native CDS children."""

    attributes: dict[str, str] = {}
    if value == ".":
        return attributes
    for token in filter(None, value.split(";")):
        key, separator, item = token.partition("=")
        if not separator or not key:
            raise ValueError(f"Malformed GFF3 attribute {token!r}")
        attributes[key] = item
    return attributes


def _native_parent_id(alignment: AlignmentRecord) -> str:
    """Return the native Miniprot transcript identifier."""

    identifier = parse_gff_attributes(alignment.raw_attributes).get("ID", "")
    if not identifier:
        raise ValueError(
            f"{alignment.alignment_id}: raw_attributes lacks native ID"
        )
    return identifier


def attach_native_cds_features(
    gff_path: Path, alignments: Sequence[AlignmentRecord]
) -> None:
    """Join native CDS and explicit stop-codon children to alignment rows."""

    by_parent: dict[str, list[NativeCdsFeature]] = defaultdict(list)
    stops_by_parent: dict[str, list[NativeStopFeature]] = defaultdict(list)
    with gff_path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip() or raw.startswith("#"):
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"{gff_path}:{line_number}: expected 9 columns")
            feature_type = fields[2]
            if feature_type not in {"CDS", "stop_codon"}:
                continue
            attributes = parse_gff_attributes(fields[8])
            parents = attributes.get("Parent", "")
            if not parents:
                raise ValueError(
                    f"{gff_path}:{line_number}: {feature_type} lacks Parent"
                )
            start, end = int(fields[3]) - 1, int(fields[4])
            for raw_parent in parents.split(","):
                parent = raw_parent.strip()
                if not parent:
                    raise ValueError(
                        f"{gff_path}:{line_number}: {feature_type} has an "
                        "empty Parent"
                    )
                if feature_type == "CDS":
                    by_parent[parent].append(NativeCdsFeature(
                        parent, attributes.get("ID", ""), fields[0], start, end,
                        fields[6], fields[7], line_number,
                    ))
                else:
                    stops_by_parent[parent].append(NativeStopFeature(
                        parent, fields[0], start, end, fields[6], line_number,
                    ))
    seen: dict[str, str] = {}
    for alignment in sorted(alignments, key=lambda item: item.alignment_id):
        parent = _native_parent_id(alignment)
        previous = seen.setdefault(parent, alignment.alignment_id)
        if previous != alignment.alignment_id:
            raise ValueError(f"Native parent {parent!r} maps to multiple alignments")
        children = tuple(sorted(
            by_parent.get(parent, ()), key=lambda item: (item.start, item.end, item.line_number)
        ))
        if not children:
            raise ValueError(f"{alignment.alignment_id}: native parent has no CDS")
        for child in children:
            if child.scaffold != alignment.scaffold or child.strand != alignment.strand:
                raise ValueError(
                    f"{alignment.alignment_id}: native CDS scaffold/strand mismatch"
                )
        observed = tuple((item.start, item.end) for item in children)
        if observed != tuple(sorted(alignment.cds_intervals)):
            raise ValueError(
                f"{alignment.alignment_id}: native CDS coordinates disagree "
                "with the Stage-01 alignment table"
            )
        alignment.cds_features = children
        stops = tuple(sorted(
            stops_by_parent.get(parent, ()),
            key=lambda item: (item.start, item.end, item.line_number),
        ))
        if len(stops) > 1:
            raise ValueError(
                f"{alignment.alignment_id}: native parent has multiple "
                "stop_codon children"
            )
        alignment.stop_codon_feature = None
        if stops:
            stop = stops[0]
            if stop.scaffold != alignment.scaffold or stop.strand != alignment.strand:
                raise ValueError(
                    f"{alignment.alignment_id}: native stop_codon "
                    "scaffold/strand mismatch"
                )
            if stop.end - stop.start != 3:
                raise ValueError(
                    f"{alignment.alignment_id}: native stop_codon must span 3 bases"
                )
            alignment.stop_codon_feature = stop


def _manifest_path(value: str, root: Path) -> Path:
    """Resolve a manifest-recorded path against the pipeline root."""

    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _load_reference_proteins(
    stage01: dict[str, Any], root: Path
) -> dict[str, str]:
    """Load original Stage-01 query proteins, checking recorded hashes."""

    proteins: dict[str, str] = {}
    entries = stage01.get("inputs", {}).get("query_fastas", [])
    if not entries:
        raise ValueError("Stage-01 manifest contains no query FASTA provenance")
    for entry in entries:
        path = _manifest_path(entry["path"], root)
        if not path.is_file():
            raise FileNotFoundError(f"Reference protein FASTA is missing: {path}")
        expected = entry.get("sha256")
        if expected and sha256_file(path) != expected:
            raise ValueError(f"Reference protein FASTA hash mismatch: {path}")
        for _, header, sequence in iter_raw_fasta(path):
            query_id = header.split()[0]
            normalized = sequence.upper()
            previous = proteins.setdefault(query_id, normalized)
            if previous != normalized:
                raise ValueError(
                    f"Reference query {query_id!r} has conflicting sequences"
                )
    return proteins


def _load_flank_proteins(
    stage01: dict[str, Any], root: Path
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Load the separately declared flank library and its header metadata."""

    entry = stage01.get("inputs", {}).get("flank_query_fasta")
    if not entry:
        return {}, {}
    path = _manifest_path(entry["path"], root)
    if not path.is_file():
        raise FileNotFoundError(f"Flank protein FASTA is missing: {path}")
    expected = entry.get("sha256")
    if expected and sha256_file(path) != expected:
        raise ValueError(f"Flank protein FASTA hash mismatch: {path}")
    proteins: dict[str, str] = {}
    metadata: dict[str, dict[str, Any]] = {}
    locus_map = {"A_alpha": "mat_Aa", "A_beta": "mat_Ab"}
    for _, header, sequence in iter_raw_fasta(path):
        tokens = header.split()
        query_id = tokens[0]
        fields = {
            key: value
            for token in tokens[1:] if "=" in token
            for key, value in [token.split("=", 1)]
        }
        missing = {
            "sublocus", "ref_flank", "ref_dist_rank"
        } - set(fields)
        if missing:
            raise ValueError(
                f"{path}: flank query {query_id!r} lacks header fields: "
                + ", ".join(sorted(missing))
            )
        locus = locus_map.get(fields["sublocus"], fields["sublocus"])
        if locus not in {"mat_Aa", "mat_Ab"}:
            raise ValueError(f"{query_id}: unsupported flank sublocus {locus!r}")
        side = fields["ref_flank"].lower()
        if side not in {"left", "right"}:
            raise ValueError(f"{query_id}: ref_flank must be left or right")
        try:
            rank = int(fields["ref_dist_rank"])
        except ValueError as exc:
            raise ValueError(f"{query_id}: ref_dist_rank must be an integer") from exc
        if rank < 1:
            raise ValueError(f"{query_id}: ref_dist_rank must be >= 1")
        normalized = sequence.upper().rstrip("*")
        if not normalized or "*" in normalized:
            raise ValueError(f"{query_id}: invalid flank protein sequence")
        if query_id in proteins:
            raise ValueError(f"Duplicate flank query identifier: {query_id}")
        proteins[query_id] = normalized
        metadata[query_id] = {"locus": locus, "side": side, "rank": rank}
    return proteins, metadata


def _load_record_sequence(record: dict[str, str]) -> str:
    """Load the exact genomic FASTA record and verify its immutable digest."""

    target_index = int(record["source_record_index"])
    selected: tuple[str, str] | None = None
    for index, header, sequence in iter_raw_fasta(Path(record["source_fasta"])):
        if index == target_index:
            selected = (header.split()[0], sequence.upper())
            break
    if selected is None:
        raise ValueError(
            f"{record['record_key']}: source record index {target_index} is absent"
        )
    identifier, sequence = selected
    if identifier != record["original_id"]:
        raise ValueError(
            f"{record['record_key']}: source FASTA identifier changed from "
            f"{record['original_id']!r} to {identifier!r}"
        )
    digest = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
    if digest != record["sequence_sha256"]:
        raise ValueError(f"{record['record_key']}: genomic sequence hash changed")
    return sequence


def load_upstream_data(
    manifest: dict[str, Any], manifest_path: Path
) -> UpstreamData:
    """Load authoritative Stage-02 selections plus their Stage-01 evidence."""

    root = manifest_path.parent.parent
    upstream_value = manifest.get("upstream", {}).get("manifest_path")
    if not upstream_value:
        raise ValueError("Stage-02 manifest does not identify Stage 01")
    stage01_path = _manifest_path(upstream_value, root)
    stage01 = validate_upstream_manifest(
        stage01_path, "01_miniprot", verify_hashes=True
    )
    expected_stage01_hash = manifest.get("upstream", {}).get("manifest_sha256")
    if expected_stage01_hash and sha256_file(stage01_path) != expected_stage01_hash:
        raise ValueError("Stage-01 manifest hash differs from Stage-02 provenance")
    reference_proteins = _load_reference_proteins(stage01, root)
    flank_proteins, flank_metadata = _load_flank_proteins(stage01, root)

    records: dict[str, dict[str, str]] = {}
    sequences: dict[str, str] = {}
    statuses: dict[str, str] = {}
    candidates: dict[str, dict[str, str]] = {}
    candidate_members: dict[str, tuple[str, ...]] = {}
    selected: dict[str, str] = {}
    alignments: dict[str, AlignmentRecord] = {}
    flank_alignments: dict[str, AlignmentRecord] = {}

    for entry in sorted(
        manifest.get("work_units", []), key=lambda item: item["work_unit_id"]
    ):
        contig_path = _manifest_path(entry["contig_manifest"], root)
        contig = load_contig_manifest(contig_path, entry["work_unit_id"])
        identity = contig["work_unit"]
        stage01_section = contig["stages"]["01_miniprot"]
        stage02_section = contig["stages"]["02_candidates"]
        if stage02_section.get("status") not in {"completed", "empty"}:
            raise ValueError(
                f"{entry['work_unit_id']}: Stage 02 is not completed or empty"
            )
        source = _manifest_path(identity["source_fasta"], root)
        record_key = identity["work_unit_id"]
        record = {
            "record_key": record_key,
            "sample": identity["sample"],
            "locus": identity["locus"],
            "source_fasta": str(source),
            "original_id": identity["contig_id"],
            "source_record": identity["source_record"],
            "source_record_index": str(identity.get("source_record_index", 1)),
            "region_type": identity["region_type"],
            "sequence_length": str(identity["sequence_length"]),
            "sequence_sha256": identity["sequence_sha256"],
        }
        records[record_key] = record
        sequences[record_key] = _load_record_sequence(record)
        statuses[record_key] = stage02_section["status"]

        candidate_entry = stage02_section.get("outputs", {}).get("candidates")
        if candidate_entry:
            candidate_path = _manifest_path(candidate_entry["path"], root)
            for row in read_tsv(candidate_path, (
                "candidate_id", "record_key", "scaffold", "alignment_ids",
                "start_0based", "end_0based_exclusive", "strand",
                "best_evidence_score", "original_sublocus",
                "inferred_sublocus", "reassigned",
            )):
                candidate_id = row["candidate_id"]
                if candidate_id in candidates:
                    raise ValueError(f"Duplicate candidate_id: {candidate_id}")
                candidates[candidate_id] = row
                candidate_members[candidate_id] = tuple(
                    filter(None, row["alignment_ids"].split(";"))
                )

        neighborhood_entry = stage02_section.get("outputs", {}).get("neighborhoods")
        if neighborhood_entry:
            neighborhood_path = _manifest_path(neighborhood_entry["path"], root)
            for row in read_tsv(neighborhood_path, (
                "neighborhood_id", "record_key", "candidate_ids", "selected",
            )):
                if row["selected"].lower() != "true":
                    continue
                for candidate_id in filter(None, row["candidate_ids"].split(";")):
                    if candidate_id in selected:
                        raise ValueError(
                            f"Candidate {candidate_id} is in multiple selected neighborhoods"
                        )
                    selected[candidate_id] = row["neighborhood_id"]

        alignment_entry = stage01_section.get("outputs", {}).get("alignments")
        record_alignments: list[AlignmentRecord] = []
        if alignment_entry:
            alignment_path = _manifest_path(alignment_entry["path"], root)
            for row in read_tsv(alignment_path, (
                "alignment_id", "work_unit_id", "scaffold", "strand",
                "evidence_score", "cds_intervals", "filter_status", "query_id",
                "target_start", "target_end",
                "query_start", "query_end", "query_length", "query_coverage",
                "identity", "aligned_query_aa", "alignment_score", "frameshifts",
                "stop_codons", "raw_attributes",
            )):
                alignment_id = row["alignment_id"]
                if alignment_id in alignments:
                    raise ValueError(f"Duplicate alignment_id: {alignment_id}")
                if not row["evidence_score"]:
                    raise ValueError(f"{alignment_id}: missing evidence_score")
                alignment = AlignmentRecord(
                    alignment_id=alignment_id,
                    record_key=row["work_unit_id"],
                    scaffold=row["scaffold"],
                    strand=row["strand"],
                    evidence_score=float(row["evidence_score"]),
                    query_id=row["query_id"],
                    target_start=int(row["target_start"]),
                    target_end=int(row["target_end"]),
                    query_start=int(row["query_start"]),
                    query_end=int(row["query_end"]),
                    query_length=int(row["query_length"]),
                    query_coverage=float(row["query_coverage"]),
                    identity=float(row["identity"]) if row["identity"] else None,
                    aligned_query_aa=int(row["aligned_query_aa"]),
                    alignment_score=(
                        float(row["alignment_score"])
                        if row["alignment_score"] else None
                    ),
                    frameshifts=int(row["frameshifts"] or 0),
                    stop_codons=int(row["stop_codons"] or 0),
                    filter_status=row["filter_status"],
                    raw_attributes=row["raw_attributes"],
                    cds_intervals=parse_cds_intervals(
                        row["cds_intervals"], alignment_id
                    ),
                )
                alignments[alignment_id] = alignment
                record_alignments.append(alignment)
        if record_alignments:
            gff_entry = stage01_section.get("outputs", {}).get("miniprot_gff")
            if not gff_entry:
                raise ValueError(
                    f"{record_key}: native Miniprot GFF is required for CDS phase"
                )
            attach_native_cds_features(
                _manifest_path(gff_entry["path"], root), record_alignments
            )

        flank_entry = stage01_section.get("outputs", {}).get("flank_alignments")
        record_flanks: list[AlignmentRecord] = []
        if flank_entry:
            flank_path = _manifest_path(flank_entry["path"], root)
            for row in read_tsv(flank_path, (
                "alignment_id", "work_unit_id", "scaffold", "strand",
                "target_start", "target_end", "evidence_score", "cds_intervals",
                "filter_status", "query_id", "query_start", "query_end",
                "query_length", "query_coverage", "identity",
                "aligned_query_aa", "alignment_score", "frameshifts",
                "stop_codons", "raw_attributes",
            )):
                alignment_id = row["alignment_id"]
                if alignment_id in flank_alignments:
                    raise ValueError(f"Duplicate flank alignment_id: {alignment_id}")
                if row["query_id"] not in flank_proteins:
                    raise ValueError(
                        f"{alignment_id}: unknown flank query {row['query_id']!r}"
                    )
                alignment = AlignmentRecord(
                    alignment_id=alignment_id,
                    record_key=row["work_unit_id"],
                    scaffold=row["scaffold"],
                    strand=row["strand"],
                    evidence_score=float(row["evidence_score"]),
                    query_id=row["query_id"],
                    target_start=int(row["target_start"]),
                    target_end=int(row["target_end"]),
                    query_start=int(row["query_start"]),
                    query_end=int(row["query_end"]),
                    query_length=int(row["query_length"]),
                    query_coverage=float(row["query_coverage"]),
                    identity=float(row["identity"]) if row["identity"] else None,
                    aligned_query_aa=int(row["aligned_query_aa"]),
                    alignment_score=(
                        float(row["alignment_score"])
                        if row["alignment_score"] else None
                    ),
                    frameshifts=int(row["frameshifts"] or 0),
                    stop_codons=int(row["stop_codons"] or 0),
                    filter_status=row["filter_status"],
                    raw_attributes=row["raw_attributes"],
                    cds_intervals=parse_cds_intervals(
                        row["cds_intervals"], alignment_id
                    ),
                )
                flank_alignments[alignment_id] = alignment
                record_flanks.append(alignment)
        if record_flanks:
            gff_entry = stage01_section.get("outputs", {}).get(
                "flank_miniprot_gff"
            )
            if not gff_entry:
                raise ValueError(
                    f"{record_key}: flank Miniprot GFF is required for CDS phase"
                )
            attach_native_cds_features(
                _manifest_path(gff_entry["path"], root), record_flanks
            )

    unknown_selected = sorted(set(selected) - set(candidates))
    if unknown_selected:
        raise ValueError(
            "Selected neighborhoods reference unknown candidates: "
            + ", ".join(unknown_selected)
        )
    return UpstreamData(
        records, sequences, statuses, candidates, candidate_members, selected,
        alignments, reference_proteins, flank_alignments, flank_proteins,
        flank_metadata, stage01_path,
    )


def parent_alignment_rank_key(
    alignment: AlignmentRecord, selection: HintSelection,
) -> tuple[Any, ...]:
    """Rank by weighted identity/coverage, then the established stable tie-breaks."""

    identity = alignment.identity if alignment.identity is not None else -1.0
    score = (
        alignment.alignment_score
        if alignment.alignment_score is not None else float("-inf")
    )
    return (
        -selection.score(alignment.identity, alignment.query_coverage),
        alignment.stop_codons,
        alignment.frameshifts,
        -identity,
        -alignment.query_coverage,
        -alignment.aligned_query_aa,
        -score,
        alignment.alignment_id,
    )


def fragment_components_for_candidate(
    candidate: dict[str, str], member_ids: Sequence[str],
) -> tuple[tuple[str, ...], ...]:
    """Read and validate exact pre-rescue components from Stage 02."""

    flags = set(filter(None, candidate.get("candidate_flags", "").split(",")))
    raw = candidate.get("fragment_component_alignment_ids", "")
    candidate_id = candidate["candidate_id"]
    if not raw:
        if "fragment_gap_rescued" in flags:
            raise ValueError(
                f"{candidate_id}: rescued candidate lacks fragment-component "
                "metadata; rerun Stage 02 with the current pipeline"
            )
        return ()
    if "fragment_gap_rescued" not in flags:
        raise ValueError(
            f"{candidate_id}: fragment-component metadata exists without the "
            "fragment_gap_rescued flag"
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{candidate_id}: invalid fragment-component JSON"
        ) from exc
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError(
            f"{candidate_id}: fragment-component metadata must contain at "
            "least two components"
        )
    components: list[tuple[str, ...]] = []
    flattened: list[str] = []
    for component in payload:
        if (
            not isinstance(component, list)
            or not component
            or any(not isinstance(item, str) or not item for item in component)
        ):
            raise ValueError(
                f"{candidate_id}: malformed fragment-component membership"
            )
        values = tuple(component)
        components.append(values)
        flattened.extend(values)
    if len(flattened) != len(set(flattened)):
        raise ValueError(
            f"{candidate_id}: an alignment occurs in multiple fragment components"
        )
    if set(flattened) != set(member_ids):
        raise ValueError(
            f"{candidate_id}: fragment components do not match candidate members"
        )
    return tuple(components)


def select_parent_alignments(
    ranked: Sequence[AlignmentRecord],
    parent_limit: int,
    fragment_components: Sequence[Sequence[str]],
) -> list[AlignmentRecord]:
    """Select top parents while representing every rescued piece when possible.

    The already resolved per-candidate limit is unchanged. For a rescued
    candidate, the best parent from each original component is admitted first,
    then remaining slots are filled in the normal global rank order. Each
    admitted parent still produces its own independent hint group.
    """

    if not fragment_components:
        return list(ranked[:parent_limit])
    rank_by_id = {
        alignment.alignment_id: rank
        for rank, alignment in enumerate(ranked)
    }
    representative_ids = sorted(
        (
            min(component, key=rank_by_id.__getitem__)
            for component in fragment_components
        ),
        key=rank_by_id.__getitem__,
    )
    chosen = set(representative_ids[:parent_limit])
    for alignment in ranked:
        if len(chosen) >= parent_limit:
            break
        chosen.add(alignment.alignment_id)
    return [
        alignment for alignment in ranked
        if alignment.alignment_id in chosen
    ]


def _alert(record: dict[str, str], code: str, message: str) -> dict[str, str]:
    """Create one compact structured warning."""

    return {
        "stage": STAGE_NAME,
        "work_unit_id": record["record_key"],
        "sample": record["sample"],
        "locus": record["locus"],
        "contig": record["original_id"],
        "alert_code": code,
        "message": message,
    }


def _format_intervals(features: Sequence[NativeCdsFeature]) -> str:
    """Format exact CDS blocks as one-based inclusive strings for diagnostics."""

    return ",".join(f"{item.start + 1}-{item.end}" for item in features)


def process_record(
    record: dict[str, str],
    stage02_status: str,
    candidates: dict[str, dict[str, str]],
    candidate_members: dict[str, tuple[str, ...]],
    selected_candidate_neighborhood: dict[str, str],
    alignments: dict[str, AlignmentRecord],
    reference_proteins: dict[str, str],
    genomic_sequence: str,
    config: dict[str, Any],
    flank_alignments: dict[str, AlignmentRecord] | None = None,
    flank_proteins: dict[str, str] | None = None,
    flank_metadata: dict[str, dict[str, Any]] | None = None,
) -> HintWorkUnitResult:
    """Convert selected candidates into minimal structural evidence."""

    record_key = record["record_key"]
    selected_ids = sorted(
        candidate_id
        for candidate_id in selected_candidate_neighborhood
        if candidates[candidate_id]["record_key"] == record_key
    )
    if stage02_status == "empty":
        if selected_ids:
            raise ValueError(f"{record_key}: empty Stage 02 has selected candidates")
        return HintWorkUnitResult(record_key, "empty")
    if stage02_status != "completed":
        raise ValueError(f"{record_key}: unsupported Stage-02 status {stage02_status!r}")
    if not selected_ids:
        return HintWorkUnitResult(
            record_key, "empty", alerts=[_alert(
                record, "no_selected_candidates",
                "Stage 02 selected no candidates for this record.",
            )]
        )

    hints: list[AugustusHint] = []
    metadata: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    start_rows: list[dict[str, Any]] = []
    stop_rows: list[dict[str, Any]] = []
    flank_rows: list[dict[str, Any]] = []
    seen_alignment_ids: set[str] = set()
    for candidate_id in selected_ids:
        candidate = candidates[candidate_id]
        neighborhood_id = selected_candidate_neighborhood[candidate_id]
        if candidate["scaffold"] != record["original_id"]:
            raise ValueError(f"{candidate_id}: candidate scaffold differs from FASTA")
        if candidate["strand"] not in {"+", "-"}:
            raise ValueError(f"{candidate_id}: invalid candidate strand")
        member_ids = candidate_members.get(candidate_id, ())
        if not member_ids:
            raise ValueError(f"{candidate_id}: selected candidate has no alignments")
        parent_records: list[AlignmentRecord] = []
        for alignment_id in member_ids:
            if alignment_id in seen_alignment_ids:
                raise ValueError(
                    f"{alignment_id}: belongs to multiple selected candidates"
                )
            seen_alignment_ids.add(alignment_id)
            alignment = alignments.get(alignment_id)
            if alignment is None:
                raise ValueError(f"{candidate_id}: missing alignment {alignment_id}")
            if alignment.record_key != record_key:
                raise ValueError(f"{alignment_id}: wrong record_key")
            if alignment.scaffold != record["original_id"]:
                raise ValueError(f"{alignment_id}: wrong scaffold")
            if alignment.strand != candidate["strand"]:
                raise ValueError(f"{alignment_id}: strand disagrees with candidate")
            if alignment.filter_status != "PASS":
                raise ValueError(f"{alignment_id}: selected member is not PASS")
            if alignment.query_id not in reference_proteins:
                raise ValueError(
                    f"{alignment_id}: reference query {alignment.query_id!r} is missing"
                )
            parent_records.append(alignment)

        # Stage 02 remains authoritative: never infer Aa/Ab again from this subset.
        inferred_sublocus = candidate.get("inferred_sublocus") or record["locus"]
        if inferred_sublocus not in config["hints"]["selection"]:
            raise ValueError(f"{candidate_id}: unsupported inferred sublocus {inferred_sublocus!r}")
        selection = HintSelection(**config["hints"]["selection"][inferred_sublocus])
        ranked = sorted(parent_records, key=lambda item: parent_alignment_rank_key(item, selection))
        if not ranked:
            raise ValueError(f"{candidate_id}: candidate has no parent alignments")
        fragment_components = fragment_components_for_candidate(
            candidate, member_ids
        )
        parent_limit, selection_bin = selection.parent_limit(
            ranked[0].identity, ranked[0].query_coverage
        )
        component_floor = min(len(fragment_components), selection.top_n)
        if component_floor > parent_limit:
            parent_limit = component_floor
            selection_bin = f"{selection_bin}+fragment_components"
        selected_parents = select_parent_alignments(
            ranked, parent_limit, fragment_components
        )
        selected_alignment_ids = {
            item.alignment_id for item in selected_parents
        }
        selected_ids_text = ";".join(item.alignment_id for item in selected_parents)
        core_start = int(candidate["start_0based"])
        core_end = int(candidate["end_0based_exclusive"])
        metadata.append({
            "sample": record["sample"],
            "locus": inferred_sublocus,
            "original_sublocus": candidate.get("original_sublocus") or record["locus"],
            "inferred_sublocus": inferred_sublocus,
            "reassigned": candidate.get("reassigned", "false"),
            "contig": record["original_id"],
            "record_key": record_key,
            "candidate_id": candidate_id,
            "neighborhood_id": neighborhood_id,
            "strand": candidate["strand"],
            "core_start_0based": core_start,
            "core_end_0based_exclusive": core_end,
            # Compatibility names now deliberately equal the exact core.
            "expanded_start_0based": core_start,
            "expanded_end_0based_exclusive": core_end,
            "candidate_score": candidate["best_evidence_score"],
            "associated_parent_alignment_ids": ";".join(member_ids),
            "supporting_alignment_count": len(member_ids),
            "selected_parent_alignment_ids": selected_ids_text,
            "selected_parent_alignment_count": len(selected_parents),
        })

        for rank, alignment in enumerate(ranked, 1):
            selected_for_hints = alignment.alignment_id in selected_alignment_ids
            built = None
            if selected_for_hints:
                evidence = AlignmentEvidence(
                    alignment_id=alignment.alignment_id,
                    query_id=alignment.query_id,
                    candidate_id=candidate_id,
                    neighborhood_id=neighborhood_id,
                    record_key=record_key,
                    sample=record["sample"],
                    locus=inferred_sublocus,
                    scaffold=alignment.scaffold,
                    strand=alignment.strand,
                    score=alignment.evidence_score,
                    query_start=alignment.query_start,
                    query_end=alignment.query_end,
                    reference_protein=reference_proteins[alignment.query_id],
                    frameshifts=alignment.frameshifts,
                    stop_codons=alignment.stop_codons,
                    high_confidence=True,
                    # Aggregate stop locations are unavailable, so treating any
                    # reported stop as start-adjacent is intentionally conservative.
                    disruption_near_start=alignment.stop_codons > 0,
                    cds_blocks=tuple(
                        CdsBlock(item.start, item.end, item.phase)
                        for item in alignment.cds_features
                    ),
                    evidence_role="hd",
                    stop_codon_interval=(
                        (
                            alignment.stop_codon_feature.start,
                            alignment.stop_codon_feature.end,
                        )
                        if alignment.stop_codon_feature is not None else None
                    ),
                )
                built = build_alignment_hints(
                    evidence,
                    genomic_sequence,
                    introns=config["hints"]["introns"],
                    minimum_intron_length_bp=(
                        config["hints"]["minimum_intron_length_bp"]
                    ),
                    start_codon_enabled=config["hints"]["start_codon"]["enabled"],
                    stop_codon_enabled=config["hints"]["stop_codon"]["enabled"],
                )
                hints.extend(built.hints)
                start_rows.append({
                    "sample": record["sample"],
                    "locus": evidence.locus,
                    "contig": record["original_id"],
                    "record_key": record_key,
                    "candidate_id": candidate_id,
                    "neighborhood_id": neighborhood_id,
                    "alignment_id": alignment.alignment_id,
                    "query_id": alignment.query_id,
                    "strand": alignment.strand,
                    "emitted": str(built.start_decision.emitted).lower(),
                    "reason": built.start_decision.reason,
                    "genomic_codon": built.start_decision.genomic_codon or ".",
                })
                if config["hints"]["stop_codon"]["enabled"]:
                    stop_rows.append({
                        "sample": record["sample"],
                        "locus": evidence.locus,
                        "contig": record["original_id"],
                        "record_key": record_key,
                        "candidate_id": candidate_id,
                        "neighborhood_id": neighborhood_id,
                        "alignment_id": alignment.alignment_id,
                        "query_id": alignment.query_id,
                        "strand": alignment.strand,
                        "emitted": str(built.stop_decision.emitted).lower(),
                        "reason": built.stop_decision.reason,
                        "genomic_codon": built.stop_decision.genomic_codon or ".",
                    })
            emitted = built.hints if built is not None else ()
            ranking_rows.append({
                "sample": record["sample"],
                "locus": inferred_sublocus,
                "contig": record["original_id"],
                "record_key": record_key,
                "candidate_id": candidate_id,
                "neighborhood_id": neighborhood_id,
                "parent_alignment_id": alignment.alignment_id,
                "query_id": alignment.query_id,
                "rank": rank,
                "selected_for_hints": str(selected_for_hints).lower(),
                "evidence_score": alignment.evidence_score,
                "identity": "" if alignment.identity is None else alignment.identity,
                "query_coverage": alignment.query_coverage,
                "selection_score": selection.score(alignment.identity, alignment.query_coverage),
                "selection_mode": selection.mode,
                "selection_bin": selection_bin,
                "selection_parent_limit": parent_limit,
                "selection_top_n": selection.top_n,
                "frameshifts": alignment.frameshifts,
                "internal_stops": alignment.stop_codons,
                "aligned_aa_length": alignment.aligned_query_aa,
                "alignment_score": (
                    "" if alignment.alignment_score is None else alignment.alignment_score
                ),
                "strand": alignment.strand,
                "cds_intervals": _format_intervals(alignment.cds_features),
                "exclusion_reason": (
                    "" if selected_for_hints
                    else (
                        "outside_adaptive_bin"
                        if selection.mode == "adaptive_bins"
                        else "outside_top_n"
                    )
                ),
                "emitted_cdspart_hints": sum(
                    item.feature_type == "CDSpart" for item in emitted
                ),
                "emitted_intron_hints": sum(
                    item.feature_type == "intron" for item in emitted
                ),
                "emitted_start_hint": sum(
                    item.feature_type == "start" for item in emitted
                ),
                "emitted_stop_hint": sum(
                    item.feature_type == "stop" for item in emitted
                ),
            })

    flank_cfg = config["hints"]["flank_evidence"]
    if flank_cfg["enabled"]:
        flank_alignments = flank_alignments or {}
        flank_proteins = flank_proteins or {}
        flank_metadata = flank_metadata or {}
        record_flanks = [
            item for item in flank_alignments.values()
            if item.record_key == record_key
        ]
        evaluated: list[tuple[AlignmentRecord, dict[str, Any], dict[str, Any] | None, int | None]] = []
        for alignment in record_flanks:
            info = flank_metadata[alignment.query_id]
            compatible = [row for row in metadata if row["locus"] == info["locus"]]
            nearest: dict[str, Any] | None = None
            distance: int | None = None
            for row in compatible:
                candidate_distance = max(
                    int(row["core_start_0based"]) - alignment.target_end,
                    alignment.target_start - int(row["core_end_0based_exclusive"]),
                    0,
                )
                if distance is None or (candidate_distance, row["candidate_id"]) < (
                    distance, nearest["candidate_id"] if nearest else ""
                ):
                    nearest = row
                    distance = candidate_distance
            evaluated.append((alignment, info, nearest, distance))

        eligible_by_query: dict[str, list[tuple[AlignmentRecord, dict[str, Any], dict[str, Any], int]]] = defaultdict(list)
        for alignment, info, nearest, distance in evaluated:
            if (
                alignment.filter_status == "PASS"
                and info["rank"] <= flank_cfg["maximum_distance_rank"]
                and nearest is not None
                and distance is not None
                and distance <= flank_cfg["maximum_distance_from_candidate_bp"]
            ):
                eligible_by_query[alignment.query_id].append(
                    (alignment, info, nearest, distance)
                )
        selected_flank_ids = {
            sorted(
                rows,
                key=lambda item: (
                    -item[0].evidence_score,
                    -(item[0].identity if item[0].identity is not None else -1.0),
                    -item[0].query_coverage,
                    item[3],
                    item[0].alignment_id,
                ),
            )[0][0].alignment_id
            for rows in eligible_by_query.values()
        }
        for alignment, info, nearest, distance in sorted(
            evaluated,
            key=lambda item: (
                item[1]["locus"], item[1]["side"], item[1]["rank"],
                item[0].query_id, item[0].alignment_id,
            ),
        ):
            selected_for_hints = alignment.alignment_id in selected_flank_ids
            built = None
            if selected_for_hints and nearest is not None:
                evidence = AlignmentEvidence(
                    alignment_id=alignment.alignment_id,
                    query_id=alignment.query_id,
                    candidate_id=f"flank:{alignment.query_id}",
                    neighborhood_id=nearest["neighborhood_id"],
                    record_key=record_key,
                    sample=record["sample"],
                    locus=info["locus"],
                    scaffold=alignment.scaffold,
                    strand=alignment.strand,
                    score=alignment.evidence_score,
                    query_start=alignment.query_start,
                    query_end=alignment.query_end,
                    reference_protein=flank_proteins[alignment.query_id],
                    frameshifts=alignment.frameshifts,
                    stop_codons=alignment.stop_codons,
                    high_confidence=True,
                    disruption_near_start=alignment.stop_codons > 0,
                    cds_blocks=tuple(
                        CdsBlock(item.start, item.end, item.phase)
                        for item in alignment.cds_features
                    ),
                    evidence_role="flank",
                    stop_codon_interval=(
                        (
                            alignment.stop_codon_feature.start,
                            alignment.stop_codon_feature.end,
                        )
                        if alignment.stop_codon_feature is not None else None
                    ),
                )
                built = build_alignment_hints(
                    evidence,
                    genomic_sequence,
                    introns=flank_cfg["introns"],
                    minimum_intron_length_bp=flank_cfg[
                        "minimum_intron_length_bp"
                    ],
                    start_codon_enabled=flank_cfg["start_codon"]["enabled"],
                    stop_codon_enabled=flank_cfg["stop_codon"]["enabled"],
                )
                hints.extend(built.hints)
                for decision, rows in (
                    (built.start_decision, start_rows),
                    (built.stop_decision, stop_rows),
                ):
                    rows.append({
                        "sample": record["sample"],
                        "locus": info["locus"],
                        "contig": record["original_id"],
                        "record_key": record_key,
                        "candidate_id": f"flank:{alignment.query_id}",
                        "neighborhood_id": nearest["neighborhood_id"],
                        "alignment_id": alignment.alignment_id,
                        "query_id": alignment.query_id,
                        "strand": alignment.strand,
                        "emitted": str(decision.emitted).lower(),
                        "reason": decision.reason,
                        "genomic_codon": decision.genomic_codon or ".",
                    })
            emitted = built.hints if built is not None else ()
            if alignment.filter_status != "PASS":
                exclusion = "failed_flank_alignment_filter"
            elif info["rank"] > flank_cfg["maximum_distance_rank"]:
                exclusion = "distance_rank_above_configured_maximum"
            elif nearest is None:
                exclusion = "no_selected_candidate_for_sublocus"
            elif distance is None or distance > flank_cfg["maximum_distance_from_candidate_bp"]:
                exclusion = "too_far_from_selected_candidate"
            elif not selected_for_hints:
                exclusion = "secondary_alignment_for_same_flank_query"
            else:
                exclusion = ""
            flank_rows.append({
                "sample": record["sample"],
                "locus": info["locus"],
                "contig": record["original_id"],
                "record_key": record_key,
                "query_id": alignment.query_id,
                "flank_side": info["side"],
                "distance_rank": info["rank"],
                "alignment_id": alignment.alignment_id,
                "selected_for_hints": str(selected_for_hints).lower(),
                "nearest_candidate_id": nearest["candidate_id"] if nearest else "",
                "neighborhood_id": nearest["neighborhood_id"] if nearest else "",
                "distance_to_candidate_bp": "" if distance is None else distance,
                "identity": "" if alignment.identity is None else alignment.identity,
                "query_coverage": alignment.query_coverage,
                "aligned_aa_length": alignment.aligned_query_aa,
                "evidence_score": alignment.evidence_score,
                "frameshifts": alignment.frameshifts,
                "internal_stops": alignment.stop_codons,
                "strand": alignment.strand,
                "cds_intervals": _format_intervals(alignment.cds_features),
                "exclusion_reason": exclusion,
                "emitted_cdspart_hints": sum(item.feature_type == "CDSpart" for item in emitted),
                "emitted_intron_hints": sum(item.feature_type == "intron" for item in emitted),
                "emitted_start_hint": sum(item.feature_type == "start" for item in emitted),
                "emitted_stop_hint": sum(item.feature_type == "stop" for item in emitted),
            })

    hints.sort(key=hint_sort_key)
    if not hints:
        return HintWorkUnitResult(
            record_key=record_key,
            status="empty",
            hints=hints,
            candidate_metadata=metadata,
            alignment_rankings=ranking_rows,
            start_diagnostics=start_rows,
            stop_diagnostics=stop_rows,
            flank_rankings=flank_rows,
            alerts=[_alert(record, "no_structural_evidence", "No usable CDSpart hints.")],
        )
    return HintWorkUnitResult(
        record_key=record_key,
        status="completed",
        hints=hints,
        candidate_metadata=metadata,
        alignment_rankings=ranking_rows,
        start_diagnostics=start_rows,
        stop_diagnostics=stop_rows,
        flank_rankings=flank_rows,
    )


def hint_row(hint: AugustusHint) -> dict[str, Any]:
    """Convert one hint to the coordinate-explicit audit table."""

    return {
        "hint_id": hint.hint_id,
        "group_id": hint.group_id,
        "alignment_id": hint.alignment_id,
        "query_id": hint.query_id,
        "candidate_id": hint.candidate_id,
        "neighborhood_id": hint.neighborhood_id,
        "record_key": hint.record_key,
        "sample": hint.sample,
        "locus": hint.locus,
        "scaffold": hint.scaffold,
        "feature_type": hint.feature_type,
        "start_0based": hint.start,
        "end_0based_exclusive": hint.end,
        "start_1based": hint.start + 1,
        "end_1based_inclusive": hint.end,
        "strand": hint.strand,
        "score": hint.score,
        "source": hint.source,
        "phase": hint.phase,
        "evidence_role": hint.evidence_role,
    }


def per_record_dir(root: Path, record: dict[str, str]) -> Path:
    """Return the canonical record-local Stage-03 directory."""

    return PipelinePaths(root).contig(
        record["sample"], record["locus"], record["record_key"]
    ).hints_dir


def relevant_config_hash(config: dict[str, Any]) -> str:
    """Invalidate cached hints for any change in either sublocus's selection."""
    return configuration_hash({"stage_version": STAGE_VERSION, "hints": config["hints"]})


def record_signature(record_key: str, data: UpstreamData) -> str:
    """Hash every selected evidence field that can affect Stage-03 output."""

    candidate_ids = sorted(
        candidate_id
        for candidate_id in data.selected_candidate_neighborhood
        if data.candidates[candidate_id]["record_key"] == record_key
    )
    rows: list[Any] = []
    for candidate_id in candidate_ids:
        candidate = data.candidates[candidate_id]
        rows.append((
            candidate_id,
            data.selected_candidate_neighborhood[candidate_id],
            candidate.get("start_0based"),
            candidate.get("end_0based_exclusive"),
            candidate.get("strand"),
            candidate.get("best_evidence_score"),
            candidate.get("original_sublocus"),
            candidate.get("inferred_sublocus"),
            candidate.get("reassigned"),
        ))
        for alignment_id in data.candidate_members.get(candidate_id, ()):
            item = data.alignments[alignment_id]
            rows.append((
                alignment_id, item.scaffold, item.strand, item.evidence_score,
                item.query_id, item.query_start, item.query_end, item.query_length,
                item.query_coverage, item.identity, item.aligned_query_aa,
                item.alignment_score, item.frameshifts, item.stop_codons,
                item.filter_status,
                tuple((part.start, part.end, part.phase) for part in item.cds_features),
                (
                    None if item.stop_codon_feature is None else (
                        item.stop_codon_feature.start,
                        item.stop_codon_feature.end,
                        item.stop_codon_feature.strand,
                    )
                ),
                hashlib.sha256(
                    data.reference_proteins[item.query_id].encode("utf-8")
                ).hexdigest(),
            ))
    for item in sorted(
        (value for value in data.flank_alignments.values()
         if value.record_key == record_key),
        key=lambda value: value.alignment_id,
    ):
        info = data.flank_metadata[item.query_id]
        rows.append((
            "flank", item.alignment_id, item.scaffold, item.target_start,
            item.target_end, item.strand, item.evidence_score, item.query_id,
            item.query_start, item.query_end, item.query_length,
            item.query_coverage, item.identity, item.aligned_query_aa,
            item.alignment_score, item.frameshifts, item.stop_codons,
            item.filter_status, info["locus"], info["side"], info["rank"],
            tuple((part.start, part.end, part.phase) for part in item.cds_features),
            (
                None if item.stop_codon_feature is None else (
                    item.stop_codon_feature.start,
                    item.stop_codon_feature.end,
                    item.stop_codon_feature.strand,
                )
            ),
            hashlib.sha256(
                data.flank_proteins[item.query_id].encode("utf-8")
            ).hexdigest(),
        ))
    return configuration_hash({
        "record_key": record_key,
        "genomic_sequence_sha256": data.records[record_key]["sequence_sha256"],
        "selected_evidence": rows,
    })


def plot_flank_evidence_qc(
    rows: Sequence[dict[str, Any]], output_dir: Path
) -> list[Path]:
    """Write compact, filled Stage-03 QC for the isolated flank channel."""

    if not rows:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {"mat_Aa": "#2878B5", "mat_Ab": "#D55E00"}
    paths: list[Path] = []

    categories = sorted({
        (str(row["locus"]), int(row["distance_rank"])) for row in rows
    })
    passing = [
        sum(
            row["locus"] == locus
            and int(row["distance_rank"]) == rank
            and row["exclusion_reason"] != "failed_flank_alignment_filter"
            for row in rows
        )
        for locus, rank in categories
    ]
    selected = [
        sum(
            row["locus"] == locus
            and int(row["distance_rank"]) == rank
            and row["selected_for_hints"] == "true"
            for row in rows
        )
        for locus, rank in categories
    ]
    x = list(range(len(categories)))
    fig, ax = plt.subplots(figsize=(max(6.5, 0.9 * len(categories)), 4.8))
    ax.bar(
        [value - 0.2 for value in x], passing, width=0.4,
        color="#8FC1E3", edgecolor="#222222", linewidth=0.8,
        label="PASS alignments",
    )
    ax.bar(
        [value + 0.2 for value in x], selected, width=0.4,
        color="#2C7FB8", edgecolor="#222222", linewidth=0.8,
        label="Selected for hints",
    )
    ax.set_xticks(x, [f"{locus.replace('mat_', '')}\nrank {rank}" for locus, rank in categories])
    ax.set_ylabel("Alignments")
    ax.set_title(f"Flank evidence recovery (n={len(rows)} alignments)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "flank_evidence_recovery.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for locus in ("mat_Aa", "mat_Ab"):
        subset = [row for row in rows if row["locus"] == locus and row["identity"] != ""]
        if not subset:
            continue
        ax.scatter(
            [100 * float(row["identity"]) for row in subset],
            [100 * float(row["query_coverage"]) for row in subset],
            s=[55 if row["selected_for_hints"] == "true" else 28 for row in subset],
            c=colors[locus], edgecolors="#111111", linewidths=0.55,
            alpha=0.82, label=f"{locus} (n={len(subset)})",
        )
    ax.set_xlabel("Protein identity (%)")
    ax.set_ylabel("Query coverage (%)")
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 101)
    ax.set_title(f"Flank alignment quality (n={len(rows)} alignments)")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = output_dir / "flank_alignment_quality.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    paths.append(path)
    return paths


def write_record_outputs(
    root: Path,
    record: dict[str, str],
    result: HintWorkUnitResult,
    upstream_hash: str,
    config_hash: str,
    signature: str,
) -> list[Path]:
    """Atomically write one record and update its authoritative manifest."""

    directory = per_record_dir(root, record)
    paths_and_rows = {
        "hints_table": (directory / "hints.tsv", HINT_COLUMNS,
                        [hint_row(item) for item in result.hints]),
        "candidate_metadata": (
            directory / "candidate_metadata.tsv", CANDIDATE_METADATA_COLUMNS,
            result.candidate_metadata,
        ),
        "alignment_hint_ranking": (
            directory / "alignment_hint_ranking.tsv", ALIGNMENT_RANKING_COLUMNS,
            result.alignment_rankings,
        ),
        "start_hint_diagnostics": (
            directory / "start_hint_diagnostics.tsv", START_DIAGNOSTIC_COLUMNS,
            result.start_diagnostics,
        ),
        "stop_hint_diagnostics": (
            directory / "stop_hint_diagnostics.tsv", STOP_DIAGNOSTIC_COLUMNS,
            result.stop_diagnostics,
        ),
        "flank_alignment_summary": (
            directory / "flank_alignment_summary.tsv", FLANK_RANKING_COLUMNS,
            result.flank_rankings,
        ),
    }
    output_paths: list[Path] = []
    gff_path = directory / "hints.gff3"
    if result.hints:
        atomic_write_text(gff_path, render_hints_gff(result.hints))
        output_paths.append(gff_path)
    else:
        gff_path.unlink(missing_ok=True)
    for _, (path, columns, rows) in paths_and_rows.items():
        if rows:
            atomic_write_tsv(path, columns, rows)
            output_paths.append(path)
        else:
            path.unlink(missing_ok=True)
    # Keep the machine-readable audit table and the AUGUSTUS GFF under
    # different manifest keys.  ``Path.stem`` cannot be used here because
    # both ``hints.gff3`` and ``hints.tsv`` have the stem ``hints``; the TSV
    # would silently overwrite the GFF entry and Stage 04 would hand AUGUSTUS
    # a tabular report instead of valid extrinsic evidence.
    outputs: dict[str, dict[str, Any]] = {}
    if gff_path in output_paths:
        outputs["hints"] = {
            "path": relative_path(gff_path, root),
            "sha256": sha256_file(gff_path),
            "size_bytes": gff_path.stat().st_size,
        }
    for name, (path, _, _) in paths_and_rows.items():
        if path in output_paths:
            outputs[name] = {
                "path": relative_path(path, root),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    identity = {
        "work_unit_id": record["record_key"],
        "sample": record["sample"],
        "locus": record["locus"],
        "source_fasta": relative_path(Path(record["source_fasta"]), root),
        "source_record": record["original_id"],
        "source_record_index": int(record["source_record_index"]),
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
            **result.statistics,
            "outputs": outputs,
            "error": result.error,
        },
        result.alerts,
    )
    return output_paths


def resume_valid(
    status_path: Path,
    root: Path,
    upstream_hash: str,
    config_hash: str,
    signature: str,
) -> bool:
    """Return true only for a fully hash-validated matching cached result."""

    try:
        section = load_contig_manifest(status_path)["stages"][STAGE_NAME]
        if section.get("status") not in {"completed", "empty"}:
            return False
        if section.get("upstream_manifest_sha256") != upstream_hash:
            return False
        if section.get("config_sha256") != config_hash:
            return False
        if section.get("input_signature") != signature:
            return False
        for entry in section.get("outputs", {}).values():
            path = _manifest_path(entry["path"], root)
            if not path.is_file() or sha256_file(path) != entry.get("sha256"):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def run_stage(config_path: Path, arguments: argparse.Namespace) -> int:
    """Run Stage 03 and write record/global provenance atomically."""

    started = utc_timestamp()
    config = load_hint_config(config_path)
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
    upstream_path = Path(config["upstream"]["candidates_manifest"])
    upstream = validate_upstream_manifest(
        upstream_path, "02_candidates", verify_hashes=True
    )
    data = load_upstream_data(upstream, upstream_path)
    allocation = resolve_cpu_allocation(
        config["execution"]["total_cpus"],
        1,
        config["execution"]["maximum_parallel_work_units"],
        len(data.records),
    )
    LOGGER.info(
        "Stage start: records=%d selected_candidates=%d introns=%s "
        "minimum_intron_length_bp=%d start=%s stop=%s flank_evidence=%s",
        len(data.records), len(data.selected_candidate_neighborhood),
        config["hints"]["introns"],
        config["hints"]["minimum_intron_length_bp"],
        config["hints"]["start_codon"]["enabled"],
        config["hints"]["stop_codon"]["enabled"],
        config["hints"]["flank_evidence"]["enabled"],
    )
    LOGGER.info("Hint parent selection by corrected sublocus: %s", config["hints"]["selection"])
    if arguments.dry_run:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    write_resolved_config(config, pipeline_paths.resolved_config, STAGE_NAME)
    upstream_hash = sha256_file(upstream_path)
    relevant_hash = relevant_config_hash(config)

    def transform(record_key: str) -> HintWorkUnitResult:
        return process_record(
            data.records[record_key],
            data.stage02_status[record_key],
            data.candidates,
            data.candidate_members,
            data.selected_candidate_neighborhood,
            data.alignments,
            data.reference_proteins,
            data.sequences[record_key],
            config,
            flank_alignments=data.flank_alignments,
            flank_proteins=data.flank_proteins,
            flank_metadata=data.flank_metadata,
        )

    results: list[HintWorkUnitResult] = []
    pending: list[str] = []
    for record_key in sorted(data.records):
        status_path = per_record_dir(root, data.records[record_key]).parent / "contig_manifest.json"
        signature = record_signature(record_key, data)
        if (
            config["execution"]["resume"]
            and not config["execution"]["overwrite"]
            and resume_valid(
                status_path, root, upstream_hash, relevant_hash, signature
            )
        ):
            result = transform(record_key)
            result.reused = True
            results.append(result)
            LOGGER.info("Resumed work unit %s", record_key)
        else:
            pending.append(record_key)
    successes, failures = execute_parallel(
        pending,
        transform,
        allocation.maximum_parallel_work_units,
        config["execution"]["fail_fast"],
    )
    results.extend(result for _, result in successes)
    for failure in failures:
        error = f"{type(failure.exception).__name__}: {failure.exception}"
        results.append(HintWorkUnitResult(failure.item, "failed", error=error))
        LOGGER.error("Failed work unit %s: %s", failure.item, error)
    completed = {item.record_key for item in results}
    for record_key in sorted(set(data.records) - completed):
        results.append(HintWorkUnitResult(
            record_key, "failed", error="Cancelled by fail-fast execution"
        ))
    results.sort(key=lambda item: item.record_key)
    for result in results:
        if not result.reused:
            write_record_outputs(
                root,
                data.records[result.record_key],
                result,
                upstream_hash,
                relevant_hash,
                record_signature(result.record_key, data),
            )

    candidate_metadata_rows = [
        row for result in results for row in result.candidate_metadata
    ]
    alignment_ranking_rows = [
        row for result in results for row in result.alignment_rankings
    ]
    start_diagnostic_rows = [
        row for result in results for row in result.start_diagnostics
    ]
    stop_diagnostic_rows = [
        row for result in results for row in result.stop_diagnostics
    ]
    flank_ranking_rows = [
        row for result in results for row in result.flank_rankings
    ]
    candidate_evidence_rows = build_candidate_evidence_rows(
        candidate_metadata_rows, alignment_ranking_rows
    )
    locus_evidence_rows = build_locus_evidence_summary(candidate_evidence_rows)
    global_tables = (
        (pipeline_paths.summaries / "candidate_metadata.tsv",
         CANDIDATE_METADATA_COLUMNS, candidate_metadata_rows),
        (pipeline_paths.summaries / "alignment_hint_ranking.tsv",
         ALIGNMENT_RANKING_COLUMNS, alignment_ranking_rows),
        (pipeline_paths.summaries / "start_hint_diagnostics.tsv",
         START_DIAGNOSTIC_COLUMNS, start_diagnostic_rows),
        (pipeline_paths.summaries / "stop_hint_diagnostics.tsv",
         STOP_DIAGNOSTIC_COLUMNS, stop_diagnostic_rows),
        (pipeline_paths.summaries / "flank_alignment_summary.tsv",
         FLANK_RANKING_COLUMNS, flank_ranking_rows),
        (pipeline_paths.summaries / "candidate_evidence_qc.tsv",
         CANDIDATE_EVIDENCE_QC_COLUMNS, candidate_evidence_rows),
        (pipeline_paths.summaries / "locus_evidence_summary.tsv",
         LOCUS_EVIDENCE_SUMMARY_COLUMNS, locus_evidence_rows),
    )
    required_files: list[dict[str, Any]] = []
    for path, columns, rows in global_tables:
        atomic_write_tsv(path, columns, rows)
        required_files.append({
            "path": relative_path(path, root),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        })
    plot_paths = plot_candidate_evidence_qc(
        candidate_evidence_rows,
        pipeline_paths.qc / "03_hints",
    )
    plot_paths.extend(plot_flank_evidence_qc(
        flank_ranking_rows,
        pipeline_paths.qc / "03_hints",
    ))
    for path in plot_paths:
        required_files.append({
            "path": relative_path(path, root),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        })
    work_units = [{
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
        "work_units_resumed": sum(item.reused for item in results),
        "selected_candidates": sum(
            item.statistics["candidate_count"] for item in results
        ),
        "qc_plot_count": len(plot_paths),
    }
    for key in (
        "hint_count", "hint_group_count", "cdspart_hint_count",
        "intron_hint_count", "start_hint_count", "stop_hint_count",
        "flank_hint_count", "selected_flank_alignment_count",
        "selected_parent_alignment_count", "filtered_parent_alignment_count",
    ):
        summary[key] = sum(item.statistics[key] for item in results)
    overall_evidence = next(
        (row for row in locus_evidence_rows if row["locus"] == "all"), None
    )
    if overall_evidence is not None:
        summary.update({
            "all_parent_alignments": overall_evidence["all_parent_count"],
            "frameshift_free_parent_alignments": (
                overall_evidence["all_frameshift_free_count"]
            ),
            "frameshift_free_parent_fraction": (
                overall_evidence["all_frameshift_free_fraction"]
            ),
            "candidates_with_selected_introns": (
                overall_evidence["candidates_with_selected_introns"]
            ),
            "identical_splice_chain_candidates": (
                overall_evidence["identical_splice_chain_candidates"]
            ),
            "multi_parent_intron_support_fraction": (
                overall_evidence["multi_parent_intron_support_fraction"]
            ),
        })
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "stage": STAGE_NAME,
        "stage_version": STAGE_VERSION,
        "status": "failed" if summary["work_units_failed"] else "completed",
        "started_at": started,
        "completed_at": utc_timestamp(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "upstream": {
            "stage": "02_candidates",
            "manifest_path": relative_path(upstream_path, root),
            "manifest_sha256": upstream_hash,
            "stage01_manifest_path": relative_path(data.stage01_manifest_path, root),
            "stage01_manifest_sha256": sha256_file(data.stage01_manifest_path),
            "verified": True,
            "hash_verification": True,
        },
        "config": {
            "source_path": str(config_path.resolve()),
            "resolved_path": relative_path(pipeline_paths.resolved_config, root),
            "source_sha256": sha256_file(config_path),
            "resolved_sha256": sha256_file(pipeline_paths.resolved_config),
            "relevant_sha256": relevant_hash,
        },
        "software": {
            "python": sys.version.split()[0],
            "git_commit": git_commit(SCRIPT_PATH.parents[3]),
        },
        "inputs": {"upstream_manifest_sha256": upstream_hash},
        "outputs": {"root": str(root), "required_files": required_files},
        "summary": summary,
        "work_unit_count": len(results),
        "completed_count": summary["work_units_completed"],
        "empty_count": summary["work_units_empty"],
        "failed_count": summary["work_units_failed"],
        "work_units": work_units,
    }
    atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), manifest)
    LOGGER.info("Stage end: %s", summary)
    return 1 if summary["work_units_failed"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stage 03 and retain nonzero process status on every failure."""

    try:
        arguments = parse_cli(argv)
        return run_stage(arguments.config.resolve(), arguments)
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Hint stage failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
