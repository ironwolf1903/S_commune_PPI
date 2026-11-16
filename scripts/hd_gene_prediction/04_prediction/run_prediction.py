#!/usr/bin/env python3
"""Run one AUGUSTUS prediction and independently validate each MAT protein.

Stage 04 runs AUGUSTUS once per complete genomic record.  The normal path does
not rank alternative AUGUSTUS proteins.  Every transcript overlapping a
selected MAT candidate is independently assigned ``HD1``, ``HD2``, or
``HD_unk`` by the two general full-length HMMs, then checked with the fixed
class-specific auxiliary HMM matrix.  Auxiliary evidence reports QC only and
never changes the primary assignment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

SCRIPT_PATH = Path(__file__).resolve()
STAGE_DIR = SCRIPT_PATH.parent
SRC_ROOT = SCRIPT_PATH.parents[2]
for import_path in (STAGE_DIR, SRC_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from augustus import (  # noqa: E402
    AugustusOptions,
    VALID_STRANDS,
    build_augustus_command,
    resolve_installed_species,
)
from augustus_parser import (  # noqa: E402
    AugustusParseError,
    AugustusPrediction,
    parse_augustus_gff,
)
from hmmer import (  # noqa: E402
    HMM_HIT_COLUMNS,
    HmmHit,
    HmmModel,
    auxiliary_evidence,
    build_hmmsearch_command,
    parse_domtblout,
    full_sequence_metrics,
    discover_homeodomain_models,
)
from plotting import PlotContext, TrackFeature, plot_diagnostic  # noqa: E402
from validation import (  # noqa: E402
    VALIDATION_COLUMNS,
    AuxiliaryEvidence,
    FullLengthThresholds,
    ProteinValidation,
    assign_hd_type,
    auxiliary_model_keys,
    build_protein_validation,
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
from hd_gene_prediction.common.fasta import iter_raw_fasta, safe_identifier  # noqa: E402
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
from hd_gene_prediction.common.array_jobs import prepare_plan, verify_plan, worker_keys, code_hash

LOGGER = logging.getLogger("hd_gene_prediction.04_prediction")
STAGE_NAME = "04_prediction"
STAGE_VERSION = "6.3"
PLOT_FLANK_BP = 10_000
MAX_PLOT_ALIGNMENTS = 5

DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": {"output_root": None},
    "upstream": {"hints_manifest": None, "softmask_manifest": None},
    "plots": {"output_root": None},
    "augustus": {
        "executable": "augustus",
        "species": "schco3",
        "strand": "both",
        "extrinsic_config": None,
        "alternatives_from_evidence": False,
        "softmasking": True,
    },
    "hmmer": {
        "executable": "hmmsearch",
        "ranking_metric": "bit_score",
        "homeodomain_directory": None,
        "models": {
            "full_hd1": {
                "path": None,
                "minimum_score": 20.0,
                "maximum_evalue": None,
            },
            "full_hd2": {
                "path": None,
                "minimum_score": 20.0,
                "maximum_evalue": None,
            },
            "aa_hd1_nterm": {"path": None, "minimum_score": 21.4},
            "aa_hd2_nterm": {"path": None, "minimum_score": 32.1},
        },
    },
    "final_collection": {
        "minimum_protein_length_aa": 100,
        "maximum_internal_stop_codons": 0,
    },
    "array": {
        "work_units_per_task": 128,
        "max_concurrent_tasks": 4,
        "workers_per_task": 20,
    },
    "execution": {
        "total_cpus": None,
        "fail_fast": False,
        "overwrite": False,
        "resume": True,
    },
    "logging": {"level": "INFO"},
}

PREDICTION_COLUMNS = (
    "prediction_id", "gene_id", "transcript_id", "protein_id",
    "original_augustus_gene_id", "original_augustus_transcript_id",
    "record_key", "sample", "locus", "region_type", "scaffold", "strand",
    "gene_start_0based", "gene_end_0based_exclusive", "gene_start_1based",
    "gene_end_1based_inclusive", "gene_span_bp", "CDS_part_count",
    "intron_count", "protein_length", "CDS_length_nt", "start_codon_complete",
    "stop_codon_complete", "internal_stop_count", "source_fasta",
    "source_record", "translation_flags", "augustus_probability",
    "hint_support_percent", "supported_cds_exons", "total_cds_exons",
    "supported_cds_introns", "total_cds_introns",
    "fully_obeyed_hint_groups", "incompatible_hint_groups",
    "associated_candidate_ids", "associated_neighborhood_ids",
    "primary_candidate_id", "original_sublocus", "inferred_sublocus",
    "reassigned", "hd_assignment", "final_class", "validation_status",
    "included_in_final_results", "final_flags",
)
ALERT_COLUMNS = (
    "record_key", "sample", "locus", "alert_code", "severity", "message",
    "prediction_ids", "candidate_ids", "neighborhood_ids",
)
SAMPLE_SUMMARY_COLUMNS = (
    "sample", "contig_count_total", "gene_candidate_count",
    "candidate_neighborhood_count", "augustus_gene_prediction_count",
    "augustus_protein_prediction_count", "classified_HD1_count",
    "classified_HD2_count", "classified_HD_unk_count",
    "final_HD1_count", "final_HD2_count", "final_HD_count_total",
    "plots_generated",
)
CANDIDATE_PREDICTION_QC_COLUMNS = (
    "sample", "locus", "record_key", "candidate_id", "neighborhood_id",
    "strand", "start_0based", "end_0based_exclusive", "span_bp",
    "selected_parent_count", "maximum_selected_identity",
    "maximum_selected_query_coverage", "associated_prediction_count",
    "associated_prediction_ids", "maximum_hint_support_percent",
    "supported_cds_exons", "supported_cds_introns", "recovery_status",
)
CANDIDATE_PREDICTION_SUMMARY_COLUMNS = (
    "sample", "locus", "candidate_count", "recovered_candidate_count",
    "protein_hint_supported_candidate_count",
    "prediction_without_protein_support_count", "unrecovered_candidate_count",
    "recovery_fraction", "protein_hint_support_fraction",
)


class PredictionConfigurationError(ConfigurationError):
    """Indicate an invalid Stage-04 YAML configuration."""


class AugustusHintError(ValueError):
    """Indicate that AUGUSTUS did not receive or parse valid hint evidence."""


class StageCommandError(RuntimeError):
    """Describe one failed AUGUSTUS or HMMER command without swallowing it."""

    def __init__(
        self,
        stage: str,
        command: Sequence[str],
        return_code: int,
        stderr_path: Path,
    ) -> None:
        super().__init__(
            f"{stage} exited {return_code}: {shlex.join(command)}; "
            f"stderr={stderr_path}"
        )
        self.stage = stage
        self.command = tuple(command)
        self.return_code = return_code
        self.stderr_path = stderr_path


@dataclass(frozen=True)
class PredictionWorkUnit:
    """One complete genomic record and its authoritative evidence."""

    record_key: str
    sample: str
    locus: str
    region_type: str
    source_fasta: Path
    source_record: str
    source_record_index: int
    sequence_length: int
    sequence_sha256: str
    input_fasta: Path
    hints_gff: Path
    hint_count: int
    candidates: tuple[dict[str, Any], ...]
    neighborhoods: tuple[dict[str, Any], ...]
    miniprot_alignments: tuple[dict[str, Any], ...]
    sequence: str
    masked_sequence: str | None = None
    repeats: tuple[dict[str, Any], ...] = ()
    flank_alignments: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ValidatedPrediction:
    """One candidate-associated transcript and its independent validation."""

    prediction_id: str
    primary_candidate_id: str
    original_sublocus: str
    inferred_sublocus: str
    validation: ProteinValidation
    included_in_final_results: bool
    reassigned: bool = False
    final_flags: tuple[str, ...] = ()


@dataclass
class PredictionWorkUnitResult:
    """Outputs and exact commands for one record."""

    record_key: str
    status: str
    predictions: list[AugustusPrediction] = field(default_factory=list)
    validations: list[ValidatedPrediction] = field(default_factory=list)
    hmm_hits: list[HmmHit] = field(default_factory=list)
    alerts: list[dict[str, str]] = field(default_factory=list)
    commands: list[dict[str, Any]] = field(default_factory=list)
    plot_paths: list[Path] = field(default_factory=list)
    error: str | None = None
    reused: bool = False


def _require_bool(value: Any, path: str) -> None:
    if not isinstance(value, bool):
        raise PredictionConfigurationError(f"{path} must be true or false")


def _parse_boolean_field(value: Any, field: str) -> bool:
    """Parse a strict boolean originating in a TSV or in-memory fixture."""

    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{field} must be true or false, got {value!r}")


def _require_positive_int_or_none(value: Any, path: str) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 1
    ):
        raise PredictionConfigurationError(f"{path} must be a positive integer")


def _numeric(value: Any, path: str) -> float:
    """Return one finite number, accepting scientific-notation YAML strings."""

    if isinstance(value, bool):
        raise PredictionConfigurationError(f"{path} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PredictionConfigurationError(f"{path} must be numeric") from exc
    if not (float("-inf") < number < float("inf")):
        raise PredictionConfigurationError(f"{path} must be finite")
    return number


def _validate_full_hmm_threshold(rule: dict[str, Any], path: str) -> str:
    """Validate one mutually exclusive full-sequence score or E-value gate."""

    has_score = rule["minimum_score"] is not None
    has_evalue = rule["maximum_evalue"] is not None
    if has_score == has_evalue:
        raise PredictionConfigurationError(
            f"{path} must set exactly one of minimum_score or maximum_evalue"
        )
    if has_score:
        threshold = _numeric(rule["minimum_score"], f"{path}.minimum_score")
        if threshold < 0:
            raise PredictionConfigurationError(
                f"{path}.minimum_score must be nonnegative"
            )
        rule["minimum_score"] = threshold
        return "bit_score"
    threshold = _numeric(rule["maximum_evalue"], f"{path}.maximum_evalue")
    if threshold <= 0:
        raise PredictionConfigurationError(
            f"{path}.maximum_evalue must be positive"
        )
    rule["maximum_evalue"] = threshold
    return "evalue"


def load_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate the reduced Stage-04 configuration."""

    try:
        config = load_merged_config(path, DEFAULT_CONFIG)
    except ConfigurationError as exc:
        raise PredictionConfigurationError(str(exc)) from exc
    config_path = path.expanduser().resolve()
    for section, key in (
        ("pipeline", "output_root"),
        ("upstream", "hints_manifest"),
        ("augustus", "extrinsic_config"),
    ):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise PredictionConfigurationError(f"{section}.{key} is required")
        config[section][key] = str(resolve_path(value, config_path))
    extrinsic = Path(config["augustus"]["extrinsic_config"])
    if not extrinsic.is_file():
        raise FileNotFoundError(
            f"AUGUSTUS extrinsic configuration does not exist: {extrinsic}"
        )
    species = config["augustus"]["species"]
    if not isinstance(species, str) or not species.strip():
        raise PredictionConfigurationError("augustus.species must be nonempty")
    if config["augustus"]["strand"] not in VALID_STRANDS:
        raise PredictionConfigurationError(
            "augustus.strand must be both, forward, or backward"
        )
    _require_bool(
        config["augustus"]["alternatives_from_evidence"],
        "augustus.alternatives_from_evidence",
    )
    for tool in ("augustus", "hmmer"):
        executable = config[tool]["executable"]
        if not isinstance(executable, str) or not executable.strip():
            raise PredictionConfigurationError(f"{tool}.executable must be nonempty")
    _require_bool(config["augustus"]["softmasking"], "augustus.softmasking")
    if config["hmmer"]["ranking_metric"] not in {"bit_score", "evalue"}:
        raise PredictionConfigurationError("hmmer.ranking_metric must be bit_score or evalue")
    for section, key in (("upstream", "softmask_manifest"), ("plots", "output_root"),
                         ("hmmer", "homeodomain_directory")):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise PredictionConfigurationError(f"{section}.{key} is required")
        config[section][key] = str(resolve_path(value, config_path))
    discover_homeodomain_models(Path(config["hmmer"]["homeodomain_directory"]))
    full_threshold_metrics: set[str] = set()
    for key, rule in config["hmmer"]["models"].items():
        model_path = rule["path"]
        if not isinstance(model_path, str) or not model_path.strip():
            raise PredictionConfigurationError(f"hmmer.models.{key}.path is required")
        resolved = resolve_path(model_path, config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"HMM model does not exist: {resolved}")
        rule["path"] = str(resolved)
        rule_path = f"hmmer.models.{key}"
        if key in {"full_hd1", "full_hd2"}:
            full_threshold_metrics.add(
                _validate_full_hmm_threshold(rule, rule_path)
            )
            continue
        threshold = _numeric(rule["minimum_score"], f"{rule_path}.minimum_score")
        if threshold < 0:
            raise PredictionConfigurationError(
                f"{rule_path}.minimum_score must be nonnegative"
            )
        rule["minimum_score"] = threshold
    if len(full_threshold_metrics) != 1:
        raise PredictionConfigurationError(
            "hmmer.models.full_hd1 and hmmer.models.full_hd2 must use the "
            "same threshold metric"
        )
    final = config["final_collection"]
    for key in ("minimum_protein_length_aa", "maximum_internal_stop_codons"):
        value = final[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise PredictionConfigurationError(
                f"final_collection.{key} must be a nonnegative integer"
            )
    for key in ("fail_fast", "overwrite", "resume"):
        _require_bool(config["execution"][key], f"execution.{key}")
    _require_positive_int_or_none(config["execution"]["total_cpus"], "execution.total_cpus")
    for key, value in config["array"].items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise PredictionConfigurationError(f"array.{key} must be a positive integer")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise PredictionConfigurationError(f"Invalid logging.level: {level!r}")
    return config


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse Stage-04 command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", default=None)
    resume.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--overwrite", action="store_true", default=None)
    parser.add_argument("--total-cpus", type=int)
    parser.add_argument("--fail-fast", action="store_true", default=None)
    parser.add_argument("--log-level")
    parser.add_argument("--dry-run", action="store_true")
    from hd_gene_prediction.common.array_jobs import add_array_arguments
    add_array_arguments(parser)
    return parser.parse_args(argv)


def apply_overrides(config: dict[str, Any], arguments: argparse.Namespace) -> None:
    """Apply explicit operational CLI overrides only."""

    values = {
        "resume": arguments.resume,
        "overwrite": arguments.overwrite,
        "total_cpus": arguments.total_cpus,
        "fail_fast": arguments.fail_fast,
    }
    for key, value in values.items():
        if value is not None:
            config["execution"][key] = value
    if arguments.log_level is not None:
        config["logging"]["level"] = arguments.log_level


def resolve_executable(configured: str, fallback: str) -> Path:
    """Resolve one explicitly configured executable or PATH command."""

    candidate = Path(configured).expanduser()
    if candidate.parent != Path(".") or os.sep in configured:
        resolved = candidate.resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise FileNotFoundError(f"Executable is unavailable: {resolved}")
        return resolved
    found = shutil.which(configured or fallback)
    if not found:
        raise FileNotFoundError(f"Executable not found on PATH: {configured or fallback}")
    return Path(found).resolve()


def executable_version(executable: Path, *, hmmer: bool = False) -> str:
    """Return a compact external-tool version string."""

    argument = "-h" if hmmer else "--version"
    completed = subprocess.run(
        [str(executable), argument], capture_output=True, text=True,
        encoding="utf-8", timeout=30, check=False,
    )
    text = (completed.stdout or completed.stderr).strip()
    if hmmer:
        return next((line for line in text.splitlines() if line.startswith("# HMMER ")), "unknown")
    return text.splitlines()[0] if text else "unknown"


def read_tsv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    """Read a TSV after enforcing required columns."""

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = sorted(set(required) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return list(reader)


def _manifest_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def validate_augustus_hints(
    path: Path,
    *,
    expected_count: int | None = None,
    expected_sequence: str | None = None,
) -> int:
    """Validate the Stage-03 GFF3 contract before AUGUSTUS is launched.

    This deliberately rejects generic TSV files.  AUGUSTUS may exit zero after
    printing one error per malformed hint, which previously allowed a complete
    ab-initio run to masquerade as a hint-guided prediction.
    """

    if path.suffix.lower() not in {".gff", ".gff3"}:
        raise AugustusHintError(
            f"AUGUSTUS hints must be GFF3, not {path.name!r}; rerun Stage 03 "
            "to refresh its per-contig manifest"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Hints file is missing: {path}")
    first_nonempty = ""
    feature_count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if not first_nonempty:
                first_nonempty = line.strip()
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 9:
                raise AugustusHintError(
                    f"{path}:{line_number}: expected nine GFF3 columns"
                )
            sequence, source, feature, start, end, _, strand, phase, attributes = fields
            if expected_sequence is not None and sequence != expected_sequence:
                raise AugustusHintError(
                    f"{path}:{line_number}: sequence {sequence!r} does not match "
                    f"the input record {expected_sequence!r}"
                )
            if source != "P" or "src=P" not in attributes.split(";"):
                raise AugustusHintError(
                    f"{path}:{line_number}: Stage-03 protein hint lacks source P"
                )
            if feature not in {"CDSpart", "intron", "start", "stop"}:
                raise AugustusHintError(
                    f"{path}:{line_number}: unsupported Stage-03 feature {feature!r}"
                )
            try:
                start_value, end_value = int(start), int(end)
            except ValueError as exc:
                raise AugustusHintError(
                    f"{path}:{line_number}: non-integer GFF3 coordinates"
                ) from exc
            if start_value < 1 or end_value < start_value:
                raise AugustusHintError(
                    f"{path}:{line_number}: invalid GFF3 interval {start}-{end}"
                )
            if strand not in {"+", "-"} or phase not in {"0", "1", "2", "."}:
                raise AugustusHintError(
                    f"{path}:{line_number}: invalid strand or phase"
                )
            feature_count += 1
    if first_nonempty != "##gff-version 3":
        raise AugustusHintError(
            f"{path}: first nonempty line must be '##gff-version 3'"
        )
    if expected_count is not None and feature_count != expected_count:
        raise AugustusHintError(
            f"{path}: manifest declares {expected_count} hints but GFF3 contains "
            f"{feature_count} features"
        )
    return feature_count


def validate_augustus_stderr(path: Path) -> None:
    """Fail a nominally successful AUGUSTUS command that rejected hints."""

    if not path.is_file():
        raise FileNotFoundError(f"AUGUSTUS stderr output is missing: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    markers = (
        "Error in hint line",
        "Unknown hint feature",
        "No source specified",
    )
    matched = [marker for marker in markers if marker.lower() in text.lower()]
    if matched:
        raise AugustusHintError(
            f"AUGUSTUS rejected hint evidence in {path}: {', '.join(matched)}"
        )


def _load_sequence(
    source_fasta: Path,
    source_record_index: int,
    source_record: str,
    expected_sha: str,
) -> str:
    """Load one complete FASTA record and verify its identity and SHA256."""

    selected: tuple[str, str] | None = None
    for index, header, sequence in iter_raw_fasta(source_fasta):
        if index == source_record_index:
            selected = (header.split()[0], sequence.upper())
            break
    if selected is None or selected[0] != source_record:
        raise ValueError(f"Cannot recover source FASTA record {source_record!r}")
    observed = hashlib.sha256(selected[1].encode("utf-8")).hexdigest()
    if observed != expected_sha:
        raise ValueError(f"Source FASTA sequence hash changed: {source_record}")
    return selected[1]


def load_work_units(
    manifest: dict[str, Any], manifest_path: Path
) -> dict[str, PredictionWorkUnit]:
    """Load Stage-03 evidence and Stage-02 selected neighborhoods."""

    root = manifest_path.parent.parent
    units: dict[str, PredictionWorkUnit] = {}
    for entry in sorted(
        manifest.get("work_units", []), key=lambda item: item["work_unit_id"]
    ):
        contig_path = _manifest_path(entry["contig_manifest"], root)
        contig = load_contig_manifest(contig_path, entry["work_unit_id"])
        identity = contig["work_unit"]
        stage02 = contig["stages"]["02_candidates"]
        stage03 = contig["stages"]["03_hints"]
        if stage03.get("status") not in {"completed", "empty"}:
            raise ValueError(
                f"{entry['work_unit_id']}: Stage 03 is not completed or empty"
            )
        source_fasta = _manifest_path(identity["source_fasta"], root)
        sequence = _load_sequence(
            source_fasta,
            int(identity.get("source_record_index", 1)),
            identity["source_record"],
            identity["sequence_sha256"],
        )
        candidate_rows: list[dict[str, Any]] = []
        candidate_entry = stage03.get("outputs", {}).get("candidate_metadata")
        if candidate_entry:
            for row in read_tsv(
                _manifest_path(candidate_entry["path"], root),
                (
                    "candidate_id", "neighborhood_id", "contig", "strand",
                    "core_start_0based", "core_end_0based_exclusive",
                    "original_sublocus", "inferred_sublocus", "reassigned",
                ),
            ):
                item: dict[str, Any] = dict(row)
                item["start"] = int(row["core_start_0based"])
                item["end"] = int(row["core_end_0based_exclusive"])
                candidate_rows.append(item)
        neighborhood_rows: list[dict[str, Any]] = []
        neighborhood_entry = stage02.get("outputs", {}).get("neighborhoods")
        if neighborhood_entry:
            for row in read_tsv(
                _manifest_path(neighborhood_entry["path"], root),
                (
                    "neighborhood_id", "candidate_ids", "start_0based",
                    "end_0based_exclusive", "selected",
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
                neighborhood_rows.append(item)
        ranking_rows: list[dict[str, Any]] = []
        ranking_entry = stage03.get("outputs", {}).get("alignment_hint_ranking")
        if ranking_entry:
            ranking_rows = read_tsv(
                _manifest_path(ranking_entry["path"], root),
                (
                    "candidate_id", "neighborhood_id", "parent_alignment_id",
                    "query_id", "rank", "selected_for_hints", "strand",
                    "cds_intervals",
                ),
            )
        flank_rows: list[dict[str, Any]] = []
        flank_entry = stage03.get("outputs", {}).get("flank_alignment_summary")
        if flank_entry:
            flank_rows = [
                row for row in read_tsv(
                    _manifest_path(flank_entry["path"], root),
                    (
                        "query_id", "flank_side", "distance_rank",
                        "alignment_id", "selected_for_hints", "strand",
                        "cds_intervals", "identity", "query_coverage",
                    ),
                )
                if row["selected_for_hints"].lower() == "true"
            ]
        hint_entry = stage03.get("outputs", {}).get("hints")
        hints_path = (
            _manifest_path(hint_entry["path"], root)
            if hint_entry else contig_path.parent / "03_hints/hints.gff3"
        )
        record_key = identity["work_unit_id"]
        hint_count = int(stage03.get("hint_count", 0))
        if hint_count:
            validate_augustus_hints(
                hints_path,
                expected_count=hint_count,
                expected_sequence=identity["source_record"],
            )
        prediction_dir = contig_path.parent / "04_prediction"
        units[record_key] = PredictionWorkUnit(
            record_key=record_key,
            sample=identity["sample"],
            locus=identity["locus"],
            region_type=identity["region_type"],
            source_fasta=source_fasta,
            source_record=identity["source_record"],
            source_record_index=int(identity.get("source_record_index", 1)),
            sequence_length=int(identity["sequence_length"]),
            sequence_sha256=identity["sequence_sha256"],
            input_fasta=prediction_dir / ".input_record.fasta",
            hints_gff=hints_path,
            hint_count=hint_count,
            candidates=tuple(sorted(
                candidate_rows,
                key=lambda item: (item["start"], item["end"], item["candidate_id"]),
            )),
            neighborhoods=tuple(sorted(
                neighborhood_rows,
                key=lambda item: (item["start"], item["end"], item["neighborhood_id"]),
            )),
            miniprot_alignments=tuple(sorted(
                ranking_rows,
                key=lambda item: (
                    item["candidate_id"], int(item["rank"]),
                    item["parent_alignment_id"],
                ),
            )),
            sequence=sequence,
            flank_alignments=tuple(sorted(
                flank_rows,
                key=lambda item: (
                    item["flank_side"], int(item["distance_rank"]),
                    item["query_id"], item["alignment_id"],
                ),
            )),
        )
    return units


def record_dir(root: Path, unit: PredictionWorkUnit) -> Path:
    """Return the canonical per-record Stage-04 output directory."""

    return PipelinePaths(root).contig(
        unit.sample, unit.locus, unit.record_key
    ).prediction_dir


def write_single_record_fasta(unit: PredictionWorkUnit) -> None:
    """Write the complete source record consumed by AUGUSTUS."""

    lines = [f">{unit.source_record}"]
    sequence = unit.masked_sequence if unit.masked_sequence is not None else unit.sequence
    lines.extend(
        sequence[index:index + 80]
        for index in range(0, len(sequence), 80)
    )
    atomic_write_text(unit.input_fasta, "\n".join(lines) + "\n")


def model_configs(config: dict[str, Any]) -> dict[str, HmmModel]:
    """Convert resolved YAML model entries into typed immutable contracts."""

    models: dict[str, HmmModel] = {}
    for key, rule in config["hmmer"]["models"].items():
        models[key] = HmmModel(
            key=key,
            path=Path(rule["path"]),
            minimum_score=(
                None
                if rule["minimum_score"] is None
                else float(rule["minimum_score"])
            ),
            maximum_full_sequence_evalue=(
                float(rule["maximum_evalue"])
                if key in {"full_hd1", "full_hd2"}
                and rule["maximum_evalue"] is not None
                else None
            ),
        )
    models.update(discover_homeodomain_models(Path(config["hmmer"]["homeodomain_directory"])))
    return models


def full_length_thresholds(models: dict[str, HmmModel]) -> FullLengthThresholds:
    """Build the paired full-HMM gate using its configured metric."""

    hd1 = models["full_hd1"]
    hd2 = models["full_hd2"]
    evalues = (
        hd1.maximum_full_sequence_evalue,
        hd2.maximum_full_sequence_evalue,
    )
    if all(value is not None for value in evalues):
        return FullLengthThresholds(
            float(evalues[0]), float(evalues[1]), metric="evalue"
        )
    if any(value is not None for value in evalues):
        raise ValueError("Full HD1 and HD2 HMMs use different threshold metrics")
    if hd1.minimum_score is None or hd2.minimum_score is None:
        raise ValueError("Full HD1 and HD2 HMM bit-score thresholds are missing")
    return FullLengthThresholds(
        float(hd1.minimum_score), float(hd2.minimum_score), metric="bit_score"
    )


def run_command(
    stage: str,
    command: Sequence[str],
    stdout_path: Path,
    stderr_path: Path,
) -> None:
    """Run an external command, recording output atomically and failing loudly."""

    LOGGER.info("Command: %s", shlex.join(command))
    completed = subprocess.run(
        list(command), capture_output=True, text=True, encoding="utf-8", check=False
    )
    atomic_write_text(stdout_path, completed.stdout)
    atomic_write_text(stderr_path, completed.stderr)
    if completed.returncode:
        raise StageCommandError(stage, command, completed.returncode, stderr_path)


def run_hmm_model(
    executable: Path,
    model: HmmModel,
    protein_fasta: Path,
    output_dir: Path,
    cpu: int,
) -> tuple[list[str], list[HmmHit], dict[str, Any]]:
    """Run one batched HMM search and atomically retain its domtblout."""

    output_dir.mkdir(parents=True, exist_ok=True)
    domtblout = output_dir / f"{model.key}.domtblout"
    temporary_domtblout = output_dir / f".{model.key}.domtblout.tmp"
    stdout_path = output_dir / f"{model.key}.stdout.txt"
    stderr_path = output_dir / f"{model.key}.stderr.txt"
    temporary_domtblout.unlink(missing_ok=True)
    command = build_hmmsearch_command(
        executable, model, protein_fasta, temporary_domtblout, cpu
    )
    run_command(f"hmmsearch:{model.key}", command, stdout_path, stderr_path)
    if not temporary_domtblout.is_file():
        raise FileNotFoundError(
            f"hmmsearch did not create domtblout: {temporary_domtblout}"
        )
    temporary_domtblout.replace(domtblout)
    return command, parse_domtblout(domtblout, model.key), {
        "model": str(model.path),
        "model_sha256": sha256_file(model.path),
        "protein_fasta": str(protein_fasta),
        "domtblout": str(domtblout),
    }


def _write_proteins(
    path: Path, predictions: Sequence[AugustusPrediction]
) -> None:
    """Write protein sequences with stable IDs."""

    lines: list[str] = []
    for prediction in predictions:
        lines.append(f">{prediction.protein_id}")
        lines.extend(
            prediction.protein[index:index + 80]
            for index in range(0, len(prediction.protein), 80)
        )
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def associate_predictions(
    predictions: Sequence[AugustusPrediction],
    candidates: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Associate transcripts by strand and genomic overlap without ranking them."""

    primary: dict[str, dict[str, Any]] = {}
    neighborhood_by_candidate = {
        item["candidate_id"]: item["neighborhood_id"] for item in candidates
    }
    for prediction in predictions:
        overlaps: list[tuple[int, dict[str, Any]]] = []
        for candidate in candidates:
            if prediction.strand != candidate["strand"]:
                continue
            overlap = max(
                0,
                min(prediction.gene_end, candidate["end"])
                - max(prediction.gene_start, candidate["start"]),
            )
            if overlap:
                overlaps.append((overlap, candidate))
        overlaps.sort(key=lambda item: (-item[0], item[1]["candidate_id"]))
        prediction.associated_candidate_ids = tuple(sorted(
            item[1]["candidate_id"] for item in overlaps
        ))
        prediction.associated_neighborhood_ids = tuple(sorted({
            neighborhood_by_candidate[item]
            for item in prediction.associated_candidate_ids
        }))
        if overlaps:
            primary[prediction.prediction_id] = overlaps[0][1]
    return primary


def _alert(
    unit: PredictionWorkUnit,
    code: str,
    message: str,
    *,
    severity: str = "WARNING",
    prediction_ids: Sequence[str] = (),
    candidate_ids: Sequence[str] = (),
    neighborhood_ids: Sequence[str] = (),
) -> dict[str, str]:
    return {
        "record_key": unit.record_key,
        "sample": unit.sample,
        "locus": unit.locus,
        "alert_code": code,
        "severity": severity,
        "message": message,
        "prediction_ids": ";".join(prediction_ids),
        "candidate_ids": ";".join(candidate_ids),
        "neighborhood_ids": ";".join(neighborhood_ids),
    }


def prediction_evidence_alerts(
    unit: PredictionWorkUnit,
    predictions: Sequence[AugustusPrediction],
) -> list[dict[str, str]]:
    """Report unrecovered candidates and predictions that used no protein hints."""

    alerts: list[dict[str, str]] = []
    candidate_ids = {item["candidate_id"] for item in unit.candidates}
    associated_ids = {
        candidate_id
        for prediction in predictions
        for candidate_id in prediction.associated_candidate_ids
    }
    missing = sorted(candidate_ids - associated_ids)
    if missing:
        alerts.append(_alert(
            unit,
            "candidate_without_augustus_prediction",
            f"{len(missing)} selected candidate(s) have no overlapping "
            "same-strand AUGUSTUS prediction.",
            candidate_ids=missing,
        ))
    neighboring = sorted(
        prediction.prediction_id for prediction in predictions
        if not prediction.associated_candidate_ids
    )
    if neighboring:
        alerts.append(_alert(
            unit,
            "neighboring_augustus_predictions",
            f"{len(neighboring)} AUGUSTUS gene(s) do not overlap a selected "
            "MAT candidate.",
            severity="INFO",
            prediction_ids=neighboring,
        ))
    candidate_predictions = [
        prediction for prediction in predictions
        if prediction.associated_candidate_ids
    ]
    unsupported = [
        prediction for prediction in candidate_predictions
        if (prediction.supported_cds_exons or 0) == 0
        and (prediction.supported_cds_introns or 0) == 0
    ]
    if unsupported:
        alerts.append(_alert(
            unit,
            "candidate_prediction_without_protein_hint_support",
            f"{len(unsupported)} of {len(candidate_predictions)} "
            "candidate-associated prediction(s) have zero protein-supported "
            "CDS exons and introns.",
            prediction_ids=[item.prediction_id for item in unsupported],
            candidate_ids=sorted({
                candidate_id for item in unsupported
                for candidate_id in item.associated_candidate_ids
            }),
        ))
    flank_blocks = [
        block
        for row in unit.flank_alignments
        for block in _parse_plot_blocks(row["cds_intervals"])
    ]
    possible_fusions = [
        prediction for prediction in candidate_predictions
        if any(
            block_start < prediction.gene_end
            and block_end > prediction.gene_start
            for block_start, block_end in flank_blocks
        )
    ]
    if possible_fusions:
        alerts.append(_alert(
            unit,
            "candidate_prediction_overlaps_flank_evidence",
            f"{len(possible_fusions)} candidate-associated AUGUSTUS model(s) "
            "overlap rank-1 flank protein evidence; inspect for a fused model.",
            prediction_ids=[item.prediction_id for item in possible_fusions],
            candidate_ids=sorted({
                candidate_id for item in possible_fusions
                for candidate_id in item.associated_candidate_ids
            }),
        ))
    return alerts


def build_candidate_prediction_qc(
    units: dict[str, PredictionWorkUnit],
    predictions: Sequence[AugustusPrediction],
) -> list[dict[str, Any]]:
    """Build one auditable prediction-recovery row per selected candidate."""

    predictions_by_record: dict[str, list[AugustusPrediction]] = defaultdict(list)
    for prediction in predictions:
        predictions_by_record[prediction.record_key].append(prediction)
    rows: list[dict[str, Any]] = []
    for record_key in sorted(units):
        unit = units[record_key]
        selected_by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for alignment in unit.miniprot_alignments:
            if str(alignment.get("selected_for_hints", "")).lower() == "true":
                selected_by_candidate[alignment["candidate_id"]].append(alignment)
        for candidate in unit.candidates:
            candidate_id = candidate["candidate_id"]
            associated = sorted(
                (
                    prediction for prediction in predictions_by_record.get(record_key, ())
                    if candidate_id in prediction.associated_candidate_ids
                ),
                key=lambda item: item.prediction_id,
            )
            selected = selected_by_candidate.get(candidate_id, [])
            supported_exons = sum(
                prediction.supported_cds_exons or 0 for prediction in associated
            )
            supported_introns = sum(
                prediction.supported_cds_introns or 0 for prediction in associated
            )
            if not associated:
                recovery_status = "no_prediction"
            elif supported_exons or supported_introns:
                recovery_status = "prediction_with_protein_support"
            else:
                recovery_status = "prediction_without_protein_support"
            support_values = [
                prediction.hint_support_percent for prediction in associated
                if prediction.hint_support_percent is not None
            ]
            identities = [
                float(row["identity"]) for row in selected
                if row.get("identity") not in {None, ""}
            ]
            coverages = [
                float(row["query_coverage"]) for row in selected
                if row.get("query_coverage") not in {None, ""}
            ]
            start = int(candidate["start"])
            end = int(candidate["end"])
            rows.append({
                "sample": unit.sample,
                "locus": candidate.get("inferred_sublocus") or unit.locus,
                "record_key": record_key,
                "candidate_id": candidate_id,
                "neighborhood_id": candidate["neighborhood_id"],
                "strand": candidate["strand"],
                "start_0based": start,
                "end_0based_exclusive": end,
                "span_bp": end - start,
                "selected_parent_count": len(selected),
                "maximum_selected_identity": max(identities) if identities else "",
                "maximum_selected_query_coverage": max(coverages) if coverages else "",
                "associated_prediction_count": len(associated),
                "associated_prediction_ids": ";".join(
                    item.prediction_id for item in associated
                ),
                "maximum_hint_support_percent": (
                    max(support_values) if support_values else ""
                ),
                "supported_cds_exons": supported_exons,
                "supported_cds_introns": supported_introns,
                "recovery_status": recovery_status,
            })
    return rows


def summarize_candidate_prediction_qc(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize candidate recovery per sample/locus and useful run totals."""

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sample, locus = str(row["sample"]), str(row["locus"])
        for key in ((sample, locus), (sample, "all"), ("all", locus),
                    ("all", "all")):
            grouped[key].append(row)
    summaries: list[dict[str, Any]] = []
    for (sample, locus), group in sorted(grouped.items()):
        total = len(group)
        supported = sum(
            row["recovery_status"] == "prediction_with_protein_support"
            for row in group
        )
        unsupported = sum(
            row["recovery_status"] == "prediction_without_protein_support"
            for row in group
        )
        unrecovered = sum(
            row["recovery_status"] == "no_prediction" for row in group
        )
        recovered = total - unrecovered
        summaries.append({
            "sample": sample,
            "locus": locus,
            "candidate_count": total,
            "recovered_candidate_count": recovered,
            "protein_hint_supported_candidate_count": supported,
            "prediction_without_protein_support_count": unsupported,
            "unrecovered_candidate_count": unrecovered,
            "recovery_fraction": recovered / total if total else 0.0,
            "protein_hint_support_fraction": supported / total if total else 0.0,
        })
    return summaries


def _group_hits(
    hits: Iterable[HmmHit],
) -> dict[tuple[str, str], list[HmmHit]]:
    grouped: dict[tuple[str, str], list[HmmHit]] = defaultdict(list)
    for hit in hits:
        grouped[(hit.protein_id, hit.model_key)].append(hit)
    return grouped


def validate_predictions(
    unit: PredictionWorkUnit,
    predictions: Sequence[AugustusPrediction],
    primary_candidates: dict[str, dict[str, Any]],
    models: dict[str, HmmModel],
    hmmer_executable: Path,
    directory: Path,
    cpu: int,
    commands: list[dict[str, Any]],
    *, ranking_metric: str = "bit_score",
    context_by_prediction: dict[str, PredictionWorkUnit] | None = None,
) -> tuple[list[ValidatedPrediction], list[HmmHit], list[dict[str, str]]]:
    """Assign and validate each candidate-associated transcript independently."""

    targets = [
        item for item in predictions if item.prediction_id in primary_candidates
    ]
    if not targets:
        return [], [], []
    hmmer_dir = directory / "hmmer"
    full_fasta = hmmer_dir / "candidate_predictions.faa"
    _write_proteins(full_fasta, targets)
    all_hits: list[HmmHit] = []
    for key in ("full_hd1", "full_hd2"):
        command, hits, metadata = run_hmm_model(
            hmmer_executable, models[key], full_fasta, hmmer_dir, cpu
        )
        all_hits.extend(hits)
        commands.append({
            "stage": f"hmmsearch:{key}", "argv": command, **metadata
        })
    grouped = _group_hits(all_hits)
    thresholds = full_length_thresholds(models)
    assignments = {}
    auxiliary_targets: dict[str, list[AugustusPrediction]] = defaultdict(list)
    for prediction in targets:
        score1, evalue1 = full_sequence_metrics(grouped.get((prediction.protein_id, "full_hd1"), ()))
        score2, evalue2 = full_sequence_metrics(grouped.get((prediction.protein_id, "full_hd2"), ()))
        assignment = assign_hd_type(
            score1, score2,
            thresholds,
            ranking_metric=ranking_metric, hd1_evalue=evalue1, hd2_evalue=evalue2,
        )
        assignments[prediction.protein_id] = assignment
        candidate = primary_candidates[prediction.prediction_id]
        locus = candidate["inferred_sublocus"]
        for model_key in auxiliary_model_keys(locus, assignment.assignment, models):
            auxiliary_targets[model_key].append(prediction)

    # Run both Aa N-terminal profiles against every candidate-associated
    # protein for cohort QC.  Their off-class results are descriptive only:
    # class assignment and validation still use the fixed matrix above.
    for model_key in ("aa_hd1_nterm", "aa_hd2_nterm"):
        if model_key in models:
            auxiliary_targets[model_key] = list(targets)

    for model_key in sorted(auxiliary_targets):
        subset = auxiliary_targets[model_key]
        subset_fasta = hmmer_dir / f"{model_key}.targets.faa"
        _write_proteins(subset_fasta, subset)
        command, hits, metadata = run_hmm_model(
            hmmer_executable, models[model_key], subset_fasta, hmmer_dir, cpu
        )
        all_hits.extend(hits)
        commands.append({
            "stage": f"hmmsearch:{model_key}", "argv": command, **metadata
        })
    grouped = _group_hits(all_hits)
    validations: list[ValidatedPrediction] = []
    alerts: list[dict[str, str]] = []
    for prediction in targets:
        context = (context_by_prediction or {}).get(prediction.prediction_id, unit)
        candidate = primary_candidates[prediction.prediction_id]
        assignment = assignments[prediction.protein_id]
        locus = candidate["inferred_sublocus"]
        auxiliary: dict[str, AuxiliaryEvidence] = {}
        for model_key in auxiliary_model_keys(locus, assignment.assignment, models):
            auxiliary[model_key] = auxiliary_evidence(
                models[model_key],
                grouped.get((prediction.protein_id, model_key), ()),
                merge_fragments=model_key == "degenerate_hd1_homeodomain",
                maximum_domain_evalue=models[model_key].maximum_domain_evalue,
            )
        validation = build_protein_validation(
            sample=context.sample,
            contig=context.source_record,
            candidate_id=candidate["candidate_id"],
            protein_id=prediction.protein_id,
            mat_sublocus=locus,
            assignment=assignment,
            auxiliary=auxiliary,
        )
        flags = list(validation.validation_flags)
        if len(prediction.associated_candidate_ids) > 1:
            flags.append("overlaps_multiple_candidates")
        final_flags: list[str] = []
        if validation.hd_assignment == "HD_unk":
            final_flags.append("unresolved_hd_assignment")
        if prediction.protein_length < 1:
            final_flags.append("empty_protein")
        if prediction.internal_stop_count:
            final_flags.append("internal_stop_codons")
        validation = replace(validation, validation_flags=tuple(flags))
        if validation.validation_status != "PASS":
            alerts.append(_alert(
                context,
                "protein_validation_" + validation.validation_status.lower(),
                f"{prediction.protein_id}: {validation.validation_status}",
                prediction_ids=(prediction.protein_id,),
                candidate_ids=prediction.associated_candidate_ids,
                neighborhood_ids=prediction.associated_neighborhood_ids,
            ))
        validations.append(ValidatedPrediction(
            prediction_id=prediction.prediction_id,
            primary_candidate_id=candidate["candidate_id"],
            original_sublocus=candidate["original_sublocus"],
            inferred_sublocus=locus,
            validation=validation,
            included_in_final_results=False,
            reassigned=_parse_boolean_field(
                candidate["reassigned"], "candidate.reassigned"
            ),
            final_flags=tuple(final_flags),
        ))
    return validations, all_hits, alerts


def apply_final_collection(
    validated: Sequence[ValidatedPrediction],
    predictions: dict[str, AugustusPrediction],
    config: dict[str, Any],
) -> list[ValidatedPrediction]:
    """Apply retained quality gates without using auxiliary HMMs as filters."""

    minimum_length = int(config["minimum_protein_length_aa"])
    maximum_stops = int(config["maximum_internal_stop_codons"])
    collected: list[ValidatedPrediction] = []
    for item in validated:
        prediction = predictions[item.prediction_id]
        flags = [
            flag for flag in item.final_flags
            if flag not in {"internal_stop_codons", "empty_protein"}
        ]
        if item.validation.hd_assignment == "HD_unk" and "unresolved_hd_assignment" not in flags:
            flags.append("unresolved_hd_assignment")
        if prediction.protein_length < minimum_length:
            flags.append("protein_below_minimum_length")
        if prediction.internal_stop_count > maximum_stops:
            flags.append("too_many_internal_stop_codons")
        include = (
            item.validation.hd_assignment in {"HD1", "HD2"}
            and not flags
        )
        collected.append(replace(
            item,
            included_in_final_results=include,
            final_flags=tuple(flags),
        ))
    return collected


def process_work_unit(
    unit: PredictionWorkUnit,
    config: dict[str, Any],
    augustus_executable: Path,
) -> PredictionWorkUnitResult:
    """Run one AUGUSTUS invocation; HMM QC is exclusively collector work."""

    directory = record_dir(PipelinePaths.from_configured_root(
        Path(config["pipeline"]["output_root"])
    ).root, unit)
    directory.mkdir(parents=True, exist_ok=True)
    if not unit.hint_count or not unit.candidates:
        return PredictionWorkUnitResult(unit.record_key, "skipped_no_hints")
    validate_augustus_hints(
        unit.hints_gff,
        expected_count=unit.hint_count,
        expected_sequence=unit.source_record,
    )
    write_single_record_fasta(unit)
    options = AugustusOptions(
        species=resolve_installed_species(config["augustus"]["species"]),
        strand=config["augustus"]["strand"],
        extrinsic_config=Path(config["augustus"]["extrinsic_config"]),
        alternatives_from_evidence=config["augustus"]["alternatives_from_evidence"],
        softmasking=config["augustus"].get("softmasking", True),
    )
    command = build_augustus_command(
        augustus_executable, unit.input_fasta, unit.hints_gff, options,
        use_hints=True,
    )
    raw_gff = directory / "augustus.raw.gff3"
    stderr_path = directory / "augustus.stderr.txt"
    run_command("augustus", command, raw_gff, stderr_path)
    validate_augustus_stderr(stderr_path)
    commands: list[dict[str, Any]] = [{
        "stage": "augustus",
        "argv": command,
        "input_fasta": str(unit.input_fasta),
        "hints_gff": str(unit.hints_gff),
        "output_gff": str(raw_gff),
    }]
    predictions = parse_augustus_gff(raw_gff, unit, unit.sequence)
    if not predictions:
        return PredictionWorkUnitResult(
            unit.record_key,
            "no_augustus_predictions",
            alerts=prediction_evidence_alerts(unit, ()),
            commands=commands,
        )
    associate_predictions(predictions, unit.candidates)
    alerts = prediction_evidence_alerts(unit, predictions)
    return PredictionWorkUnitResult(
        unit.record_key,
        "completed",
        list(predictions),
        [],
        [],
        alerts,
        commands,
    )


def write_prediction_receipt(root, unit, result, signature):
    directory = record_dir(root, unit)
    outputs = []
    if result.status != "skipped_no_hints":
        outputs = [directory / "augustus.raw.gff3", directory / "augustus.stderr.txt", unit.input_fasta]
    atomic_write_json(directory / "prediction_receipt.json", {
        "signature": signature, "record_key": unit.record_key, "status": result.status,
        "commands": result.commands,
        "outputs": [{"path": str(p), "sha256": sha256_file(p)} for p in outputs],
    })


def load_prediction_receipt(root, unit, signature):
    receipt = json.loads((record_dir(root, unit) / "prediction_receipt.json").read_text())
    if receipt["signature"] != signature or receipt["record_key"] != unit.record_key:
        raise ValueError(f"Prediction receipt is stale: {unit.record_key}")
    if receipt["status"] not in {"completed", "no_augustus_predictions", "skipped_no_hints"}:
        raise ValueError(f"Prediction did not complete: {unit.record_key}")
    for output in receipt["outputs"]:
        if sha256_file(Path(output["path"])) != output["sha256"]:
            raise ValueError(f"Prediction output changed: {output['path']}")
    predictions = []
    if receipt["status"] != "skipped_no_hints":
        validate_augustus_hints(
            unit.hints_gff,
            expected_count=unit.hint_count,
            expected_sequence=unit.source_record,
        )
        validate_augustus_stderr(
            record_dir(root, unit) / "augustus.stderr.txt"
        )
        predictions = parse_augustus_gff(record_dir(root, unit) / "augustus.raw.gff3", unit, unit.sequence)
        associate_predictions(predictions, unit.candidates)
    return PredictionWorkUnitResult(
        unit.record_key,
        receipt["status"],
        predictions,
        alerts=prediction_evidence_alerts(unit, predictions),
        commands=receipt["commands"],
        reused=True,
    )


def _validation_by_prediction(
    result: PredictionWorkUnitResult,
) -> dict[str, ValidatedPrediction]:
    return {item.prediction_id: item for item in result.validations}


def prediction_row(
    prediction: AugustusPrediction,
    validated: ValidatedPrediction | None,
) -> dict[str, Any]:
    """Convert one parsed transcript to the stable comprehensive audit row."""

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
        "gene_start_1based": prediction.gene_start + 1,
        "gene_end_1based_inclusive": prediction.gene_end,
        "gene_span_bp": prediction.gene_end - prediction.gene_start,
        "CDS_part_count": len(prediction.cds_parts),
        "intron_count": prediction.intron_count,
        "protein_length": prediction.protein_length,
        "CDS_length_nt": prediction.cds_length_nt,
        "start_codon_complete": str(prediction.start_codon_complete).lower(),
        "stop_codon_complete": str(prediction.stop_codon_complete).lower(),
        "internal_stop_count": prediction.internal_stop_count,
        "source_fasta": str(prediction.source_fasta),
        "source_record": prediction.source_record,
        "translation_flags": ";".join(prediction.translation_flags),
        "augustus_probability": "" if prediction.augustus_probability is None else prediction.augustus_probability,
        "hint_support_percent": "" if prediction.hint_support_percent is None else prediction.hint_support_percent,
        "supported_cds_exons": "" if prediction.supported_cds_exons is None else prediction.supported_cds_exons,
        "total_cds_exons": "" if prediction.total_cds_exons is None else prediction.total_cds_exons,
        "supported_cds_introns": "" if prediction.supported_cds_introns is None else prediction.supported_cds_introns,
        "total_cds_introns": "" if prediction.total_cds_introns is None else prediction.total_cds_introns,
        "fully_obeyed_hint_groups": "" if prediction.fully_obeyed_hint_groups is None else prediction.fully_obeyed_hint_groups,
        "incompatible_hint_groups": "" if prediction.incompatible_hint_groups is None else prediction.incompatible_hint_groups,
        "associated_candidate_ids": ";".join(prediction.associated_candidate_ids),
        "associated_neighborhood_ids": ";".join(prediction.associated_neighborhood_ids),
        "primary_candidate_id": "" if validated is None else validated.primary_candidate_id,
        "original_sublocus": "" if validated is None else validated.original_sublocus,
        "inferred_sublocus": "" if validated is None else validated.inferred_sublocus,
        "reassigned": "" if validated is None else str(validated.reassigned).lower(),
        "hd_assignment": "" if validated is None else validated.validation.hd_assignment,
        "final_class": "" if validated is None else validated.validation.final_class,
        "validation_status": "" if validated is None else validated.validation.validation_status,
        "included_in_final_results": str(
            validated is not None and validated.included_in_final_results
        ).lower(),
        "final_flags": "" if validated is None else ";".join(validated.final_flags),
    }


def final_fasta_header(
    prediction: AugustusPrediction,
    validated: ValidatedPrediction,
) -> str:
    """Render the externally stable Stage-05 input metadata header."""

    return " ".join((
        prediction.protein_id,
        "source=augustus",
        f"sample={prediction.sample}",
        f"locus={validated.inferred_sublocus}",
        f"original_sublocus={validated.original_sublocus}",
        f"inferred_sublocus={validated.inferred_sublocus}",
        f"reassigned={str(validated.reassigned).lower()}",
        f"contig={prediction.scaffold}",
        f"work_unit_id={prediction.record_key}",
        f"hd_type={validated.validation.hd_assignment}",
        f"strand={prediction.strand}",
        f"gene_id={prediction.gene_id}",
        f"transcript_id={prediction.transcript_id}",
        f"record_key={prediction.record_key}",
        f"candidate_ids={';'.join(prediction.associated_candidate_ids)}",
        f"neighborhood_ids={';'.join(prediction.associated_neighborhood_ids) or '.'}",
    ))


def render_final_fasta(
    predictions: Sequence[AugustusPrediction],
    validations: dict[str, ValidatedPrediction],
    hd_type: str | None = None,
) -> str:
    """Render included proteins, optionally restricted to HD1 or HD2."""

    lines: list[str] = []
    for prediction in sorted(predictions, key=lambda item: item.protein_id):
        validated = validations.get(prediction.prediction_id)
        if validated is None or not validated.included_in_final_results:
            continue
        if hd_type and validated.validation.hd_assignment != hd_type:
            continue
        lines.append(">" + final_fasta_header(prediction, validated))
        lines.extend(
            prediction.protein[index:index + 80]
            for index in range(0, len(prediction.protein), 80)
        )
    return "\n".join(lines) + ("\n" if lines else "")


def render_final_gff(
    predictions: Sequence[AugustusPrediction],
    validations: dict[str, ValidatedPrediction],
) -> str:
    """Render included gene/transcript/CDS structures as deterministic GFF3."""

    lines = ["##gff-version 3"]
    for prediction in sorted(
        predictions, key=lambda item: (item.scaffold, item.gene_start, item.gene_end, item.protein_id)
    ):
        validated = validations.get(prediction.prediction_id)
        if validated is None or not validated.included_in_final_results:
            continue
        attributes = (
            f"hd_type={validated.validation.hd_assignment};"
            f"final_class={validated.validation.final_class};"
            f"original_sublocus={validated.original_sublocus};"
            f"inferred_sublocus={validated.inferred_sublocus};"
            f"reassigned={str(validated.reassigned).lower()};"
            f"candidate_ids={','.join(prediction.associated_candidate_ids)}"
        )
        lines.append(
            f"{prediction.scaffold}\tAUGUSTUS\tgene\t{prediction.gene_start + 1}\t"
            f"{prediction.gene_end}\t.\t{prediction.strand}\t.\t"
            f"ID={prediction.gene_id};{attributes}"
        )
        lines.append(
            f"{prediction.scaffold}\tAUGUSTUS\tmRNA\t{prediction.gene_start + 1}\t"
            f"{prediction.gene_end}\t.\t{prediction.strand}\t.\t"
            f"ID={prediction.transcript_id};Parent={prediction.gene_id};{attributes}"
        )
        for index, (start, end, phase) in enumerate(
            sorted(prediction.cds_parts, key=lambda item: item[0]), 1
        ):
            lines.append(
                f"{prediction.scaffold}\tAUGUSTUS\tCDS\t{start + 1}\t{end}\t.\t"
                f"{prediction.strand}\t{phase}\tID={prediction.transcript_id}.cds{index};"
                f"Parent={prediction.transcript_id}"
            )
    return "\n".join(lines) + "\n"


def _parse_plot_blocks(value: str) -> tuple[tuple[int, int], ...]:
    blocks: list[tuple[int, int]] = []
    for token in filter(None, value.split(",")):
        start, end = token.split("-", 1)
        blocks.append((int(start) - 1, int(end)))
    return tuple(sorted(blocks))


def generate_plots(
    unit: PredictionWorkUnit,
    result: PredictionWorkUnitResult,
    directory: Path,
    output_root: Path | None = None,
) -> list[Path]:
    """Generate one AUGUSTUS-versus-Miniprot PNG per selected neighborhood."""

    validated = _validation_by_prediction(result)
    candidates_by_id = {item["candidate_id"]: item for item in unit.candidates}
    outputs: list[Path] = []
    for neighborhood in unit.neighborhoods:
        candidate_ids = set(neighborhood["candidate_id_set"])
        start = max(0, int(neighborhood["start"]) - PLOT_FLANK_BP)
        end = min(unit.sequence_length, int(neighborhood["end"]) + PLOT_FLANK_BP)
        strands = {
            candidates_by_id[item]["strand"]
            for item in candidate_ids if item in candidates_by_id
        }
        orientation = "reverse" if strands == {"-"} else "genomic"
        loci = {
            candidates_by_id[item]["inferred_sublocus"]
            for item in candidate_ids if item in candidates_by_id
        }
        locus = next(iter(loci)) if len(loci) == 1 else unit.locus
        augustus_features: list[TrackFeature] = []
        for prediction in result.predictions:
            if prediction.gene_start >= end or prediction.gene_end <= start:
                continue
            item = validated.get(prediction.prediction_id)
            highlighted = bool(candidate_ids.intersection(
                prediction.associated_candidate_ids
            ))
            label = (
                item.validation.final_class
                if item is not None else prediction.original_augustus_transcript_id
            )
            if item is None and highlighted:
                reference_types = {
                    "HD1" if "HD1" in row["query_id"] else "HD2"
                    for row in unit.miniprot_alignments
                    if row["candidate_id"] in prediction.associated_candidate_ids
                    and row["selected_for_hints"].lower() == "true"
                    and ("HD1" in row["query_id"] or "HD2" in row["query_id"])
                }
                if len(reference_types) == 1:
                    label += f" [{next(iter(reference_types))}; Miniprot]"
            augustus_features.append(TrackFeature(
                label=label,
                strand=prediction.strand,
                blocks=tuple((part[0], part[1]) for part in prediction.cds_parts),
                highlighted=highlighted,
                identifier=prediction.prediction_id,
                candidate_spans=tuple(sorted(
                    (
                        int(candidates_by_id[candidate_id]["start"]),
                        int(candidates_by_id[candidate_id]["end"]),
                    )
                    for candidate_id in prediction.associated_candidate_ids
                    if candidate_id in candidate_ids
                    and candidate_id in candidates_by_id
                )),
            ))
        alignment_features: list[TrackFeature] = []
        plot_rows = [
            row for row in unit.miniprot_alignments
            if row["selected_for_hints"].lower() == "true"
            and row["candidate_id"] in candidate_ids
        ]
        plot_rows.sort(key=lambda row: (
            -float(row.get("evidence_score") or 0.0),
            int(row.get("rank") or 0),
            row["parent_alignment_id"],
        ))
        # Five per candidate keeps both members of HD pairs visible.
        ranks_per_candidate: dict[str, int] = defaultdict(int)
        for row in plot_rows:
            if ranks_per_candidate[row["candidate_id"]] >= MAX_PLOT_ALIGNMENTS:
                continue
            ranks_per_candidate[row["candidate_id"]] += 1
            blocks = _parse_plot_blocks(row["cds_intervals"])
            if not blocks:
                continue
            alignment_features.append(TrackFeature(
                label=f"{row['query_id']} ({row['parent_alignment_id']})",
                strand=row["strand"],
                blocks=blocks,
                identifier=row["parent_alignment_id"],
                hd_type=("HD1" if "HD1" in row["query_id"] else
                         "HD2" if "HD2" in row["query_id"] else ""),
                identity=(
                    float(row["identity"])
                    if row.get("identity") not in {None, ""} else None
                ),
                query_coverage=(
                    float(row["query_coverage"])
                    if row.get("query_coverage") not in {None, ""} else None
                ),
            ))
        flank_features: list[TrackFeature] = []
        for row in unit.flank_alignments:
            blocks = _parse_plot_blocks(row["cds_intervals"])
            if not blocks:
                continue
            flank_features.append(TrackFeature(
                label=(
                    f"{row['flank_side'][0].upper()}{row['distance_rank']} "
                    f"{row['query_id']}"
                ),
                strand=row["strand"],
                blocks=blocks,
                identifier=row["alignment_id"],
            ))
        filename = (
            f"{safe_identifier(unit.sample)}.{safe_identifier(locus)}."
            f"{safe_identifier(unit.record_key)}."
            f"{safe_identifier(neighborhood['neighborhood_id'])}.png"
        )
        output = ((output_root / safe_identifier(unit.sample) / filename)
                  if output_root else directory / "plots" / filename)
        plot_diagnostic(
            PlotContext(
                sample=unit.sample,
                locus=locus,
                contig=unit.source_record,
                interval_start=start,
                interval_end=end,
                orientation=orientation,
                neighborhood_id=neighborhood["neighborhood_id"],
            ),
            augustus_features,
            alignment_features,
            output,
            repeats=[TrackFeature(label=f"{r['name']} ({r['family']})", strand=r["strand"],
                                  blocks=((r["start"], r["end"]),)) for r in unit.repeats],
            flank_context=flank_features,
        )
        outputs.append(output)
    return outputs


def write_record_outputs(
    root: Path,
    unit: PredictionWorkUnit,
    result: PredictionWorkUnitResult,
    input_signature: str,
    config_hash: str,
    augustus_version: str,
    hmmer_version: str,
) -> list[Path]:
    """Write record audit/final outputs and authoritative resume state."""

    directory = record_dir(root, unit)
    directory.mkdir(parents=True, exist_ok=True)
    validation_by_id = _validation_by_prediction(result)
    prediction_path = directory / "augustus_predictions.tsv"
    validation_path = directory / "protein_validation.tsv"
    hit_path = directory / "hmm_hits.tsv"
    alert_path = directory / "alerts.tsv"
    all_protein_path = directory / "augustus_proteins.faa"
    final_fasta_path = directory / "final_HD_all.faa"
    final_gff_path = directory / "final_HD_genes.gff3"
    atomic_write_tsv(
        prediction_path,
        PREDICTION_COLUMNS,
        [
            prediction_row(item, validation_by_id.get(item.prediction_id))
            for item in result.predictions
        ],
    )
    atomic_write_tsv(
        validation_path,
        VALIDATION_COLUMNS,
        [item.validation.to_row() for item in result.validations],
    )
    atomic_write_tsv(
        hit_path, HMM_HIT_COLUMNS, [asdict(item) for item in result.hmm_hits]
    )
    atomic_write_tsv(alert_path, ALERT_COLUMNS, result.alerts)
    _write_proteins(all_protein_path, result.predictions)
    atomic_write_text(
        final_fasta_path,
        render_final_fasta(result.predictions, validation_by_id),
    )
    atomic_write_text(
        final_gff_path,
        render_final_gff(result.predictions, validation_by_id),
    )
    if result.status == "completed" and not result.plot_paths:
        result.plot_paths = generate_plots(unit, result, directory)
    commands_path = directory / "commands.json"
    atomic_write_json(commands_path, result.commands)
    output_paths = [
        prediction_path, validation_path, hit_path, alert_path,
        all_protein_path, final_fasta_path, final_gff_path, commands_path,
        *result.plot_paths,
    ]
    for optional in (directory / "augustus.raw.gff3", directory / "augustus.stderr.txt",
                     directory / "prediction_receipt.json", unit.input_fasta):
        if optional.is_file():
            output_paths.append(optional)
    outputs = {
        (
            f"plot_{index:03d}" if path in result.plot_paths
            else path.stem
        ): {
            "path": relative_path(path, root),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for index, path in enumerate(output_paths, 1)
        if path.is_file()
    }
    identity = {
        "work_unit_id": unit.record_key,
        "sample": unit.sample,
        "locus": unit.locus,
        "source_fasta": relative_path(unit.source_fasta, root),
        "source_record": unit.source_record,
        "source_record_index": unit.source_record_index,
        "contig_id": unit.source_record,
        "contig_key": unit.record_key,
        "region_type": unit.region_type,
        "sequence_length": unit.sequence_length,
        "sequence_sha256": unit.sequence_sha256,
    }
    assignments = [item.validation.hd_assignment for item in result.validations]
    final = [item for item in result.validations if item.included_in_final_results]
    update_contig_manifest(
        directory.parent / "contig_manifest.json",
        identity,
        STAGE_NAME,
        {
            "status": result.status,
            "completed_at": utc_timestamp(),
            "config_sha256": config_hash,
            "input_signature": input_signature,
            "augustus_version": augustus_version,
            "hmmer_version": hmmer_version,
            "augustus_gene_count": len(result.predictions),
            "augustus_protein_count": len(result.predictions),
            "HD1_count": assignments.count("HD1"),
            "HD2_count": assignments.count("HD2"),
            "HD_unk_count": assignments.count("HD_unk"),
            "no_HD_hit_count": assignments.count("HD_unk"),
            "final_HD1_count": sum(
                item.validation.hd_assignment == "HD1" for item in final
            ),
            "final_HD2_count": sum(
                item.validation.hd_assignment == "HD2" for item in final
            ),
            "final_HD_count": len(final),
            "plots_generated": len(result.plot_paths),
            "outputs": outputs,
            "commands": {str(i): value for i, value in enumerate(result.commands, 1)},
            "error": result.error,
        },
        result.alerts,
    )
    return output_paths


def work_unit_signature(
    unit: PredictionWorkUnit,
    upstream_manifest_hash: str,
    config_hash: str,
    extrinsic_hash: str,
    model_hashes: dict[str, str],
) -> str:
    """Hash every biological and software input needed for safe resume."""

    hints_hash = sha256_file(unit.hints_gff) if unit.hints_gff.is_file() else None
    return configuration_hash({
        "record_key": unit.record_key,
        "sequence_sha256": unit.sequence_sha256,
        "softmask_sha256": hashlib.sha256((unit.masked_sequence or unit.sequence).encode()).hexdigest(),
        "repeat_annotations": unit.repeats,
        "hints_sha256": hints_hash,
        "upstream_manifest_sha256": upstream_manifest_hash,
        "candidate_metadata": unit.candidates,
        "selected_miniprot_alignments": unit.miniprot_alignments,
        "selected_flank_alignments": unit.flank_alignments,
        "neighborhoods": [
            {key: sorted(value) if isinstance(value, set) else value
             for key, value in item.items()}
            for item in unit.neighborhoods
        ],
        "config_sha256": config_hash,
        "extrinsic_config_sha256": extrinsic_hash,
        "hmm_sha256": model_hashes,
    })


def resume_valid(
    manifest_path: Path,
    root: Path,
    input_signature: str,
    config_hash: str,
) -> bool:
    """Verify cached Stage-04 state and every declared output hash."""

    try:
        section = load_contig_manifest(manifest_path)["stages"][STAGE_NAME]
        if section.get("status") not in {
            "completed", "skipped_no_hints", "no_augustus_predictions"
        }:
            return False
        if section.get("input_signature") != input_signature:
            return False
        if section.get("config_sha256") != config_hash:
            return False
        for entry in section.get("outputs", {}).values():
            path = _manifest_path(entry["path"], root)
            if not path.is_file() or sha256_file(path) != entry.get("sha256"):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _concatenate_tsv(
    sources: Sequence[Path], destination: Path, columns: Sequence[str]
) -> None:
    rows: list[dict[str, str]] = []
    for source in sources:
        if source.is_file():
            rows.extend(read_tsv(source, columns))
    atomic_write_tsv(destination, columns, rows)


def aggregate_outputs(
    root: Path, units: dict[str, PredictionWorkUnit]
) -> list[Path]:
    """Aggregate deterministic per-record files, including safely resumed units."""

    paths = PipelinePaths(root)
    record_directories = [record_dir(root, units[key]) for key in sorted(units)]
    prediction_summary = paths.summaries / "augustus_predictions.tsv"
    validation_summary = paths.summaries / "protein_validation.tsv"
    hit_summary = paths.summaries / "hmm_hits.tsv"
    alert_summary = paths.summaries / "prediction_alerts.tsv"
    sample_summary = paths.summaries / "sample_summary.tsv"
    _concatenate_tsv(
        [item / "augustus_predictions.tsv" for item in record_directories],
        prediction_summary,
        PREDICTION_COLUMNS,
    )
    _concatenate_tsv(
        [item / "protein_validation.tsv" for item in record_directories],
        validation_summary,
        VALIDATION_COLUMNS,
    )
    _concatenate_tsv(
        [item / "hmm_hits.tsv" for item in record_directories],
        hit_summary,
        HMM_HIT_COLUMNS,
    )
    _concatenate_tsv(
        [item / "alerts.tsv" for item in record_directories],
        alert_summary,
        ALERT_COLUMNS,
    )
    prediction_rows = read_tsv(prediction_summary, PREDICTION_COLUMNS)
    by_sample: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in prediction_rows:
        by_sample[row["sample"]].append(row)
    samples = sorted({unit.sample for unit in units.values()})
    sample_rows: list[dict[str, Any]] = []
    for sample in samples:
        sample_units = [unit for unit in units.values() if unit.sample == sample]
        rows = by_sample.get(sample, [])
        final_rows = [
            row for row in rows
            if row["included_in_final_results"].lower() == "true"
        ]
        sample_rows.append({
            "sample": sample,
            "contig_count_total": len(sample_units),
            "gene_candidate_count": sum(len(unit.candidates) for unit in sample_units),
            "candidate_neighborhood_count": sum(
                len(unit.neighborhoods) for unit in sample_units
            ),
            "augustus_gene_prediction_count": len(rows),
            "augustus_protein_prediction_count": len(rows),
            "classified_HD1_count": sum(row["hd_assignment"] == "HD1" for row in rows),
            "classified_HD2_count": sum(row["hd_assignment"] == "HD2" for row in rows),
            "classified_HD_unk_count": sum(row["hd_assignment"] == "HD_unk" for row in rows),
            "final_HD1_count": sum(row["hd_assignment"] == "HD1" for row in final_rows),
            "final_HD2_count": sum(row["hd_assignment"] == "HD2" for row in final_rows),
            "final_HD_count_total": len(final_rows),
            "plots_generated": sum(
                int(load_contig_manifest(record_dir(root, unit).parent / "contig_manifest.json")
                    ["stages"][STAGE_NAME].get("plots_generated", 0))
                for unit in sample_units
            ),
        })
    atomic_write_tsv(sample_summary, SAMPLE_SUMMARY_COLUMNS, sample_rows)
    final_all = paths.final / "final_HD_all.faa"
    final_hd1 = paths.final / "final_HD1.faa"
    final_hd2 = paths.final / "final_HD2.faa"
    final_gff = paths.final / "final_HD_genes.gff3"
    fasta_text = "".join(
        (directory / "final_HD_all.faa").read_text(encoding="utf-8")
        for directory in record_directories
        if (directory / "final_HD_all.faa").is_file()
    )
    atomic_write_text(final_all, fasta_text)
    records: list[tuple[str, str, str]] = []
    header = ""
    sequence: list[str] = []
    for raw in fasta_text.splitlines():
        if raw.startswith(">"):
            if header:
                records.append((header, "".join(sequence), _header_value(header, "hd_type")))
            header, sequence = raw[1:], []
        elif header:
            sequence.append(raw.strip())
    if header:
        records.append((header, "".join(sequence), _header_value(header, "hd_type")))
    for hd_type, destination in (("HD1", final_hd1), ("HD2", final_hd2)):
        lines: list[str] = []
        for item_header, item_sequence, item_type in records:
            if item_type != hd_type:
                continue
            lines.append(">" + item_header)
            lines.extend(
                item_sequence[index:index + 80]
                for index in range(0, len(item_sequence), 80)
            )
        atomic_write_text(destination, "\n".join(lines) + ("\n" if lines else ""))
    gff_lines = ["##gff-version 3"]
    for directory in record_directories:
        path = directory / "final_HD_genes.gff3"
        if not path.is_file():
            continue
        gff_lines.extend(
            line for line in path.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")
        )
    atomic_write_text(final_gff, "\n".join(gff_lines) + "\n")
    return [
        prediction_summary, validation_summary, hit_summary, alert_summary,
        sample_summary,
        final_all, final_hd1, final_hd2, final_gff,
    ]


def _header_value(header: str, key: str) -> str:
    for token in header.split()[1:]:
        name, separator, value = token.partition("=")
        if separator and name == key:
            return value
    return ""


def run_stage(config_path: Path, arguments: argparse.Namespace) -> int:
    """Execute Stage 04, plots, aggregation, and provenance."""

    started = utc_timestamp()
    config = load_config(config_path)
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
    upstream_path = Path(config["upstream"]["hints_manifest"])
    upstream = validate_upstream_manifest(
        upstream_path, "03_hints", verify_hashes=True
    )
    units = load_work_units(upstream, upstream_path)
    sys.path.insert(0, str(STAGE_DIR.parent / "00_softmask"))
    from softmask import load_prepared_masks
    masks_path = Path(config["upstream"]["softmask_manifest"])
    masks, repeat_intervals = load_prepared_masks(masks_path)
    for key, unit in list(units.items()):
        source_key = (str(unit.source_fasta.resolve()), unit.source_record_index)
        sequence = masks[source_key]
        if sequence.upper() != unit.sequence:
            raise ValueError(f"Softmask mismatch for {key}")
        units[key] = replace(unit, masked_sequence=sequence, repeats=repeat_intervals[source_key])
    augustus_executable = resolve_executable(
        config["augustus"]["executable"], "augustus"
    )
    hmmer_executable = resolve_executable(
        config["hmmer"]["executable"], "hmmsearch"
    )
    augustus_version = executable_version(augustus_executable)
    hmmer_version = executable_version(hmmer_executable, hmmer=True)
    models = model_configs(config)
    allocation = resolve_cpu_allocation(
        config["execution"]["total_cpus"],
        1,
        config["array"]["workers_per_task"],
        len(units),
    )
    # AUGUSTUS runs single-threaded across records; collected HMMER uses the allocation.
    threads_per_worker = allocation.threads_per_worker
    LOGGER.info(
        "Stage start: records=%d workers=%d threads_per_worker=%d species=%s strand=%s",
        len(units), allocation.maximum_parallel_work_units,
        threads_per_worker, config["augustus"]["species"],
        config["augustus"]["strand"],
    )
    LOGGER.info("AUGUSTUS: %s (%s)", augustus_executable, augustus_version)
    LOGGER.info("HMMER: %s (%s)", hmmer_executable, hmmer_version)
    requested_species = config["augustus"]["species"]
    resolved_species = resolve_installed_species(requested_species)
    augustus_config_root = os.environ.get("AUGUSTUS_CONFIG_PATH")
    if augustus_config_root and not (
        Path(augustus_config_root).expanduser().resolve()
        / "species" / resolved_species
    ).is_dir():
        raise FileNotFoundError(
            "Installed AUGUSTUS species directory is unavailable: "
            f"{resolved_species!r} below {augustus_config_root}"
        )
    if resolved_species != requested_species:
        LOGGER.info(
            "Resolved AUGUSTUS species directory %s -> %s",
            requested_species, resolved_species,
        )
    options = AugustusOptions(
        species=resolved_species,
        strand=config["augustus"]["strand"],
        extrinsic_config=Path(config["augustus"]["extrinsic_config"]),
        alternatives_from_evidence=config["augustus"]["alternatives_from_evidence"],
        softmasking=config["augustus"]["softmasking"],
    )
    if arguments.dry_run:
        for unit in units.values():
            LOGGER.info("DRY RUN %s", shlex.join(build_augustus_command(
                augustus_executable, unit.input_fasta, unit.hints_gff,
                options, use_hints=True,
            )))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    phase = getattr(arguments, "phase", "all")
    if phase in {"all", "prepare", "collect"}:
        write_resolved_config(config, pipeline_paths.resolved_config, STAGE_NAME)
    config_hash = configuration_hash({
        "stage_version": STAGE_VERSION,
        "augustus": config["augustus"],
        "augustus_species_resolved": resolved_species,
        "augustus_executable": str(augustus_executable),
        "augustus_version": augustus_version,
        "hmmsearch_executable": str(hmmer_executable),
        "hmmsearch_version": hmmer_version,
        "hmmer_models": config["hmmer"]["models"],
        "ranking_metric": config["hmmer"]["ranking_metric"],
        "softmask_manifest_sha256": sha256_file(masks_path),
        "plots": config["plots"],
        "implementation": code_hash(STAGE_DIR.parent),
        "final_collection": config["final_collection"],
        "plot_flank_bp": PLOT_FLANK_BP,
        "maximum_plot_alignments": MAX_PLOT_ALIGNMENTS,
    })
    extrinsic_path = Path(config["augustus"]["extrinsic_config"])
    extrinsic_hash = sha256_file(extrinsic_path)
    upstream_hash = sha256_file(upstream_path)
    model_hashes = {key: sha256_file(value.path) for key, value in models.items()}
    signatures = {
        key: work_unit_signature(
            unit, upstream_hash, config_hash, extrinsic_hash, model_hashes
        )
        for key, unit in units.items()
    }
    plan_path = getattr(arguments, "array_plan", None)
    fingerprint = {"signatures": signatures, "array": config["array"]}
    selected = set(units)
    if phase == "all":
        atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), {"stage": STAGE_NAME, "status": "running"})
    if phase != "all":
        if plan_path is None:
            raise ValueError("--array-plan is required")
        if phase == "prepare":
            plan = prepare_plan(plan_path, STAGE_NAME,
                                {k: u.sequence_length for k, u in units.items()},
                                config["array"]["work_units_per_task"], fingerprint)
            atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), {
                "stage": STAGE_NAME, "status": "running", "array_plan": str(plan_path),
            })
            LOGGER.info("Prepared %d array tasks: %s", len(plan["partitions"]), plan_path)
            return 0
        plan = verify_plan(plan_path, STAGE_NAME, units, fingerprint)
        if phase == "worker":
            selected = worker_keys(plan, arguments.array_index)
        else:
            for index in range(len(plan["partitions"])):
                receipt = json.loads(plan_path.with_suffix(f".task_{index}.json").read_text())
                if receipt.get("plan_sha256") != sha256_file(plan_path) or receipt.get("status") != "completed":
                    raise ValueError(f"Array task {index} did not complete this run")
    results: list[PredictionWorkUnitResult] = []
    pending = []
    for key in sorted(selected):
        if phase == "collect":
            results.append(load_prediction_receipt(root, units[key], signatures[key]))
        elif config["execution"]["resume"] and not config["execution"]["overwrite"]:
            try:
                results.append(load_prediction_receipt(root, units[key], signatures[key]))
            except (OSError, ValueError, KeyError):
                pending.append(key)
        else:
            pending.append(key)

    def worker(key: str) -> PredictionWorkUnitResult:
        result = process_work_unit(
            units[key], config, augustus_executable,
        )
        write_prediction_receipt(root, units[key], result, signatures[key])
        return result

    successes, failures = execute_parallel(
        pending,
        worker,
        allocation.maximum_parallel_work_units,
        config["execution"]["fail_fast"],
    )
    results.extend(result for _, result in successes)
    for failure in failures:
        error = f"{type(failure.exception).__name__}: {failure.exception}"
        results.append(PredictionWorkUnitResult(
            failure.item, "failed", error=error
        ))
        LOGGER.error("Failed work unit %s: %s", failure.item, error)
    completed = {item.record_key for item in results}
    for key in sorted(selected - completed):
        results.append(PredictionWorkUnitResult(
            key, "failed", error="Cancelled by fail-fast execution"
        ))
    results.sort(key=lambda item: item.record_key)
    failed = any(r.status == "failed" for r in results)
    if phase == "worker":
        summary = {"samples_processed": len({units[k].sample for k in selected}),
                   "gene_candidates": sum(len(units[k].candidates) for k in selected),
                   "work_units": len(results), "augustus_predictions": sum(len(r.predictions) for r in results),
                   "work_units_resumed": sum(r.reused for r in results),
                   "work_units_failed": sum(r.status == "failed" for r in results)}
        atomic_write_json(plan_path.with_suffix(f".task_{arguments.array_index}.json"), {
            "plan_sha256": sha256_file(plan_path), "status": "failed" if failed else "completed",
            "summary": summary,
        })
        LOGGER.info("Array worker end: %s", summary)
        return 1 if failed else 0
    if failed:
        atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), {
            "stage": STAGE_NAME, "status": "failed", "failed_count": sum(r.status == "failed" for r in results),
        })
        raise RuntimeError("Prediction failed; collection and QC require every worker to succeed")
    atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), {"stage": STAGE_NAME, "status": "running"})
    qc_directory = pipeline_paths.qc / "04_prediction"
    # Persist collection and make every locus figure before starting any HMM.
    predictions = [p for r in results for p in r.predictions]
    primary, contexts = {}, {}
    for result in results:
        unit = units[result.record_key]
        primary.update(associate_predictions(result.predictions, unit.candidates))
        contexts.update({p.prediction_id: unit for p in result.predictions})
        result.plot_paths = generate_plots(unit, result, record_dir(root, unit),
                                          Path(config["plots"]["output_root"]))
    collected_dir = root / "04_prediction" / "collected"
    _write_proteins(collected_dir / "candidate_predictions.faa",
                    [p for p in predictions if p.prediction_id in primary])
    atomic_write_json(collected_dir / "collection.json", {
        "status": "completed", "upstream_sha256": upstream_hash,
        "record_count": len(results), "predictions": len(predictions),
        "candidate_predictions": len(primary),
        "raw_receipts": {k: sha256_file(record_dir(root, u) / "prediction_receipt.json") for k, u in units.items()},
        "plots": [str(p) for r in results for p in r.plot_paths],
    })
    LOGGER.info("All predictions collected and %d locus plots written; starting global HMM QC",
                sum(len(r.plot_paths) for r in results))
    qc_commands = []
    validated, all_hits, qc_alerts = ([], [], [])
    if predictions:
        validated, all_hits, qc_alerts = validate_predictions(
            next(iter(units.values())), predictions, primary, models, hmmer_executable,
            qc_directory, allocation.total_cpus, qc_commands,
            ranking_metric=config["hmmer"]["ranking_metric"], context_by_prediction=contexts,
        )
        validated = apply_final_collection(validated, {p.prediction_id: p for p in predictions}, config["final_collection"])
    candidate_qc_rows = build_candidate_prediction_qc(units, predictions)
    candidate_qc_summary = summarize_candidate_prediction_qc(candidate_qc_rows)
    candidate_qc_path = (
        pipeline_paths.summaries / "candidate_prediction_qc.tsv"
    )
    candidate_qc_summary_path = (
        pipeline_paths.summaries / "candidate_prediction_summary.tsv"
    )
    atomic_write_tsv(
        candidate_qc_path,
        CANDIDATE_PREDICTION_QC_COLUMNS,
        candidate_qc_rows,
    )
    atomic_write_tsv(
        candidate_qc_summary_path,
        CANDIDATE_PREDICTION_SUMMARY_COLUMNS,
        candidate_qc_summary,
    )
    from qc_plots import plot_qc
    qc_paths = plot_qc(
        validated,
        predictions,
        all_hits,
        qc_directory,
        model_thresholds={
            key: models[key].minimum_score
            for key in ("aa_hd1_nterm", "aa_hd2_nterm")
            if key in models and models[key].minimum_score is not None
        },
        candidate_rows=candidate_qc_rows,
    )
    atomic_write_json(qc_directory / "commands.json", qc_commands)
    resumed_count = sum(item.reused for item in results)
    for result in results:
        prediction_ids = {p.prediction_id for p in result.predictions}
        protein_ids = {p.protein_id for p in result.predictions}
        result.validations = [v for v in validated if v.prediction_id in prediction_ids]
        result.hmm_hits = [h for h in all_hits if h.protein_id in protein_ids]
        result.alerts.extend(a for a in qc_alerts if a["record_key"] == result.record_key)
        result.reused = False
    for result in results:
        if not result.reused:
            write_record_outputs(
                root, units[result.record_key], result,
                signatures[result.record_key], config_hash,
                augustus_version, hmmer_version,
            )
    aggregate_paths = aggregate_outputs(root, units)
    aggregate_paths.extend(qc_paths)
    aggregate_paths.extend([
        candidate_qc_path,
        candidate_qc_summary_path,
    ])
    aggregate_paths.extend([collected_dir / "candidate_predictions.faa",
                            collected_dir / "collection.json",
                            qc_directory / "commands.json"])
    # Declare only this run's QC products, not stale files from earlier classes.
    for command in qc_commands:
        domain_table = Path(command["domtblout"])
        aggregate_paths.extend([Path(command["protein_fasta"]), domain_table,
                                domain_table.with_suffix(".stdout.txt"),
                                domain_table.with_suffix(".stderr.txt")])
    aggregate_paths = list(dict.fromkeys(aggregate_paths))
    sections = {
        key: load_contig_manifest(
            record_dir(root, unit).parent / "contig_manifest.json"
        )["stages"][STAGE_NAME]
        for key, unit in units.items()
    }
    summary = {
        "work_units": len(units),
        "work_units_completed": sum(
            section["status"] == "completed" for section in sections.values()
        ),
        "work_units_skipped_no_hints": sum(
            section["status"] == "skipped_no_hints" for section in sections.values()
        ),
        "work_units_no_predictions": sum(
            section["status"] == "no_augustus_predictions" for section in sections.values()
        ),
        "work_units_failed": sum(
            str(section["status"]).startswith("failed") for section in sections.values()
        ),
        "work_units_resumed": resumed_count,
        "augustus_predictions": sum(
            int(section.get("augustus_protein_count", 0)) for section in sections.values()
        ),
        "HD1": sum(int(section.get("HD1_count", 0)) for section in sections.values()),
        "HD2": sum(int(section.get("HD2_count", 0)) for section in sections.values()),
        "HD_unk": sum(int(section.get("HD_unk_count", 0)) for section in sections.values()),
        "final_HD": sum(int(section.get("final_HD_count", 0)) for section in sections.values()),
        "plots_generated": sum(int(section.get("plots_generated", 0)) for section in sections.values()),
        "selected_candidates": len(candidate_qc_rows),
        "candidates_with_augustus_prediction": sum(
            row["recovery_status"] != "no_prediction"
            for row in candidate_qc_rows
        ),
        "candidates_with_protein_hint_support": sum(
            row["recovery_status"] == "prediction_with_protein_support"
            for row in candidate_qc_rows
        ),
        "candidate_predictions_without_protein_hint_support": sum(
            row["recovery_status"] == "prediction_without_protein_support"
            for row in candidate_qc_rows
        ),
        "candidates_without_augustus_prediction": sum(
            row["recovery_status"] == "no_prediction"
            for row in candidate_qc_rows
        ),
    }
    required_files = [{
        "path": relative_path(path, root),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    } for path in aggregate_paths]
    work_entries = [{
        "work_unit_id": key,
        "sample": units[key].sample,
        "locus": units[key].locus,
        "contig_key": key,
        "status": sections[key]["status"],
        "contig_manifest": relative_path(
            record_dir(root, units[key]).parent / "contig_manifest.json", root
        ),
        "error": sections[key].get("error"),
    } for key in sorted(units)]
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
            "stage": "03_hints",
            "manifest_path": relative_path(upstream_path, root),
            "manifest_sha256": upstream_hash,
            "verified": True,
            "hash_verification": True,
        },
        "config": {
            "source_path": str(config_path.resolve()),
            "resolved_path": relative_path(pipeline_paths.resolved_config, root),
            "source_sha256": sha256_file(config_path),
            "resolved_sha256": sha256_file(pipeline_paths.resolved_config),
            "relevant_sha256": config_hash,
        },
        "software": {
            "python": platform.python_version(),
            "git_commit": git_commit(SCRIPT_PATH.parents[3]),
            "augustus_path": str(augustus_executable),
            "augustus_version": augustus_version,
            "augustus_species_requested": requested_species,
            "augustus_species_resolved": resolved_species,
            "hmmsearch_path": str(hmmer_executable),
            "hmmsearch_version": hmmer_version,
        },
        "inputs": {
            "softmask_manifest": {
                "path": str(masks_path), "sha256": sha256_file(masks_path),
            },
            "extrinsic_config": {
                "path": str(extrinsic_path), "sha256": extrinsic_hash,
            },
            "hmm_models": {
                key: {"path": str(models[key].path), "sha256": model_hashes[key],
                      "minimum_score": models[key].minimum_score,
                      "maximum_domain_evalue": models[key].maximum_domain_evalue,
                      "maximum_full_sequence_evalue":
                          models[key].maximum_full_sequence_evalue}
                for key in sorted(models)
            },
        },
        "outputs": {"root": str(root), "required_files": required_files},
        "summary": summary,
        "work_unit_count": len(units),
        "completed_count": summary["work_units_completed"],
        "empty_count": (
            summary["work_units_skipped_no_hints"]
            + summary["work_units_no_predictions"]
        ),
        "failed_count": summary["work_units_failed"],
        "work_units": work_entries,
    }
    atomic_write_json(pipeline_paths.stage_manifest(STAGE_NAME), manifest)
    LOGGER.info("Stage end: %s", summary)
    return 1 if summary["work_units_failed"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stage 04, returning nonzero on setup or work-unit failure."""

    try:
        arguments = parse_cli(argv)
        return run_stage(arguments.config.resolve(), arguments)
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Prediction stage failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
