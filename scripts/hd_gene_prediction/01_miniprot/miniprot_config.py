"""Stage-01 Miniprot defaults, semantic validation, and path resolution."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from hd_gene_prediction.common.config import (
    ConfigurationError,
    load_merged_config,
    resolve_path,
)


# These reproduce the established production invocation.  They are pipeline
# implementation details, not alternative biological modes.
MINIPROT_EXTRA_ARGS: tuple[str, ...] = ("-J", "20", "-k", "5", "-C", "1.5")

# Evidence scores are used for deterministic ordering after the independently
# configurable biological filters have been applied.  Keeping this calibration
# in code prevents two runs from silently using incomparable score scales.
EVIDENCE_SCORE_CONFIG: dict[str, Any] = {
    "aligned_aa_saturation": 150,
    "weights": {
        "identity": 0.30,
        "query_coverage": 0.35,
        "aligned_query_aa": 0.15,
        "relative_alignment_score": 0.20,
    },
    "penalties": {"per_frameshift": 0.10, "per_stop": 0.30},
}


DEFAULT_CONFIG: dict[str, Any] = {
    "inputs": {
        "fasta_globs": [],
        "query_fastas": [],
        "default_sample": None,
        "default_locus": None,
    },
    "pipeline": {"output_root": None},
    "miniprot": {
        "executable": "miniprot",
        "threads": 1,
        "splice_model": 1,
        "maximum_intron_bp": 1000,
        "maximum_secondary_alignments": 50,
        "maximum_output_alignments": 50,
        "minimum_relative_score": 0.8,
        "minimum_query_coverage_for_output": 0.2,
        "frameshift_stop_penalty": 23,
    },
    "alignment_filter": {
        "minimum_identity": 0.25,
        "minimum_query_coverage": 0.2,
        "minimum_aligned_query_aa": 50,
        "maximum_frameshifts": 2,
        "maximum_stop_codons": 0,
        "maximum_intron_bp": 1000,
    },
    "flank_evidence": {
        "enabled": False,
        "query_fasta": None,
        "alignment_filter": {
            "minimum_identity": 0.35,
            "minimum_query_coverage": 0.50,
            "minimum_aligned_query_aa": 50,
            "maximum_frameshifts": 0,
            "maximum_stop_codons": 0,
            "maximum_intron_bp": 1000,
        },
    },
    "cleanup_no_hit_contigs": {"enabled": False},
    "array": {
        "work_units_per_task": 128,
        "max_concurrent_tasks": 4,
        "workers_per_task": 8,
    },
    "execution": {
        "total_cpus": None,
        "fail_fast": False,
        "overwrite": False,
        "resume": True,
    },
    "logging": {"level": "INFO"},
}


def validate_config(config: dict[str, Any], config_path: Path) -> None:
    """Validate Miniprot-stage values and referenced protein FASTAs."""

    if not config["inputs"]["fasta_globs"]:
        raise ConfigurationError("inputs.fasta_globs must contain at least one glob")
    if not config["inputs"]["query_fastas"]:
        raise ConfigurationError("inputs.query_fastas must contain at least one path")
    if not config["pipeline"]["output_root"]:
        raise ConfigurationError("pipeline.output_root is required")
    if not isinstance(config["miniprot"]["executable"], str) or not config[
        "miniprot"
    ]["executable"].strip():
        raise ConfigurationError("miniprot.executable must be nonempty")
    for index, value in enumerate(config["inputs"]["query_fastas"]):
        path = resolve_path(value, config_path)
        if not path.is_file():
            raise ConfigurationError(
                f"inputs.query_fastas[{index}] does not exist: {path}"
            )
    for key in (
        "threads", "maximum_intron_bp", "maximum_secondary_alignments",
        "maximum_output_alignments", "frameshift_stop_penalty",
    ):
        value = config["miniprot"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigurationError(f"miniprot.{key} must be an integer >= 1")
    for key in ("minimum_relative_score", "minimum_query_coverage_for_output"):
        value = config["miniprot"][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"miniprot.{key} must be numeric")
        if not 0 <= float(value) <= 1:
            raise ConfigurationError(f"miniprot.{key} must be between 0 and 1")
    for key in ("minimum_identity", "minimum_query_coverage"):
        value = config["alignment_filter"][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"alignment_filter.{key} must be numeric")
        if not 0 <= float(value) <= 1:
            raise ConfigurationError(f"alignment_filter.{key} must be in [0, 1]")
    for key, minimum in (
        ("minimum_aligned_query_aa", 1),
        ("maximum_frameshifts", 0),
        ("maximum_stop_codons", 0),
        ("maximum_intron_bp", 1),
    ):
        value = config["alignment_filter"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ConfigurationError(
                f"alignment_filter.{key} must be an integer >= {minimum}"
            )
    flank = config["flank_evidence"]
    if not isinstance(flank["enabled"], bool):
        raise ConfigurationError("flank_evidence.enabled must be true or false")
    if flank["enabled"]:
        value = flank["query_fasta"]
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                "flank_evidence.query_fasta is required when enabled"
            )
        path = resolve_path(value, config_path)
        if not path.is_file():
            raise ConfigurationError(
                f"flank_evidence.query_fasta does not exist: {path}"
            )
    for key in ("minimum_identity", "minimum_query_coverage"):
        value = flank["alignment_filter"][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
            raise ConfigurationError(
                f"flank_evidence.alignment_filter.{key} must be numeric in [0, 1]"
            )
    for key, minimum in (
        ("minimum_aligned_query_aa", 1),
        ("maximum_frameshifts", 0),
        ("maximum_stop_codons", 0),
        ("maximum_intron_bp", 1),
    ):
        value = flank["alignment_filter"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ConfigurationError(
                f"flank_evidence.alignment_filter.{key} must be an integer >= {minimum}"
            )
    total_cpus = config["execution"]["total_cpus"]
    if total_cpus is not None and (
        isinstance(total_cpus, bool) or not isinstance(total_cpus, int) or total_cpus < 1
    ):
        raise ConfigurationError("execution.total_cpus must be null or >= 1")
    for key, value in config["array"].items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigurationError(f"array.{key} must be a positive integer")
    if not isinstance(config["cleanup_no_hit_contigs"]["enabled"], bool):
        raise ConfigurationError(
            "cleanup_no_hit_contigs.enabled must be true or false"
        )
    for key in ("fail_fast", "overwrite", "resume"):
        if not isinstance(config["execution"][key], bool):
            raise ConfigurationError(f"execution.{key} must be true or false")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise ConfigurationError(f"Invalid logging.level: {level!r}")


def load_config(path: Path) -> dict[str, Any]:
    """Load and resolve one strict Miniprot stage configuration."""

    resolved = path.expanduser().resolve()
    config = load_merged_config(resolved, DEFAULT_CONFIG, validate_config)
    config["inputs"]["query_fastas"] = [
        str(resolve_path(value, resolved))
        for value in config["inputs"]["query_fastas"]
    ]
    if config["flank_evidence"]["enabled"]:
        config["flank_evidence"]["query_fasta"] = str(
            resolve_path(config["flank_evidence"]["query_fasta"], resolved)
        )
    config["pipeline"]["output_root"] = str(
        resolve_path(config["pipeline"]["output_root"], resolved)
    )
    return config


__all__ = [
    "DEFAULT_CONFIG",
    "EVIDENCE_SCORE_CONFIG",
    "MINIPROT_EXTRA_ARGS",
    "load_config",
    "validate_config",
]
