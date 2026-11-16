"""Strict, stage-specific configuration for MAT reference expansion."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from copy import deepcopy
from typing import Any, Callable, Mapping

from hd_gene_prediction.common.config import (
    ConfigurationError,
    load_yaml,
    resolve_path,
    strict_merge,
)

LOCUS_NAMES = ("mat_Aa", "mat_Ab")
STAGE_DIRECTORIES = {
    "blast": "01_blast",
    "filter_validate": "02_filter_validate",
    "cluster_export": "03_cluster_export",
}
INPUT_DEFAULTS = {"mat_Aa_references": None, "mat_Ab_references": None}
EXECUTION_DEFAULTS = {"total_cpus": None, "resume": True, "overwrite": False}
LOGGING_DEFAULTS = {"level": "INFO"}
PLOT_DEFAULTS = {"score_metric": "bit_score", "formats": ["png"], "dpi": 200}
BASIC_PLOT_DEFAULTS = {"formats": ["png"], "dpi": 200}

BLAST_DEFAULTS: dict[str, Any] = {
    "inputs": INPUT_DEFAULTS,
    "output_root": None,
    "ncbi": {"email": None, "api_key_environment": "NCBI_API_KEY"},
    "blast": {
        "executable": "blastp", "database": "nr", "taxid": 5334,
        "evalue": 10.0, "max_target_sequences": 5000,
        "reuse_existing_retrieval": False,
    },
    "plots": PLOT_DEFAULTS,
    "execution": EXECUTION_DEFAULTS,
    "logging": LOGGING_DEFAULTS,
}

FILTER_VALIDATE_DEFAULTS: dict[str, Any] = {
    "inputs": INPUT_DEFAULTS,
    "upstream": {"manifest": None},
    "output_root": None,
    "filter": {
        locus: {
            "minimum_identity_percent": 80.0,
            "minimum_query_coverage_percent": 90.0,
            "minimum_subject_coverage_percent": 90.0,
            "score_metric": "bit_score", "score_threshold": 100.0,
        }
        for locus in LOCUS_NAMES
    },
    "hmmer": {
        "executable": "hmmsearch", "ranking_metric": "bit_score",
        "full_hd1": {
            "path": None, "minimum_score": 20.0, "maximum_evalue": None,
        },
        "full_hd2": {
            "path": None, "minimum_score": 20.0, "maximum_evalue": None,
        },
        "auxiliary": {
            "enabled": True,
            "aa_hd1_nterm": {
                "path": None, "minimum_score": 21.4, "maximum_evalue": None,
            },
            "aa_hd2_nterm": {
                "path": None, "minimum_score": 32.1, "maximum_evalue": None,
            },
            "homeodomain_directory": None,
        },
    },
    "plots": BASIC_PLOT_DEFAULTS,
    "execution": EXECUTION_DEFAULTS,
    "logging": LOGGING_DEFAULTS,
}

CLUSTER_EXPORT_DEFAULTS: dict[str, Any] = {
    "inputs": INPUT_DEFAULTS,
    "upstream": {"manifest": None},
    "output_root": None,
    "mmseqs": {
        "executable": "mmseqs",
        **{
            locus: {
                "minimum_sequence_identity": 0.80, "coverage": 0.90,
                "coverage_mode": 0, "cluster_mode": 0,
                "evalue": 1.0e-20, "sensitivity": 7.5,
            }
            for locus in LOCUS_NAMES
        },
    },
    "library": {
        "include_hd_only_without_gene_label": False,
        "require_auxiliary_hmm_support": False,
    },
    "plots": BASIC_PLOT_DEFAULTS,
    "execution": EXECUTION_DEFAULTS,
    "logging": LOGGING_DEFAULTS,
}


def _number(value: Any, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be numeric") from exc
    if result < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}")
    return result


def _validate_hmm_threshold(block: dict[str, Any], name: str) -> str:
    """Validate one explicit bit-score or E-value acceptance threshold."""
    has_score = block["minimum_score"] is not None
    has_evalue = block["maximum_evalue"] is not None
    if has_score == has_evalue:
        raise ConfigurationError(
            f"{name} must set exactly one of minimum_score or maximum_evalue"
        )
    if has_score:
        block["minimum_score"] = _number(
            block["minimum_score"], f"{name}.minimum_score"
        )
        return "bit_score"
    block["maximum_evalue"] = _number(
        block["maximum_evalue"], f"{name}.maximum_evalue"
    )
    if block["maximum_evalue"] <= 0:
        raise ConfigurationError(f"{name}.maximum_evalue must be > 0")
    return "evalue"


def _existing_path(value: Any, name: str, config_path: Path, directory: bool = False) -> str:
    if not value:
        raise ConfigurationError(f"{name} is required")
    result = resolve_path(value, config_path)
    valid = result.is_dir() if directory else result.is_file()
    if not valid:
        raise ConfigurationError(f"{name} does not exist: {result}")
    return str(result)


def _validate_common(config: dict[str, Any], config_path: Path) -> None:
    for locus in LOCUS_NAMES:
        key = f"{locus}_references"
        config["inputs"][key] = _existing_path(config["inputs"][key], f"inputs.{key}", config_path)
    if not config["output_root"]:
        raise ConfigurationError("output_root is required")
    config["output_root"] = str(resolve_path(config["output_root"], config_path))
    for key in ("resume", "overwrite"):
        if not isinstance(config["execution"][key], bool):
            raise ConfigurationError(f"execution.{key} must be true or false")
    cpus = config["execution"]["total_cpus"]
    if cpus is not None and (isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1):
        raise ConfigurationError("execution.total_cpus must be null or a positive integer")
    if config["logging"]["level"] not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigurationError("logging.level is invalid")


def _validate_plots(config: dict[str, Any], score_metric: bool = False) -> None:
    plots = config["plots"]
    if score_metric and plots["score_metric"] not in {"bit_score", "evalue"}:
        raise ConfigurationError("plots.score_metric must be bit_score or evalue")
    if not isinstance(plots["formats"], list) or not plots["formats"] or not set(plots["formats"]) <= {"png", "pdf", "svg"}:
        raise ConfigurationError("plots.formats must contain png, pdf, and/or svg")
    if isinstance(plots["dpi"], bool) or not isinstance(plots["dpi"], int) or plots["dpi"] < 72:
        raise ConfigurationError("plots.dpi must be an integer >= 72")


def _validate_upstream(config: dict[str, Any], config_path: Path) -> None:
    config["upstream"]["manifest"] = _existing_path(
        config["upstream"]["manifest"], "upstream.manifest", config_path
    )


def validate_blast_config(config: dict[str, Any], config_path: Path) -> None:
    _validate_common(config, config_path)
    _validate_plots(config, score_metric=True)
    reuse_retrieval = config["blast"]["reuse_existing_retrieval"]
    if not isinstance(reuse_retrieval, bool):
        raise ConfigurationError("blast.reuse_existing_retrieval must be true or false")
    email = config["ncbi"]["email"]
    if not reuse_retrieval and (
        not isinstance(email, str) or "@" not in email or "$" in email
    ):
        raise ConfigurationError("ncbi.email must be a real contact address; set NCBI_EMAIL")
    api_name = config["ncbi"]["api_key_environment"]
    if not isinstance(api_name, str) or not api_name.strip():
        raise ConfigurationError("ncbi.api_key_environment must be nonempty")
    config["_ncbi_api_key_present"] = bool(os.environ.get(api_name))
    for key in ("executable", "database"):
        if not isinstance(config["blast"][key], str) or not config["blast"][key].strip():
            raise ConfigurationError(f"blast.{key} must be nonempty")
    if isinstance(config["blast"]["taxid"], bool) or not isinstance(config["blast"]["taxid"], int) or config["blast"]["taxid"] < 1:
        raise ConfigurationError("blast.taxid must be a positive integer")
    if isinstance(config["blast"]["max_target_sequences"], bool) or not isinstance(config["blast"]["max_target_sequences"], int) or config["blast"]["max_target_sequences"] < 1:
        raise ConfigurationError("blast.max_target_sequences must be a positive integer")
    _number(config["blast"]["evalue"], "blast.evalue")


def validate_filter_config(config: dict[str, Any], config_path: Path) -> None:
    _validate_common(config, config_path)
    _validate_upstream(config, config_path)
    _validate_plots(config)
    for locus in LOCUS_NAMES:
        rules = config["filter"][locus]
        for key in ("minimum_identity_percent", "minimum_query_coverage_percent", "minimum_subject_coverage_percent"):
            value = _number(rules[key], f"filter.{locus}.{key}")
            if value > 100:
                raise ConfigurationError(f"filter.{locus}.{key} must be <= 100")
        if rules["score_metric"] not in {"bit_score", "evalue"}:
            raise ConfigurationError(f"filter.{locus}.score_metric must be bit_score or evalue")
        _number(rules["score_threshold"], f"filter.{locus}.score_threshold")
    hmmer = config["hmmer"]
    if hmmer["ranking_metric"] not in {"bit_score", "evalue"}:
        raise ConfigurationError("hmmer.ranking_metric must be bit_score or evalue")
    full_threshold_metrics: set[str] = set()
    for key in ("full_hd1", "full_hd2"):
        hmmer[key]["path"] = _existing_path(hmmer[key]["path"], f"hmmer.{key}.path", config_path)
        full_threshold_metrics.add(_validate_hmm_threshold(hmmer[key], f"hmmer.{key}"))
    if len(full_threshold_metrics) != 1:
        raise ConfigurationError(
            "hmmer.full_hd1 and hmmer.full_hd2 must use the same threshold metric"
        )
    auxiliary = hmmer["auxiliary"]
    if not isinstance(auxiliary["enabled"], bool):
        raise ConfigurationError("hmmer.auxiliary.enabled must be true or false")
    for key in ("aa_hd1_nterm", "aa_hd2_nterm"):
        auxiliary[key]["path"] = _existing_path(
            auxiliary[key]["path"], f"hmmer.auxiliary.{key}.path", config_path
        )
        _validate_hmm_threshold(auxiliary[key], f"hmmer.auxiliary.{key}")
    auxiliary["homeodomain_directory"] = _existing_path(
        auxiliary["homeodomain_directory"], "hmmer.auxiliary.homeodomain_directory",
        config_path, directory=True,
    )


def validate_cluster_config(config: dict[str, Any], config_path: Path) -> None:
    _validate_common(config, config_path)
    _validate_upstream(config, config_path)
    _validate_plots(config)
    for locus in LOCUS_NAMES:
        rules = config["mmseqs"][locus]
        for key in ("minimum_sequence_identity", "coverage"):
            value = _number(rules[key], f"mmseqs.{locus}.{key}")
            if value > 1:
                raise ConfigurationError(f"mmseqs.{locus}.{key} must be <= 1")
        if rules["coverage_mode"] not in {0, 1, 2, 3, 4, 5}:
            raise ConfigurationError(f"mmseqs.{locus}.coverage_mode must be 0..5")
        if rules["cluster_mode"] not in {0, 1, 2, 3}:
            raise ConfigurationError(f"mmseqs.{locus}.cluster_mode must be 0..3")
        _number(rules["evalue"], f"mmseqs.{locus}.evalue")
        sensitivity = _number(rules["sensitivity"], f"mmseqs.{locus}.sensitivity")
        if not 1 <= sensitivity <= 7.5:
            raise ConfigurationError(f"mmseqs.{locus}.sensitivity must be 1..7.5")
    for key in ("include_hd_only_without_gene_label", "require_auxiliary_hmm_support"):
        if not isinstance(config["library"][key], bool):
            raise ConfigurationError(f"library.{key} must be true or false")


def _overlay(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively overlay a stage mapping on the shared pipeline mapping."""

    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _overlay(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _load_stage_config(
    path: Path,
    defaults: Mapping[str, Any],
    validator: Callable[[dict[str, Any], Path], None],
) -> dict[str, Any]:
    """Merge pipeline.yaml with one strict stage YAML and validate the result."""

    resolved = path.expanduser().resolve()
    stage_values = load_yaml(resolved)
    pipeline_value = stage_values.pop("pipeline_config", None)
    if not isinstance(pipeline_value, str) or not pipeline_value.strip():
        raise ConfigurationError("pipeline_config must name the shared pipeline YAML")
    pipeline_path = resolve_path(pipeline_value, resolved)
    shared_values = load_yaml(pipeline_path)
    config = strict_merge(dict(defaults), _overlay(shared_values, stage_values))
    validator(config, resolved)
    config["_pipeline_config_path"] = str(pipeline_path)
    return config


def load_blast_config(path: Path) -> dict[str, Any]:
    return _load_stage_config(path, BLAST_DEFAULTS, validate_blast_config)


def load_filter_config(path: Path) -> dict[str, Any]:
    return _load_stage_config(path, FILTER_VALIDATE_DEFAULTS, validate_filter_config)


def load_cluster_config(path: Path) -> dict[str, Any]:
    return _load_stage_config(path, CLUSTER_EXPORT_DEFAULTS, validate_cluster_config)


LOADERS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "blast": load_blast_config,
    "filter_validate": load_filter_config,
    "cluster_export": load_cluster_config,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve one reference-expansion stage config")
    parser.add_argument("--stage", choices=tuple(LOADERS), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--print-stage-root", action="store_true")
    parser.add_argument("--print-upstream-manifest", action="store_true")
    args = parser.parse_args(argv)
    config = LOADERS[args.stage](args.config.resolve())
    if args.print_stage_root:
        print(Path(config["output_root"]) / STAGE_DIRECTORIES[args.stage])
    if args.print_upstream_manifest:
        manifest = config.get("upstream", {}).get("manifest")
        if manifest is None:
            raise ConfigurationError(f"Stage {args.stage} has no upstream manifest")
        print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
