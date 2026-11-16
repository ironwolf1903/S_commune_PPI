"""Configuration loading and validation for the homeodomain pipeline.

HMM threshold names live here so parsing, execution, documentation, and tests
share one authoritative vocabulary.  HMMER-internal thresholding and parsed-hit
post-filtering are deliberately represented by different configuration types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only in missing dependency envs
    yaml = None


ANALYSIS_GROUPS = ("AaHD1", "AaHD2", "AbHD1", "AbHD2")
INTERNAL_THRESHOLD_MODES = ("default", "cut_ga", "cut_tc", "cut_nc")
POST_FILTER_MODES = (
    "none",
    "domain_evalue",
    "domain_bitscore",
    "sequence_evalue",
    "sequence_bitscore",
)
CLIPPING_MODES = ("alphafold_disorder", "homeodomain_end", "pre_homeodomain")
EXISTING_OUTPUT_POLICIES = ("archive", "reuse", "error")

# Removed keys are rejected rather than accepted and ignored.  Keeping the
# migration text beside validation prevents obsolete aliases from reappearing.
OBSOLETE_HMMER_KEYS = {
    "filter_mode": "Use per-HMM `post_filter.mode` instead.",
    "seq_evalue": "Use per-HMM `post_filter: {mode: sequence_evalue, value: ...}` instead.",
    "domain_ievalue": "Use per-HMM `post_filter: {mode: domain_evalue, value: ...}` instead.",
    "domain_cevalue": "Use the supported independent-domain `domain_evalue` post-filter instead.",
    "seq_bitscore": "Use per-HMM `post_filter: {mode: sequence_bitscore, value: ...}` instead.",
    "dom_bitscore": "Use per-HMM `post_filter: {mode: domain_bitscore, value: ...}` instead.",
    "evalue_threshold": "Use a precisely named per-HMM `post_filter` instead.",
    "domain_ievalue_threshold": "Use per-HMM `post_filter: {mode: domain_evalue, value: ...}` instead.",
    "report_seq_evalue": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "report_dom_evalue": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "include_seq_evalue": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "include_dom_evalue": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "report_seq_bitscore": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "report_dom_bitscore": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "include_seq_bitscore": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "include_dom_bitscore": "Use per-HMM `internal_threshold.mode` and `post_filter` instead.",
    "database_size": "This low-level HMMER override is no longer exposed by the pipeline.",
    "domain_database_size": "This low-level HMMER override is no longer exposed by the pipeline.",
    "cpu": "Use global `hmmer.cpus` instead.",
    "use_cut_ga": "Use per-HMM `internal_threshold.mode: cut_ga` instead.",
    "use_cut_tc": "Use per-HMM `internal_threshold.mode: cut_tc` instead.",
    "use_cut_nc": "Use per-HMM `internal_threshold.mode: cut_nc` instead.",
    "use_envelope_coordinates": "Selected HD coordinates always use `ali_from/ali_to`; no replacement is needed.",
    "candidate_overlap_fraction": "Use `hd_candidates.overlap_fraction` instead.",
    "extra_args": "Arbitrary HMMER arguments are no longer accepted because they can bypass explicit threshold semantics.",
}


class ConfigError(ValueError):
    """Raised when YAML configuration is invalid or obsolete."""


@dataclass(frozen=True)
class InputConfig:
    name: str
    fasta: Path


@dataclass(frozen=True)
class InternalThresholdConfig:
    """Threshold strategy applied inside ``hmmsearch``."""

    mode: str = "default"


@dataclass(frozen=True)
class PostFilterConfig:
    """Threshold applied by Python after parsing HMMER domain records."""

    mode: str = "none"
    value: float | None = None


@dataclass(frozen=True)
class DomainConfig:
    id: str
    hmm: Path
    source: str = ""
    color: str = "#4C78A8"
    expected_hd_types: tuple[str, ...] = ()
    internal_threshold: InternalThresholdConfig = field(default_factory=InternalThresholdConfig)
    post_filter: PostFilterConfig = field(default_factory=PostFilterConfig)

    @property
    def path(self) -> Path:
        return self.hmm


@dataclass(frozen=True)
class HmmerConfig:
    """True global HMMER execution settings only."""

    executable: str = "hmmsearch"
    cpus: int | None = None
    reuse_existing: bool = True


@dataclass(frozen=True)
class HdCandidatesConfig:
    overlap_fraction: float = 0.5
    fragment_max_sequence_gap: int = 100
    fragment_max_sequence_overlap: int = 20


@dataclass(frozen=True)
class ClippingConfig:
    mode: str = "alphafold_disorder"
    post_hd_residues: int = 0


@dataclass(frozen=True)
class ExecutionConfig:
    existing_output: str = "error"


@dataclass(frozen=True)
class DeepLocConfig:
    enabled: bool = False
    executable: str = "deeploc2"
    model: str = "Fast"
    device: str = "cpu"
    reuse_existing: bool = False
    output_file: Path | None = None


@dataclass(frozen=True)
class MobiDBLiteConfig:
    enabled: bool = False
    executable: str = "mobidb_lite"
    reuse_existing: bool = True
    output_file: Path | None = None
    threads: int = 4
    force: bool = True
    terminal_idr_tolerance: int = 5
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class CNLSMapperConfig:
    enabled: bool = False
    base_url: str = "https://nls-mapper.iab.keio.ac.jp/cgi-bin"
    endpoint: str = "NLS_Mapper_y.cgi"
    cut_off: str = "5.0"
    linker: str = "Entire region"
    request_delay_seconds: float = 8.0
    max_workers: int = 1
    timeout_seconds: float = 60.0
    reuse_existing: bool = True
    max_retries: int = 3
    precomputed_html_dir: Path | None = None
    tls_ca_bundle: str = "system"


@dataclass(frozen=True)
class OutputConfig:
    outdir: Path


@dataclass(frozen=True)
class PlotConfig:
    enabled: bool = False
    dpi: int = 300
    batch_size: int = 35
    label_mode: str = "compact"
    max_label_length: int = 45
    formats: tuple[str, ...] = ("png",)
    colors: dict[str, str] = field(
        default_factory=lambda: {
            "protein_line": "#444444",
            "disorder_region": "#E15759",
            "homeodomain_envelope": "#9ECAE1",
            "homeodomain": "#4C78A8",
            "monopartite_nls": "#D55E00",
            "bipartite_nls": "#CC79A7",
            "clip_position": "#000000",
        }
    )
    show: dict[str, bool] = field(
        default_factory=lambda: {
            "boundaries": True,
            "homeodomain_envelope": True,
            "disorder_regions": True,
            "classical_nls_regions": True,
            "clip_position": True,
        }
    )


@dataclass(frozen=True)
class QCConfig:
    unusually_short_hd: int = 45
    unusually_long_hd: int = 90
    unusually_short_n_terminal: int = 5
    low_hmm_coverage: float = 0.5
    envelope_minus_alignment: int = 25


@dataclass(frozen=True)
class PipelineConfig:
    config_path: Path
    inputs: tuple[InputConfig, ...]
    hmms: tuple[DomainConfig, ...]
    hmm_routing: dict[str, tuple[str, ...]]
    hmmer: HmmerConfig
    hd_candidates: HdCandidatesConfig
    clipping: ClippingConfig
    execution: ExecutionConfig
    deeploc: DeepLocConfig
    mobidb_lite: MobiDBLiteConfig
    cnls_mapper: CNLSMapperConfig
    output: OutputConfig
    plots: PlotConfig
    qc: QCConfig


def load_config(path: str | Path) -> PipelineConfig:
    """Load YAML and validate its complete user-facing schema."""

    if yaml is None:
        raise ConfigError("PyYAML is required to read config files. Install it with `pip install pyyaml`.")
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigError(f"Config file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigError("Config root must be a mapping.")
    if "domains" in raw:
        raise ConfigError(
            "Configuration key `domains` is no longer supported. Define named profiles under "
            "`hmms` and reference their IDs from `hmm_routing`."
        )
    _reject_unknown_keys(
        raw,
        {"paths", "inputs", "hmms", "hmm_routing", "hmmer", "hd_candidates", "clipping", "execution", "deeploc", "mobidb_lite", "cnls_mapper", "output", "plots", "qc"},
        "configuration root",
    )

    paths_raw = raw.get("paths") or {}
    _ensure_mapping(paths_raw, "paths")
    _reject_unknown_keys(paths_raw, {"content_root"}, "paths")
    content_root_raw = paths_raw.get("content_root")
    if content_root_raw is None:
        base_dir = config_path.parent
    else:
        content_root = Path(str(content_root_raw)).expanduser()
        if not content_root.is_absolute():
            content_root = config_path.parent / content_root
        base_dir = content_root.resolve()

    inputs = _parse_inputs(raw.get("inputs"), base_dir)
    hmms = _parse_hmms(raw.get("hmms"), base_dir)
    routing = _parse_hmm_routing(raw.get("hmm_routing"), hmms)
    return PipelineConfig(
        config_path=config_path,
        inputs=tuple(inputs),
        hmms=tuple(hmms),
        hmm_routing=routing,
        hmmer=_parse_hmmer(raw.get("hmmer") or {}),
        hd_candidates=_parse_hd_candidates(raw.get("hd_candidates") or {}),
        clipping=_parse_clipping(raw.get("clipping") or {}),
        execution=_parse_execution(raw.get("execution") or {}),
        deeploc=_parse_deeploc(raw.get("deeploc") or {}, base_dir),
        mobidb_lite=_parse_mobidb_lite(raw.get("mobidb_lite") or {}, base_dir),
        cnls_mapper=_parse_cnls_mapper(raw.get("cnls_mapper") or {}, base_dir),
        output=_parse_output(raw.get("output") or {}, base_dir),
        plots=_parse_plots(raw.get("plots") or {}),
        qc=_parse_qc(raw.get("qc") or {}),
    )


def _parse_inputs(raw_inputs: Any, base_dir: Path) -> list[InputConfig]:
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ConfigError("`inputs` must be a non-empty list.")
    inputs: list[InputConfig] = []
    seen_names: set[str] = set()
    for index, raw in enumerate(raw_inputs, start=1):
        context = f"inputs[{index}]"
        _ensure_mapping(raw, context)
        _reject_unknown_keys(raw, {"name", "fasta"}, context)
        name = _required_str(raw, "name", context)
        if name in seen_names:
            raise ConfigError(f"Duplicate input name: {name}")
        seen_names.add(name)
        inputs.append(InputConfig(name, _resolve_path(_required_str(raw, "fasta", context), base_dir)))
    return inputs


def _parse_hmms(raw_hmms: Any, base_dir: Path) -> list[DomainConfig]:
    if not isinstance(raw_hmms, dict) or not raw_hmms:
        raise ConfigError("`hmms` must be a non-empty mapping of HMM IDs to profile settings.")
    profiles: list[DomainConfig] = []
    for raw_id, raw in raw_hmms.items():
        hmm_id = str(raw_id)
        context = f"hmms.{hmm_id}"
        _ensure_mapping(raw, context)
        _reject_unknown_keys(
            raw,
            {"path", "source", "color", "expected_hd_types", "internal_threshold", "post_filter"},
            context,
        )
        expected = raw.get("expected_hd_types") or []
        if isinstance(expected, str):
            expected = [expected]
        if not isinstance(expected, list):
            raise ConfigError(f"`{context}.expected_hd_types` must be a list when provided.")
        profiles.append(
            DomainConfig(
                id=hmm_id,
                hmm=_resolve_path(_required_str(raw, "path", context), base_dir),
                source=str(raw.get("source", "")),
                color=str(raw.get("color", "#4C78A8")),
                expected_hd_types=tuple(str(value) for value in expected),
                internal_threshold=_parse_internal_threshold(raw.get("internal_threshold") or {}, context),
                post_filter=_parse_post_filter(raw.get("post_filter") or {}, context),
            )
        )
    return profiles


def _parse_internal_threshold(raw: Any, parent: str) -> InternalThresholdConfig:
    context = f"{parent}.internal_threshold"
    _ensure_mapping(raw, context)
    _reject_unknown_keys(raw, {"mode"}, context)
    mode = str(raw.get("mode", "default")).strip().lower()
    if mode not in INTERNAL_THRESHOLD_MODES:
        raise ConfigError(
            f"`{context}.mode` has unknown value `{mode}`; allowed values: "
            f"{', '.join(INTERNAL_THRESHOLD_MODES)}."
        )
    return InternalThresholdConfig(mode)


def _parse_post_filter(raw: Any, parent: str) -> PostFilterConfig:
    context = f"{parent}.post_filter"
    _ensure_mapping(raw, context)
    _reject_unknown_keys(raw, {"mode", "value"}, context)
    mode = str(raw.get("mode", "none")).strip().lower()
    if mode not in POST_FILTER_MODES:
        raise ConfigError(
            f"`{context}.mode` has unknown value `{mode}`; allowed values: "
            f"{', '.join(POST_FILTER_MODES)}."
        )
    if mode == "none":
        if "value" in raw:
            raise ConfigError(f"`{context}.value` must not be specified when mode is `none`.")
        return PostFilterConfig(mode="none", value=None)
    if "value" not in raw or raw.get("value") is None:
        raise ConfigError(f"`{context}.value` is required when mode is `{mode}`.")
    try:
        value = float(raw["value"])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"`{context}.value` must be a number.") from exc
    if not math.isfinite(value):
        raise ConfigError(f"`{context}.value` must be finite.")
    if mode.endswith("evalue") and value < 0:
        raise ConfigError(f"`{context}.value` must be non-negative for E-value filtering.")
    return PostFilterConfig(mode=mode, value=value)


def _parse_hmm_routing(raw: Any, hmms: list[DomainConfig]) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, dict):
        raise ConfigError("`hmm_routing` is required and must map analysis groups to HMM ID lists.")
    known = {profile.id for profile in hmms}
    _reject_unknown_keys(raw, set(ANALYSIS_GROUPS), "hmm_routing")
    routing: dict[str, tuple[str, ...]] = {}
    for group in ANALYSIS_GROUPS:
        values = raw.get(group, [])
        if not isinstance(values, list):
            raise ConfigError(f"`hmm_routing.{group}` must be a list of HMM IDs.")
        ids = tuple(str(value) for value in values)
        undefined = sorted(set(ids) - known)
        if undefined:
            raise ConfigError(f"`hmm_routing.{group}` references undefined HMM(s): {', '.join(undefined)}.")
        if len(ids) != len(set(ids)):
            raise ConfigError(f"`hmm_routing.{group}` contains duplicate HMM IDs.")
        routing[group] = ids
    return routing


def _parse_hmmer(raw: Any) -> HmmerConfig:
    _ensure_mapping(raw, "hmmer")
    for key in raw:
        if key in OBSOLETE_HMMER_KEYS:
            raise ConfigError(f"Configuration key `hmmer.{key}` is no longer supported. {OBSOLETE_HMMER_KEYS[key]}")
    _reject_unknown_keys(raw, {"executable", "cpus", "reuse_existing"}, "hmmer")
    cpus = _slurm_cpu_default() if raw.get("cpus") is None else _coerce_positive_int(raw["cpus"], "hmmer.cpus")
    return HmmerConfig(
        executable=str(raw.get("executable", "hmmsearch")),
        cpus=cpus,
        reuse_existing=bool(raw.get("reuse_existing", True)),
    )


def _parse_hd_candidates(raw: Any) -> HdCandidatesConfig:
    _ensure_mapping(raw, "hd_candidates")
    _reject_unknown_keys(
        raw,
        {
            "overlap_fraction",
            "fragment_max_sequence_gap",
            "fragment_max_sequence_overlap",
        },
        "hd_candidates",
    )
    try:
        fraction = float(raw.get("overlap_fraction", 0.5))
    except (TypeError, ValueError) as exc:
        raise ConfigError("`hd_candidates.overlap_fraction` must be a number.") from exc
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ConfigError("`hd_candidates.overlap_fraction` must be greater than 0 and at most 1.")
    fragment_gap = _coerce_nonnegative_int(
        raw.get("fragment_max_sequence_gap", 100),
        "hd_candidates.fragment_max_sequence_gap",
    )
    fragment_overlap = _coerce_nonnegative_int(
        raw.get("fragment_max_sequence_overlap", 20),
        "hd_candidates.fragment_max_sequence_overlap",
    )
    return HdCandidatesConfig(fraction, fragment_gap, fragment_overlap)


def _parse_clipping(raw: Any) -> ClippingConfig:
    _ensure_mapping(raw, "clipping")
    _reject_unknown_keys(raw, {"mode", "post_hd_residues"}, "clipping")
    mode = str(raw.get("mode", "alphafold_disorder")).strip().lower()
    if mode not in CLIPPING_MODES:
        raise ConfigError(
            f"`clipping.mode` has unknown value `{mode}`; allowed values: "
            f"{', '.join(CLIPPING_MODES)}."
        )
    raw_margin = raw.get("post_hd_residues", 0)
    if isinstance(raw_margin, bool):
        raise ConfigError("`clipping.post_hd_residues` must be a non-negative integer.")
    try:
        margin = int(raw_margin)
    except (TypeError, ValueError) as exc:
        raise ConfigError("`clipping.post_hd_residues` must be a non-negative integer.") from exc
    if margin < 0 or margin != raw_margin:
        raise ConfigError("`clipping.post_hd_residues` must be a non-negative integer.")
    if mode == "pre_homeodomain" and margin != 0:
        raise ConfigError(
            "`clipping.post_hd_residues` must be 0 when `clipping.mode` is "
            "`pre_homeodomain`."
        )
    return ClippingConfig(mode=mode, post_hd_residues=margin)


def _parse_execution(raw: Any) -> ExecutionConfig:
    _ensure_mapping(raw, "execution")
    _reject_unknown_keys(raw, {"existing_output"}, "execution")
    policy = str(raw.get("existing_output", "error")).strip().lower()
    if policy not in EXISTING_OUTPUT_POLICIES:
        raise ConfigError(
            f"`execution.existing_output` has unknown value `{policy}`; allowed values: "
            f"{', '.join(EXISTING_OUTPUT_POLICIES)}."
        )
    return ExecutionConfig(existing_output=policy)


def _parse_deeploc(raw: Any, base_dir: Path) -> DeepLocConfig:
    _ensure_mapping(raw, "deeploc")
    obsolete = {
        "nucleus_probability_threshold": "`deeploc_is_nuclear` now reflects the reported localization label; probability is retained as data.",
        "extra_args": "The pipeline uses DeepLoc's fixed table-only invocation so attention output cannot be enabled accidentally.",
        "plot_attention": "DeepLoc attention is not generated or used by this pipeline.",
        "delete_attention_plots_after_parsing": "DeepLoc attention artifacts are no longer generated, parsed, or deleted.",
        "keep_attention_csvs": "DeepLoc attention CSVs are no longer generated or consumed.",
        "attention_csv_dir": "DeepLoc attention CSVs are no longer consumed.",
        "attention_score_column": "DeepLoc attention scores are no longer part of this pipeline.",
        "attention_threshold": "DeepLoc attention scores are no longer part of this pipeline.",
        "attention_threshold_direction": "DeepLoc attention scores are no longer part of this pipeline.",
        "attention_min_region_length": "DeepLoc attention regions are no longer part of this pipeline.",
    }
    for key in raw:
        if key in obsolete:
            raise ConfigError(f"Configuration key `deeploc.{key}` is no longer supported. {obsolete[key]}")
    _reject_unknown_keys(raw, {"enabled", "executable", "model", "device", "reuse_existing", "output_file"}, "deeploc")
    output_file = raw.get("output_file")
    return DeepLocConfig(
        enabled=bool(raw.get("enabled", False)),
        executable=str(raw.get("executable", "deeploc2")),
        model=str(raw.get("model", "Fast")),
        device=str(raw.get("device", "cpu")),
        reuse_existing=bool(raw.get("reuse_existing", False)),
        output_file=_resolve_path(output_file, base_dir) if output_file else None,
    )


def _parse_mobidb_lite(raw: Any, base_dir: Path) -> MobiDBLiteConfig:
    _ensure_mapping(raw, "mobidb_lite")
    if "format" in raw:
        raise ConfigError(
            "Configuration key `mobidb_lite.format` is no longer supported. The pipeline always requests "
            "MobiDB-lite `mobidb` output because its consensus disorder annotation is required."
        )
    if "terminal_tolerance" in raw:
        raise ConfigError("Configuration key `mobidb_lite.terminal_tolerance` is no longer supported. Use `terminal_idr_tolerance`.")
    _reject_unknown_keys(raw, {"enabled", "executable", "reuse_existing", "output_file", "threads", "force", "terminal_idr_tolerance", "extra_args"}, "mobidb_lite")
    output_file = raw.get("output_file")
    raw_threads = raw.get("threads")
    threads = (_slurm_cpu_default() or 4) if raw_threads is None else _coerce_positive_int(raw_threads, "mobidb_lite.threads")
    extra_args = raw.get("extra_args") or []
    if not isinstance(extra_args, list):
        raise ConfigError("`mobidb_lite.extra_args` must be a list of command-line tokens.")
    return MobiDBLiteConfig(
        enabled=bool(raw.get("enabled", False)),
        executable=str(raw.get("executable", "mobidb_lite")),
        reuse_existing=bool(raw.get("reuse_existing", True)),
        output_file=_resolve_path(output_file, base_dir) if output_file else None,
        threads=threads,
        force=bool(raw.get("force", True)),
        terminal_idr_tolerance=max(0, int(raw.get("terminal_idr_tolerance", 5))),
        extra_args=tuple(str(value) for value in extra_args),
    )


def _parse_cnls_mapper(raw: Any, base_dir: Path) -> CNLSMapperConfig:
    _ensure_mapping(raw, "cnls_mapper")
    _reject_unknown_keys(raw, {"enabled", "base_url", "endpoint", "cut_off", "linker", "request_delay_seconds", "max_workers", "timeout_seconds", "reuse_existing", "max_retries", "precomputed_html_dir", "tls_ca_bundle"}, "cnls_mapper")
    precomputed = raw.get("precomputed_html_dir")
    raw_ca_bundle = str(raw.get("tls_ca_bundle", "system")).strip()
    if not raw_ca_bundle:
        raise ConfigError("`cnls_mapper.tls_ca_bundle` must be `system`, `certifi`, or a CA bundle path.")
    if raw_ca_bundle.lower() in {"system", "certifi"}:
        tls_ca_bundle = raw_ca_bundle.lower()
    else:
        tls_ca_bundle = str(_resolve_path(raw_ca_bundle, base_dir))
    return CNLSMapperConfig(
        enabled=bool(raw.get("enabled", False)),
        base_url=str(raw.get("base_url", "https://nls-mapper.iab.keio.ac.jp/cgi-bin")).rstrip("/"),
        endpoint=str(raw.get("endpoint", "NLS_Mapper_y.cgi")).lstrip("/"),
        cut_off=str(raw.get("cut_off", "5.0")),
        linker=str(raw.get("linker", "Entire region")),
        request_delay_seconds=max(0.0, float(raw.get("request_delay_seconds", 8))),
        max_workers=_coerce_positive_int(raw.get("max_workers", 1), "cnls_mapper.max_workers"),
        timeout_seconds=max(1.0, float(raw.get("timeout_seconds", 60))),
        reuse_existing=bool(raw.get("reuse_existing", True)),
        max_retries=max(1, int(raw.get("max_retries", 3))),
        precomputed_html_dir=_resolve_path(precomputed, base_dir) if precomputed else None,
        tls_ca_bundle=tls_ca_bundle,
    )


def _parse_output(raw: Any, base_dir: Path) -> OutputConfig:
    _ensure_mapping(raw, "output")
    _reject_unknown_keys(raw, {"outdir"}, "output")
    return OutputConfig(_resolve_path(raw.get("outdir", "results/hd_annotation"), base_dir))


def _parse_plots(raw: Any) -> PlotConfig:
    _ensure_mapping(raw, "plots")
    for obsolete in ("split_by_hd_type", "hd_type_patterns"):
        if obsolete in raw:
            raise ConfigError(
                f"Configuration key `plots.{obsolete}` is no longer supported. Sequence plots are always grouped by AaHD1, AaHD2, AbHD1, and AbHD2."
            )
    _reject_unknown_keys(raw, {"enabled", "dpi", "batch_size", "label_mode", "max_label_length", "formats", "colors", "show"}, "plots")
    colors_raw = raw.get("colors") or {}
    show_raw = raw.get("show") or {}
    _ensure_mapping(colors_raw, "plots.colors")
    _ensure_mapping(show_raw, "plots.show")
    valid_colors = {"protein_line", "disorder_region", "homeodomain_envelope", "homeodomain", "monopartite_nls", "bipartite_nls", "clip_position"}
    obsolete_colors = {
        "structured_region",
        "low_complexity_region",
        "nls_region",
        "deeploc_attention_region",
        "classical_nls",
    }
    removed_colors = sorted(set(colors_raw) & obsolete_colors)
    if removed_colors:
        raise ConfigError(
            "Obsolete plotting color key(s): "
            + ", ".join(f"plots.colors.{key}" for key in removed_colors)
            + ". Those features are not drawn by the current grouped sequence plots."
        )
    _reject_unknown_keys(colors_raw, valid_colors, "plots.colors")
    valid_show = {"boundaries", "homeodomain_envelope", "disorder_regions", "classical_nls_regions", "clip_position"}
    obsolete_show = {"evalue", "nls_regions", "deeploc_attention_regions", "low_complexity_regions"}
    removed_show = sorted(set(show_raw) & obsolete_show)
    if removed_show:
        raise ConfigError(
            "Obsolete plotting visibility key(s): "
            + ", ".join(f"plots.show.{key}" for key in removed_show)
            + ". These annotations are no longer drawn by this pipeline."
        )
    _reject_unknown_keys(show_raw, valid_show, "plots.show")
    colors = PlotConfig().colors
    colors.update({str(key): str(value) for key, value in colors_raw.items()})
    show = PlotConfig().show
    show.update({str(key): bool(value) for key, value in show_raw.items()})
    label_mode = str(raw.get("label_mode", "compact")).lower()
    if label_mode not in {"compact", "full"}:
        raise ConfigError("`plots.label_mode` must be either `compact` or `full`.")
    return PlotConfig(
        enabled=bool(raw.get("enabled", False)),
        dpi=int(raw.get("dpi", 300)),
        batch_size=max(1, int(raw.get("batch_size", 35))),
        label_mode=label_mode,
        max_label_length=max(8, int(raw.get("max_label_length", 45))),
        formats=_parse_plot_formats(raw.get("formats", ["png"])),
        colors=colors,
        show=show,
    )


def _parse_qc(raw: Any) -> QCConfig:
    _ensure_mapping(raw, "qc")
    allowed = {"unusually_short_hd", "unusually_long_hd", "unusually_short_n_terminal", "low_hmm_coverage", "envelope_minus_alignment"}
    _reject_unknown_keys(raw, allowed, "qc")
    return QCConfig(
        unusually_short_hd=int(raw.get("unusually_short_hd", 45)),
        unusually_long_hd=int(raw.get("unusually_long_hd", 90)),
        unusually_short_n_terminal=int(raw.get("unusually_short_n_terminal", 5)),
        low_hmm_coverage=float(raw.get("low_hmm_coverage", 0.5)),
        envelope_minus_alignment=int(raw.get("envelope_minus_alignment", 25)),
    )


def _required_str(raw: dict[str, Any], key: str, context: str) -> str:
    value = raw.get(key)
    if value is None or str(value).strip() == "":
        raise ConfigError(f"`{context}.{key}` is required.")
    return str(value)


def _ensure_mapping(value: Any, context: str) -> None:
    if not isinstance(value, dict):
        raise ConfigError(f"`{context}` must be a mapping.")


def _reject_unknown_keys(raw: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(str(key) for key in raw if str(key) not in allowed)
    if unknown:
        raise ConfigError(f"Unknown configuration key(s) in `{context}`: {', '.join(unknown)}.")


def _coerce_positive_int(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"`{context}` must be a positive integer or null.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"`{context}` must be a positive integer or null.") from exc
    if parsed <= 0:
        raise ConfigError(f"`{context}` must be a positive integer or null.")
    return parsed


def _coerce_nonnegative_int(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"`{context}` must be a non-negative integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"`{context}` must be a non-negative integer.") from exc
    if parsed < 0 or parsed != value:
        raise ConfigError(f"`{context}` must be a non-negative integer.")
    return parsed


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _slurm_cpu_default() -> int | None:
    raw = os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _parse_plot_formats(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ("png",)
    values = [raw] if isinstance(raw, str) else raw
    if not isinstance(values, list):
        raise ConfigError('`plots.formats` must be a list such as ["png"] or ["png", "pdf"].')
    cleaned: list[str] = []
    for value in values:
        fmt = str(value).lower().lstrip(".").strip()
        if fmt not in {"png", "pdf", "svg"}:
            raise ConfigError(f"Unsupported plot format: {fmt}")
        if fmt not in cleaned:
            cleaned.append(fmt)
    return tuple(cleaned or ["png"])
