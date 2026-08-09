"""Configuration loading and validation for the homeodomain pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only in missing dependency envs
    yaml = None


class ConfigError(ValueError):
    """Raised when the YAML configuration is missing required values."""


@dataclass(frozen=True)
class InputConfig:
    name: str
    fasta: Path


@dataclass(frozen=True)
class DomainConfig:
    id: str
    hmm: Path
    source: str = ""
    color: str = "#4C78A8"


@dataclass(frozen=True, init=False)
class HmmerConfig:
    executable: str = "hmmsearch"
    filter_mode: str = "evalue"
    seq_evalue: float | None = None
    domain_ievalue: float | None = None
    domain_cevalue: float | None = None
    seq_bitscore: float | None = None
    dom_bitscore: float | None = None
    report_seq_evalue: float | None = None
    report_dom_evalue: float | None = None
    include_seq_evalue: float | None = None
    include_dom_evalue: float | None = None
    report_seq_bitscore: float | None = None
    report_dom_bitscore: float | None = None
    include_seq_bitscore: float | None = None
    include_dom_bitscore: float | None = None
    database_size: float | None = None
    domain_database_size: float | None = None
    cpu: int | None = None
    use_cut_ga: bool = False
    use_cut_tc: bool = False
    use_cut_nc: bool = False
    use_envelope_coordinates: bool = True
    extra_args: tuple[str, ...] = ()

    def __init__(
        self,
        executable: str = "hmmsearch",
        filter_mode: str = "evalue",
        seq_evalue: float | None = None,
        domain_ievalue: float | None = None,
        domain_cevalue: float | None = None,
        seq_bitscore: float | None = None,
        dom_bitscore: float | None = None,
        report_seq_evalue: float | None = None,
        report_dom_evalue: float | None = None,
        include_seq_evalue: float | None = None,
        include_dom_evalue: float | None = None,
        report_seq_bitscore: float | None = None,
        report_dom_bitscore: float | None = None,
        include_seq_bitscore: float | None = None,
        include_dom_bitscore: float | None = None,
        database_size: float | None = None,
        domain_database_size: float | None = None,
        cpu: int | None = None,
        use_cut_ga: bool = False,
        use_cut_tc: bool = False,
        use_cut_nc: bool = False,
        use_envelope_coordinates: bool = True,
        extra_args: tuple[str, ...] = (),
        evalue_threshold: float | None = None,
        domain_ievalue_threshold: float | None = None,
    ) -> None:
        if evalue_threshold is not None:
            seq_evalue = evalue_threshold
        if domain_ievalue_threshold is not None:
            domain_ievalue = domain_ievalue_threshold
        object.__setattr__(self, "executable", executable)
        object.__setattr__(self, "filter_mode", filter_mode)
        object.__setattr__(self, "seq_evalue", seq_evalue)
        object.__setattr__(self, "domain_ievalue", domain_ievalue)
        object.__setattr__(self, "domain_cevalue", domain_cevalue)
        object.__setattr__(self, "seq_bitscore", seq_bitscore)
        object.__setattr__(self, "dom_bitscore", dom_bitscore)
        object.__setattr__(self, "report_seq_evalue", report_seq_evalue)
        object.__setattr__(self, "report_dom_evalue", report_dom_evalue)
        object.__setattr__(self, "include_seq_evalue", include_seq_evalue)
        object.__setattr__(self, "include_dom_evalue", include_dom_evalue)
        object.__setattr__(self, "report_seq_bitscore", report_seq_bitscore)
        object.__setattr__(self, "report_dom_bitscore", report_dom_bitscore)
        object.__setattr__(self, "include_seq_bitscore", include_seq_bitscore)
        object.__setattr__(self, "include_dom_bitscore", include_dom_bitscore)
        object.__setattr__(self, "database_size", database_size)
        object.__setattr__(self, "domain_database_size", domain_database_size)
        object.__setattr__(self, "cpu", cpu)
        object.__setattr__(self, "use_cut_ga", use_cut_ga)
        object.__setattr__(self, "use_cut_tc", use_cut_tc)
        object.__setattr__(self, "use_cut_nc", use_cut_nc)
        object.__setattr__(self, "use_envelope_coordinates", use_envelope_coordinates)
        object.__setattr__(self, "extra_args", tuple(extra_args or ()))

    @property
    def evalue_threshold(self) -> float | None:
        """Backward-compatible alias for hmmer.seq_evalue."""

        return self.seq_evalue

    @property
    def domain_ievalue_threshold(self) -> float | None:
        """Backward-compatible alias for hmmer.domain_ievalue."""

        return self.domain_ievalue


@dataclass(frozen=True)
class DeepLocConfig:
    enabled: bool = False
    executable: str = "deeploc2"
    model: str = "Fast"
    device: str = "cpu"
    reuse_existing: bool = False
    plot_attention: bool = False
    delete_attention_plots_after_parsing: bool = False
    keep_attention_csvs: bool = True
    nucleus_probability_threshold: float = 0.5
    extra_args: tuple[str, ...] = ()
    output_file: Path | None = None
    attention_csv_dir: Path | None = None
    attention_score_column: str = "Alpha"
    attention_threshold: float = 0.01
    attention_threshold_direction: str = "below"
    attention_min_region_length: int = 2


@dataclass(frozen=True)
class MobiDBLiteConfig:
    enabled: bool = False
    executable: str = "mobidb_lite"
    reuse_existing: bool = True
    output_file: Path | None = None
    threads: int = 4
    force: bool = True
    format: str = "mobidb"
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
    timeout_seconds: float = 60.0
    reuse_existing: bool = True
    max_retries: int = 3


@dataclass(frozen=True)
class OutputConfig:
    outdir: Path


@dataclass(frozen=True)
class PlotConfig:
    enabled: bool = True
    dpi: int = 300
    batch_size: int = 35
    split_by_hd_type: bool = False
    label_mode: str = "compact"
    max_label_length: int = 45
    formats: tuple[str, ...] = ("png",)
    hd_type_patterns: dict[str, str] = field(default_factory=dict)
    colors: dict[str, str] = field(
        default_factory=lambda: {
            "protein_line": "#444444",
            "structured_region": "#444444",
            "disorder_region": "#E15759",
            "low_complexity_region": "#59A14F",
            "nls_region": "#F2CF5B",
            "deeploc_attention_region": "#F2CF5B",
            "classical_nls": "#D62728",
        }
    )
    show: dict[str, bool] = field(
        default_factory=lambda: {
            "boundaries": True,
            "evalue": True,
            "nls_regions": True,
            "deeploc_attention_regions": True,
            "classical_nls_regions": True,
            "disorder_regions": True,
            "low_complexity_regions": True,
        }
    )


@dataclass(frozen=True)
class QCConfig:
    unusually_short_hd: int = 45
    unusually_long_hd: int = 90
    unusually_short_n_terminal: int = 5


@dataclass(frozen=True)
class PipelineConfig:
    config_path: Path
    inputs: tuple[InputConfig, ...]
    domains: tuple[DomainConfig, ...]
    hmmer: HmmerConfig
    deeploc: DeepLocConfig
    mobidb_lite: MobiDBLiteConfig
    cnls_mapper: CNLSMapperConfig
    output: OutputConfig
    plots: PlotConfig
    qc: QCConfig


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a pipeline YAML configuration."""

    if yaml is None:
        raise ConfigError(
            "PyYAML is required to read config files. Install it with `pip install pyyaml`."
        )

    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigError(f"Config file does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ConfigError("Config root must be a mapping.")

    paths_raw = raw.get("paths") or {}
    if not isinstance(paths_raw, dict):
        raise ConfigError("`paths` must be a mapping.")

    content_root_raw = paths_raw.get("content_root")

    if content_root_raw is not None:
        content_root = Path(str(content_root_raw)).expanduser()
        if not content_root.is_absolute():
            content_root = config_path.parent / content_root
        base_dir = content_root.resolve()
    else:
        base_dir = config_path.parent

    inputs = _parse_inputs(raw.get("inputs"), base_dir)
    domains = _parse_domains(raw.get("domains"), base_dir)
    hmmer = _parse_hmmer(raw.get("hmmer") or {})
    deeploc = _parse_deeploc(raw.get("deeploc") or {}, base_dir)
    mobidb_lite = _parse_mobidb_lite(raw.get("mobidb_lite") or {}, base_dir)
    cnls_mapper = _parse_cnls_mapper(raw.get("cnls_mapper") or {})
    output = _parse_output(raw.get("output") or {}, base_dir)
    plots = _parse_plots(raw.get("plots") or {})
    qc = _parse_qc(raw.get("qc") or {})

    return PipelineConfig(
        config_path=config_path,
        inputs=tuple(inputs),
        domains=tuple(domains),
        hmmer=hmmer,
        deeploc=deeploc,
        mobidb_lite=mobidb_lite,
        cnls_mapper=cnls_mapper,
        output=output,
        plots=plots,
        qc=qc,
    )


def _parse_inputs(raw_inputs: Any, base_dir: Path) -> list[InputConfig]:
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ConfigError("`inputs` must be a non-empty list.")

    inputs: list[InputConfig] = []
    seen_names: set[str] = set()
    for idx, raw in enumerate(raw_inputs, start=1):
        if not isinstance(raw, dict):
            raise ConfigError(f"`inputs[{idx}]` must be a mapping.")
        name = _required_str(raw, "name", f"inputs[{idx}]")
        if name in seen_names:
            raise ConfigError(f"Duplicate input name: {name}")
        seen_names.add(name)
        fasta = _resolve_path(_required_str(raw, "fasta", f"inputs[{idx}]"), base_dir)
        inputs.append(InputConfig(name=name, fasta=fasta))
    return inputs


def _parse_domains(raw_domains: Any, base_dir: Path) -> list[DomainConfig]:
    if not isinstance(raw_domains, list) or not raw_domains:
        raise ConfigError("`domains` must be a non-empty list.")

    domains: list[DomainConfig] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_domains, start=1):
        if not isinstance(raw, dict):
            raise ConfigError(f"`domains[{idx}]` must be a mapping.")
        domain_id = _required_str(raw, "id", f"domains[{idx}]")
        if domain_id in seen_ids:
            raise ConfigError(f"Duplicate domain id: {domain_id}")
        seen_ids.add(domain_id)
        domains.append(
            DomainConfig(
                id=domain_id,
                hmm=_resolve_path(_required_str(raw, "hmm", f"domains[{idx}]"), base_dir),
                source=str(raw.get("source", "")),
                color=str(raw.get("color", "#4C78A8")),
            )
        )
    return domains


def _parse_hmmer(raw: dict[str, Any]) -> HmmerConfig:
    _ensure_mapping(raw, "hmmer")
    filter_mode = str(raw.get("filter_mode", "evalue")).strip().lower()
    if filter_mode not in {"evalue", "bitscore", "none"}:
        raise ConfigError("`hmmer.filter_mode` must be one of: evalue, bitscore, none.")

    raw_seq_evalue = _optional_float(raw, "seq_evalue", default=None)
    raw_domain_ievalue = _optional_float(raw, "domain_ievalue", default=None)
    raw_domain_cevalue = _optional_float(raw, "domain_cevalue", default=None)
    raw_legacy_seq_evalue = _optional_float(raw, "evalue_threshold", default=None)
    raw_legacy_domain_ievalue = _optional_float(raw, "domain_ievalue_threshold", default=None)
    raw_seq_bitscore = _optional_float(raw, "seq_bitscore", default=None)
    raw_dom_bitscore = _optional_float(raw, "dom_bitscore", default=None)

    _validate_nonnegative_threshold(raw_seq_evalue, "hmmer.seq_evalue")
    _validate_nonnegative_threshold(raw_domain_ievalue, "hmmer.domain_ievalue")
    _validate_nonnegative_threshold(raw_domain_cevalue, "hmmer.domain_cevalue")
    _validate_nonnegative_threshold(raw_legacy_seq_evalue, "hmmer.evalue_threshold")
    _validate_nonnegative_threshold(raw_legacy_domain_ievalue, "hmmer.domain_ievalue_threshold")
    _validate_finite_threshold(raw_seq_bitscore, "hmmer.seq_bitscore")
    _validate_finite_threshold(raw_dom_bitscore, "hmmer.dom_bitscore")

    if filter_mode == "evalue":
        if "seq_evalue" in raw:
            seq_evalue = raw_seq_evalue
        elif "evalue_threshold" in raw:
            seq_evalue = raw_legacy_seq_evalue
        else:
            seq_evalue = 1e-5

        if "domain_ievalue" in raw:
            domain_ievalue = raw_domain_ievalue
        elif "domain_ievalue_threshold" in raw:
            domain_ievalue = raw_legacy_domain_ievalue
        else:
            domain_ievalue = 1e-5

        domain_cevalue = raw_domain_cevalue
        seq_bitscore = None
        dom_bitscore = None
    elif filter_mode == "bitscore":
        seq_evalue = None
        domain_ievalue = None
        domain_cevalue = None
        seq_bitscore = raw_seq_bitscore
        dom_bitscore = raw_dom_bitscore
    else:
        seq_evalue = None
        domain_ievalue = None
        domain_cevalue = None
        seq_bitscore = None
        dom_bitscore = None

    if filter_mode == "evalue" and all(
        value is None for value in (seq_evalue, domain_ievalue, domain_cevalue)
    ):
        raise ConfigError(
            "`hmmer.filter_mode: evalue` requires at least one of "
            "`hmmer.seq_evalue`, `hmmer.domain_ievalue`, or `hmmer.domain_cevalue`."
        )
    if filter_mode == "bitscore" and all(value is None for value in (seq_bitscore, dom_bitscore)):
        raise ConfigError(
            "`hmmer.filter_mode: bitscore` requires at least one of "
            "`hmmer.seq_bitscore` or `hmmer.dom_bitscore`."
        )

    report_seq_evalue = _optional_float(raw, "report_seq_evalue", default=None)
    report_dom_evalue = _optional_float(raw, "report_dom_evalue", default=None)
    include_seq_evalue = _optional_float(raw, "include_seq_evalue", default=None)
    include_dom_evalue = _optional_float(raw, "include_dom_evalue", default=None)
    report_seq_bitscore = _optional_float(raw, "report_seq_bitscore", default=None)
    report_dom_bitscore = _optional_float(raw, "report_dom_bitscore", default=None)
    include_seq_bitscore = _optional_float(raw, "include_seq_bitscore", default=None)
    include_dom_bitscore = _optional_float(raw, "include_dom_bitscore", default=None)
    database_size = _optional_float(raw, "database_size", default=None)
    domain_database_size = _optional_float(raw, "domain_database_size", default=None)
    cpu = _optional_int(raw, "cpu", default=None)

    for key, value in (
        ("report_seq_evalue", report_seq_evalue),
        ("report_dom_evalue", report_dom_evalue),
        ("include_seq_evalue", include_seq_evalue),
        ("include_dom_evalue", include_dom_evalue),
        ("database_size", database_size),
        ("domain_database_size", domain_database_size),
    ):
        _validate_nonnegative_threshold(value, f"hmmer.{key}")
    for key, value in (
        ("report_seq_bitscore", report_seq_bitscore),
        ("report_dom_bitscore", report_dom_bitscore),
        ("include_seq_bitscore", include_seq_bitscore),
        ("include_dom_bitscore", include_dom_bitscore),
    ):
        _validate_finite_threshold(value, f"hmmer.{key}")
    if cpu is not None and cpu <= 0:
        raise ConfigError("`hmmer.cpu` must be a positive integer or null.")

    use_cut_ga = bool(raw.get("use_cut_ga", False))
    use_cut_tc = bool(raw.get("use_cut_tc", False))
    use_cut_nc = bool(raw.get("use_cut_nc", False))
    active_cutoffs = [use_cut_ga, use_cut_tc, use_cut_nc]
    if sum(active_cutoffs) > 1:
        raise ConfigError("Only one of `hmmer.use_cut_ga`, `hmmer.use_cut_tc`, or `hmmer.use_cut_nc` may be true.")
    manual_threshold_keys = (
        "report_seq_evalue",
        "report_dom_evalue",
        "include_seq_evalue",
        "include_dom_evalue",
        "report_seq_bitscore",
        "report_dom_bitscore",
        "include_seq_bitscore",
        "include_dom_bitscore",
    )
    has_explicit_report_or_include_threshold = any(
        _has_config_value(raw, key) for key in manual_threshold_keys
    )
    if any(active_cutoffs) and has_explicit_report_or_include_threshold:
        raise ConfigError(
            "HMMER GA/TC/NC cutoffs cannot be combined with explicit report/include "
            "threshold flags. Remove the `hmmer.report_*` and `hmmer.include_*` "
            "threshold settings, or disable the cutoff option."
        )

    if not any(active_cutoffs) and not has_explicit_report_or_include_threshold:
        if filter_mode == "evalue":
            if report_seq_evalue is None and seq_evalue is not None:
                report_seq_evalue = seq_evalue
            if report_dom_evalue is None and domain_cevalue is not None:
                report_dom_evalue = domain_cevalue
            if include_dom_evalue is None and domain_ievalue is not None:
                include_dom_evalue = domain_ievalue
        elif filter_mode == "bitscore":
            if report_seq_bitscore is None and seq_bitscore is not None:
                report_seq_bitscore = seq_bitscore
            if report_dom_bitscore is None and dom_bitscore is not None:
                report_dom_bitscore = dom_bitscore

    return HmmerConfig(
        executable=str(raw.get("executable", "hmmsearch")),
        filter_mode=filter_mode,
        seq_evalue=seq_evalue,
        domain_ievalue=domain_ievalue,
        domain_cevalue=domain_cevalue,
        seq_bitscore=seq_bitscore,
        dom_bitscore=dom_bitscore,
        report_seq_evalue=report_seq_evalue,
        report_dom_evalue=report_dom_evalue,
        include_seq_evalue=include_seq_evalue,
        include_dom_evalue=include_dom_evalue,
        report_seq_bitscore=report_seq_bitscore,
        report_dom_bitscore=report_dom_bitscore,
        include_seq_bitscore=include_seq_bitscore,
        include_dom_bitscore=include_dom_bitscore,
        database_size=database_size,
        domain_database_size=domain_database_size,
        cpu=cpu,
        use_cut_ga=use_cut_ga,
        use_cut_tc=use_cut_tc,
        use_cut_nc=use_cut_nc,
        use_envelope_coordinates=bool(raw.get("use_envelope_coordinates", True)),
        extra_args=_parse_hmmer_extra_args(raw.get("extra_args", [])),
    )


def _parse_deeploc(raw: dict[str, Any], base_dir: Path) -> DeepLocConfig:
    _ensure_mapping(raw, "deeploc")
    output_file = raw.get("output_file")
    attention_csv_dir = raw.get("attention_csv_dir")
    direction = str(raw.get("attention_threshold_direction", "below")).lower()
    if direction not in {"below", "above"}:
        raise ConfigError("`deeploc.attention_threshold_direction` must be either `below` or `above`.")
    return DeepLocConfig(
        enabled=bool(raw.get("enabled", False)),
        executable=str(raw.get("executable", "deeploc2")),
        model=str(raw.get("model", "Fast")),
        device=str(raw.get("device", "cpu")),
        reuse_existing=bool(raw.get("reuse_existing", False)),
        plot_attention=bool(raw.get("plot_attention", False)),
        delete_attention_plots_after_parsing=bool(raw.get("delete_attention_plots_after_parsing", False)),
        keep_attention_csvs=bool(raw.get("keep_attention_csvs", True)),
        nucleus_probability_threshold=float(raw.get("nucleus_probability_threshold", 0.5)),
        extra_args=tuple(str(arg) for arg in raw.get("extra_args", []) or []),
        output_file=_resolve_path(output_file, base_dir) if output_file else None,
        attention_csv_dir=_resolve_path(attention_csv_dir, base_dir) if attention_csv_dir else None,
        attention_score_column=str(raw.get("attention_score_column", "Alpha")),
        attention_threshold=float(raw.get("attention_threshold", 0.01)),
        attention_threshold_direction=direction,
        attention_min_region_length=max(1, int(raw.get("attention_min_region_length", 2))),
    )


def _parse_mobidb_lite(raw: dict[str, Any], base_dir: Path) -> MobiDBLiteConfig:
    _ensure_mapping(raw, "mobidb_lite")
    output_file = raw.get("output_file")
    return MobiDBLiteConfig(
        enabled=bool(raw.get("enabled", False)),
        executable=str(raw.get("executable", "mobidb_lite")),
        reuse_existing=bool(raw.get("reuse_existing", True)),
        output_file=_resolve_path(output_file, base_dir) if output_file else None,
        threads=max(1, int(raw.get("threads", 4))),
        force=bool(raw.get("force", True)),
        format=str(raw.get("format", "mobidb")),
        terminal_idr_tolerance=max(0, int(raw.get("terminal_idr_tolerance", raw.get("terminal_tolerance", 5)))),
        extra_args=tuple(str(arg) for arg in raw.get("extra_args", []) or []),
    )


def _parse_cnls_mapper(raw: dict[str, Any]) -> CNLSMapperConfig:
    _ensure_mapping(raw, "cnls_mapper")
    return CNLSMapperConfig(
        enabled=bool(raw.get("enabled", False)),
        base_url=str(raw.get("base_url", "https://nls-mapper.iab.keio.ac.jp/cgi-bin")).rstrip("/"),
        endpoint=str(raw.get("endpoint", "NLS_Mapper_y.cgi")).lstrip("/"),
        cut_off=str(raw.get("cut_off", "5.0")),
        linker=str(raw.get("linker", "Entire region")),
        request_delay_seconds=max(0.0, float(raw.get("request_delay_seconds", 8))),
        timeout_seconds=max(1.0, float(raw.get("timeout_seconds", 60))),
        reuse_existing=bool(raw.get("reuse_existing", True)),
        max_retries=max(1, int(raw.get("max_retries", 3))),
    )


def _parse_output(raw: dict[str, Any], base_dir: Path) -> OutputConfig:
    _ensure_mapping(raw, "output")
    outdir = raw.get("outdir", "results/hd_pipeline")
    return OutputConfig(outdir=_resolve_path(outdir, base_dir))


def _parse_plots(raw: dict[str, Any]) -> PlotConfig:
    _ensure_mapping(raw, "plots")
    colors = {
        "protein_line": "#444444",
        "structured_region": "#444444",
        "disorder_region": "#E15759",
        "low_complexity_region": "#59A14F",
        "nls_region": "#F2CF5B",
        "deeploc_attention_region": "#F2CF5B",
        "classical_nls": "#D62728",
    }
    colors.update({str(k): str(v) for k, v in (raw.get("colors") or {}).items()})

    show = {
        "boundaries": True,
        "evalue": True,
        "nls_regions": True,
        "deeploc_attention_regions": True,
        "classical_nls_regions": True,
        "disorder_regions": True,
        "low_complexity_regions": True,
    }
    show.update({str(k): bool(v) for k, v in (raw.get("show") or {}).items()})

    return PlotConfig(
        enabled=bool(raw.get("enabled", True)),
        dpi=int(raw.get("dpi", 300)),
        batch_size=max(1, int(raw.get("batch_size", 35))),
        split_by_hd_type=bool(raw.get("split_by_hd_type", False)),
        label_mode=str(raw.get("label_mode", "compact")),
        max_label_length=max(8, int(raw.get("max_label_length", 45))),
        formats=_parse_plot_formats(raw.get("formats", ["png"])),
        hd_type_patterns={str(k): str(v) for k, v in (raw.get("hd_type_patterns") or {}).items()},
        colors=colors,
        show=show,
    )


def _parse_qc(raw: dict[str, Any]) -> QCConfig:
    _ensure_mapping(raw, "qc")
    return QCConfig(
        unusually_short_hd=int(raw.get("unusually_short_hd", 45)),
        unusually_long_hd=int(raw.get("unusually_long_hd", 90)),
        unusually_short_n_terminal=int(raw.get("unusually_short_n_terminal", 5)),
    )


def _required_str(raw: dict[str, Any], key: str, context: str) -> str:
    value = raw.get(key)
    if value is None or str(value).strip() == "":
        raise ConfigError(f"`{context}.{key}` is required.")
    return str(value)


def _ensure_mapping(value: Any, context: str) -> None:
    if not isinstance(value, dict):
        raise ConfigError(f"`{context}` must be a mapping.")


def _optional_float(raw: dict[str, Any], key: str, default: float | None = None) -> float | None:
    if key not in raw:
        return default
    value = raw.get(key)
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"`hmmer.{key}` must be a number or null.") from exc


def _optional_int(raw: dict[str, Any], key: str, default: int | None = None) -> int | None:
    if key not in raw:
        return default
    value = raw.get(key)
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"`hmmer.{key}` must be an integer or null.")
    try:
        return int(text)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"`hmmer.{key}` must be an integer or null.") from exc


def _has_config_value(raw: dict[str, Any], key: str) -> bool:
    if key not in raw:
        return False
    value = raw.get(key)
    if value is None:
        return False
    text = str(value).strip()
    return text != "" and text.lower() not in {"none", "null"}


def _parse_hmmer_extra_args(raw_args: Any) -> tuple[str, ...]:
    if raw_args is None:
        return ()
    if not isinstance(raw_args, list):
        raise ConfigError("`hmmer.extra_args` must be a YAML list of individual command-line tokens.")
    tokens: list[str] = []
    for index, arg in enumerate(raw_args, start=1):
        token = str(arg)
        if not token.strip():
            raise ConfigError(f"`hmmer.extra_args[{index}]` must not be empty.")
        if any(char.isspace() for char in token):
            raise ConfigError(
                "`hmmer.extra_args` entries must be individual command-line tokens. "
                "Split flags and values into separate YAML list items, for example "
                "`extra_args: ['-Z', '90746521']` instead of "
                "`extra_args: ['-Z 90746521']`."
            )
        tokens.append(token)
    return tuple(tokens)


def _validate_nonnegative_threshold(value: float | None, key: str) -> None:
    if value is None:
        return
    if not math.isfinite(value) or value < 0:
        raise ConfigError(f"`{key}` must be a finite, non-negative number or null.")


def _validate_finite_threshold(value: float | None, key: str) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ConfigError(f"`{key}` must be a finite number or null.")


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()



def _parse_plot_formats(raw_formats: Any) -> tuple[str, ...]:
    if raw_formats is None:
        return ("png",)
    if isinstance(raw_formats, str):
        formats = [raw_formats]
    elif isinstance(raw_formats, list):
        formats = [str(item) for item in raw_formats]
    else:
        raise ConfigError('`plots.formats` must be a list such as ["png"] or ["png", "pdf"].')
    cleaned = []
    for fmt in formats:
        fmt = fmt.lower().lstrip(".").strip()
        if fmt not in {"png", "pdf", "svg"}:
            raise ConfigError(f"Unsupported plot format: {fmt}")
        if fmt not in cleaned:
            cleaned.append(fmt)
    return tuple(cleaned or ["png"])
