"""DeepLoc 2.0 execution, prediction-table parsing, and attention-region parsing."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .config import DeepLocConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepLocPrediction:
    protein_id: str
    predicted_localizations: str
    predicted_sorting_signals: str
    deeploc_nucleus_probability: float | None
    is_nuclear: bool
    deeploc_attention_regions: tuple[tuple[int, int], ...]
    deeploc_attention_threshold: float | None
    deeploc_attention_threshold_direction: str
    deeploc_attention_score_column: str
    has_deeploc_attention: bool
    has_putative_localization_signal: bool
    deeploc_status: str = "predicted"

    def to_columns(self) -> dict[str, object]:
        payload = asdict(self)
        regions = self.deeploc_attention_regions
        payload["deeploc_attention_regions_json"] = json.dumps(regions)
        payload["deeploc_attention_regions"] = _format_regions(regions)
        payload["nls_regions_json"] = payload["deeploc_attention_regions_json"]
        payload["nls_regions"] = payload["deeploc_attention_regions"]
        payload["nucleus_probability"] = self.deeploc_nucleus_probability
        payload["has_predicted_nls"] = self.has_putative_localization_signal
        payload.pop("protein_id", None)
        payload.pop("deeploc_attention_regions", None)
        return payload


def run_deeploc(
    combined_fasta: Path,
    deeploc: DeepLocConfig,
    output_dir: Path,
) -> Path:
    """Run DeepLoc 2.0 once on the combined FASTA and return its result table."""

    output_dir.mkdir(parents=True, exist_ok=True)
    if deeploc.output_file is not None:
        if not deeploc.output_file.exists():
            raise FileNotFoundError(f"Configured DeepLoc output file does not exist: {deeploc.output_file}")
        LOGGER.info("Reusing configured DeepLoc output table: %s", deeploc.output_file)
        return deeploc.output_file

    if deeploc.reuse_existing:
        try:
            existing = find_deeploc_table(output_dir)
            LOGGER.info("Reusing existing DeepLoc output table: %s", existing)
            return existing
        except FileNotFoundError:
            LOGGER.info("No reusable DeepLoc table found under %s; running DeepLoc.", output_dir)

    executable = shutil.which(deeploc.executable)
    if executable is None:
        raise RuntimeError(
            f"DeepLoc executable not found: {deeploc.executable}. "
            "Disable deeploc.enabled, set deeploc.output_file, or set deeploc.executable."
        )
    if not combined_fasta.exists():
        raise FileNotFoundError(f"Combined DeepLoc FASTA does not exist: {combined_fasta}")

    log_path = output_dir / "deeploc2.log"
    command = [
        executable,
        "-f",
        str(combined_fasta),
        "-o",
        str(output_dir),
        "-m",
        deeploc.model,
        "-d",
        deeploc.device,
    ]
    if deeploc.plot_attention:
        command.append("-p")
        command.append("--no-attention-plots")
    command.extend(deeploc.extra_args)
    LOGGER.info("Running DeepLoc once on combined FASTA: %s", " ".join(command))
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(completed.stdout or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"DeepLoc failed with exit code {completed.returncode}. See {log_path}")
    return find_deeploc_table(output_dir)


def find_deeploc_table(output_dir: Path) -> Path:
    """Find the most likely DeepLoc result table in an output directory."""

    candidates = [
        path
        for path in output_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".csv", ".tsv", ".txt"}
        and "log" not in path.name.lower()
        and not _looks_like_attention_table(path)
    ]
    if not candidates:
        raise FileNotFoundError(f"No DeepLoc tabular output found under {output_dir}")

    def score(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        keyword_score = sum(token in name for token in ("prediction", "predictions", "result", "results", "deeploc"))
        suffix_score = {".csv": 3, ".tsv": 2, ".txt": 1}.get(path.suffix.lower(), 0)
        return (keyword_score, suffix_score, name)

    selected = sorted(candidates, key=score, reverse=True)[0]
    LOGGER.info("Using DeepLoc prediction table: %s", selected)
    return selected


def parse_deeploc_table(
    table_path: Path,
    protein_ids: Iterable[str],
    nucleus_probability_threshold: float,
) -> dict[str, DeepLocPrediction]:
    """Parse a DeepLoc result table into predictions keyed by FASTA protein id."""

    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pandas is required to parse DeepLoc output.") from exc

    protein_id_set = set(protein_ids)
    frame = _read_table(pd, table_path)
    if frame.empty:
        LOGGER.warning("DeepLoc output table is empty: %s", table_path)
        return {}

    normalized = {_normalize_column(col): col for col in frame.columns}
    id_col = _find_column(normalized, "protein_id", "protein", "entry", "accession", "sequence_id", "id", "name", "query")
    if id_col is None:
        id_col = frame.columns[0]
        LOGGER.warning("Could not identify DeepLoc protein id column in %s; using first column.", table_path)

    localization_col = _find_column(
        normalized,
        "predicted_localization",
        "predicted_localizations",
        "localization",
        "localizations",
        "location",
        "prediction",
        "predictions",
    )
    signal_col = _find_column(
        normalized,
        "predicted_sorting_signal",
        "predicted_sorting_signals",
        "sorting_signal",
        "sorting_signals",
        "signal",
        "signals",
    )
    nucleus_col = _find_nucleus_probability_column(normalized)

    predictions: dict[str, DeepLocPrediction] = {}
    for _, row in frame.iterrows():
        protein_id = _match_protein_id(str(row.get(id_col, "")).strip(), protein_id_set)
        if not protein_id:
            continue
        localizations = _cell_to_str(row.get(localization_col)) if localization_col else ""
        signals = _cell_to_str(row.get(signal_col)) if signal_col else ""
        nucleus_probability = _cell_to_float(row.get(nucleus_col)) if nucleus_col else None
        localizations_from_prob = _localization_from_probability_columns(frame.columns, row)
        if not localizations and localizations_from_prob:
            localizations = localizations_from_prob
        is_nuclear = _is_nuclear(localizations, nucleus_probability, nucleus_probability_threshold)
        predictions[protein_id] = DeepLocPrediction(
            protein_id=protein_id,
            predicted_localizations=localizations,
            predicted_sorting_signals=signals,
            deeploc_nucleus_probability=nucleus_probability,
            is_nuclear=is_nuclear,
            deeploc_attention_regions=(),
            deeploc_attention_threshold=None,
            deeploc_attention_threshold_direction="",
            deeploc_attention_score_column="",
            has_deeploc_attention=False,
            has_putative_localization_signal=is_nuclear or "nls" in signals.lower(),
        )

    LOGGER.info("Parsed %s DeepLoc predictions from %s", len(predictions), table_path)
    return predictions


def parse_attention_csv_dir(
    attention_csv_dir: Path | None,
    protein_ids: Iterable[str],
    deeploc: DeepLocConfig,
    deeploc_output_dir: Path | None = None,
    prediction_table: Path | None = None,
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Parse per-protein DeepLoc attention CSV/TSV/TXT files into coordinate regions.

    If `attention_csv_dir` is provided, it is used as an override for precomputed
    attention files. Otherwise, attention files are discovered recursively under
    the DeepLoc output directory when `deeploc.plot_attention` is enabled.
    """

    search_dir = attention_csv_dir
    if search_dir is None:
        if not deeploc.plot_attention:
            return {}
        search_dir = deeploc_output_dir
    if search_dir is None:
        return {}
    if not search_dir.exists():
        raise FileNotFoundError(f"DeepLoc attention file directory does not exist: {search_dir}")

    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pandas is required to parse DeepLoc attention files.") from exc

    protein_id_set = set(protein_ids)
    regions_by_id: dict[str, tuple[tuple[int, int], ...]] = {}
    for table_path in _iter_attention_tables(search_dir, prediction_table):
        protein_id = _protein_id_from_attention_path(table_path, protein_id_set)
        if not protein_id:
            LOGGER.debug("Skipping attention file with no matching protein id: %s", table_path)
            continue
        frame = _read_table(pd, table_path)
        if deeploc.attention_score_column not in frame.columns:
            LOGGER.debug(
                "Skipping %s because score column `%s` is absent.",
                table_path,
                deeploc.attention_score_column,
            )
            continue
        scores = [_cell_to_float(value) for value in frame[deeploc.attention_score_column].tolist()]
        passing_positions = [
            idx + 1
            for idx, score in enumerate(scores)
            if score is not None and _score_passes(score, deeploc.attention_threshold, deeploc.attention_threshold_direction)
        ]
        regions = tuple(
            region
            for region in _merge_consecutive_positions(passing_positions)
            if region[1] - region[0] + 1 >= deeploc.attention_min_region_length
        )
        regions_by_id[protein_id] = regions
        LOGGER.debug("Parsed %s DeepLoc attention regions from %s", len(regions), table_path)
    LOGGER.info("Parsed DeepLoc attention regions for %s proteins from %s", len(regions_by_id), search_dir)
    return regions_by_id


def merge_attention_regions(
    predictions: dict[str, DeepLocPrediction],
    attention_regions: dict[str, tuple[tuple[int, int], ...]],
    deeploc: DeepLocConfig,
) -> dict[str, DeepLocPrediction]:
    """Attach parsed attention regions to DeepLoc predictions."""

    merged = dict(predictions)
    for protein_id, regions in attention_regions.items():
        existing = merged.get(protein_id)
        if existing is None:
            existing = DeepLocPrediction(
                protein_id=protein_id,
                predicted_localizations="",
                predicted_sorting_signals="",
                deeploc_nucleus_probability=None,
                is_nuclear=False,
                deeploc_attention_regions=(),
                deeploc_attention_threshold=None,
                deeploc_attention_threshold_direction="",
                deeploc_attention_score_column="",
                has_deeploc_attention=False,
                has_putative_localization_signal=False,
                deeploc_status="attention_only",
            )
        merged[protein_id] = DeepLocPrediction(
            protein_id=protein_id,
            predicted_localizations=existing.predicted_localizations,
            predicted_sorting_signals=existing.predicted_sorting_signals,
            deeploc_nucleus_probability=existing.deeploc_nucleus_probability,
            is_nuclear=existing.is_nuclear,
            deeploc_attention_regions=regions,
            deeploc_attention_threshold=deeploc.attention_threshold,
            deeploc_attention_threshold_direction=deeploc.attention_threshold_direction,
            deeploc_attention_score_column=deeploc.attention_score_column,
            has_deeploc_attention=bool(regions),
            has_putative_localization_signal=existing.has_putative_localization_signal or bool(regions),
            deeploc_status=existing.deeploc_status,
        )
    return merged


def disabled_columns() -> dict[str, object]:
    return _empty_columns("disabled", is_nuclear=None, has_signal=None)


def missing_prediction_columns() -> dict[str, object]:
    return _empty_columns("missing_prediction", is_nuclear=False, has_signal=False)


def _empty_columns(status: str, is_nuclear: bool | None, has_signal: bool | None) -> dict[str, object]:
    return {
        "deeploc_status": status,
        "predicted_localizations": "",
        "predicted_sorting_signals": "",
        "deeploc_nucleus_probability": None,
        "nucleus_probability": None,
        "is_nuclear": is_nuclear,
        "has_putative_localization_signal": has_signal,
        "has_predicted_nls": has_signal,
        "has_deeploc_attention": False if has_signal is not None else None,
        "deeploc_attention_regions": "",
        "deeploc_attention_regions_json": "[]",
        "deeploc_attention_threshold": None,
        "deeploc_attention_threshold_direction": "",
        "deeploc_attention_score_column": "",
        "nls_regions": "",
        "nls_regions_json": "[]",
    }


def _read_table(pd, table_path: Path):
    if table_path.suffix.lower() == ".tsv":
        return pd.read_csv(table_path, sep="\t")
    if table_path.suffix.lower() == ".csv":
        return pd.read_csv(table_path)
    return pd.read_csv(table_path, sep=None, engine="python")


def _find_column(normalized: dict[str, object], *aliases: str) -> object | None:
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    for alias in aliases:
        for normalized_name, original in normalized.items():
            if alias in normalized_name:
                return original
    return None


def _find_nucleus_probability_column(normalized: dict[str, object]) -> object | None:
    preferred = (
        "deeploc_nucleus_probability",
        "nucleus_probability",
        "nuclear_probability",
        "probability_nucleus",
        "prob_nucleus",
        "nucleus_prob",
        "nuclear_prob",
        "nucleus",
        "nuclear",
    )
    for alias in preferred:
        if alias in normalized:
            return normalized[alias]
    for normalized_name, original in normalized.items():
        if any(token in normalized_name for token in ("nucleus", "nuclear")) and any(
            token in normalized_name for token in ("prob", "score")
        ):
            return original
    return None


def _normalize_column(column: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")


def _match_protein_id(raw_id: str, protein_ids: set[str]) -> str:
    if not raw_id:
        return ""
    raw_id = raw_id.lstrip(">").strip()
    candidates = [raw_id, raw_id.split()[0], Path(raw_id).stem]
    for candidate in candidates:
        if candidate in protein_ids:
            return candidate
    normalized = _normal_id(raw_id.split()[0])
    for protein_id in protein_ids:
        if _normal_id(protein_id) == normalized:
            return protein_id
    return raw_id.split()[0]

import unicodedata

def _deeploc_slugify(value: str) -> str:
    value = str(value)
    value = (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    value = re.sub(r"[^\w\s-]", "", value.lower())
    return re.sub(r"[-\s]+", "-", value).strip("-_")

def _protein_id_from_attention_path(csv_path: Path, protein_ids: set[str]) -> str:
    stem = csv_path.stem

    # DeepLoc writes: alpha_<slugified_original_id>.csv
    csv_slug = stem
    for prefix in ("alpha_", "attention_", "deeploc_"):
        if csv_slug.startswith(prefix):
            csv_slug = csv_slug[len(prefix):]
            break

    # Exact DeepLoc-slug match: this should handle dots removed from HD2.2, cov_70.7, etc.
    for protein_id in protein_ids:
        if _deeploc_slugify(protein_id) == csv_slug:
            return protein_id

    candidates = [stem, csv_slug, csv_path.parent.name, csv_path.parent.parent.name]

    for suffix in ("_attention", "-attention", ".attention", "_deeploc", "-deeploc"):
        if csv_slug.endswith(suffix):
            candidates.append(csv_slug[: -len(suffix)])

    for candidate in candidates:
        if candidate in protein_ids:
            return candidate

    normalized_candidates = {_normal_id(candidate) for candidate in candidates}

    for protein_id in protein_ids:
        if _normal_id(protein_id) in normalized_candidates:
            return protein_id

    return ""

def _normal_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()


def _cell_to_str(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.lower() == "nan":
        return ""
    return text


def _cell_to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if str(value).lower() == "nan":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _score_passes(score: float, threshold: float, direction: str) -> bool:
    if direction == "below":
        return score < threshold
    return score > threshold


def _merge_consecutive_positions(positions: list[int]) -> list[tuple[int, int]]:
    if not positions:
        return []
    positions = sorted(set(positions))
    regions: list[tuple[int, int]] = []
    start = prev = positions[0]
    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        regions.append((start, prev))
        start = prev = pos
    regions.append((start, prev))
    return regions


def _format_regions(regions: tuple[tuple[int, int], ...]) -> str:
    return ";".join(f"{start}-{end}" for start, end in regions)


def _is_nuclear(localizations: str, nucleus_probability: float | None, threshold: float) -> bool:
    if nucleus_probability is not None:
        return nucleus_probability >= threshold
    text = localizations.lower()
    return "nucleus" in text or "nuclear" in text


def _localization_from_probability_columns(columns: Iterable[object], row: object) -> str:
    probabilities: list[tuple[str, float]] = []
    for col in columns:
        name = str(col)
        value = _cell_to_float(row.get(col))
        if value is None:
            continue
        if _normalize_column(name) in {
            "nucleus",
            "cytoplasm",
            "extracellular",
            "mitochondrion",
            "plastid",
            "endoplasmic_reticulum",
            "peroxisome",
            "golgi_apparatus",
            "cell_membrane",
            "lysosome_vacuole",
        }:
            probabilities.append((name, value))
    if not probabilities:
        return ""
    probabilities.sort(key=lambda item: item[1], reverse=True)
    return probabilities[0][0]


def _iter_attention_tables(search_dir: Path, prediction_table: Path | None) -> Iterable[Path]:
    prediction_table = prediction_table.resolve() if prediction_table is not None else None
    for path in sorted(search_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
            continue
        if prediction_table is not None and path.resolve() == prediction_table:
            continue
        if "log" in path.name.lower():
            continue
        if _looks_like_attention_table(path):
            yield path


def cleanup_attention_plot_files(output_dir: Path, deeploc: DeepLocConfig) -> list[Path]:
    """Optionally delete DeepLoc-generated attention image files after parsing."""

    if not deeploc.delete_attention_plots_after_parsing:
        return []
    deleted: list[Path] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".png", ".pdf", ".svg"}:
            continue
        try:
            path.unlink()
        except OSError as exc:
            LOGGER.warning("Could not delete DeepLoc attention plot %s: %s", path, exc)
            continue
        LOGGER.info("Deleted DeepLoc attention plot file: %s", path)
        deleted.append(path)
    return deleted


def _looks_like_attention_table(path: Path) -> bool:
    name = path.name.lower()
    if any(token in name for token in ("attention", "alpha")):
        return True
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline().strip().lower()
    except OSError:
        return False
    columns = {re.sub(r"[^a-z0-9]+", "_", col).strip("_") for col in re.split(r"[,\t; ]+", header) if col}
    return "aa" in columns and "alpha" in columns
