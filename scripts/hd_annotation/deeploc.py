"""DeepLoc 2.0 table-only execution and sequence-level prediction parsing."""

from __future__ import annotations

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
    deeploc_is_nuclear: bool
    deeploc_has_nls_signal: bool
    deeploc_status: str = "predicted"

    def to_columns(self) -> dict[str, object]:
        payload = asdict(self)
        payload["deeploc_localizations"] = self.predicted_localizations
        payload["deeploc_signals"] = self.predicted_sorting_signals
        # Compatibility aliases for consumers of the former summary table.
        payload["nucleus_probability"] = self.deeploc_nucleus_probability
        payload["is_nuclear"] = self.deeploc_is_nuclear
        payload["has_predicted_nls"] = self.deeploc_has_nls_signal
        payload.pop("protein_id", None)
        return payload


def build_deeploc_command(
    combined_fasta: Path,
    output_dir: Path,
    deeploc: DeepLocConfig,
    executable: str | None = None,
) -> list[str]:
    """Build the fixed table-only DeepLoc2 command from supported fields."""

    return [
        executable or deeploc.executable,
        "-f",
        str(combined_fasta),
        "-o",
        str(output_dir),
        "-m",
        deeploc.model,
        "-d",
        deeploc.device,
    ]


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

    if not combined_fasta.exists():
        raise FileNotFoundError(f"Combined DeepLoc FASTA does not exist: {combined_fasta}")

    if deeploc.reuse_existing:
        try:
            existing = find_deeploc_table(output_dir)
            if existing.stat().st_mtime >= combined_fasta.stat().st_mtime:
                LOGGER.info("Reusing existing DeepLoc output table: %s", existing)
                return existing
            LOGGER.info("DeepLoc input changed after %s; running DeepLoc again.", existing)
        except FileNotFoundError:
            LOGGER.info("No reusable DeepLoc table found under %s; running DeepLoc.", output_dir)

    executable = shutil.which(deeploc.executable)
    if executable is None:
        raise RuntimeError(
            f"DeepLoc executable not found: {deeploc.executable}. "
            "Disable deeploc.enabled, set deeploc.output_file, or set deeploc.executable."
        )
    log_path = output_dir / "deeploc2.log"
    command = build_deeploc_command(combined_fasta, output_dir, deeploc, executable)
    LOGGER.info("Running DeepLoc in table-only mode on combined FASTA: %s", " ".join(command))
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
        and not path.name.lower().startswith("alpha_")
        and "attention" not in path.name.lower()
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
        is_nuclear = _is_nuclear(localizations)
        has_nls_signal = "nuclear localization signal" in signals.lower()
        predictions[protein_id] = DeepLocPrediction(
            protein_id=protein_id,
            predicted_localizations=localizations,
            predicted_sorting_signals=signals,
            deeploc_nucleus_probability=nucleus_probability,
            deeploc_is_nuclear=is_nuclear,
            deeploc_has_nls_signal=has_nls_signal,
        )

    LOGGER.info("Parsed %s DeepLoc predictions from %s", len(predictions), table_path)
    return predictions


def disabled_columns() -> dict[str, object]:
    return _empty_columns("disabled", is_nuclear=None, has_signal=None)


def missing_prediction_columns() -> dict[str, object]:
    return _empty_columns("missing_prediction", is_nuclear=False, has_signal=False)


def _empty_columns(status: str, is_nuclear: bool | None, has_signal: bool | None) -> dict[str, object]:
    return {
        "deeploc_status": status,
        "predicted_localizations": "",
        "predicted_sorting_signals": "",
        "deeploc_localizations": "",
        "deeploc_signals": "",
        "deeploc_nucleus_probability": None,
        "nucleus_probability": None,
        "deeploc_is_nuclear": is_nuclear,
        "deeploc_has_nls_signal": has_signal,
        "is_nuclear": is_nuclear,
        "has_predicted_nls": has_signal,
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


def _is_nuclear(localizations: str) -> bool:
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
