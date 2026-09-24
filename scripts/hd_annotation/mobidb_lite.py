"""Optional MobiDB-lite execution and mobidb JSON-lines parsing.

MobiDB-lite ``mobidb`` output is normally JSON-lines with one object per
protein. Region coordinates are interpreted directly as 1-based inclusive
biological residue coordinates. Disorder uses only the final MobiDB-lite
consensus key, ``prediction-disorder-mobidb_lite``; method-specific
``prediction-disorder-*`` keys are ignored.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import MobiDBLiteConfig

LOGGER = logging.getLogger(__name__)

_ID_ALIASES = (
    "acc",
    "accession",
    "id",
    "protein_id",
    "protein",
    "name",
    "sequence_id",
    "seq_id",
    "query",
    "entry",
)

DISORDER_KEY = "prediction-disorder-mobidb_lite"
LOW_COMPLEXITY_KEY = "prediction-low_complexity-seg"
POSITIVE_POLYELECTROLYTE_KEY = "prediction-positive_polyelectrolyte-mobidb_lite_sub"
EXTENDED_KEY = "prediction-extended-mobidb_lite_sub"


@dataclass(frozen=True)
class MobiDBLitePrediction:
    protein_id: str
    disorder_regions: tuple[tuple[int, int], ...]
    low_complexity_regions: tuple[tuple[int, int], ...]
    positive_polyelectrolyte_regions: tuple[tuple[int, int], ...]
    extended_regions: tuple[tuple[int, int], ...]
    disorder_fraction: float | None
    structured_fraction: float | None
    low_complexity_fraction: float | None
    positive_polyelectrolyte_fraction: float | None
    extended_fraction: float | None
    num_disorder_regions: int
    longest_disorder_region: int
    n_terminal_disorder_fraction: float | None = None
    hd_region_disorder_fraction: float | None = None
    c_terminal_disorder_fraction: float | None = None
    mobidb_status: str = "predicted"

    def to_columns(
        self,
        protein_length: int | object,
        selected_hd_start: int | object,
        selected_hd_end: int | object,
        terminal_idr_tolerance: int = 5,
    ) -> dict[str, object]:
        return prediction_columns(self, protein_length, selected_hd_start, selected_hd_end, terminal_idr_tolerance)


def run_mobidb_lite(combined_fasta: Path, config: MobiDBLiteConfig, output_dir: Path) -> Path:
    """Run MobiDB-lite once on a combined FASTA and return the JSON-lines file."""

    output_dir.mkdir(parents=True, exist_ok=True)
    default_output = output_dir / "mobidb_lite_predictions.mjson"
    log_path = output_dir / "mobidb_lite.log"

    if config.output_file is not None:
        if not config.output_file.exists():
            raise FileNotFoundError(f"Configured MobiDB-lite output file does not exist: {config.output_file}")
        LOGGER.info("Reusing configured MobiDB-lite output file: %s", config.output_file)
        return config.output_file

    if not combined_fasta.exists():
        raise FileNotFoundError(f"Combined MobiDB-lite FASTA does not exist: {combined_fasta}")

    if (
        config.reuse_existing
        and default_output.exists()
        and default_output.stat().st_mtime >= combined_fasta.stat().st_mtime
    ):
        LOGGER.info("Reusing existing MobiDB-lite output file: %s", default_output)
        return default_output

    command = [config.executable]
    if config.force:
        command.append("--force")
    # The parser deliberately consumes MobiDB-lite's consensus-bearing mobidb
    # JSON-lines format; this scientific invariant is not a YAML option.
    command.extend(["--format", "mobidb"])
    if config.threads:
        command.extend(["--threads", str(config.threads)])
    command.extend(config.extra_args)
    command.extend([str(combined_fasta), str(default_output)])

    LOGGER.info("Running MobiDB-lite once on combined FASTA: %s", shlex.join(command))
    try:
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"MobiDB-lite executable not found: {config.executable}. "
            "Set mobidb_lite.executable to the executable in its own environment, "
            "for example /home/demir/miniconda3/envs/modidb-lite-env/bin/mobidb_lite."
        ) from exc

    log_path.write_text(f"$ {shlex.join(command)}\n\n{completed.stdout or ''}", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"MobiDB-lite failed with exit code {completed.returncode}. See {log_path}")
    if not default_output.exists():
        raise RuntimeError(f"MobiDB-lite completed but did not create expected output: {default_output}")
    return default_output


def parse_mobidb_lite_output(path: Path, protein_lengths: dict[str, int]) -> dict[str, MobiDBLitePrediction]:
    """Parse MobiDB-lite JSON-lines output into predictions keyed by protein id."""

    if not path.exists():
        raise FileNotFoundError(f"MobiDB-lite output file does not exist: {path}")

    protein_id_set = set(protein_lengths)
    predictions: dict[str, MobiDBLitePrediction] = {}
    parsed_count = 0

    for payload in _iter_json_objects(path):
        if not isinstance(payload, Mapping):
            continue
        raw_id = _find_protein_id(payload)
        protein_id = _match_protein_id(raw_id, protein_id_set)
        if not protein_id:
            LOGGER.warning("Skipping MobiDB-lite record with no recognizable protein id in %s", path)
            continue
        protein_length = protein_lengths.get(protein_id)
        if protein_length is None:
            LOGGER.debug("Skipping MobiDB-lite record outside configured FASTA inputs: %s", protein_id)
            continue

        prediction = _prediction_from_payload(payload, protein_id, protein_length)
        if protein_id in predictions:
            LOGGER.warning("Duplicate MobiDB-lite prediction for %s; keeping the last record.", protein_id)
        predictions[protein_id] = prediction
        parsed_count += 1

    LOGGER.info("Parsed %s MobiDB-lite records and matched %s configured proteins from %s", parsed_count, len(predictions), path)
    return predictions


def disabled_columns() -> dict[str, object]:
    """Columns used when the optional MobiDB-lite stage is disabled."""

    return _empty_columns("disabled")


def missing_prediction_columns() -> dict[str, object]:
    """Columns used when MobiDB-lite ran but a protein was absent from the output."""

    return _empty_columns("missing")


def no_hit_columns() -> dict[str, object]:
    """Backward-readable alias for a missing MobiDB-lite prediction."""

    return missing_prediction_columns()


def prediction_columns(
    prediction: MobiDBLitePrediction,
    protein_length: int | object,
    selected_hd_start: int | object,
    selected_hd_end: int | object,
    terminal_idr_tolerance: int = 5,
) -> dict[str, object]:
    """Return final-summary columns, including HD-aware compartment fractions."""

    columns: dict[str, object] = {
        "mobidb_status": prediction.mobidb_status,
        "disorder_regions": _format_regions(prediction.disorder_regions),
        "disorder_regions_json": json.dumps(prediction.disorder_regions),
        "low_complexity_regions": _format_regions(prediction.low_complexity_regions),
        "low_complexity_regions_json": json.dumps(prediction.low_complexity_regions),
        "positive_polyelectrolyte_regions_json": json.dumps(prediction.positive_polyelectrolyte_regions),
        "extended_regions_json": json.dumps(prediction.extended_regions),
        "disorder_fraction": prediction.disorder_fraction,
        "structured_fraction": prediction.structured_fraction,
        "low_complexity_fraction": prediction.low_complexity_fraction,
        "positive_polyelectrolyte_fraction": prediction.positive_polyelectrolyte_fraction,
        "extended_fraction": prediction.extended_fraction,
        "num_disorder_regions": prediction.num_disorder_regions,
        "longest_disorder_region": prediction.longest_disorder_region,
    }
    columns.update(
        compartment_disorder_columns(
            prediction,
            protein_length=protein_length,
            selected_hd_start=selected_hd_start,
            selected_hd_end=selected_hd_end,
            terminal_idr_tolerance=terminal_idr_tolerance,
        )
    )
    return columns


def compartment_disorder_columns(
    prediction: MobiDBLitePrediction,
    protein_length: int | object,
    selected_hd_start: int | object,
    selected_hd_end: int | object,
    terminal_idr_tolerance: int = 5,
) -> dict[str, object]:
    """Calculate compartment fractions and terminal/HD/internal IDR composition."""

    length = _safe_int(protein_length)
    if length is None or length <= 0:
        return _empty_compartment_columns()

    hd_interval = _selected_hd_interval(selected_hd_start, selected_hd_end, length)
    if hd_interval is None:
        n_fraction = None
        hd_fraction = None
        c_fraction = None
    else:
        hd_start, hd_end = hd_interval
        n_terminal = (1, hd_start - 1) if hd_start > 1 else None
        hd_region = (hd_start, hd_end)
        c_terminal = (hd_end + 1, length) if hd_end < length else None
        n_fraction = _fraction_in_interval(prediction.disorder_regions, n_terminal)
        hd_fraction = _fraction_in_interval(prediction.disorder_regions, hd_region)
        c_fraction = _fraction_in_interval(prediction.disorder_regions, c_terminal)

    tolerance = max(0, _safe_int(terminal_idr_tolerance) or 0)
    counts = _classify_idr_residues(
        prediction.disorder_regions,
        protein_length=length,
        selected_hd_start=selected_hd_start,
        selected_hd_end=selected_hd_end,
        terminal_idr_tolerance=tolerance,
    )
    total = sum(counts.values())
    fractions = {key: (value / total if total else 0.0) for key, value in counts.items()}

    return {
        "n_terminal_disorder_fraction": n_fraction,
        "hd_region_disorder_fraction": hd_fraction,
        "c_terminal_disorder_fraction": c_fraction,
        "terminal_idr_tolerance": tolerance,
        "total_disorder_residues": total,
        "n_terminal_idr_residues": counts["n_terminal"],
        "hd_overlapping_idr_residues": counts["hd_overlapping"],
        "internal_linker_idr_residues": counts["internal_linker"],
        "c_terminal_idr_residues": counts["c_terminal"],
        "n_terminal_idr_fraction": fractions["n_terminal"],
        "hd_overlapping_idr_fraction": fractions["hd_overlapping"],
        "internal_linker_idr_fraction": fractions["internal_linker"],
        "c_terminal_idr_fraction": fractions["c_terminal"],
        "disorder_class_summary": (
            f"N-term IDR {_fraction_label(fractions['n_terminal'])}; "
            f"HD-overlap {_fraction_label(fractions['hd_overlapping'])}; "
            f"internal/linker {_fraction_label(fractions['internal_linker'])}; "
            f"C-term IDR {_fraction_label(fractions['c_terminal'])}"
        ),
    }


def _selected_hd_interval(
    selected_hd_start: int | object,
    selected_hd_end: int | object,
    protein_length: int,
) -> tuple[int, int] | None:
    hd_start = _safe_int(selected_hd_start)
    hd_end = _safe_int(selected_hd_end)
    if hd_start is None or hd_end is None:
        return None
    hd_start, hd_end = sorted((hd_start, hd_end))
    hd_start = max(1, min(hd_start, protein_length))
    hd_end = max(1, min(hd_end, protein_length))
    if hd_start > hd_end:
        return None
    return (hd_start, hd_end)


def _classify_idr_residues(
    disorder_regions: tuple[tuple[int, int], ...],
    protein_length: int,
    selected_hd_start: int | object,
    selected_hd_end: int | object,
    terminal_idr_tolerance: int,
) -> dict[str, int]:
    counts = {
        "n_terminal": 0,
        "hd_overlapping": 0,
        "internal_linker": 0,
        "c_terminal": 0,
    }
    if protein_length <= 0:
        return counts

    hd_interval = _selected_hd_interval(selected_hd_start, selected_hd_end, protein_length)
    tolerance = max(0, int(terminal_idr_tolerance))
    n_terminal_max_start = 1 + tolerance
    c_terminal_min_end = protein_length - tolerance

    for region_start, region_end in _merge_regions(disorder_regions):
        region_start = max(1, min(region_start, protein_length))
        region_end = max(1, min(region_end, protein_length))
        if region_start > region_end:
            region_start, region_end = region_end, region_start

        is_n_terminal_idr = region_start <= n_terminal_max_start
        is_c_terminal_idr = region_end >= c_terminal_min_end

        for position in range(region_start, region_end + 1):
            if hd_interval is not None and hd_interval[0] <= position <= hd_interval[1]:
                counts["hd_overlapping"] += 1
            elif is_n_terminal_idr and is_c_terminal_idr:
                if hd_interval is not None:
                    if position < hd_interval[0]:
                        counts["n_terminal"] += 1
                    elif position > hd_interval[1]:
                        counts["c_terminal"] += 1
                    else:
                        counts["hd_overlapping"] += 1
                elif position <= protein_length / 2:
                    counts["n_terminal"] += 1
                else:
                    counts["c_terminal"] += 1
            elif is_n_terminal_idr:
                counts["n_terminal"] += 1
            elif is_c_terminal_idr:
                counts["c_terminal"] += 1
            else:
                counts["internal_linker"] += 1
    return counts

def _prediction_from_payload(payload: Mapping[str, Any], protein_id: str, protein_length: int) -> MobiDBLitePrediction:
    disorder_payload = _exact_prediction_payload(payload, DISORDER_KEY)
    low_complexity_payload = _exact_prediction_payload(payload, LOW_COMPLEXITY_KEY)
    positive_payload = _exact_prediction_payload(payload, POSITIVE_POLYELECTROLYTE_KEY)
    extended_payload = _exact_prediction_payload(payload, EXTENDED_KEY)

    disorder_regions = _payload_regions(disorder_payload, protein_length)
    low_complexity_regions = _payload_regions(low_complexity_payload, protein_length)
    positive_regions = _payload_regions(positive_payload, protein_length)
    extended_regions = _payload_regions(extended_payload, protein_length)

    disorder_fraction = _payload_fraction(disorder_payload, disorder_regions, protein_length)
    structured_fraction = None if disorder_fraction is None else max(0.0, 1.0 - disorder_fraction)

    return MobiDBLitePrediction(
        protein_id=protein_id,
        disorder_regions=disorder_regions,
        low_complexity_regions=low_complexity_regions,
        positive_polyelectrolyte_regions=positive_regions,
        extended_regions=extended_regions,
        disorder_fraction=disorder_fraction,
        structured_fraction=structured_fraction,
        low_complexity_fraction=_payload_fraction(low_complexity_payload, low_complexity_regions, protein_length),
        positive_polyelectrolyte_fraction=_payload_fraction(positive_payload, positive_regions, protein_length),
        extended_fraction=_payload_fraction(extended_payload, extended_regions, protein_length),
        num_disorder_regions=len(disorder_regions),
        longest_disorder_region=max((end - start + 1 for start, end in disorder_regions), default=0),
    )


def _iter_json_objects(path: Path) -> Iterable[Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    yielded = False
    line_errors = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            line_errors += 1
            continue
        yielded = True
        if isinstance(parsed, list):
            yield from parsed
        else:
            yield parsed

    if yielded:
        if line_errors:
            LOGGER.debug("Ignored %s non-JSON lines while parsing %s as JSON-lines", line_errors, path)
        return

    if not text.strip():
        return
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse MobiDB-lite output as JSON-lines or JSON: {path}") from exc
    if isinstance(parsed, list):
        yield from parsed
    else:
        yield parsed


def _find_protein_id(payload: Mapping[str, Any]) -> str:
    for key in _ID_ALIASES:
        if key in payload and payload[key] is not None:
            return _string_id(payload[key])

    normalized = {_normalize_name(key): key for key in payload}
    for alias in _ID_ALIASES:
        normalized_alias = _normalize_name(alias)
        if normalized_alias in normalized:
            return _string_id(payload[normalized[normalized_alias]])

    for nested_key in ("metadata", "meta", "protein", "sequence"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            nested_id = _find_protein_id(nested)
            if nested_id:
                return nested_id
    return ""


def _string_id(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return _string_id(value[0]) if value else ""
    if isinstance(value, Mapping):
        return _find_protein_id(value)
    return str(value).lstrip(">").strip()


def _match_protein_id(raw_id: str, protein_ids: set[str]) -> str:
    if not raw_id:
        return ""
    first_token = raw_id.split()[0]
    candidates = [raw_id, first_token, Path(first_token).stem]
    candidates.extend(token for token in re.split(r"[|]", first_token) if token)
    for candidate in candidates:
        if candidate in protein_ids:
            return candidate
    normalized_candidates = {_normal_id(candidate) for candidate in candidates if candidate}
    for protein_id in protein_ids:
        if _normal_id(protein_id) in normalized_candidates:
            return protein_id
    return first_token


def _exact_prediction_payload(payload: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    for container in _prediction_containers(payload):
        if key not in container:
            continue
        value = container[key]
        if isinstance(value, Mapping):
            return value
        return {"regions": value}
    return None


def _prediction_containers(payload: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    yield payload
    for nested_key in ("predictions", "prediction", "features", "annotations"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            yield nested


def _payload_regions(payload: Mapping[str, Any] | None, protein_length: int) -> tuple[tuple[int, int], ...]:
    if payload is None:
        return ()
    raw_regions = payload.get("regions") if isinstance(payload, Mapping) else payload
    return _normalize_regions(raw_regions, protein_length)


def _payload_fraction(
    payload: Mapping[str, Any] | None,
    regions: tuple[tuple[int, int], ...],
    protein_length: int,
) -> float | None:
    content_fraction = _content_fraction(payload)
    if not regions and content_fraction is not None:
        return content_fraction
    return _region_fraction(regions, protein_length)


def _normalize_regions(raw_regions: Any, protein_length: int) -> tuple[tuple[int, int], ...]:
    raw_pairs = list(_raw_region_pairs(raw_regions))
    if not raw_pairs:
        return ()
    regions: list[tuple[int, int]] = []
    for raw_start, raw_end in raw_pairs:
        start = int(raw_start)
        end = int(raw_end)
        if end < start:
            start, end = end, start
        start = max(1, min(start, protein_length))
        end = max(1, min(end, protein_length))
        if start <= end:
            regions.append((start, end))
    return tuple(_merge_regions(regions))


def _raw_region_pairs(raw_regions: Any) -> Iterable[tuple[float, float]]:
    if raw_regions is None:
        return
    if isinstance(raw_regions, Mapping):
        start = _first_numeric(raw_regions, "start", "from", "begin", "beg", "first", "start_position")
        end = _first_numeric(raw_regions, "end", "to", "stop", "last", "end_position")
        if start is not None and end is not None:
            yield (start, end)
            return
        if "regions" in raw_regions:
            yield from _raw_region_pairs(raw_regions.get("regions"))
            return
        for value in raw_regions.values():
            yield from _raw_region_pairs(value)
        return
    if isinstance(raw_regions, str):
        pair_matches = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:-|\.\.|:|,)\s*(-?\d+(?:\.\d+)?)", raw_regions)
        if pair_matches:
            for start, end in pair_matches:
                yield (float(start), float(end))
            return
        numbers = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", raw_regions)]
        for idx in range(0, len(numbers) - 1, 2):
            yield (numbers[idx], numbers[idx + 1])
        return
    if isinstance(raw_regions, (list, tuple)):
        if len(raw_regions) >= 2 and _is_numeric(raw_regions[0]) and _is_numeric(raw_regions[1]):
            yield (float(raw_regions[0]), float(raw_regions[1]))
            return
        for item in raw_regions:
            yield from _raw_region_pairs(item)


def _merge_regions(regions: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(regions):
        if not merged or start > merged[-1][1] + 1:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _region_fraction(regions: tuple[tuple[int, int], ...], protein_length: int) -> float | None:
    if protein_length <= 0:
        return None
    return _covered_length(regions) / protein_length


def _covered_length(regions: Iterable[tuple[int, int]]) -> int:
    return sum(max(0, end - start + 1) for start, end in regions)


def _fraction_in_interval(regions: tuple[tuple[int, int], ...], interval: tuple[int, int] | None) -> float | None:
    if interval is None:
        return None
    start, end = interval
    if end < start:
        return None
    covered = 0
    for region_start, region_end in regions:
        overlap_start = max(start, region_start)
        overlap_end = min(end, region_end)
        if overlap_start <= overlap_end:
            covered += overlap_end - overlap_start + 1
    return covered / (end - start + 1)


def _content_fraction(payload: Mapping[str, Any] | None) -> float | None:
    if not isinstance(payload, Mapping):
        return None
    for key in ("content_fraction", "fraction", "content", "content_percent"):
        value = _safe_float(payload.get(key))
        if value is None:
            continue
        if value > 1.0 and value <= 100.0:
            value /= 100.0
        return max(0.0, min(value, 1.0))
    return None


def _empty_columns(status: str) -> dict[str, object]:
    columns = {
        "mobidb_status": status,
        "disorder_regions": "",
        "disorder_regions_json": "[]",
        "low_complexity_regions": "",
        "low_complexity_regions_json": "[]",
        "positive_polyelectrolyte_regions_json": "[]",
        "extended_regions_json": "[]",
        "disorder_fraction": None,
        "structured_fraction": None,
        "low_complexity_fraction": None,
        "positive_polyelectrolyte_fraction": None,
        "extended_fraction": None,
        "num_disorder_regions": None,
        "longest_disorder_region": None,
    }
    columns.update(_empty_compartment_columns())
    return columns


def _empty_compartment_columns() -> dict[str, object]:
    return {
        "n_terminal_disorder_fraction": None,
        "hd_region_disorder_fraction": None,
        "c_terminal_disorder_fraction": None,
        "terminal_idr_tolerance": None,
        "total_disorder_residues": None,
        "n_terminal_idr_residues": None,
        "hd_overlapping_idr_residues": None,
        "internal_linker_idr_residues": None,
        "c_terminal_idr_residues": None,
        "n_terminal_idr_fraction": None,
        "hd_overlapping_idr_fraction": None,
        "internal_linker_idr_fraction": None,
        "c_terminal_idr_fraction": None,
        "disorder_class_summary": "",
    }


def _format_regions(regions: Iterable[tuple[int, int]]) -> str:
    return ";".join(f"{start}-{end}" for start, end in regions)


def _fraction_label(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


def _normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _normal_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_").lower()


def _first_numeric(payload: Mapping[str, Any], *keys: str) -> float | None:
    normalized = {_normalize_name(key): value for key, value in payload.items()}
    for key in keys:
        value = _safe_float(normalized.get(_normalize_name(key)))
        if value is not None:
            return value
    return None


def _is_numeric(value: Any) -> bool:
    return _safe_float(value) is not None


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: object) -> int | None:
    numeric = _safe_float(value)
    if numeric is None:
        return None
    return int(numeric)
