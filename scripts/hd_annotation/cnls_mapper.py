"""Optional cNLS Mapper web-client integration."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import re
import ssl
import time
import uuid
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from functools import lru_cache
from textwrap import wrap
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .config import CNLSMapperConfig
from .fasta import ProteinRecord
LOGGER = logging.getLogger(__name__)

SOURCE_NAME = "cNLS_Mapper"
MAX_SNIPPET_CHARS = 500
CNLS_SUMMARY_COLUMNS = [
    "cnls_monopartite_present",
    "cnls_monopartite_best_score",
    "cnls_monopartite_regions",
    "cnls_monopartite_hit_count",
    "cnls_bipartite_present",
    "cnls_bipartite_best_score",
    "cnls_bipartite_regions",
    "cnls_bipartite_hit_count",
    "cnls_category",
    "has_classical_nls",
    "has_bipartite_nls",
    "has_monopartite_nls",
    "classical_nls_count_raw",
    "classical_nls_count_merged",
    "bipartite_nls_count_merged",
    "monopartite_nls_count_merged",
    "classical_nls_regions_json",
    "bipartite_nls_regions_json",
    "monopartite_nls_regions_json",
    "best_classical_nls_score",
]
MAPPING_COLUMNS = ["cnls_id", "original_protein_id", "input_name", "sequence_length"]
RAW_COLUMNS = [
    "cnls_id",
    "original_protein_id",
    "input_name",
    "nls_type",
    "start",
    "end",
    "score",
    "sequence",
    "raw_text",
    "source",
]
MERGED_COLUMNS = [
    "cnls_id",
    "original_protein_id",
    "input_name",
    "nls_type",
    "merged_start",
    "merged_end",
    "best_score",
    "hit_count",
    "best_motif",
    "source",
]
NO_HIT_COLUMNS = ["cnls_id", "original_protein_id", "input_name", "reason", "raw_text"]
ERROR_COLUMNS = [
    "cnls_id",
    "original_protein_id",
    "input_name",
    "error_type",
    "message",
    "attempts",
    "http_status",
    "html_path",
]
_AMINO_ACID_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
_STOPWORD_MOTIFS = {
    "BIPARTITE",
    "MONOPARTITE",
    "NLS",
    "NLSS",
    "POSITION",
    "POSITIONS",
    "PREDICTED",
    "QUERY",
    "SCORE",
    "SEQUENCE",
}


@dataclass(frozen=True)
class CNLSHit:
    cnls_id: str
    original_protein_id: str
    input_name: str
    nls_type: str
    start: int
    end: int
    score: float
    sequence: str
    raw_text: str

    def to_row(self) -> dict[str, object]:
        return {
            "cnls_id": self.cnls_id,
            "original_protein_id": self.original_protein_id,
            "input_name": self.input_name,
            "nls_type": self.nls_type,
            "start": self.start,
            "end": self.end,
            "score": self.score,
            "sequence": self.sequence,
            "raw_text": self.raw_text,
            "source": SOURCE_NAME,
        }


@dataclass(frozen=True)
class CNLSMergedHit:
    cnls_id: str
    original_protein_id: str
    input_name: str
    nls_type: str
    merged_start: int
    merged_end: int
    best_score: float
    hit_count: int
    best_motif: str

    def to_row(self) -> dict[str, object]:
        return {
            "cnls_id": self.cnls_id,
            "original_protein_id": self.original_protein_id,
            "input_name": self.input_name,
            "nls_type": self.nls_type,
            "merged_start": self.merged_start,
            "merged_end": self.merged_end,
            "best_score": self.best_score,
            "hit_count": self.hit_count,
            "best_motif": self.best_motif,
            "source": SOURCE_NAME,
        }


@dataclass(frozen=True)
class CNLSParseResult:
    hits: tuple[CNLSHit, ...]
    no_hit_reason: str = ""
    error_message: str = ""


@dataclass(frozen=True)
class _FetchResult:
    html: str
    attempts: int
    http_status: int | None = None
    error_message: str = ""


@dataclass(frozen=True)
class _MappedRecord:
    cnls_id: str
    record: ProteinRecord


def disabled_columns() -> dict[str, object]:
    """Columns used when the optional web-server prediction stage was not run."""

    return {
        "cnls_monopartite_present": None,
        "cnls_monopartite_best_score": None,
        "cnls_monopartite_regions": "",
        "cnls_monopartite_hit_count": 0,
        "cnls_bipartite_present": None,
        "cnls_bipartite_best_score": None,
        "cnls_bipartite_regions": "",
        "cnls_bipartite_hit_count": 0,
        "cnls_category": "not_run",
        "has_classical_nls": None,
        "has_bipartite_nls": None,
        "has_monopartite_nls": None,
        "classical_nls_count_raw": 0,
        "classical_nls_count_merged": 0,
        "bipartite_nls_count_merged": 0,
        "monopartite_nls_count_merged": 0,
        "classical_nls_regions_json": "[]",
        "bipartite_nls_regions_json": "[]",
        "monopartite_nls_regions_json": "[]",
        "best_classical_nls_score": None,
    }


def no_hit_columns() -> dict[str, object]:
    return {
        "cnls_monopartite_present": False,
        "cnls_monopartite_best_score": None,
        "cnls_monopartite_regions": "",
        "cnls_monopartite_hit_count": 0,
        "cnls_bipartite_present": False,
        "cnls_bipartite_best_score": None,
        "cnls_bipartite_regions": "",
        "cnls_bipartite_hit_count": 0,
        "cnls_category": "none",
        "has_classical_nls": False,
        "has_bipartite_nls": False,
        "has_monopartite_nls": False,
        "classical_nls_count_raw": 0,
        "classical_nls_count_merged": 0,
        "bipartite_nls_count_merged": 0,
        "monopartite_nls_count_merged": 0,
        "classical_nls_regions_json": "[]",
        "bipartite_nls_regions_json": "[]",
        "monopartite_nls_regions_json": "[]",
        "best_classical_nls_score": None,
    }


def run_cnls_mapper(
    records: Iterable[ProteinRecord],
    cnls_mapper: CNLSMapperConfig,
    html_dir: Path,
    summary_dir: Path,
) -> dict[tuple[str, str], dict[str, object]]:
    """Run or parse cNLS Mapper results and return final-summary columns by protein key."""

    mapped_records = _mapped_records(records)
    if cnls_mapper.precomputed_html_dir is not None and not cnls_mapper.precomputed_html_dir.is_dir():
        raise FileNotFoundError(
            "Configured cNLS Mapper precomputed HTML directory does not exist: "
            f"{cnls_mapper.precomputed_html_dir}"
        )
    html_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(summary_dir / "cnls_id_mapping.tsv", MAPPING_COLUMNS, _mapping_rows(mapped_records))

    raw_hits: list[CNLSHit] = []
    no_hits: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    error_keys: set[tuple[str, str]] = set()

    fetch_results: dict[str, _FetchResult] = {}
    invalid_ids: set[str] = set()
    network_records: list[_MappedRecord] = []

    for mapped in mapped_records:
        record = mapped.record
        html_path = html_dir / f"{mapped.cnls_id}.html"
        validation_error = _sequence_validation_error(record.sequence)
        if validation_error:
            errors.append(_error_row(mapped, "invalid_sequence", validation_error, 0, None, html_path))
            error_keys.add(_mapped_key(mapped))
            invalid_ids.add(mapped.cnls_id)
            continue

        precomputed_path = (
            cnls_mapper.precomputed_html_dir / html_path.name
            if cnls_mapper.precomputed_html_dir is not None
            else None
        )
        if precomputed_path is not None and precomputed_path.exists():
            html_text = precomputed_path.read_text(encoding="utf-8", errors="replace")
            fetch_results[mapped.cnls_id] = _FetchResult(html=html_text, attempts=0)
            LOGGER.info("Using precomputed cNLS Mapper HTML: %s", precomputed_path)
        elif cnls_mapper.reuse_existing and html_path.exists():
            html_text = html_path.read_text(encoding="utf-8", errors="replace")
            fetch_results[mapped.cnls_id] = _FetchResult(html=html_text, attempts=0)
            LOGGER.info("Reusing cached cNLS Mapper HTML: %s", html_path)
        else:
            network_records.append(mapped)

    if network_records:
        workers = min(cnls_mapper.max_workers, len(network_records))
        LOGGER.info(
            "Submitting %s cNLS Mapper queries with %s worker(s)",
            len(network_records),
            workers,
        )
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cnls") as executor:
            results = executor.map(
                lambda mapped: _fetch_with_delay(mapped, cnls_mapper),
                network_records,
            )
            for mapped, fetch_result in zip(network_records, results):
                fetch_results[mapped.cnls_id] = fetch_result
                html_path = html_dir / f"{mapped.cnls_id}.html"
                if fetch_result.html:
                    html_path.write_text(fetch_result.html, encoding="utf-8")

    for mapped in mapped_records:
        if mapped.cnls_id in invalid_ids:
            continue
        record = mapped.record
        html_path = html_dir / f"{mapped.cnls_id}.html"
        fetch_result = fetch_results[mapped.cnls_id]

        if fetch_result.error_message and not fetch_result.html:
            LOGGER.error(
                "cNLS Mapper failed for %s (%s): %s; other annotation stages remain intact.",
                record.protein_id,
                record.input_name,
                fetch_result.error_message,
            )
            errors.append(
                _error_row(
                    mapped,
                    "request_failed",
                    fetch_result.error_message,
                    fetch_result.attempts,
                    fetch_result.http_status,
                    html_path,
                )
            )
            error_keys.add(_mapped_key(mapped))
        else:
            parse_result = parse_cnls_html(
                fetch_result.html,
                cnls_id=mapped.cnls_id,
                original_protein_id=record.protein_id,
                input_name=record.input_name,
            )
            if parse_result.hits:
                raw_hits.extend(parse_result.hits)
            elif parse_result.no_hit_reason:
                no_hits.append(
                    {
                        "cnls_id": mapped.cnls_id,
                        "original_protein_id": record.protein_id,
                        "input_name": record.input_name,
                        "reason": parse_result.no_hit_reason,
                        "raw_text": _snippet(_html_to_text(fetch_result.html)),
                    }
                )
            else:
                errors.append(
                    _error_row(
                        mapped,
                        "parse_failed",
                        parse_result.error_message or "No parseable cNLS predictions or known no-hit marker were found.",
                        fetch_result.attempts,
                        fetch_result.http_status,
                        html_path,
                    )
                )
                error_keys.add(_mapped_key(mapped))

    merged_hits = merge_overlapping_hits(raw_hits)
    _write_rows(summary_dir / "cnls_raw_predictions.tsv", RAW_COLUMNS, [hit.to_row() for hit in raw_hits])
    _write_rows(summary_dir / "cnls_merged_predictions.tsv", MERGED_COLUMNS, [hit.to_row() for hit in merged_hits])
    _write_rows(summary_dir / "cnls_no_hits.tsv", NO_HIT_COLUMNS, no_hits)
    _write_rows(summary_dir / "cnls_errors.tsv", ERROR_COLUMNS, errors)

    LOGGER.info(
        "cNLS Mapper complete: %s raw hits, %s merged hits, %s no-hit pages, %s errors",
        len(raw_hits),
        len(merged_hits),
        len(no_hits),
        len(errors),
    )
    columns_by_key = _summary_columns_by_key(mapped_records, raw_hits, merged_hits)
    for key in error_keys:
        columns_by_key[key] = disabled_columns()
    return columns_by_key


def _fetch_with_delay(mapped: _MappedRecord, cnls_mapper: CNLSMapperConfig) -> _FetchResult:
    """Fetch one record and pace each worker before it accepts another query."""

    result = _fetch_with_retries(mapped, cnls_mapper)
    if cnls_mapper.request_delay_seconds > 0:
        time.sleep(cnls_mapper.request_delay_seconds)
    return result


def parse_cnls_html(html_text: str, cnls_id: str, original_protein_id: str, input_name: str) -> CNLSParseResult:
    """Parse a cNLS Mapper result page into raw hit rows."""

    hits = tuple(_parse_hits_from_html(html_text, cnls_id, original_protein_id, input_name))
    if hits:
        return CNLSParseResult(hits=hits)

    text = _html_to_text(html_text)

    error_message = _detect_error_page(text)
    if error_message:
        return CNLSParseResult(hits=(), error_message=error_message)

    no_hit_reason = _detect_no_hit_page(text)
    if no_hit_reason:
        return CNLSParseResult(hits=(), no_hit_reason=no_hit_reason)

    if _has_empty_cnls_result_tables(html_text):
        return CNLSParseResult(hits=(), no_hit_reason="no_cNLS_predictions")

    return CNLSParseResult(hits=(), error_message="Unrecognized cNLS Mapper result page.")


def merge_overlapping_hits(hits: Iterable[CNLSHit]) -> tuple[CNLSMergedHit, ...]:
    """Merge overlapping or touching intervals within each protein and cNLS type."""

    grouped: dict[tuple[str, str, str], list[CNLSHit]] = {}
    for hit in hits:
        key = (hit.input_name, hit.original_protein_id, hit.nls_type)
        grouped.setdefault(key, []).append(hit)

    merged: list[CNLSMergedHit] = []
    for (_input_name, _protein_id, _nls_type), group_hits in sorted(grouped.items()):
        group_hits = sorted(group_hits, key=lambda hit: (hit.start, hit.end, -hit.score))
        current: list[CNLSHit] = []
        current_start: int | None = None
        current_end: int | None = None
        for hit in group_hits:
            if current_start is None or current_end is None:
                current = [hit]
                current_start = hit.start
                current_end = hit.end
                continue
            if hit.start <= current_end + 1:
                current.append(hit)
                current_end = max(current_end, hit.end)
                continue
            merged.append(_merged_hit(current, current_start, current_end))
            current = [hit]
            current_start = hit.start
            current_end = hit.end
        if current and current_start is not None and current_end is not None:
            merged.append(_merged_hit(current, current_start, current_end))
    return tuple(merged)


def _mapped_records(records: Iterable[ProteinRecord]) -> list[_MappedRecord]:
    return [_MappedRecord(cnls_id=f"CNLS_{idx:06d}", record=record) for idx, record in enumerate(records, start=1)]


def _mapped_key(mapped: _MappedRecord) -> tuple[str, str]:
    return (mapped.record.input_name, mapped.record.protein_id)


def _mapping_rows(mapped_records: Iterable[_MappedRecord]) -> list[dict[str, object]]:
    return [
        {
            "cnls_id": mapped.cnls_id,
            "original_protein_id": mapped.record.protein_id,
            "input_name": mapped.record.input_name,
            "sequence_length": mapped.record.length,
        }
        for mapped in mapped_records
    ]


def _fetch_with_retries(mapped: _MappedRecord, cnls_mapper: CNLSMapperConfig) -> _FetchResult:
    last_error = ""
    last_status: int | None = None
    for attempt in range(1, cnls_mapper.max_retries + 1):
        try:
            html_text, status = _submit_sequence(mapped, cnls_mapper)
            if status is not None and status >= 400:
                return _FetchResult(html=html_text, attempts=attempt, http_status=status, error_message=f"HTTP {status}")
            return _FetchResult(html=html_text, attempts=attempt, http_status=status)
        except HTTPError as exc:
            last_status = exc.code
            body = exc.read().decode("utf-8", errors="replace")
            if body and (attempt == cnls_mapper.max_retries or exc.code < 500):
                return _FetchResult(html=body, attempts=attempt, http_status=exc.code, error_message=f"HTTP {exc.code}")
            last_error = f"HTTP {exc.code}: {exc.reason}"
        except (OSError, URLError, TimeoutError) as exc:
            last_error = str(exc)
        if attempt < cnls_mapper.max_retries:
            time.sleep(min(5.0, max(1.0, float(attempt))))
    return _FetchResult(html="", attempts=cnls_mapper.max_retries, http_status=last_status, error_message=last_error)


def _submit_sequence(mapped: _MappedRecord, cnls_mapper: CNLSMapperConfig) -> tuple[str, int | None]:
    url = urljoin(f"{cnls_mapper.base_url}/", cnls_mapper.endpoint)
    fasta_text = _single_record_fasta(mapped.cnls_id, mapped.record.sequence)
    body, content_type = _multipart_body(
        [
            ("field", "typedseq", ""),
            ("file", "fileseq", f"{mapped.cnls_id}.fasta", "text/plain", fasta_text.encode("utf-8")),
            ("field", "cut_off", cnls_mapper.cut_off),
            ("field", "linker", cnls_mapper.linker),
            ("field", ".submit", "Predict NLS"),
            ("field", ".cgifields", "cut_off"),
            ("field", ".cgifields", "linker"),
        ]
    )
    request = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": content_type,
            "User-Agent": "hd_pipeline cNLS Mapper optional web client",
        },
    )
    with urlopen(  # noqa: S310 - configured user URL
        request,
        timeout=cnls_mapper.timeout_seconds,
        context=_tls_context(cnls_mapper.tls_ca_bundle),
    ) as response:
        payload = response.read().decode("utf-8", errors="replace")
        return payload, getattr(response, "status", None)


@lru_cache(maxsize=8)
def _tls_context(ca_bundle: str) -> ssl.SSLContext | None:
    """Build a verified HTTPS context from the configured trust store."""

    selection = str(ca_bundle).strip()
    if selection.lower() == "system":
        return None
    if selection.lower() == "certifi":
        try:
            import certifi
        except ImportError as exc:  # pragma: no cover - depends on deployment
            raise RuntimeError(
                "cNLS Mapper is configured with `tls_ca_bundle: certifi`, but certifi is not installed."
            ) from exc
        selection = certifi.where()
    path = Path(selection).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Configured cNLS Mapper CA bundle does not exist: {path}")
    return ssl.create_default_context(cafile=str(path))


def _multipart_body(parts: list[tuple[object, ...]]) -> tuple[bytes, str]:
    boundary = f"----hdPipelineCNLS{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for part in parts:
        kind = str(part[0])
        if kind == "field":
            _, name, value = part
            chunks.append(f"--{boundary}\r\n".encode("utf-8"))
            chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
            chunks.append(str(value).encode("utf-8"))
            chunks.append(b"\r\n")
        elif kind == "file":
            _, name, filename, content_type, payload = part
            chunks.append(f"--{boundary}\r\n".encode("utf-8"))
            chunks.append(
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8")
            )
            chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
            chunks.append(bytes(payload))
            chunks.append(b"\r\n")
        else:  # pragma: no cover - internal guard
            raise ValueError(f"Unknown multipart part kind: {kind}")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _single_record_fasta(cnls_id: str, sequence: str) -> str:
    sequence = re.sub(r"\s+", "", str(sequence))
    return f">{cnls_id}\n" + "\n".join(wrap(sequence, width=80)) + "\n"


def _sequence_validation_error(sequence: str) -> str:
    sequence = re.sub(r"\s+", "", str(sequence)).upper()
    if len(sequence) < 11:
        return "cNLS Mapper accepts sequences of at least 11 amino acids."
    if len(sequence) > 4999:
        return "cNLS Mapper accepts sequences up to 4999 amino acids."
    if re.search(r"[BXZ]", sequence):
        return "cNLS Mapper rejects non-amino-acid codes B, X, and Z."
    return ""


def _parse_hits_from_text(text: str, cnls_id: str, original_protein_id: str, input_name: str) -> list[CNLSHit]:
    hits: list[CNLSHit] = []
    seen: set[tuple[str, int, int, float, str]] = set()
    for nls_type, section_lines in _typed_sections(text):
        candidates: list[str] = list(section_lines)
        for idx in range(len(section_lines)):
            for width in (2, 3, 4):
                window = section_lines[idx : idx + width]
                if len(window) == width:
                    candidates.append(" ".join(window))
        for candidate in candidates:
            hit = _parse_candidate_line(candidate, nls_type, cnls_id, original_protein_id, input_name)
            if hit is None:
                continue
            key = (hit.nls_type, hit.start, hit.end, round(hit.score, 6), hit.sequence)
            if key in seen:
                continue
            seen.add(key)
            hits.append(hit)
    hits.sort(key=lambda hit: (hit.original_protein_id, hit.nls_type, hit.start, hit.end, -hit.score))
    return hits

def _parse_hits_from_html(html_text: str, cnls_id: str, original_protein_id: str, input_name: str) -> list[CNLSHit]:
    hits: list[CNLSHit] = []
    seen: set[tuple[str, int, int, float, str]] = set()

    for table_html in re.findall(r"(?is)<table\b[^>]*>(.*?)</table>", html_text or ""):
        header_text = _html_to_text(table_html).replace("\n", " ").lower()

        if "predicted monopartite nls" in header_text:
            nls_type = "monopartite"
        elif "predicted bipartite nls" in header_text:
            nls_type = "bipartite"
        else:
            continue

        rows = re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", table_html)
        if len(rows) < 3:
            continue

        data_row = rows[-1]
        cells = re.findall(r"(?is)<td\b[^>]*>(.*?)</td>", data_row)
        if len(cells) < 3:
            continue

        positions = [_clean_code_text(_html_to_text(code)) for code in re.findall(r"(?is)<code\b[^>]*>(.*?)</code>", cells[0])]
        sequences = [_clean_code_text(_html_to_text(code)) for code in re.findall(r"(?is)<code\b[^>]*>(.*?)</code>", cells[1])]
        scores = [_clean_code_text(_html_to_text(code)) for code in re.findall(r"(?is)<code\b[^>]*>(.*?)</code>", cells[2])]

        positions = [p for p in positions if p]
        sequences = [s for s in sequences if s]
        scores = [s for s in scores if s]

        n = min(len(positions), len(sequences), len(scores))

        for i in range(n):
            try:
                start = int(float(positions[i]))
                sequence = sequences[i].upper()
                score = float(scores[i])
            except ValueError:
                continue

            if not sequence:
                continue

            end = start + len(sequence) - 1

            hit = CNLSHit(
                cnls_id=cnls_id,
                original_protein_id=original_protein_id,
                input_name=input_name,
                nls_type=nls_type,
                start=start,
                end=end,
                score=score,
                sequence=sequence,
                raw_text=f"{nls_type} Pos={start} Seq={sequence} Score={score}",
            )

            key = (hit.nls_type, hit.start, hit.end, round(hit.score, 6), hit.sequence)
            if key in seen:
                continue

            seen.add(key)
            hits.append(hit)

    hits.sort(key=lambda hit: (hit.original_protein_id, hit.nls_type, hit.start, hit.end, -hit.score))
    return hits


def _clean_code_text(value: str) -> str:
    return re.sub(r"\s+", "", str(value or "")).strip()

def _typed_sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    current_type = ""
    current_lines: list[str] = []
    for line in text.splitlines():
        lowered = line.lower()
        next_type = ""
        if "monopartite" in lowered:
            next_type = "monopartite"
        elif "bipartite" in lowered:
            next_type = "bipartite"
        if next_type:
            if current_type and current_lines:
                sections.append((current_type, current_lines))
            current_type = next_type
            current_lines = [line]
            continue
        if current_type:
            current_lines.append(line)
    if current_type and current_lines:
        sections.append((current_type, current_lines))
    return sections


def _parse_candidate_line(
    line: str,
    nls_type: str,
    cnls_id: str,
    original_protein_id: str,
    input_name: str,
) -> CNLSHit | None:
    cleaned = re.sub(r"\s+", " ", line).strip()
    if not cleaned or "no " in cleaned.lower() and "nls" in cleaned.lower():
        return None
    motif, motif_span = _extract_motif(cleaned)
    if not motif:
        return None
    score, score_span = _extract_score(cleaned)
    if score is None or _looks_like_row_number_score(cleaned, score, score_span, motif_span):
        return None
    start, end = _extract_coordinates(cleaned, motif, motif_span, score_span)
    if start is None:
        return None
    if end is None:
        end = start + len(motif) - 1
    if end < start or end - start + 1 > 120:
        return None
    return CNLSHit(
        cnls_id=cnls_id,
        original_protein_id=original_protein_id,
        input_name=input_name,
        nls_type=nls_type,
        start=int(start),
        end=int(end),
        score=float(score),
        sequence=motif,
        raw_text=_snippet(cleaned),
    )


def _extract_motif(line: str) -> tuple[str, tuple[int, int] | None]:
    best: tuple[str, tuple[int, int]] | None = None
    for match in re.finditer(r"[A-Za-z]{3,80}", line):
        token = match.group(0).upper()
        if token in _STOPWORD_MOTIFS or len(token) > 80:
            continue
        if not set(token).issubset(_AMINO_ACID_ALPHABET):
            continue
        if "K" not in token and "R" not in token:
            continue
        if best is None or len(token) > len(best[0]):
            best = (token, match.span())
    if best is None:
        return "", None
    return best


def _extract_score(line: str) -> tuple[float | None, tuple[int, int] | None]:
    labelled = list(re.finditer(r"score\s*[:=]\s*(\d+(?:\.\d+)?)", line, flags=re.IGNORECASE))
    if labelled:
        match = labelled[-1]
        return float(match.group(1)), match.span(1)

    number_matches = list(re.finditer(r"(?<![A-Za-z])(\d+(?:\.\d+)?)(?![A-Za-z])", line))
    plausible = [match for match in number_matches if _plausible_score(match.group(1))]
    if not plausible:
        return None, None
    if len(plausible) == 1 and plausible[0].span() == number_matches[0].span() and plausible[0].start() <= 2:
        return None, None
    match = plausible[-1]
    return float(match.group(1)), match.span(1)


def _plausible_score(value: str) -> bool:
    try:
        numeric = float(value)
    except ValueError:
        return False
    return 0 <= numeric <= 20 and not math.isnan(numeric)


def _looks_like_row_number_score(
    line: str,
    score: float,
    score_span: tuple[int, int] | None,
    motif_span: tuple[int, int] | None,
) -> bool:
    if score_span is None or motif_span is None or "score" in line.lower():
        return False
    if score > 4 or score_span[1] > motif_span[0]:
        return False
    return bool(re.search(r"\d{1,5}\s*[-–]\s*\d{1,5}", line))


def _extract_coordinates(
    line: str,
    motif: str,
    motif_span: tuple[int, int] | None,
    score_span: tuple[int, int] | None,
) -> tuple[int | None, int | None]:
    for match in re.finditer(r"(\d{1,5})\s*[-–]\s*(\d{1,5})", line):
        start = int(match.group(1))
        end = int(match.group(2))
        if 0 < start <= end and end - start + 1 <= 120:
            return start, end

    ints = [match for match in re.finditer(r"(?<![A-Za-z.])(\d{1,5})(?![A-Za-z.])", line)]
    if score_span is not None:
        ints = [match for match in ints if match.span() != score_span]
    if motif_span is None:
        values = [int(match.group(1)) for match in ints]
        if len(values) >= 2:
            return values[-2], values[-1]
        if len(values) == 1:
            return values[0], values[0] + len(motif) - 1
        return None, None

    before = [int(match.group(1)) for match in ints if match.end() <= motif_span[0]]
    after = [int(match.group(1)) for match in ints if match.start() >= motif_span[1]]
    if len(before) >= 2:
        return before[-2], before[-1]
    if len(after) >= 2:
        return after[0], after[1]
    if before:
        return before[-1], before[-1] + len(motif) - 1
    if after:
        return after[0], after[0] + len(motif) - 1
    return None, None


def _detect_error_page(text: str) -> str:
    lowered = text.lower()
    patterns = [
        r"query sequence should be\s*>\s*10\s*aa",
        r"sequence should be\s*>\s*10\s*aa",
        r"sequence should be\s*<\s*5000",
        r"too long",
        r"prohibited",
        r"non-amino acid",
        r"invalid sequence",
    ]
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            return _snippet(text)
    return ""


def _detect_no_hit_page(text: str) -> str:
    lowered = text.lower()
    patterns = [
        r"no\s+(?:predicted\s+)?(?:putative\s+)?nls",
        r"no\s+(?:monopartite\s+or\s+bipartite\s+)?nls",
        r"nls\w*\s+(?:is|are|was|were)\s+not\s+found",
        r"not\s+found\s+.*nls",
    ]
    for pattern in patterns:
        if re.search(pattern, lowered):
            return "no_cNLS_predictions"
    return ""


def _html_to_text(html_text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html_text or "")
    text = re.sub(r"(?i)<br\s*/?>|</(?:p|div|tr|table|h[1-6]|li)>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = unescape(text).replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _merged_hit(hits: list[CNLSHit], start: int, end: int) -> CNLSMergedHit:
    best = max(hits, key=lambda hit: (hit.score, -(hit.end - hit.start + 1)))
    first = hits[0]
    return CNLSMergedHit(
        cnls_id=first.cnls_id,
        original_protein_id=first.original_protein_id,
        input_name=first.input_name,
        nls_type=first.nls_type,
        merged_start=start,
        merged_end=end,
        best_score=best.score,
        hit_count=len(hits),
        best_motif=best.sequence,
    )


def _summary_columns_by_key(
    mapped_records: Iterable[_MappedRecord],
    raw_hits: Iterable[CNLSHit],
    merged_hits: Iterable[CNLSMergedHit],
) -> dict[tuple[str, str], dict[str, object]]:
    by_key = {(mapped.record.input_name, mapped.record.protein_id): no_hit_columns() for mapped in mapped_records}
    raw_counts: dict[tuple[str, str], int] = {}
    for hit in raw_hits:
        key = (hit.input_name, hit.original_protein_id)
        raw_counts[key] = raw_counts.get(key, 0) + 1

    merged_by_key: dict[tuple[str, str], list[CNLSMergedHit]] = {}
    for hit in merged_hits:
        merged_by_key.setdefault((hit.input_name, hit.original_protein_id), []).append(hit)

    for key, hits in merged_by_key.items():
        regions = [_region_payload(hit) for hit in hits]
        bipartite = [region for region in regions if region["type"] == "bipartite"]
        monopartite = [region for region in regions if region["type"] == "monopartite"]
        best_score = max((float(region["best_score"]) for region in regions), default=None)
        by_key[key] = {
            "cnls_monopartite_present": bool(monopartite),
            "cnls_monopartite_best_score": max(
                (float(region["best_score"]) for region in monopartite), default=None
            ),
            "cnls_monopartite_regions": _format_summary_regions(monopartite),
            "cnls_monopartite_hit_count": len(monopartite),
            "cnls_bipartite_present": bool(bipartite),
            "cnls_bipartite_best_score": max(
                (float(region["best_score"]) for region in bipartite), default=None
            ),
            "cnls_bipartite_regions": _format_summary_regions(bipartite),
            "cnls_bipartite_hit_count": len(bipartite),
            "cnls_category": _cnls_category(bool(monopartite), bool(bipartite)),
            "has_classical_nls": bool(regions),
            "has_bipartite_nls": bool(bipartite),
            "has_monopartite_nls": bool(monopartite),
            "classical_nls_count_raw": raw_counts.get(key, 0),
            "classical_nls_count_merged": len(regions),
            "bipartite_nls_count_merged": len(bipartite),
            "monopartite_nls_count_merged": len(monopartite),
            "classical_nls_regions_json": json.dumps(regions, sort_keys=True),
            "bipartite_nls_regions_json": json.dumps(bipartite, sort_keys=True),
            "monopartite_nls_regions_json": json.dumps(monopartite, sort_keys=True),
            "best_classical_nls_score": best_score,
        }

    for key, raw_count in raw_counts.items():
        by_key.setdefault(key, no_hit_columns())["classical_nls_count_raw"] = raw_count
    return by_key


def _format_summary_regions(regions: Iterable[dict[str, object]]) -> str:
    return ";".join(f"{region['start']}-{region['end']}" for region in regions)


def _cnls_category(monopartite: bool, bipartite: bool) -> str:
    if monopartite and bipartite:
        return "both"
    if monopartite:
        return "monopartite_only"
    if bipartite:
        return "bipartite_only"
    return "none"


def _region_payload(hit: CNLSMergedHit) -> dict[str, object]:
    return {
        "type": hit.nls_type,
        "start": hit.merged_start,
        "end": hit.merged_end,
        "best_score": hit.best_score,
        "hit_count": hit.hit_count,
        "best_motif": hit.best_motif,
        "source": SOURCE_NAME,
    }


def _write_rows(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _error_row(
    mapped: _MappedRecord,
    error_type: str,
    message: str,
    attempts: int,
    http_status: int | None,
    html_path: Path,
) -> dict[str, object]:
    return {
        "cnls_id": mapped.cnls_id,
        "original_protein_id": mapped.record.protein_id,
        "input_name": mapped.record.input_name,
        "error_type": error_type,
        "message": message,
        "attempts": attempts,
        "http_status": "" if http_status is None else http_status,
        "html_path": str(html_path),
    }


def _snippet(value: str) -> str:
    value = re.sub(r"\s+", " ", str(value)).strip()
    if len(value) <= MAX_SNIPPET_CHARS:
        return value
    return value[: MAX_SNIPPET_CHARS - 3] + "..."

def _has_empty_cnls_result_tables(html_text: str) -> bool:
    found_prediction_table = False

    for table_html in re.findall(r"(?is)<table\b[^>]*>(.*?)</table>", html_text or ""):
        header_text = _html_to_text(table_html).replace("\n", " ").lower()

        if "predicted monopartite nls" not in header_text and "predicted bipartite nls" not in header_text:
            continue

        found_prediction_table = True
        rows = re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", table_html)
        if len(rows) < 3:
            continue

        data_row = rows[-1]
        cells = re.findall(r"(?is)<td\b[^>]*>(.*?)</td>", data_row)
        if len(cells) < 3:
            continue

        codes = [
            _clean_code_text(_html_to_text(code))
            for code in re.findall(r"(?is)<code\b[^>]*>(.*?)</code>", data_row)
        ]
        codes = [code for code in codes if code]

        if codes:
            return False

    return found_prediction_table
