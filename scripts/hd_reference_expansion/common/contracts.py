"""Atomic contracts for cleaned and subsequently HMM-validated candidates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from hd_gene_prediction.common.provenance import atomic_write_json

from .models import CandidateProtein

CONTRACT_SCHEMA = "candidate_contract_v1"
TUPLE_FIELDS = {
    "all_accessions", "query_ids", "self_hit_reasons", "anchor_gene_labels",
    "auxiliary_flags", "library_exclusion_reasons",
}


def write_candidate_contract(path: Path, candidates: Iterable[CandidateProtein]) -> None:
    records = [
        asdict(item)
        for item in sorted(candidates, key=lambda value: (value.locus, value.accession))
    ]
    atomic_write_json(path, {"schema": CONTRACT_SCHEMA, "candidates": records})


def load_candidate_contract(path: Path) -> dict[str, list[CandidateProtein]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != CONTRACT_SCHEMA or not isinstance(payload.get("candidates"), list):
        raise ValueError(f"Unsupported candidate contract: {path}")
    result = {"mat_Aa": [], "mat_Ab": []}
    seen: set[tuple[str, str]] = set()
    for raw in payload["candidates"]:
        if not isinstance(raw, dict):
            raise ValueError(f"Malformed candidate contract record in {path}")
        values = dict(raw)
        for field in TUPLE_FIELDS:
            values[field] = tuple(values.get(field, ()))
        candidate = CandidateProtein(**values)
        key = (candidate.locus, candidate.accession)
        if candidate.locus not in result or key in seen:
            raise ValueError(f"Invalid or duplicate candidate key in {path}: {key}")
        digest = hashlib.sha256(candidate.sequence.encode("ascii")).hexdigest()
        if digest != candidate.sequence_sha256:
            raise ValueError(f"Candidate sequence hash mismatch in {path}: {key}")
        result[candidate.locus].append(candidate)
        seen.add(key)
    return result
