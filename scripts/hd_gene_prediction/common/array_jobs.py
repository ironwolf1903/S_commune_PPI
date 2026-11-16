"""Frozen, disjoint work partitions shared by Miniprot and AUGUSTUS arrays."""
from __future__ import annotations

import json
from pathlib import Path

from .provenance import atomic_write_json, configuration_hash, sha256_file


def add_array_arguments(parser) -> None:
    parser.add_argument("--phase", choices=("all", "prepare", "worker", "collect"), default="all")
    parser.add_argument("--array-plan", type=Path)
    parser.add_argument("--array-index", type=int)


def partition_units(weights: dict[str, int], work_units_per_task: int) -> list[list[str]]:
    """Build deterministic length-balanced tasks with a strict unit-count cap."""
    if (isinstance(work_units_per_task, bool) or not isinstance(work_units_per_task, int)
            or work_units_per_task < 1 or not weights):
        raise ValueError("Array requires work_units_per_task >= 1 and nonempty work")
    if any(isinstance(weight, bool) or not isinstance(weight, int) or weight < 1
           for weight in weights.values()):
        raise ValueError("Array work-unit weights must be positive integers")
    count = (len(weights) + work_units_per_task - 1) // work_units_per_task
    groups = [[] for _ in range(count)]
    totals = [0] * len(groups)
    for key in sorted(weights, key=lambda k: (-weights[k], k)):
        available = [i for i, group in enumerate(groups)
                     if len(group) < work_units_per_task]
        index = min(available, key=lambda i: (totals[i], len(groups[i]), i))
        groups[index].append(key)
        totals[index] += weights[key]
    return [sorted(group) for group in groups]


def prepare_plan(path: Path, stage: str, weights: dict[str, int], work_units_per_task: int,
                 fingerprint: dict) -> dict:
    if path.exists():
        raise FileExistsError(f"Array plan already exists; choose a new run path: {path}")
    partitions = partition_units(weights, work_units_per_task)
    plan = {"stage": stage, "fingerprint": configuration_hash(fingerprint),
            "work_units_per_task": work_units_per_task,
            "work_unit_count": len(weights), "task_count": len(partitions),
            "partitions": partitions}
    atomic_write_json(path, plan)
    return plan


def verify_plan(path: Path, stage: str, keys, fingerprint: dict) -> dict:
    plan = json.loads(path.read_text())
    flattened = [key for group in plan["partitions"] for key in group]
    if (plan["stage"] != stage or plan["fingerprint"] != configuration_hash(fingerprint)
            or sorted(flattened) != sorted(keys) or len(set(flattened)) != len(flattened)):
        raise ValueError("Array plan no longer matches inputs/configuration; prepare a new run")
    return plan


def worker_keys(plan: dict, index: int | None) -> set[str]:
    if index is None or not 0 <= index < len(plan["partitions"]):
        raise ValueError("Array index is missing or out of bounds")
    return set(plan["partitions"][index])


def code_hash(directory: Path) -> str:
    """Invalidate jobs if implementation changes between submission and collection."""
    return configuration_hash({str(p.relative_to(directory)): sha256_file(p)
                               for p in sorted(directory.rglob("*.py"))})
