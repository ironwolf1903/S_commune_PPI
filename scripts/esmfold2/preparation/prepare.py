"""Stage 01: validate allele-labelled inputs and snapshot a deterministic array."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from ..common import (PIPELINE, digest, file_sha, load_config, lock, parse_id,
                    read_fasta, save_json, write_tsv)


def prepare(config_path):
    config = load_config(config_path)
    out = Path(config["output"]["directory"])
    targets, excluded, seen, sources = [], [], set(), []
    for entry in config["inputs"]["fastas"]:
        sources.append({**entry, "sha256": file_sha(entry["path"])})
        for protein_id, sequence in read_fasta(entry["path"]):
            if protein_id in seen:
                raise ValueError(f"Duplicate ID across FASTAs: {protein_id}")
            seen.add(protein_id)
            metadata = parse_id(protein_id, entry["source"])
            reason = None
            if metadata["sublocus"] not in config["inputs"]["subloci"]:
                reason = "sublocus_not_selected"
            elif entry["source"] == "reference" and "_ref_" not in protein_id:
                reason = "not_a_labelled_reference"
            elif not metadata["assigned"]:
                reason = "unassigned_or_ambiguous_allele"
            elif len(sequence) > config["execution"]["max_sequence_length"]:
                reason = "exceeds_configured_length_limit"
            if reason:
                excluded.append({**metadata, "reason": reason})
                continue
            targets.append({
                **metadata, "sequence": sequence, "length": len(sequence),
                "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(), "target_key": digest(protein_id)[:20],
                "source_fasta": entry["path"],
            })
    if not targets:
        raise ValueError("No eligible proteins: supply allele-labelled FASTAs")
    if config["inputs"]["require_assigned_predictions"] and not any(
        t["source"] == "predicted" for t in targets
    ):
        raise ValueError(
            "No assigned predicted proteins. Current Aax/Abx records are excluded; "
            "supply the future allele-labelled FASTA before preparing this run."
        )
    targets.sort(key=lambda t: (t["length"], t["protein_id"]))
    size = config["execution"]["targets_per_task"]
    for index, target in enumerate(targets):
        target["task_index"] = index // size
    regions = []
    if config["qc"]["regions_tsv"]:
        from ..common import read_tsv
        lengths = {t["protein_id"]: t["length"] for t in targets}
        for row in read_tsv(config["qc"]["regions_tsv"]):
            if row["protein_id"] not in lengths:
                continue
            start, end = int(row["start"]), int(row["end"])
            if not 1 <= start <= end <= lengths[row["protein_id"]]:
                raise ValueError(f"Invalid region: {row}")
            regions.append({**row, "start": start, "end": end})
    manifest = {
        "schema_version": 1, "config": config, "inputs": sources,
        "targets": targets, "excluded": excluded, "regions": regions,
        "task_count": (len(targets) + size - 1) // size,
        "code": {str(p.relative_to(PIPELINE)): file_sha(p) for p in sorted(PIPELINE.rglob("*.py"))},
    }
    manifest["fingerprint"] = digest(manifest)
    directory = out / "manifests" / manifest["fingerprint"][:16]
    with lock(out / ".prepare.lock"):
        path = directory / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Manifest collision")
        save_json(path, manifest)
        fields = ["protein_id", "target_key", "source", "allele", "hd_class",
                  "length", "sequence_sha256", "task_index"]
        write_tsv(directory / "targets.tsv", targets, fields)
        write_tsv(directory / "excluded.tsv", excluded, ["protein_id", "source", "reason"])
        save_json(directory / "summary.json", {
            "eligible": len(targets), "excluded": len(excluded),
            "models_requested": len(targets) * len(config["model"]["seeds"]),
            "by_class": dict(Counter(t["hd_class"] for t in targets)),
            "by_source": dict(Counter(t["source"] for t in targets)),
            "tasks": manifest["task_count"],
        })
    print(path)
    return path
