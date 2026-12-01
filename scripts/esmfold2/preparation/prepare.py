"""Stage 01: validate allele-labelled inputs and snapshot a deterministic array."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from ..common import (PIPELINE, digest, file_sha, load_config, lock, parse_id,
                    read_fasta, read_tsv, save_json, write_tsv)


def prepare(config_path, run_name=None, smoke=False):
    config = load_config(config_path, run_name)
    if smoke:
        config["output"]["directory"] = str(Path(config["output"]["directory"]) / "smoke")
        config["execution"]["targets_per_task"] = 1
        config["execution"]["reuse_from"] = []  # Smoke must exercise inference.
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
    input_count = len(targets)
    deduplication = []
    catalogue = config["inputs"].get("allele_directory")
    if catalogue:
        from .catalogue import attach_catalogue, deduplicate
        extra_sources = attach_catalogue(targets, catalogue)
        targets, deduplication = deduplicate(targets)
        for relative in ("assignments/allele_assignment.tsv", "assignments/gene_numbering.tsv",
                         "references/reference_cluster_membership.tsv"):
            path = Path(catalogue) / "tables" / relative
            sources.append({"path": str(path), "source": "allele_metadata", "sha256": file_sha(path)})
        for path in extra_sources:
            sources.append({"path": str(path), "source": "reference_cluster_evidence", "sha256": file_sha(path)})
    pair_rows = []
    variants = {}
    if config.get("run", {}).get("literature_test"):
        from .literature import build_panel
        targets, pair_rows, variants, panel_sources = build_panel(targets, config)
        sources.extend(panel_sources)
        deduplication = [r for r in deduplication if r["target_key"] in variants]
    elif config.get("run", {}).get("mode") == "multimer":
        from .catalogue import make_pairs
        pairs_path = config["run"]["pairs_tsv"]
        specs = read_tsv(pairs_path) if pairs_path else None
        targets = make_pairs(targets, specs, config["execution"]["max_sequence_length"])
        by_id = {row["pair_id"]: row for row in specs}
        for target in targets:
            pair_id = target["protein_id"]
            row = by_id[pair_id]
            left, right = (chain["protein_id"] for chain in target["chains"])
            pair_rows.append({"pair_id": pair_id, "protein_a": left, "protein_b": right,
                              "expected_label": row.get("expected_label") or "unknown",
                              "evidence_basis": row.get("evidence_basis") or ""})
        sources.append({"path": pairs_path, "source": "pairs",
                        "selection_sha256": digest(sorted((row["pair_id"], row["protein_a"], row["protein_b"])
                                                          for row in pair_rows))})
    if smoke:
        targets = [max(targets, key=lambda t: (t["length"], t["protein_id"]))]
        keys = {t["target_key"] for t in targets}
        deduplication = [r for r in deduplication if r["target_key"] in keys]
    targets.sort(key=lambda t: (t["length"], t["protein_id"]))
    from .resources import auto_resources
    resource_plan = None if smoke else auto_resources(config, targets)
    size = config["execution"]["targets_per_task"]
    for index, target in enumerate(targets):
        target["task_index"] = index // size
    regions = []
    if config["qc"]["regions_tsv"]:
        lengths = {t["protein_id"]: t["length"] for t in targets}
        for row in read_tsv(config["qc"]["regions_tsv"]):
            if row["protein_id"] not in lengths:
                continue
            start, end = int(row["start"]), int(row["end"])
            if not 1 <= start <= end <= lengths[row["protein_id"]]:
                raise ValueError(f"Invalid region: {row}")
            regions.append({**row, "start": start, "end": end})
    manifest = {
        "schema_version": 2, "config": config, "inputs": sources, "smoke": smoke,
        "targets": targets, "excluded": excluded, "regions": regions,
        "task_count": (len(targets) + size - 1) // size,
        "code": {str(p.relative_to(PIPELINE)): file_sha(p) for p in sorted(PIPELINE.rglob("*.py"))},
    }
    if variants:
        manifest["panel_variants"] = variants
    if resource_plan:
        manifest["resource_plan"] = resource_plan
    manifest["fingerprint"] = digest(manifest)
    directory = out / "manifests" / manifest["fingerprint"][:16]
    with lock(out / ".prepare.lock"):
        path = directory / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Manifest collision")
        save_json(path, manifest)
        if pair_rows and not (directory / "pairs.tsv").exists():
            selected_ids = {t["protein_id"] for t in targets}
            fields = ["pair_id", "protein_a", "protein_b", "expected_label", "evidence_basis"]
            if variants:
                fields[1:1] = ["gene_a", "gene_b"]
            write_tsv(directory / "pairs.tsv", [r for r in pair_rows if r["pair_id"] in selected_ids], fields)
        if resource_plan:
            save_json(directory / "resource_plan.json", resource_plan)
        fields = ["protein_id", "target_key", "source", "allele", "hd_class",
                  "length", "sequence_sha256", "task_index"]
        write_tsv(directory / "targets.tsv", targets, fields)
        if catalogue:
            write_tsv(directory / "deduplication.tsv", deduplication,
                      ["protein_id", "original_protein_id", "representative_id", "target_key",
                       "allele", "hd_type", "hd_gene", "cluster_label", "source", "source_fasta",
                       "length", "sequence_sha256", "group_size", "is_representative", "relative_directory"])
        write_tsv(directory / "excluded.tsv", excluded, ["protein_id", "source", "reason"])
        save_json(directory / "summary.json", {
            "eligible": len(targets), "excluded": len(excluded),
            "eligible_input_records": input_count,
            "represented_input_records": sum(t.get("member_count", 1) for t in targets),
            "deduplication": "exact sequence AND allele AND HD family AND cluster" if catalogue else "disabled",
            "models_requested": len(targets) * len(config["model"]["seeds"]),
            "by_class": dict(Counter(t["hd_class"] for t in targets)),
            "by_source": dict(Counter(t["source"] for t in targets)),
            "tasks": manifest["task_count"],
        })
        if smoke:
            save_json(out / "manifests/latest.json", manifest)
    print(path)
    return path
