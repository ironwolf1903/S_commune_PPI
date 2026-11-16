#!/usr/bin/env python3
"""Join assigned allele names to cached contextual states and deduplicate exactly."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.tree.shared.common import (load_config, output_root, parse_identifier, read_fasta,
    read_tsv, resolve_path, selected_classes, sequence_hash, sha256_file, write_fasta,
    write_json, write_tsv)
import yaml


CATALOG_COLUMNS = ("leaf_id", "original_protein_id", "assigned_protein_id", "allele",
    "sublocus", "hd_type", "hd_class", "role", "sequence_sha256", "sequence_length",
    "residue_h5", "residue_dataset", "source_dataset", "sequence")
LEAF_COLUMNS = ("leaf_id", "hd_class", "role", "alleles", "n_sequences", "n_predicted",
    "n_references", "sequence_sha256", "sequence_length", "representative_original_id",
    "residue_h5", "residue_dataset", "sequence")
MEMBER_COLUMNS = ("leaf_id", "hd_class", "allele", "original_protein_id", "assigned_protein_id",
    "role", "allele_variant", "allele_sequence_count", "label")


def load_embedding_catalog(config: dict) -> tuple[dict[str, dict], list[dict]]:
    path = Path(config["inputs"]["embedding_config"])
    generation = yaml.safe_load(path.read_text())["embedding"]
    records, provenance = {}, []
    region = config["preparation"]["region"]
    selected = set(selected_classes(config))
    for name, item in sorted(generation["inputs"].items()):
        directory = resolve_path(item["output_dir"], path.parent)
        fasta = resolve_path(item["fasta"], path.parent)
        if region == "pre_homeodomain":
            directory = directory / "slices" / region
            fasta = directory / "sequences.faa"
        # Exclude irrelevant subloci before requiring caches.
        sequences = read_fasta(fasta)
        relevant = {identifier: sequence for identifier, sequence in sequences.items()
                    if parse_identifier(identifier)[1] in selected}
        if not relevant:
            continue
        metadata_path = directory / "metadata.tsv"
        metadata = {row["protein_id"]: row for row in read_tsv(metadata_path)}
        h5_path = directory / "per_residue_embeddings.h5"
        if not h5_path.is_file():
            raise ValueError(f"Cached residue embeddings required: {h5_path}")
        for identifier, sequence in relevant.items():
            if identifier in records:
                raise ValueError(f"Duplicate protein ID across embedding datasets: {identifier}")
            row = metadata.get(identifier)
            if row is None or int(row["sequence_length"]) != len(sequence):
                raise ValueError(f"FASTA/metadata ID or sequence-length mismatch: {identifier}")
            records[identifier] = dict(original_protein_id=identifier, sequence=sequence,
                residue_h5=str(h5_path), residue_dataset=row["residue_dataset"],
                source_dataset=name, role="reference" if item.get("reference", False) else "predicted")
        provenance.append(dict(dataset=name, fasta=str(fasta), fasta_sha256=sha256_file(fasta),
            metadata=str(metadata_path), metadata_sha256=sha256_file(metadata_path),
            residue_h5=str(h5_path), proteins=len(relevant)))
    return records, provenance


def join_assignments(records: dict[str, dict], assignments: list[dict], selected: set[str],
                     include_references: bool) -> list[dict]:
    joined, seen = [], set()
    for row in assignments:
        allele = row["assigned_allele"]
        if not allele or row["inferred_sublocus"] not in {"mat_" + name[:2] for name in selected}:
            continue
        original = row["original_protein_id"]
        if original in seen:
            raise ValueError(f"Repeated assigned protein ID: {original}")
        seen.add(original)
        if original not in records:
            raise ValueError(f"Assigned protein missing from embedding cache: {original}")
        source = records[original]
        if source["role"] != "predicted":
            raise ValueError(f"Predicted assignment points to a reference: {original}")
        renamed = row["renamed_protein_id"]
        parsed_allele, hd_class = parse_identifier(renamed)
        if parsed_allele != allele or hd_class != allele[:2] + row["hd_type"]:
            raise ValueError(f"Assigned name disagrees with allele/HD type: {renamed}")
        joined.append(source | dict(assigned_protein_id=renamed, allele=allele,
            hd_class=hd_class, sublocus="mat_" + hd_class[:2], hd_type=hd_class[2:]))
    if include_references:
        for identifier, source in sorted(records.items()):
            if source["role"] != "reference":
                continue
            allele, hd_class = parse_identifier(identifier)
            joined.append(source | dict(assigned_protein_id=identifier, allele=allele,
                hd_class=hd_class, sublocus="mat_" + hd_class[:2], hd_type=hd_class[2:]))
    return joined


def load_outgroups(config: dict) -> list[dict]:
    table = config["inputs"]["outgroups"]
    if not table:
        return []
    path = Path(table)
    selected = set(selected_classes(config))
    rows = []
    for row in read_tsv(path):
        if row["hd_class"] not in selected:
            continue
        identifier = row["protein_id"]
        fasta = resolve_path(row["sequence_file"], path.parent)
        sequence = read_fasta(fasta).get(identifier)
        if not sequence:
            raise ValueError(f"Outgroup {identifier} missing from {fasta}")
        residue_h5 = str(resolve_path(row["residue_h5"], path.parent)) if row.get("residue_h5") else ""
        if config["alignment"]["engine"] == "vcmsa" and (not residue_h5 or not row.get("residue_dataset")):
            raise ValueError(f"vcMSA outgroup {identifier} requires matching cached residue embeddings")
        hd_class = row["hd_class"]
        rows.append(dict(original_protein_id=identifier, assigned_protein_id=identifier,
            allele="", sublocus="mat_" + hd_class[:2], hd_type=hd_class[2:],
            hd_class=hd_class, role="outgroup", sequence=sequence,
            residue_h5=residue_h5, residue_dataset=row.get("residue_dataset", ""),
            source_dataset=row.get("source", "outgroup_table")))
    return rows


def deduplicate(records: list[dict], enabled: bool = True) -> tuple[list[dict], list[dict], list[dict]]:
    """Collapse exact sequences within HD class, preserving every allele membership."""
    groups = defaultdict(list)
    for record in records:
        sequence = record["sequence"]
        if set(sequence) - set("ACDEFGHIKLMNPQRSTVWYBXZJUO"):
            raise ValueError(f"Unaligned protein contains gap/stop/invalid character: {record['original_protein_id']}")
        digest = sequence_hash(sequence)
        # Outgroup/ingroup exact identity is scientifically incompatible with rooting.
        role_key = "outgroup" if record["role"] == "outgroup" else "ingroup"
        key = (record["hd_class"], digest, role_key,
               "" if enabled else record["original_protein_id"])
        groups[key].append(record | dict(sequence_sha256=digest, sequence_length=len(sequence)))
    identity_roles = defaultdict(set)
    for key in groups:
        identity_roles[key[:2]].add(key[2])
    if any(len(roles) > 1 for roles in identity_roles.values()):
        raise ValueError("An outgroup is identical to an ingroup sequence; cannot root safely")
    catalog, leaves = [], []
    for (hd_class, digest, role_key, extra), members in sorted(groups.items()):
        leaf_id = hd_class + "_" + digest[:16]
        if extra:
            leaf_id += "_" + sequence_hash(extra)[:8]
        if any(member["sequence"] != members[0]["sequence"] for member in members):
            raise ValueError("Sequence hash collision; refusing to merge")
        # Reference as representative makes the choice reproducible, not input-order dependent.
        representative = min(members, key=lambda r: (r["role"] != "reference", r["original_protein_id"]))
        for member in sorted(members, key=lambda r: r["original_protein_id"]):
            catalog.append({key: (leaf_id if key == "leaf_id" else member[key]) for key in CATALOG_COLUMNS})
        leaves.append(dict(leaf_id=leaf_id, hd_class=hd_class,
            role="outgroup" if role_key == "outgroup" else "ingroup",
            alleles=";".join(sorted({m["allele"] for m in members} - {""})),
            n_sequences=len(members), n_predicted=sum(m["role"] == "predicted" for m in members),
            n_references=sum(m["role"] == "reference" for m in members),
            sequence_sha256=digest, sequence_length=len(representative["sequence"]),
            representative_original_id=representative["original_protein_id"],
            residue_h5=representative["residue_h5"], residue_dataset=representative["residue_dataset"],
            sequence=representative["sequence"]))
    if len({leaf["leaf_id"] for leaf in leaves}) != len(leaves):
        raise ValueError("Truncated leaf-ID hash collision; refusing ambiguous IDs")
    variants = defaultdict(set)
    counts = Counter((row["allele"], row["hd_class"], row["leaf_id"]) for row in catalog)
    for allele, hd_class, leaf in counts:
        if allele:
            variants[allele, hd_class].add(leaf)
    members = []
    for row in catalog:
        allele, hd_class, leaf = row["allele"], row["hd_class"], row["leaf_id"]
        variant = sorted(variants[allele, hd_class]).index(leaf) + 1 if allele else 1
        suffix = f".v{variant}" if len(variants[allele, hd_class]) > 1 else ""
        label = (f"{allele}hd{hd_class[-1]}{suffix} (n={counts[allele, hd_class, leaf]})"
                 if allele else row["original_protein_id"])
        members.append({key: row[key] for key in ("leaf_id", "hd_class", "allele", "original_protein_id", "assigned_protein_id", "role")}
            | dict(allele_variant=variant, allele_sequence_count=counts[allele, hd_class, leaf], label=label))
    return catalog, leaves, members


def run(config: dict) -> dict:
    root = output_root(config) / "01_prepare"
    records, provenance = load_embedding_catalog(config)
    assignments_path = Path(config["inputs"]["allele_assignments"])
    joined = join_assignments(records, read_tsv(assignments_path), set(selected_classes(config)),
                              config["inputs"]["include_references"])
    joined.extend(load_outgroups(config))
    catalog, leaves, members = deduplicate(joined, config["preparation"]["deduplicate"])
    write_tsv(root / "catalog.tsv", catalog, CATALOG_COLUMNS)
    write_tsv(root / "leaves.tsv", leaves, LEAF_COLUMNS)
    write_tsv(root / "deduplication.tsv", members, MEMBER_COLUMNS)
    for hd_class in selected_classes(config):
        selected = [leaf for leaf in leaves if leaf["hd_class"] == hd_class]
        if not selected:
            raise ValueError(f"No assigned proteins/references selected for {hd_class}")
        directory = root / "shards" / hd_class
        write_fasta(directory / "sequences.faa", {row["leaf_id"]: row["sequence"] for row in selected})
        write_tsv(directory / "leaves.tsv", selected, LEAF_COLUMNS)
    summary = dict(status="completed", region=config["preparation"]["region"],
        selected_classes=selected_classes(config), proteins=len(catalog), unique_sequences=len(leaves),
        duplicate_records_collapsed=len(catalog)-len(leaves),
        allele_assignments_sha256=sha256_file(assignments_path), datasets=provenance,
        counts_note="n counts input protein records (predicted + included references), not unique strains; per-allele memberships remain separate")
    write_json(root / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config)), indent=2))
