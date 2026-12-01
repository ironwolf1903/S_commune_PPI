"""Exact, provenance-preserving allele/cluster deduplication and explicit pairs."""
from collections import defaultdict
from pathlib import Path
import re

from ..common import digest, read_tsv


def reference_cluster_evidence(target, base):
    """Recover missing reference membership from the catalogue's original inputs.

    Manual references may be clustered but absent from the sources.tsv-derived
    reference table. Never infer their cluster from an allele name alone.
    """
    mapping_path = base / "references/cluster_id_mapping.tsv"
    biological_class = f"{target['sublocus']} {target['hd_type']}"
    mappings = [r for r in read_tsv(mapping_path) if r["biological_class"] == biological_class]
    paths = sorted({Path(r["assignment_source"]) for r in mappings})
    matches = []
    for path in paths:
        for row in read_tsv(path):
            if row["protein_id"] != target["protein_id"]:
                continue
            if (row["is_noise"].lower() != "false" or row["biological_class"] != biological_class
                    or row["hd_type"] != target["hd_type"] or row["locus"] != target["sublocus"]):
                raise ValueError(f"Invalid/noise reference cluster evidence: {target['protein_id']}")
            labels = {r["cluster_id"] for r in mappings
                      if Path(r["assignment_source"]) == path and r["raw_cluster_label"] == row["cluster_label"]}
            if len(labels) != 1:
                raise ValueError(f"Missing/ambiguous cluster ID mapping: {target['protein_id']}")
            matches.append((next(iter(labels)), path))
    if len(matches) != 1:
        raise ValueError(f"Missing/ambiguous reference assignment: {target['protein_id']}")
    cluster, path = matches[0]
    return {"join_status": "joined", "is_noise": "false", "Allele": target["allele"],
            "normalized_hd_type": target["hd_type"], "cluster_label": cluster}, [mapping_path, path]


def attach_catalogue(targets, directory):
    base = Path(directory) / "tables"
    assignments = read_tsv(base / "assignments/allele_assignment.tsv")
    references = read_tsv(base / "references/reference_cluster_membership.tsv")
    numbering = read_tsv(base / "assignments/gene_numbering.tsv")
    predicted = {r["renamed_protein_id"]: r for r in assignments if r["assigned_allele"]}
    refs = {r["Protein_header"].strip(): r for r in references}
    slots = defaultdict(set)
    extra_sources = set()
    for row in numbering:
        slots[(row["assigned_allele"], row["cluster_label"])].add(int(row["gene_slot"]))
    for target in targets:
        pid = target["protein_id"]
        if target["source"] == "predicted":
            row = predicted.get(pid)
            if not row or row["assigned_allele"] != target["allele"] or row["hd_type"] != target["hd_type"]:
                raise ValueError(f"Missing/conflicting allele assignment: {pid}")
            slot = int(row["gene_slot"])
            target["cluster_label"] = row["cluster_label"]
            target["original_protein_id"] = row["original_protein_id"]
        else:
            row = refs.get(pid)
            if row is None:
                row, paths = reference_cluster_evidence(target, base)
                extra_sources.update(paths)
                target["reference_assignment_source"] = str(paths[-1])
            if (not row or row["join_status"] != "joined" or row["is_noise"] != "false"
                    or row["Allele"] != target["allele"] or row["normalized_hd_type"] != target["hd_type"]):
                raise ValueError(f"Missing/conflicting reference assignment: {pid}")
            target["cluster_label"] = row["cluster_label"]
            candidates = slots[(target["allele"], target["cluster_label"])]
            if len(candidates) != 1:
                raise ValueError(f"Reference cluster has ambiguous numbering: {pid}: {candidates}")
            slot = next(iter(candidates))
        if target["gene_slot"] is not None and target["gene_slot"] != slot:
            raise ValueError(f"Header slot disagrees with catalogue: {pid}")
        target["gene_slot"] = slot
        target["hd_gene"] = f"{target['hd_type']}_{slot}"
    return sorted(extra_sources)


def deduplicate(targets):
    groups = defaultdict(list)
    for target in targets:
        # Exact full sequences, never an identity threshold, fragment or hash alone.
        groups[(target["allele"], target["hd_type"], target["cluster_label"],
                target["sequence"])].append(target)
    representatives, mapping = [], []
    for key, members in sorted(groups.items()):
        if len({m["gene_slot"] for m in members}) != 1:
            raise ValueError(f"Identical allele/cluster sequences have different gene slots: {key[:3]}")
        members.sort(key=lambda m: (m["source"] != "reference", m["protein_id"]))
        representative = dict(members[0])
        target_key = digest([*key[:3], key[3]])[:20]
        representative.update(
            target_key=target_key,
            relative_directory=f"proteins/{representative['allele']}/{representative['hd_gene']}/{target_key}",
            members=[{k: v for k, v in m.items() if k not in {"sequence", "target_key"}} for m in members],
            member_count=len(members),
            reference_count=sum(m["source"] == "reference" for m in members),
            predicted_count=sum(m["source"] == "predicted" for m in members),
        )
        representatives.append(representative)
        for member in members:
            mapping.append({**member, "representative_id": representative["protein_id"],
                            "target_key": target_key, "group_size": len(members),
                            "is_representative": member["protein_id"] == representative["protein_id"],
                            "relative_directory": representative["relative_directory"]})
    return representatives, mapping


def make_pairs(targets, pair_specs, max_length, *, allow_same_family=False):
    if pair_specs is None:
        raise ValueError("Multimer preparation requires runs.<name>.pairs_tsv; no automatic Cartesian pairing")
    by_id = {}
    for target in targets:
        for member in target.get("members", [target]):
            by_id[member["protein_id"]] = target
        by_id[target["target_key"]] = target
    result, seen_ids, seen_pairs = [], set(), set()
    rows = read_tsv(pair_specs) if isinstance(pair_specs, (str, Path)) else pair_specs
    for row in rows:
        pair_id = row["pair_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pair_id) or pair_id in seen_ids:
            raise ValueError(f"Invalid/duplicate pair_id: {pair_id}")
        seen_ids.add(pair_id)
        left, right = by_id[row["protein_a"]], by_id[row["protein_b"]]
        pair_key = tuple(sorted([left["target_key"], right["target_key"]]))
        if pair_key in seen_pairs:
            raise ValueError(f"Duplicate deduplicated pair (including reversed order): {pair_id}")
        seen_pairs.add(pair_key)
        if left["sublocus"] != right["sublocus"] or (not allow_same_family and {left["hd_type"], right["hd_type"]} != {"HD1", "HD2"}):
            raise ValueError(f"Pairs must be HD1 + HD2 within the same sublocus: {pair_id}")
        left, right = sorted([left, right], key=lambda t: (t["hd_type"], t["target_key"]))
        length = left["length"] + right["length"]
        if length > max_length:
            raise ValueError(f"Combined complex length exceeds limit: {pair_id} ({length})")
        key = digest([left["target_key"], right["target_key"]])[:20]
        result.append({
            "protein_id": pair_id, "target_key": key, "mode": "multimer",
            "chains": [{"chain_id": chain, "protein_id": t["protein_id"], "sequence": t["sequence"],
                        "target_key": t["target_key"], "allele": t["allele"], "hd_gene": t["hd_gene"]}
                       for chain, t in zip("AB", [left, right])],
            "sequence": left["sequence"] + right["sequence"],
            # Includes the chain boundary to prevent reuse of a concatenated monomer.
            "sequence_sha256": digest([left["sequence"], right["sequence"]]),
            "length": length, "allele": left["allele"] + "__" + right["allele"],
            "hd_class": left["sublocus"] + "complex", "sublocus": left["sublocus"],
            "source": "complex", "af3_reference": False,
            "relative_directory": (f"complexes/{left['allele']}__{right['allele']}/"
                                   f"{left['hd_gene']}__{right['hd_gene']}/{key}"),
        })
    if not result:
        raise ValueError("Empty pair table")
    return result
