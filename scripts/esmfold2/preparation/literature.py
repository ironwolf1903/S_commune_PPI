"""Expand literature pair classes using reference-anchored allele gene clusters."""
from collections import defaultdict
from itertools import combinations_with_replacement, product
from pathlib import Path

from ..common import digest, file_sha, read_tsv
from ..visualization.overlays import boundary, residue_pairs
from .catalogue import make_pairs


def build_panel(targets, config):
    settings = config["run"]["literature_test"]
    order = settings["matrix_order"]
    numbering = Path(config["inputs"]["allele_directory"]) / "tables/assignments/gene_numbering.tsv"
    reference_slots = {(t["allele"], t["cluster_label"], t["gene_slot"])
                       for t in targets if t["reference_count"]}
    slots = {}
    for row in read_tsv(numbering):
        names = set(row["reference_gene_names"].split("|")) & set(order)
        if not names:
            continue
        if len(names) != 1:
            raise ValueError(f"Ambiguous reference gene names: {names}")
        key = (row["assigned_allele"], row["cluster_label"], int(row["gene_slot"]))
        if key in reference_slots:
            slots[key] = names.pop()
    groups = defaultdict(list)
    for target in targets:
        name = slots.get((target["allele"], target["cluster_label"], target["gene_slot"]))
        if name:
            groups[name].append(target)
    if set(order) != set(groups):
        raise ValueError(f"Missing or unexpected gene groups: {set(order) ^ set(groups)}")

    annotations_path = config["visualization"]["annotations_tsv"]
    annotations = defaultdict(list)
    for row in read_tsv(annotations_path):
        annotations[row["protein_id"]].append(row)
    variants = {}
    for name, members in groups.items():
        anchors = [m for m in members if m["reference_count"]]
        anchor = min(anchors, key=lambda t: ("_ref_uniprot_" not in t["protein_id"], t["protein_id"]))
        anchor_end, _ = boundary(anchor, annotations)
        for member in members:
            end, _ = boundary(member, annotations)
            query, reference = residue_pairs(member["sequence"][:end], anchor["sequence"][:anchor_end])
            positions = [None] * end
            for i, j in zip(query, reference):
                positions[i] = int(j) + 1
            variants[member["target_key"]] = dict(gene=name, pre_hd_length=end,
                protein_id=member["protein_id"], anchor=anchor["protein_id"], reference_positions=positions)
    rows = []
    rules = read_tsv(settings["classes_tsv"])
    for rule in rules:
        a, b = rule["gene_a"], rule["gene_b"]
        pairs = combinations_with_replacement(groups[a], 2) if a == b else product(groups[a], groups[b])
        for left, right in pairs:
            rows.append(dict(**rule, pair_id=f"{a}-{b}_{left['target_key']}_{right['target_key']}",
                             protein_a=left["protein_id"], protein_b=right["protein_id"]))
    complexes = make_pairs(targets, rows, config["execution"]["max_sequence_length"], allow_same_family=True)
    sources = [
        {"path": annotations_path, "sha256": file_sha(annotations_path), "source": "HD envelopes"},
        {"path": settings["classes_tsv"], "source": "literature pair classes",
         "selection_sha256": digest(sorted((rule["gene_a"], rule["gene_b"]) for rule in rules))},
    ]
    return complexes, rows, variants, sources
