#!/usr/bin/env python3
"""Infer one reproducible protein ML tree per HD class and optionally outgroup-root it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.tree.shared.common import (allocation_threads, load_config, output_root, read_fasta,
    read_tsv, selected_classes, sha256_file, write_fasta, write_json, write_tsv)
from Bio import Phylo
import numpy as np


def filter_alignment(sequences: dict[str, str], quality: list[dict], options: dict) -> tuple[dict, list[dict]]:
    if not sequences or len({len(row) for row in sequences.values()}) != 1:
        raise ValueError("Tree input must be an equal-width nonempty MSA")
    width = len(next(iter(sequences.values())))
    if len(quality) != width:
        raise ValueError("Site-QC table width differs from master MSA")
    retained, audit = [], []
    for index, row in enumerate(quality):
        keep = (float(row["occupancy"]) >= options["minimum_occupancy"]
                and float(row["ambiguous_fraction"]) <= options["maximum_ambiguous_fraction"]
                and float(row["canonical_occupancy"]) > 0)
        if keep:
            retained.append(index)
        audit.append(dict(master_column=index + 1, retained=keep,
            tree_column=len(retained) if keep else "", **{key: row[key] for key in ("occupancy", "ambiguous_fraction", "normalized_entropy")}))
    if not retained:
        raise ValueError("No alignment columns pass tree-site filtering")
    filtered = {identifier: "".join(sequence[index] for index in retained) for identifier, sequence in sequences.items()}
    empty = [identifier for identifier, row in filtered.items() if not set(row) - set("-X")]
    if empty:
        raise ValueError(f"Tree-site filtering removes all informative residues from {empty}; adjust filtering or outgroups, no silent leaf dropping")
    return filtered, audit


def root_tree(unrooted_path: Path, rooted_path: Path, outgroup_ids: list[str], enabled: bool) -> dict:
    tree = Phylo.read(unrooted_path, "newick")
    names = {leaf.name for leaf in tree.get_terminals()}
    if len(names) != len(tree.get_terminals()):
        raise ValueError("Tree contains repeated leaf IDs")
    requested = set(outgroup_ids)
    if requested - names:
        raise ValueError(f"Requested outgroups missing from inferred tree: {sorted(requested - names)}")
    info = dict(enabled=enabled, outgroup_ids=sorted(requested), rooted=False,
                method="none", warning=None, outgroups_monophyletic=None)
    if not enabled:
        info["warning"] = "Rooting disabled; display retains IQ-TREE's arbitrary unrooted orientation"
    elif not requested:
        info["warning"] = "No explicit outgroup present; tree remains unrooted (no silent midpoint rooting)"
    elif requested == names:
        raise ValueError("Every leaf is an outgroup; no ingroup remains")
    else:
        # For an unrooted topology either side of a single edge can be the outgroup.
        # Bio.Phylo.is_monophyletic alone tests only its arbitrary current root.
        split_clade = None
        inverse = False
        for clade in tree.find_clades(order="preorder"):
            descendants = {leaf.name for leaf in clade.get_terminals()}
            if descendants == requested or names - descendants == requested:
                split_clade, inverse = clade, descendants != requested
                break
        monophyletic = split_clade is not None
        info["outgroups_monophyletic"] = monophyletic
        if not monophyletic:
            info["warning"] = "Outgroups do not form an edge-delimited clade; refusing forced rooting"
        else:
            if inverse:
                # Rooting on the same split from the ingroup side preserves the topology.
                tree.root_with_outgroup(split_clade)
            else:
                tree.root_with_outgroup(*[leaf for leaf in tree.get_terminals() if leaf.name in requested])
            tree.rooted = True
            info.update(rooted=True, method="explicit_outgroup_edge")
    Phylo.write(tree, rooted_path, "newick")
    return info


def outgroup_alignment_support(sequences: dict[str, str], outgroups: list[str], options: dict) -> list[dict]:
    """Minimal overlap guard only: occupied sites do not establish orthology/homology."""
    canonical = set("ACDEFGHIKLMNPQRSTVWY")
    ingroups = [identifier for identifier in sequences if identifier not in outgroups]
    support = []
    for identifier in outgroups:
        occupied = np.array([residue in canonical for residue in sequences[identifier]])
        comparisons = []
        for ingroup in ingroups:
            other = np.array([residue in canonical for residue in sequences[ingroup]])
            shared = int((occupied & other).sum())
            fraction = shared / max(min(int(occupied.sum()), int(other.sum())), 1)
            comparisons.append((shared, fraction, ingroup))
        shared, fraction, best = max(comparisons, default=(0, 0.0, ""))
        passes = any(count >= options["minimum_shared_ingroup_sites"] and coverage >= options["minimum_shared_fraction"]
                     for count, coverage, _ in comparisons)
        support.append(dict(leaf_id=identifier, best_shared_ingroup=best,
            shared_canonical_sites=shared, shorter_shared_fraction=fraction,
            passes_minimum_overlap=bool(passes)))
    return support


def inference_command(options: dict, executable: str, tree_input: Path, prefix: Path) -> list[str]:
    """Build the native IQ-TREE command within the allocated CPU budget."""
    threads = allocation_threads(options["threads"])
    thread_options = (["-T", "AUTO", "--threads-max", str(threads)]
                      if options.get("auto_threads", False) else ["-T", str(threads)])
    command = [executable, "-s", str(tree_input), "-st", "AA", "-m", options["model"],
        *thread_options, "-seed", str(options["seed"]),
        "--prefix", str(prefix), "--redo", "--keep-ident"]
    if options["bootstrap_replicates"]:
        command.extend(["-B", str(options["bootstrap_replicates"])])
    if options["alrt_replicates"]:
        command.extend(["--alrt", str(options["alrt_replicates"])])
    return command


def run_shard(config: dict, hd_class: str) -> dict:
    root = output_root(config)
    source = root / "02_alignment" / hd_class
    directory = root / "03_inference" / hd_class
    directory.mkdir(parents=True, exist_ok=True)
    sequences = read_fasta(source / "master.faa")
    leaves = read_tsv(root / "01_prepare" / "shards" / hd_class / "leaves.tsv")
    if set(sequences) != {row["leaf_id"] for row in leaves}:
        raise ValueError("Master MSA and preparation leaf metadata disagree")
    if len(sequences) < 4:
        raise ValueError(f"{hd_class}: need at least four unique sequences for supported ML inference")
    options = config["inference"]
    filtered, audit = filter_alignment(sequences, read_tsv(source / "site_quality.tsv"), options["site_filter"])
    tree_input = directory / "tree_input.faa"
    write_fasta(tree_input, filtered)
    write_tsv(directory / "site_filter.tsv", audit)
    executable = options["executable"]
    if executable == "auto":
        executable = next((value for name in ("iqtree3", "iqtree2", "iqtree") if (value := shutil.which(name))), None)
        if not executable:
            raise FileNotFoundError("IQ-TREE executable not found")
    prefix = directory / "iqtree"
    command = inference_command(options, executable, tree_input, prefix)
    with (directory / "command.log").open("w") as log:
        result = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"IQ-TREE failed ({result.returncode}); see {directory / 'command.log'}")
    inferred = Path(str(prefix) + ".treefile")
    if not inferred.is_file():
        raise RuntimeError("IQ-TREE completed without a .treefile")
    tree = Phylo.read(inferred, "newick")
    tips = [leaf.name for leaf in tree.get_terminals()]
    if len(tips) != len(sequences) or set(tips) != set(sequences):
        raise ValueError("IQ-TREE changed/dropped leaf IDs")
    unrooted = directory / "tree.unrooted.nwk"
    shutil.copyfile(inferred, unrooted)
    outgroups = [row["leaf_id"] for row in leaves if row["role"] == "outgroup"]
    support = outgroup_alignment_support(filtered, outgroups, options["rooting"])
    unsupported = [row["leaf_id"] for row in support if not row["passes_minimum_overlap"]]
    rooting = root_tree(unrooted, directory / "tree.rooted.nwk", outgroups,
        options["rooting"]["enabled"] and not unsupported)
    rooting["enabled"] = options["rooting"]["enabled"]
    rooting["alignment_overlap"] = support
    rooting["overlap_note"] = "Minimal canonical-site overlap is necessary, not proof of correct alignment, orthology, or valid root placement"
    if options["rooting"]["enabled"] and unsupported:
        rooting["warning"] = f"Outgroups fail minimum ingroup overlap; tree remains unrooted: {unsupported}"
    write_json(directory / "rooting.json", rooting)
    manifest = dict(status="completed", hd_class=hd_class, command=command,
        command_text=shlex.join(command), seed=options["seed"], model=options["model"],
        sequences=len(sequences), master_columns=len(next(iter(sequences.values()))),
        retained_columns=len(next(iter(filtered.values()))),
        master_sha256=sha256_file(source / "master.faa"),
        tree_input_sha256=sha256_file(tree_input), tree_sha256=sha256_file(unrooted),
        rooting=rooting, interpretation="Protein gene trees, not whole-allele or strain phylogenies; paralogy/recombination may conflict between HD1 and HD2")
    write_json(directory / "manifest.json", manifest)
    return manifest


def run(config: dict) -> list[dict]:
    return [run_shard(config, hd_class) for hd_class in selected_classes(config)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--hd-class", choices=("AaHD1", "AaHD2", "AbHD1", "AbHD2"))
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps(run_shard(config, args.hd_class) if args.hd_class else run(config), indent=2))
