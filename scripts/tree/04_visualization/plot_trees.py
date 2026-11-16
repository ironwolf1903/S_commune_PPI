#!/usr/bin/env python3
"""Facing HD1/HD2 gene trees connected to allele-content cartoons, one PNG per sublocus."""
from __future__ import annotations

import argparse
from collections import defaultdict
import colorsys
import copy
import importlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.tree.shared.common import (load_config, output_root, read_tsv,
    sha256_file, write_json, write_tsv)
from Bio import Phylo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import numpy as np

draw_support_labels = importlib.import_module(
    "scripts.tree.04_visualization.support_layout").draw_support_labels
reference_names = importlib.import_module(
    "scripts.tree.04_visualization.reference_labels").reference_names
ingroup_view = importlib.import_module(
    "scripts.tree.04_visualization.tree_view").ingroup_view

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6A3D9A",
           "#A65E00", "#008B8B", "#D62728", "#556B2F", "#9467BD",
           "#1F77B4", "#8C564B", "#E377C2", "#737373", "#BCBD22", "#17BECF"]
HD_COLORS = {"HD1": "#4477AA", "HD2": "#EE9944"}
DEFAULTS = dict(dpi=220, width=22, tip_height=0.24, font_size=7,
                branch_lengths=True, show_support=True, minimum_support=80,
                connector_alpha=0.22, label_gap_points=3,
                connector_gap_points=0.8, scale_tick_count=8, branch_view="full")


def options(config: dict) -> dict:
    supplied = config["visualization"]
    if set(supplied) - set(DEFAULTS):
        raise ValueError(f"Unknown visualization keys: {sorted(set(supplied) - set(DEFAULTS))}")
    result = DEFAULTS | supplied
    for key in ("dpi", "width", "tip_height", "font_size"):
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)) or result[key] <= 0:
            raise ValueError(f"visualization.{key} must be positive")
    for key in ("label_gap_points", "connector_gap_points"):
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)) or result[key] < 0:
            raise ValueError(f"visualization.{key} must be nonnegative")
    if (isinstance(result["scale_tick_count"], bool)
            or not isinstance(result["scale_tick_count"], int) or result["scale_tick_count"] < 2):
        raise ValueError("visualization.scale_tick_count must be an integer >=2")
    if result["branch_view"] not in {"full", "ingroup_zoom"}:
        raise ValueError("visualization.branch_view must be full or ingroup_zoom")
    if not 0 <= result["connector_alpha"] <= 1:
        raise ValueError("visualization.connector_alpha must be in [0,1]")
    value = result["minimum_support"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
        raise ValueError("visualization.minimum_support must be in [0,100]")
    for key in ("show_support", "branch_lengths"):
        if not isinstance(result[key], bool):
            raise ValueError(f"visualization.{key} must be boolean")
    return result


def allele_key(allele: str) -> tuple:
    match = re.fullmatch(r"(Aa|Ab)(NOVEL)?(\d+)", allele)
    if not match:
        raise ValueError(f"Unexpected allele label: {allele}")
    return match[1], int(match[3]), bool(match[2])


def short_allele(allele: str) -> str:
    prefix, number, novel = allele_key(allele)
    return f"{prefix}{'N' if novel else ''}{number}"


def allele_color(allele: str) -> str | tuple:
    _, number, _ = allele_key(allele)
    if number <= len(PALETTE):
        return PALETTE[number - 1]
    return colorsys.hsv_to_rgb((number * 0.61803398875) % 1, 0.68, 0.65)


def leaf_memberships(rows: list[dict]) -> dict[str, list[dict]]:
    """One visible label per allele/identity group, not one per source record."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["allele"], row["allele_variant"])
        grouped[row["leaf_id"]][key].append(row)
    result = {}
    for leaf, by_key in grouped.items():
        result[leaf] = []
        for key in sorted(by_key):
            group = by_key[key]
            names = reference_names(group)
            result[leaf].append(group[-1] | dict(has_reference=bool(names), reference_names=names,
                reference_protein_ids=sorted({row["original_protein_id"] for row in group
                    if row.get("role") == "reference"})))
    return result


def ordered_tree(tree, leaf_meta: dict, rank: dict):
    result = copy.deepcopy(tree)
    def sort_children(clade):
        for child in clade.clades:
            sort_children(child)
        def score(child):
            values = [rank[a] for tip in child.get_terminals()
                      for a in leaf_meta[tip.name]["alleles"].split(";") if a]
            return (float(np.median(values)) if values else -1,
                    min(t.name for t in child.get_terminals()))
        clade.clades.sort(key=score)
    sort_children(result.root)
    return result


def coordinates(tree, branch_lengths=True, label_counts=None):
    tips = tree.get_terminals()
    counts = [max(1, (label_counts or {}).get(tip.name, 1)) for tip in tips]
    step = 0.95 / sum(counts)
    cursor, y = 0, {}
    for tip, count in zip(tips, counts):
        y[tip] = 0.025 + (cursor + count/2) * step
        cursor += count
    for clade in tree.find_clades(order="postorder"):
        if clade.clades:
            y[clade] = float(np.mean([y[child] for child in clade.clades]))
    x = tree.depths(unit_branch_lengths=not branch_lengths)
    if max(x.values(), default=0) <= 0:
        x = tree.depths(unit_branch_lengths=True)
    return x, y


def branch_split(clade, all_tips):
    side = frozenset(tip.name for tip in clade.get_terminals())
    return min(tuple(sorted(side)), tuple(sorted(all_tips - side)))


def restore_branch_supports(rooted, original):
    """Recover edge-associated annotations after rerooting moves node attributes.

    Bio.Phylo rerooting rotates branch lengths/topology but can retain support
    attributes on the old nodes. An unrooted split, unlike a node, is invariant
    under rerooting. Only the in-memory drawing tree is updated here.
    """
    tips = frozenset(t.name for t in rooted.get_terminals())
    if tips != frozenset(t.name for t in original.get_terminals()):
        raise ValueError("Rooted and original trees have different leaves; cannot map branch supports")
    source = {}
    for clade in original.find_clades():
        if clade is original.root or not clade.clades:
            continue
        value = clade.confidence if clade.confidence is not None else clade.name
        if value is None:
            continue
        key = branch_split(clade, tips)
        if key in source and source[key] != value:
            raise ValueError("Conflicting support annotations for the same original tree split")
        source[key] = value
    restored, changed, unmatched = 0, 0, 0
    for clade in rooted.find_clades():
        if not clade.clades:
            continue
        previous = clade.confidence if clade.confidence is not None else clade.name
        value = source.get(branch_split(clade, tips)) if clade is not rooted.root else None
        if previous != value:
            changed += 1
        clade.confidence = value if isinstance(value, (int, float)) else None
        clade.name = value if isinstance(value, str) else None
        restored += value is not None
        unmatched += value is None and clade is not rooted.root
    return dict(method="original_unrooted_bipartitions", source_support_splits=len(source),
                matched_internal_branches=restored, reassigned_annotations=changed,
                internal_branches_without_source_support=unmatched)


def draw_tree(ax, tree, metadata, members, span, opts, side):
    label_counts = {tip.name: len(members[tip.name]) for tip in tree.get_terminals()}
    x, y = coordinates(tree, opts["branch_lengths"], label_counts)
    label_step = 0.95 / sum(label_counts.values())
    ax.set_xlim((-0.02*span, 1.25*span) if side == "left" else (1.25*span, -0.02*span))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for name in ("top", "left", "right"):
        ax.spines[name].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=opts["scale_tick_count"], min_n_ticks=3))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel("Substitutions per site" if opts["branch_lengths"] else "Tree depth", fontsize=9)
    renderer = ax.figure.canvas.get_renderer()
    point = ax.figure.dpi / 72
    direction = 1 if side == "left" else -1
    label_gap = direction * opts["label_gap_points"] * point
    connector_gap = direction * opts["connector_gap_points"] * point
    inverse = ax.transData.inverted()
    for clade in tree.find_clades(order="preorder"):
        if clade.clades:
            ax.plot([x[clade], x[clade]], [min(y[c] for c in clade.clades), max(y[c] for c in clade.clades)],
                    color="#444444", linewidth=0.7, zorder=3)
        for child in clade.clades:
            ax.plot([x[clade], x[child]], [y[child], y[child]], color="#444444", linewidth=0.7, zorder=3)
    anchors, audit, label_boxes = {}, [], []
    for tip in tree.get_terminals():
        meta = metadata[tip.name]
        tip_alleles = [a for a in meta["alleles"].split(";") if a]
        tip_color = allele_color(tip_alleles[0]) if len(tip_alleles) == 1 else "#555555"
        ax.plot(x[tip], y[tip], marker="o", markersize=2.5, markerfacecolor=tip_color,
                markeredgecolor="#333333", markeredgewidth=0.35, zorder=5)
        rows = members[tip.name]
        for index, row in enumerate(rows):
            allele = row["allele"]
            # Several alleles may genuinely share one exact sequence/tip.
            offset = (index - (len(rows)-1)/2) * label_step
            if allele:
                variant = f".v{row['allele_variant']}" if ".v" in row["label"] else ""
                label = f"{short_allele(allele)}hd{meta['hd_class'][-1]}{variant} (n={row['allele_sequence_count']})"
                if row.get("has_reference"):
                    label += " †" + "/".join(row["reference_names"])
                color = allele_color(allele)
            else:
                label = meta["representative_original_id"] + f" (n={meta['n_sequences']})"
                color = "#666666"
            label_y = y[tip] + offset
            tip_display = ax.transData.transform((x[tip], label_y))
            label_x = float(inverse.transform((tip_display[0]+label_gap, tip_display[1]))[0])
            artist = ax.text(label_x, label_y, label, ha="left" if side == "left" else "right",
                    va="center", fontsize=opts["font_size"], color=color, clip_on=False,
                    zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            artist.update_bbox_position_size(renderer)
            bounds = artist.get_bbox_patch().get_window_extent(renderer).frozen()
            label_boxes.append(bounds)
            end_pixel = (bounds.x1 if side == "left" else bounds.x0) + connector_gap
            label_end = tuple(float(value) for value in inverse.transform((end_pixel, tip_display[1])))
            if allele:
                anchors[tip.name, allele] = dict(tip=(float(x[tip]), y[tip]),
                    label_end=label_end, label_bounds=tuple(bounds.extents))
            audit.append(dict(leaf_id=tip.name, allele=allele, label=label,
                n_sequences=row["allele_sequence_count"], n_leaf_sequences=meta["n_sequences"],
                n_predicted=meta["n_predicted"], n_references=meta["n_references"],
                plot_y=y[tip]+offset, hd_class=meta["hd_class"],
                tip_x=float(x[tip]), tip_y=y[tip], label_x=label_x,
                label_bbox_x0=float(bounds.x0), label_bbox_y0=float(bounds.y0),
                label_bbox_x1=float(bounds.x1), label_bbox_y1=float(bounds.y1),
                connector_start_x=label_end[0] if allele else "",
                connector_start_y=label_end[1] if allele else "",
                reference_names=";".join(row.get("reference_names", [])),
                reference_protein_ids=";".join(row.get("reference_protein_ids", []))))
    support_audit = (draw_support_labels(ax, tree, x, y, side=side,
        font_size=max(4, opts["font_size"]-1), minimum_support=opts["minimum_support"],
        obstacles=label_boxes)
        if opts["show_support"] else [])
    return anchors, audit, support_audit


def draw_allele_connection(fig, tree_ax, center_ax, anchor, rectangle_point, *, color, alpha):
    """Connect the rendered name's outer edge directly to its rectangle edge."""
    piece = ConnectionPatch(anchor["label_end"], rectangle_point, coordsA="data", coordsB="data",
        axesA=tree_ax, axesB=center_ax, arrowstyle="-", shrinkA=0, shrinkB=0,
        color=color, alpha=alpha, linewidth=0.8, zorder=-1, clip_on=False)
    fig.add_artist(piece)
    return [piece]


def gene_components(config: dict, prefix: str) -> dict:
    components = defaultdict(set)
    for row in read_tsv(config["inputs"]["allele_assignments"]):
        allele = row["assigned_allele"]
        if allele.startswith(prefix):
            components[allele, row["hd_type"]].add(row["cluster_label"])
    return components


def cartoon_row_geometry(n_rows: int) -> dict:
    """Fit boxes and allele labels between rows without changing sparse plots.

    The figure already reserves at least 0.55 inches per allele. Scaling the
    normalized box height and label offset with row spacing therefore keeps the
    physical text/box separation for large Aβ catalogues, while preserving the
    original geometry for the nine Aα patterns. Connectors still meet cy.
    """
    spacing = 0.84 / max(1, n_rows - 1)
    return dict(box_height=min(0.020, spacing * 0.40),
                label_offset=min(0.022, spacing * 0.28))


def _plot_sublocus_view(config: dict, sublocus: str, view: str) -> dict:
    opts, root = options(config), output_root(config)
    prefix = sublocus.removeprefix("mat_")
    classes = [prefix+"HD1", prefix+"HD2"]
    metadata = {row["leaf_id"]: row for row in read_tsv(root/"01_prepare/leaves.tsv") if row["hd_class"] in classes}
    members = leaf_memberships([row for row in read_tsv(root/"01_prepare/deduplication.tsv") if row["hd_class"] in classes])
    alleles = sorted({a for row in metadata.values() for a in row["alleles"].split(";") if a}, key=allele_key)
    rank = {allele: index for index, allele in enumerate(alleles)}
    trees, root_info, support_mapping, view_audit = {}, {}, {}, {}
    for hd in classes:
        directory = root/"03_inference"/hd
        tree = Phylo.read(directory/"tree.rooted.nwk", "newick")
        expected = {key for key, row in metadata.items() if row["hd_class"] == hd}
        if {t.name for t in tree.get_terminals()} != expected:
            raise ValueError(f"Tree/metadata leaf mismatch for {hd}")
        support_mapping[hd] = restore_branch_supports(tree,
            Phylo.read(directory/"tree.unrooted.nwk", "newick"))
        if view == "ingroup_zoom":
            ingroups = {key for key in expected if metadata[key]["role"] != "outgroup"}
            tree, view_audit[hd] = ingroup_view(tree, ingroups)
        else:
            view_audit[hd] = dict(requested_view="full", effective_view="full",
                displayed_tip_ids=sorted(expected), omitted_tip_ids=[], omitted_stem_length=0,
                warning=None)
        trees[hd] = ordered_tree(tree, metadata, rank)
        root_info[hd] = json.loads((directory/"rooting.json").read_text())
    n_tips = max(sum(len(members[t.name]) for t in tree.get_terminals()) for tree in trees.values())
    height = max(9, n_tips * opts["tip_height"], len(alleles)*0.55)
    fig, axes = plt.subplots(1, 3, figsize=(opts["width"], height), dpi=opts["dpi"],
                            gridspec_kw={"width_ratios": [7, 2.6, 7]})
    # Figure-level connectors sit below axes so labels/branches/box borders remain
    # on top. Transparent axes keep the complete cross-panel paths visible.
    for ax in axes:
        ax.patch.set_facecolor("none")
    fig.subplots_adjust(wspace=0.03, left=0.025, right=0.975, top=0.94, bottom=0.045)
    span = max(max(coordinates(tree, opts["branch_lengths"])[0].values()) for tree in trees.values()) or 1.0
    all_anchors, audit, support_audit = [], [], []
    for hd, ax, side in zip(classes, (axes[0], axes[2]), ("left", "right")):
        anchors, rows, support_rows = draw_tree(ax, trees[hd], metadata, members, span, opts, side)
        all_anchors.append(anchors)
        audit.extend(rows)
        support_audit.extend(row | dict(hd_class=hd) for row in support_rows)
        n_records = sum(int(r["n_sequences"]) for r in metadata.values() if r["hd_class"] == hd and r["role"] != "outgroup")
        status = "outgroup-rooted" if root_info[hd]["rooted"] else "unrooted orientation"
        zoomed = view_audit[hd]["effective_view"] == "ingroup_zoom"
        if zoomed:
            status += "; ingroup zoom"
            ax.set_xlabel("Substitutions per site from ingroup crown" if opts["branch_lengths"]
                          else "Depth from ingroup crown", fontsize=9)
        ax.set_title(f"{hd} — {len(trees[hd].get_terminals())} displayed tips; n={n_records} ingroup proteins\n{status}", fontsize=11, pad=15)
    center = axes[1]
    center.set_xlim(0, 1)
    center.set_ylim(0, 1)
    center.axis("off")
    component_map = gene_components(config, prefix)
    ys = dict(zip(alleles, np.linspace(0.08, 0.92, len(alleles))))
    row_geometry = cartoon_row_geometry(len(alleles))
    box_height = row_geometry["box_height"]
    cartoon_rows, connector_rows = [], []
    for allele in alleles:
        cy = float(ys[allele])
        center.text(0.5, cy+row_geometry["label_offset"], short_allele(allele), ha="center", va="bottom", color=allele_color(allele), fontsize=11, weight="bold")
        for index, hd in enumerate(("HD1", "HD2")):
            present = any(allele in row["alleles"].split(";") and row["hd_class"] == prefix+hd for row in metadata.values())
            count = len(component_map.get((allele, hd), set())) or int(present)
            cx = (0.25, 0.75)[index]
            if present:
                center.add_patch(Rectangle((cx-0.18, cy-box_height/2), 0.36, box_height,
                    facecolor=HD_COLORS[hd], edgecolor="#222222", linewidth=0.7, zorder=6))
                center.text(cx, cy, hd+(f" ×{count}" if count>1 else ""), ha="center", va="center", fontsize=8, zorder=7)
            else:
                center.text(cx, cy, "not observed", ha="center", va="center", fontsize=7, color="#888888")
            for (leaf, member_allele), anchor in all_anchors[index].items():
                if member_allele != allele:
                    continue
                tree_ax = axes[0 if index==0 else 2]
                endpoint = (cx+(-0.18 if index==0 else 0.18), cy)
                draw_allele_connection(fig, tree_ax, center, anchor, endpoint,
                    color=allele_color(allele), alpha=opts["connector_alpha"])
                tip_display = tree_ax.transData.transform(anchor["tip"])
                label_end_display = tree_ax.transData.transform(anchor["label_end"])
                rectangle_display = center.transData.transform(endpoint)
                connector_rows.append(dict(leaf_id=leaf, allele=allele, hd_class=prefix+hd,
                    tip_x=anchor["tip"][0], tip_y=anchor["tip"][1],
                    label_end_x=anchor["label_end"][0], label_end_y=anchor["label_end"][1],
                    rectangle_x=endpoint[0], rectangle_y=endpoint[1],
                    tip_display_x=float(tip_display[0]), tip_display_y=float(tip_display[1]),
                    label_end_display_x=float(label_end_display[0]), label_end_display_y=float(label_end_display[1]),
                    rectangle_display_x=float(rectangle_display[0]), rectangle_display_y=float(rectangle_display[1])))
            cartoon_rows.append(dict(allele=allele, hd_class=prefix+hd, present=present,
                n_cluster_components=count, n_exact_sequences=sum(allele in r["alleles"].split(";") and r["hd_class"]==prefix+hd for r in metadata.values())))
    label = "Aα" if prefix == "Aa" else "Aβ"
    region = config.get("preparation", {}).get("region", "full_length").replace("_", "-")
    support_name = "UFBoot" if config.get("inference", {}).get("bootstrap_replicates", 1000) else "SH-aLRT"
    view_label = "ingroup zoom" if view == "ingroup_zoom" else "full scale"
    fig.suptitle(f"{label}: {region} HD gene trees and allele composition — {view_label} (n={len(alleles)} allele patterns)", fontsize=15, y=0.985)
    view_note = ("Ingroup zoom: origin at each ingroup crown; retained branch lengths are unchanged. Full outgroup/stem view: full_scale/facing_gene_trees.png."
                 if view == "ingroup_zoom" else "Full-scale view includes the outgroup and complete root-to-ingroup stem; source trees are unchanged.")
    fig.text(0.5, 0.013,
        "n = input protein records, not strains. N = provisional novel allele. † names the included reference protein(s). Boxes: HD classes; × counts cluster components, not genomic dosage/order.\n"
        f"Shared exact sequences retain every allele connection; HD1/HD2 are independent gene trees. Branch labels: {support_name} when available.\n"
        "Protein names sit beside true tip markers; coloured links start after the names and meet box edges. Thin grey leaders identify displaced support labels.\n" + view_note,
        ha="center", fontsize=8, color="#555555")
    directory = root/"04_visualization"/sublocus
    if view == "full" and opts["branch_view"] == "ingroup_zoom":
        directory = directory/"full_scale"
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory/"facing_gene_trees.png"
    fig.savefig(filename, dpi=opts["dpi"], facecolor="white")
    plt.close(fig)
    write_tsv(directory/"tip_labels.tsv", audit)
    write_tsv(directory/"allele_cartoons.tsv", cartoon_rows)
    write_tsv(directory/"connections.tsv", connector_rows)
    write_tsv(directory/"support_labels.tsv", support_audit,
              list(support_audit[0]) if support_audit else ["hd_class", "support"])
    manifest = dict(status="completed", sublocus=sublocus, image=str(filename),
        alleles=len(alleles), ingroup_proteins=sum(int(r["n_sequences"]) for r in metadata.values() if r["role"]!="outgroup"),
        exact_unique_ingroup_sequences=sum(r["role"]!="outgroup" for r in metadata.values()),
        connections=len(connector_rows), support_labels=len(support_audit),
        rooting=root_info, support_mapping=support_mapping, options=opts, branch_view=view,
        display_view=view_audit,
        source_tree_sha256={hd:sha256_file(root/"03_inference"/hd/"tree.rooted.nwk") for hd in classes},
        source_support_tree_sha256={hd:sha256_file(root/"03_inference"/hd/"tree.unrooted.nwk") for hd in classes})
    write_json(directory/"manifest.json", manifest)
    return manifest


def plot_sublocus(config: dict, sublocus: str) -> dict:
    view = options(config)["branch_view"]
    manifest = _plot_sublocus_view(config, sublocus, view)
    if view == "ingroup_zoom":
        full = _plot_sublocus_view(config, sublocus, "full")
        manifest["full_scale_companion"] = full["image"]
        write_json(output_root(config)/"04_visualization"/sublocus/"manifest.json", manifest)
    return manifest


def run(config: dict):
    return [plot_sublocus(config, sublocus) for sublocus in config["selection"]["subloci"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config)), indent=2))
