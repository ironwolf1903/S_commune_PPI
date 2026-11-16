"""Small synthetic render tests; no production alignment/inference on login nodes."""
import importlib
from io import StringIO
import json

import numpy as np
import pytest

plot = importlib.import_module("scripts.tree.04_visualization.plot_trees")
common = importlib.import_module("scripts.tree.shared.common")


def test_compact_names_and_stable_colors():
    assert plot.short_allele("AaNOVEL002") == "AaN2"
    assert plot.short_allele("Aa4") == "Aa4"
    assert plot.allele_color("Aa4") == plot.allele_color("Aa4")
    assert plot.allele_color("AbNOVEL100") != plot.allele_color("AbNOVEL101")
    with pytest.raises(ValueError):
        plot.short_allele("unknown")


def test_shared_leaf_labels_keep_each_allele():
    rows = [dict(leaf_id="same", allele=allele, allele_variant="1")
            for allele in ("Aa3", "Aa3", "Aa4")]
    members = plot.leaf_memberships(rows)
    assert len(members["same"]) == 2
    assert {row["allele"] for row in members["same"]} == {"Aa3", "Aa4"}


def test_shared_reference_name_survives_later_predicted_member():
    rows = [dict(leaf_id="same", allele="Aa4", allele_variant="1", role=role,
                 original_protein_id=identifier)
            for role, identifier in (
                ("reference", "Aa4_HD2_ref_ncbi_Y4_ScH4-8_XP_003038722.1"),
                ("reference", "Aa4_HD2_cand_manual_Y4_Sc20R-7-F01S4y"),
                ("reference", "Aa4_HD2_ref_ncbi_Y3_another_reference"),
                ("predicted", "Aax_HD2_pred_augustus_g001"))]
    membership, = plot.leaf_memberships(rows)["same"]
    assert membership["role"] == "predicted"
    assert membership["has_reference"] is True
    assert membership["reference_names"] == ["Y3", "Y4"]
    assert membership["reference_protein_ids"] == sorted(
        row["original_protein_id"] for row in rows if row["role"] == "reference")


@pytest.fixture
def small_tree_plot():
    figures = []

    def render(side, *, show_support=False):
        tree = plot.Phylo.read(StringIO("(shared:0.1,(y:0.05,z:0.15)99:0.1)100;"), "newick")
        hd = "AaHD1" if side == "left" else "AaHD2"
        metadata, members = {}, {}
        for leaf, alleles in (("shared", ("Aa3", "Aa4")), ("y", ("Aa3",)), ("z", ("Aa4",))):
            metadata[leaf] = dict(hd_class=hd, alleles=";".join(alleles), role="ingroup",
                n_sequences=2, n_predicted=2, n_references=0, representative_original_id=leaf)
            members[leaf] = [dict(allele=allele, allele_variant="1", allele_sequence_count="1",
                label=allele+"hd"+hd[-1]) for allele in alleles]
        fig, axes = plot.plt.subplots(1, 3, figsize=(12, 6), dpi=80)
        figures.append(fig)
        ax = axes[0 if side == "left" else 2]
        center = axes[1]
        center.set_xlim(0, 1)
        center.set_ylim(0, 1)
        opts = plot.options(dict(visualization=dict(show_support=show_support)))
        span = max(plot.coordinates(tree)[0].values())
        anchors, labels, supports = plot.draw_tree(ax, tree, metadata, members, span, opts, side)
        return fig, ax, center, tree, anchors, labels, supports

    yield render
    for fig in figures:
        plot.plt.close(fig)


@pytest.mark.parametrize("side", ["left", "right"])
def test_connections_start_after_rendered_name_and_meet_rectangle_edge(small_tree_plot, side):
    fig, ax, center, tree, anchors, _, _ = small_tree_plot(side)
    anchor = anchors["shared", "Aa3"]
    tip = next(tip for tip in tree.get_terminals() if tip.name == "shared")
    x, y = plot.coordinates(tree, label_counts={"shared": 2, "y": 1, "z": 1})
    assert anchor["tip"] == pytest.approx((x[tip], y[tip]))
    assert "rail" not in anchor

    rectangle = plot.Rectangle((0.07 if side == "left" else 0.57, 0.49), 0.36, 0.02)
    center.add_patch(rectangle)
    edge_x = rectangle.get_x() + (rectangle.get_width() if side == "right" else 0)
    endpoint = (edge_x, rectangle.get_y()+rectangle.get_height()/2)
    pieces = plot.draw_allele_connection(fig, ax, center, anchor, endpoint,
        color="red", alpha=0.7)
    fig.canvas.draw()
    assert len(pieces) == 1
    paths = [piece.get_transform().transform(piece.get_path().vertices) for piece in pieces]
    np.testing.assert_allclose(paths[0][0], ax.transData.transform(anchor["label_end"]), atol=1e-8)
    direction = 1 if side == "left" else -1
    outer_name_edge = anchor["label_bounds"][2 if side == "left" else 0]
    assert paths[0][0, 0] == pytest.approx(outer_name_edge + direction*0.8*fig.dpi/72)
    assert direction*(paths[0][0, 0] - ax.transData.transform(anchor["tip"])[0]) > 0
    bounds = rectangle.get_window_extent(fig.canvas.get_renderer())
    rectangle_edge = (bounds.x0 if side == "left" else bounds.x1, (bounds.y0+bounds.y1)/2)
    np.testing.assert_allclose(paths[0][-1], rectangle_edge, atol=1e-8)
    assert all(piece.get_zorder() < ax.get_zorder() for piece in pieces)
    assert all(not piece.get_clip_on() for piece in pieces)


@pytest.mark.parametrize("side", ["left", "right"])
def test_shared_tip_keeps_separate_offset_names_and_connector_starts(small_tree_plot, side):
    _, ax, _, _, anchors, labels, _ = small_tree_plot(side)
    first, second = anchors["shared", "Aa3"], anchors["shared", "Aa4"]
    assert first["tip"] == second["tip"]
    assert first["label_end"][1] != second["label_end"][1]
    assert np.mean([first["label_end"][1], second["label_end"][1]]) == pytest.approx(first["tip"][1])
    assert first["label_bounds"][3] < second["label_bounds"][1]
    dots = [line for line in ax.lines if line.get_marker() == "o"]
    assert len(dots) == 3
    assert any((line.get_xdata()[0], line.get_ydata()[0]) == first["tip"] for line in dots)
    assert {row["allele"] for row in labels if row["leaf_id"] == "shared"} == {"Aa3", "Aa4"}
    for label in ax.texts:
        np.testing.assert_allclose(label.get_bbox_patch().get_facecolor(), (1, 1, 1, 1))
        assert label.get_ha() == ("left" if side == "left" else "right")


@pytest.mark.parametrize("side", ["left", "right"])
def test_names_sit_three_points_after_their_own_variable_tip(small_tree_plot, side):
    fig, ax, _, _, _, labels, _ = small_tree_plot(side)
    direction = 1 if side == "left" else -1
    assert len({row["tip_x"] for row in labels}) == 3
    assert len({row["label_x"] for row in labels}) == 3
    for row in labels:
        tip_pixel = ax.transData.transform((row["tip_x"], row["plot_y"]))
        label_pixel = ax.transData.transform((row["label_x"], row["plot_y"]))
        assert label_pixel[0] - tip_pixel[0] == pytest.approx(direction*3*fig.dpi/72)
        assert label_pixel[1] == pytest.approx(tip_pixel[1])
    assert not any(line.get_linestyle() == ":" for line in ax.lines)


def test_support_disabled_skips_annotations(small_tree_plot, monkeypatch):
    def unexpected_supports(*args, **kwargs):
        pytest.fail("Support layout must not run when show_support is false")

    monkeypatch.setattr(plot, "draw_support_labels", unexpected_supports)
    _, ax, _, _, _, labels, supports = small_tree_plot("left", show_support=False)
    assert supports == []
    assert len(ax.texts) == len(labels)


@pytest.mark.parametrize("branch_view", ["full", "ingroup_zoom"])
def test_facing_plot_and_audit(tmp_path, monkeypatch, branch_view):
    leaves, members, assignments = [], [], []
    for hd in ("AaHD1", "AaHD2"):
        for leaf, alleles in (("x", "Aa3;Aa4"), ("y", "Aa4"), ("z", "Aa1" if hd.endswith("2") else "Aa3"), ("og", "")):
            identifier = hd + leaf
            leaves.append(dict(leaf_id=identifier, hd_class=hd,
                role="outgroup" if leaf == "og" else "ingroup", alleles=alleles,
                n_sequences=1 if leaf == "og" else 2, n_predicted=0 if leaf == "og" else 2,
                n_references=1 if leaf == "og" else 0, representative_original_id=identifier))
            for allele in alleles.split(";"):
                members.append(dict(leaf_id=identifier, hd_class=hd, allele=allele,
                    allele_variant="1", allele_sequence_count="1", label=allele+"hd"+hd[-1]))
                if allele:
                    assignments.append(dict(assigned_allele=allele, hd_type=hd[2:], cluster_label=hd+"cluster"))
        directory = tmp_path/"03_inference"/hd
        directory.mkdir(parents=True)
        newick = f"({hd}og:0.4,({hd}x:0.1,({hd}y:0.2,{hd}z:0.3)95:0.2)100:0.1);"
        (directory/"tree.rooted.nwk").write_text(newick)
        (directory/"tree.unrooted.nwk").write_text(newick)
        common.write_json(directory/"rooting.json", dict(rooted=True))
    common.write_tsv(tmp_path/"01_prepare/leaves.tsv", leaves)
    common.write_tsv(tmp_path/"01_prepare/deduplication.tsv", members)
    common.write_tsv(tmp_path/"assignments.tsv", assignments)
    config = dict(visualization=dict(dpi=40, branch_view=branch_view), output=dict(directory=str(tmp_path)),
        selection=dict(subloci=["mat_Aa"]), inputs=dict(allele_assignments=str(tmp_path/"assignments.tsv")))
    science_files = [path for path in tmp_path.rglob("*") if path.is_file()]
    before_hashes = {path: common.sha256_file(path) for path in science_files}
    rendered = []
    original_close = plot.plt.close

    def inspect_closed_figure(fig):
        if hasattr(fig, "axes"):
            rendered.append(fig)
        original_close(fig)

    monkeypatch.setattr(plot.plt, "close", inspect_closed_figure)
    result = plot.run(config)
    assert len(result) == 1
    directory = tmp_path/"04_visualization/mat_Aa"
    assert (directory/"facing_gene_trees.png").stat().st_size > 1000
    labels = common.read_tsv(directory/"tip_labels.tsv")
    shared = [r for r in labels if r["leaf_id"] == "AaHD1x"]
    assert {r["allele"] for r in shared} == {"Aa3", "Aa4"}
    cartoons = common.read_tsv(directory/"allele_cartoons.tsv")
    absent = [r for r in cartoons if r["allele"] == "Aa1" and r["hd_class"] == "AaHD1"]
    assert absent[0]["present"] == "False"
    connections = common.read_tsv(directory/"connections.tsv")
    supports = common.read_tsv(directory/"support_labels.tsv")
    assert len(connections) == 8
    assert len(supports) == (4 if branch_view == "full" else 2)
    assert {float(row["support"]) for row in supports} == ({95, 100} if branch_view == "full" else {95})
    for row in connections:
        tip_label = next(label for label in labels
            if (label["leaf_id"], label["allele"]) == (row["leaf_id"], row["allele"]))
        assert (float(row["tip_x"]), float(row["tip_y"])) == pytest.approx(
            (float(tip_label["tip_x"]), float(tip_label["tip_y"])))
        assert (float(row["label_end_x"]), float(row["label_end_y"])) == pytest.approx(
            (float(tip_label["connector_start_x"]), float(tip_label["connector_start_y"])))
        assert "rail_x" not in row
        assert float(row["rectangle_x"]) == pytest.approx(0.07 if row["hd_class"] == "AaHD1" else 0.93)
    manifest = json.loads((directory/"manifest.json").read_text())
    assert manifest["alleles"] == 3
    assert manifest["connections"] == len(connections)
    assert manifest["support_labels"] == len(supports)
    assert manifest["branch_view"] == branch_view
    for hd in ("AaHD1", "AaHD2"):
        assert manifest["source_tree_sha256"][hd] == before_hashes[tmp_path/"03_inference"/hd/"tree.rooted.nwk"]
        assert manifest["source_support_tree_sha256"][hd] == before_hashes[tmp_path/"03_inference"/hd/"tree.unrooted.nwk"]
        assert manifest["display_view"][hd]["effective_view"] == branch_view
    assert {path: common.sha256_file(path) for path in science_files} == before_hashes
    if branch_view == "ingroup_zoom":
        companion = directory/"full_scale/facing_gene_trees.png"
        assert companion.stat().st_size > 1000
        assert manifest["full_scale_companion"] == str(companion)
        assert len(labels) == 8
        for hd in ("AaHD1", "AaHD2"):
            assert manifest["display_view"][hd]["omitted_tip_ids"] == [hd+"og"]
            assert manifest["display_view"][hd]["omitted_stem_length"] == pytest.approx(0.1)
        full_manifest = json.loads((companion.parent/"manifest.json").read_text())
        assert full_manifest["branch_view"] == "full"
        assert full_manifest["source_tree_sha256"] == manifest["source_tree_sha256"]
        assert full_manifest["support_labels"] == 4
        assert len(common.read_tsv(companion.parent/"tip_labels.tsv")) == 10
    else:
        assert len(labels) == 10
    assert len(rendered) == (1 if branch_view == "full" else 2)
    fig = rendered[0]
    assert all(ax.patch.get_facecolor()[3] == 0 for ax in fig.axes)
    connectors = [artist for artist in fig.artists if isinstance(artist, plot.ConnectionPatch)]
    assert len(connectors) == len(connections)
    assert all(connector.get_zorder() < min(ax.get_zorder() for ax in fig.axes) for connector in connectors)
    assert all(label.get_bbox_patch().get_facecolor() == (1, 1, 1, 1)
        for ax in (fig.axes[0], fig.axes[2]) for label in ax.texts if label.get_bbox_patch() is not None)
    assert not any(line.get_linestyle() == ":" for ax in (fig.axes[0], fig.axes[2]) for line in ax.lines)


def test_unknown_plot_option_rejected():
    with pytest.raises(ValueError, match="Unknown visualization"):
        plot.options(dict(visualization={"misspelled": True}))
