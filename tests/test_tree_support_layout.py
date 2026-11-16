"""Small, low-DPI checks for support values on mirrored, short branches."""
import importlib
import json

from Bio.Phylo.BaseTree import Clade, Tree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import pytest

layout = importlib.import_module("scripts.tree.04_visualization.support_layout")


def _crowded_tree():
    node = Clade(branch_length=0, confidence=80,
                 clades=[Clade(branch_length=0.003, name="a"),
                         Clade(branch_length=0.002, name="b")])
    for index in range(14):
        node = Clade(branch_length=0 if index % 2 else 0.00001,
                     confidence=100 if index % 2 else 99.123456789,
                     clades=[node, Clade(branch_length=0.001, name=f"t{index}")])
    node.branch_length = 0.02
    root = Clade(branch_length=0, confidence=100,
                 clades=[Clade(branch_length=6, name="outgroup"), node])
    tree = Tree(root=root)
    ycoords = {tip: 0.04 + 0.92*index/(len(tree.get_terminals())-1)
               for index, tip in enumerate(tree.get_terminals())}
    for clade in tree.find_clades(order="postorder"):
        if clade.clades:
            ycoords[clade] = sum(ycoords[child] for child in clade.clades)/len(clade.clades)
    return tree, tree.depths(), ycoords


@pytest.mark.parametrize("side", ["left", "right"])
def test_crowded_zero_length_branches_have_readable_exact_labels(side):
    tree, xcoords, ycoords = _crowded_tree()
    fig, ax = plt.subplots(figsize=(5, 6), dpi=50)
    ax.set_xlim((-0.12, 9.3) if side == "left" else (9.3, -0.12))
    ax.set_ylim(0, 1)
    fig.canvas.draw()
    rows = layout.draw_support_labels(ax, tree, xcoords, ycoords, side=side, font_size=6)
    fig.canvas.draw()
    assert len(rows) == 15
    assert sum(row["label"] == "99.123456789" for row in rows) == 7
    assert all(row["support"] >= 80 for row in rows)
    assert all(row["leader"] for row in rows)
    boxes = [Bbox.from_extents(*(row[key] for key in
             ("label_bbox_x0", "label_bbox_y0", "label_bbox_x1", "label_bbox_y1")))
             for row in rows]
    for index, box in enumerate(boxes):
        assert ax.bbox.contains(box.x0, box.y0)
        assert ax.bbox.contains(box.x1, box.y1)
        assert not any(box.overlaps(other) for other in boxes[index+1:])
    for row, artist in zip(rows, ax.texts):
        artist.update_bbox_position_size(fig.canvas.get_renderer())
        actual = artist.get_bbox_patch().get_window_extent()
        assert actual.bounds == pytest.approx(boxes[rows.index(row)].bounds)
        assert row["branch_midpoint_x"] == pytest.approx((row["parent_x"] + row["node_x"])/2)
    json.dumps(rows)
    plt.close(fig)


@pytest.mark.parametrize("side", ["left", "right"])
def test_long_branches_use_midpoint_and_support_threshold(side):
    supported = Clade(branch_length=0.8, name="98.2/99.987654321",
                      clades=[Clade(branch_length=0.1, name="a"), Clade(branch_length=0.1, name="b")])
    hidden = Clade(branch_length=0.8, confidence=79.9,
                   clades=[Clade(branch_length=0.1, name="c"), Clade(branch_length=0.1, name="d")])
    root = Clade(branch_length=0, confidence=100, clades=[supported, hidden])
    tree = Tree(root=root)
    xcoords = tree.depths()
    ycoords = {root: 0.5, supported: 0.25, hidden: 0.75}
    ycoords.update({tip: y for tip, y in zip(tree.get_terminals(), (0.1, 0.4, 0.6, 0.9))})
    fig, ax = plt.subplots(figsize=(5, 3), dpi=50)
    ax.set_xlim((-0.02, 1.4) if side == "left" else (1.4, -0.02))
    ax.set_ylim(0, 1)
    fig.canvas.draw()
    rows = layout.draw_support_labels(ax, tree, xcoords, ycoords, side=side)
    assert [row["label"] for row in rows] == ["99.987654321"]
    assert rows[0]["label_x"] == pytest.approx(0.4)
    assert rows[0]["label_y"] > rows[0]["branch_y"]
    assert not rows[0]["displaced"]
    assert not rows[0]["leader"]
    plt.close(fig)


@pytest.mark.parametrize("side", ["left", "right"])
def test_variable_width_tip_labels_are_obstacles_near_short_branches(side):
    """Tip-adjacent labels extend into the old fixed support-text region."""
    def render(*, avoid_obstacles):
        tree, xcoords, ycoords = _crowded_tree()
        fig, ax = plt.subplots(figsize=(8, 7), dpi=80)
        ax.set_xlim((-0.12, 9.3) if side == "left" else (9.3, -0.12))
        ax.set_ylim(0, 1)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        point = fig.dpi / 72
        inverse = ax.transData.inverted()
        obstacles = []
        label_artists = []
        texts = ("Aa1hd1 (n=1)", "AaN7hd1 (n=123)", "Aa9hd1 † Y1 (n=22)")
        for index, tip in enumerate(tree.get_terminals()):
            if tip.name == "outgroup":
                continue
            position = ax.transData.transform((xcoords[tip], ycoords[tip]))
            position[0] += (1 if side == "left" else -1) * 2 * point
            tx, ty = inverse.transform(position)
            artist = ax.text(tx, ty, texts[index % len(texts)], fontsize=7,
                             ha="left" if side == "left" else "right", va="center",
                             bbox=dict(facecolor="white", edgecolor="none", pad=0.15))
            artist.update_bbox_position_size(renderer)
            obstacles.append(artist.get_bbox_patch().get_window_extent().frozen())
            label_artists.append(artist)
        rows = layout.draw_support_labels(ax, tree, xcoords, ycoords, side=side,
                                          font_size=6,
                                          obstacles=obstacles if avoid_obstacles else ())
        boxes = [Bbox.from_extents(*(row[key] for key in
                 ("label_bbox_x0", "label_bbox_y0", "label_bbox_x1", "label_bbox_y1")))
                 for row in rows]
        return fig, rows, boxes, obstacles, label_artists

    baseline, _, baseline_boxes, obstacles, _ = render(avoid_obstacles=False)
    assert any(box.overlaps(obstacle) for box in baseline_boxes for obstacle in obstacles)
    plt.close(baseline)

    fig, rows, boxes, obstacles, label_artists = render(avoid_obstacles=True)
    assert len(rows) == 15
    assert len({round(box.width, 4) for box in obstacles}) == 3
    margin = 0.75 * fig.dpi / 72
    for index, box in enumerate(boxes):
        assert not any(box.padded(margin).overlaps(obstacle.padded(margin))
                       for obstacle in obstacles)
        assert not any(box.overlaps(other) for other in boxes[index+1:])
    fig.canvas.draw()
    for artist, expected in zip(fig.axes[0].texts[len(label_artists):], boxes):
        artist.update_bbox_position_size(fig.canvas.get_renderer())
        assert artist.get_bbox_patch().get_window_extent().bounds == pytest.approx(expected.bounds)
    plt.close(fig)
