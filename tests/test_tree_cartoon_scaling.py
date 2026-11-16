"""Dense Aβ cartoons fit their labels without altering the existing Aα layout."""
import importlib

import numpy as np
import pytest

plot = importlib.import_module("scripts.tree.04_visualization.plot_trees")


def test_nine_alpha_patterns_preserve_original_geometry():
    assert plot.cartoon_row_geometry(9) == dict(box_height=0.020, label_offset=0.022)


@pytest.mark.parametrize("count", [1, 9, 48, 120, 1000])
def test_cartoon_geometry_keeps_centers_and_horizontal_connector_borders(count):
    geometry = plot.cartoon_row_geometry(count)
    spacing = 0.84/max(1, count-1)
    assert 0 < geometry["box_height"] <= 0.020
    assert geometry["box_height"] < spacing
    assert geometry["box_height"]/2 < geometry["label_offset"] < spacing
    for cx in (0.25, 0.75):
        cy = 0.5
        box = plot.Rectangle((cx-0.18, cy-geometry["box_height"]/2),
                             0.36, geometry["box_height"])
        assert box.get_y()+box.get_height()/2 == pytest.approx(cy)
        assert (box.get_x(), box.get_x()+box.get_width()) == pytest.approx(
            (cx-0.18, cx+0.18))


@pytest.mark.parametrize("count", [48, 120])
def test_beta_rendered_labels_and_boxes_have_disjoint_vertical_boundaries(count):
    geometry = plot.cartoon_row_geometry(count)
    # Same minimum per-allele physical height and axes extent as plot_sublocus.
    fig, center = plot.plt.subplots(figsize=(6, max(9, count*0.55)), dpi=80)
    fig.subplots_adjust(top=0.94, bottom=0.045)
    center.set_xlim(0, 1)
    center.set_ylim(0, 1)
    labels, boxes, gene_labels = [], [], []
    try:
        for index, cy in enumerate(np.linspace(0.08, 0.92, count), start=1):
            labels.append(center.text(0.5, cy+geometry["label_offset"],
                plot.short_allele(f"AbNOVEL{index}"), ha="center", va="bottom",
                fontsize=11, weight="bold"))
            box = plot.Rectangle((0.07, cy-geometry["box_height"]/2),
                                  0.36, geometry["box_height"])
            center.add_patch(box)
            boxes.append(box)
            gene_labels.append(center.text(0.25, cy, "HD1 ×2", ha="center",
                                            va="center", fontsize=8))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_bounds = [label.get_window_extent(renderer) for label in labels]
        box_bounds = [box.get_window_extent(renderer) for box in boxes]
        gene_bounds = [label.get_window_extent(renderer) for label in gene_labels]
        for index, (label, box, gene) in enumerate(zip(label_bounds, box_bounds, gene_bounds)):
            assert box.y1 < label.y0
            assert box.y0 <= gene.y0 < gene.y1 <= box.y1
            if index+1 < count:
                assert label.y1 < box_bounds[index+1].y0
    finally:
        plot.plt.close(fig)
