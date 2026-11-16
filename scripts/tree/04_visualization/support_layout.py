"""Place branch-support values in display units on facing phylograms."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math

from matplotlib.transforms import Bbox


def _support(clade):
    """Read IQ-TREE's last support field without rounding the displayed value."""
    raw = clade.confidence if clade.confidence is not None else clade.name
    if raw is None:
        return None
    try:
        value = Decimal(str(raw).split("/")[-1].strip())
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return float(value), format(value.normalize(), "f")


def _nearest_edge(box, point):
    """Return a point on a label's border, for an unbroken support leader."""
    x, y = point
    target = (min(max(x, box.x0), box.x1), min(max(y, box.y0), box.y1))
    if box.contains(x, y):
        target = min(((box.x0, y), (box.x1, y), (x, box.y0), (x, box.y1)),
                     key=lambda p: (p[0]-x)**2 + (p[1]-y)**2)
    return target


def draw_support_labels(ax, tree, xcoords, ycoords, *, side, font_size=5,
                        minimum_support=80, obstacles=()):
    """Draw readable support values on incoming branches and return audit rows.

    Call after final axes limits and subplot positions have been set. The canvas
    must have a renderer (an initial canvas.draw() is sufficient). Labels are
    spaced in points, including when the data x axis is reversed. The synthetic
    root has no incoming branch and is deliberately not annotated.
    ``obstacles`` contains rendered label bounding boxes in display pixels; an
    extra point-based margin separates support text from these boxes. Capture
    text backgrounds as well as glyphs when supplying tip-label obstacles.
    """
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    renderer = ax.figure.canvas.get_renderer()
    point = ax.figure.dpi / 72.0
    inverse = ax.transData.inverted()
    rootward = -1 if ax.transData.transform((1, 0))[0] > ax.transData.transform((0, 0))[0] else 1
    # Keep support text out of the tip-label gutter, even with a mirrored axis.
    tree_pixels = [ax.transData.transform((value, 0))[0] for value in xcoords.values()]
    tree_tip_edge = max(tree_pixels) if rootward < 0 else min(tree_pixels)
    margin = point
    xmin, xmax = ax.bbox.x0 + margin, ax.bbox.x1 - margin
    if rootward < 0:
        xmax = min(xmax, tree_tip_edge)
    else:
        xmin = max(xmin, tree_tip_edge)
    ymin, ymax = ax.bbox.y0 + margin, ax.bbox.y1 - margin
    # Freeze caller-owned boxes so later artist positioning cannot move an
    # obstacle during the deterministic search.
    obstacle_boxes = tuple(box.frozen() for box in obstacles)
    occupied, audits = [], []
    parents = {child: parent for parent in tree.find_clades() for child in parent.clades}

    for index, clade in enumerate(tree.find_clades(order="preorder")):
        parsed = _support(clade)
        if not clade.clades or clade not in parents or parsed is None or parsed[0] < minimum_support:
            continue
        support, label = parsed
        parent = parents[clade]
        branch_x = (xcoords[parent] + xcoords[clade]) / 2
        branch_y = ycoords[clade]
        anchor = ax.transData.transform((branch_x, branch_y))
        parent_pixel = ax.transData.transform((xcoords[parent], branch_y))[0]
        node_pixel = ax.transData.transform((xcoords[clade], branch_y))[0]
        artist = ax.text(branch_x, branch_y, label, ha="center", va="center",
                         fontsize=font_size, color="#444444", clip_on=True,
                         bbox=dict(facecolor="white", edgecolor="none", boxstyle="square,pad=0.12"),
                         zorder=5)
        measured = artist.get_window_extent(renderer)
        padding = 0.12 * font_size * point
        width, height = measured.width + 2*padding, measured.height + 2*padding
        gap = 1.5 * point
        fits_branch = abs(node_pixel-parent_pixel) >= width + 2*gap
        preferred_x = float(anchor[0]) if fits_branch else float(anchor[0]) + rootward*(width/2 + gap)
        preferred_y = float(anchor[1]) + height/2 + gap
        xstep, ystep = width + 2*gap, height + 2*gap
        max_columns = max(1, math.ceil((xmax-xmin)/xstep))
        max_rows = max(1, math.ceil((ymax-ymin)/ystep))

        # Search nearby rootward lanes before moving far from the branch's row.
        # The full bounded grid is a fallback for very short, crowded branches.
        candidates = []
        for row in range(max_rows):
            for vertical in ((0,) if row == 0 else (row, -row)):
                for column in range(max_columns + 1):
                    cx = min(max(preferred_x + rootward*column*xstep, xmin+width/2), xmax-width/2)
                    cy = preferred_y + vertical*ystep
                    if cy-height/2 < ymin or cy+height/2 > ymax:
                        continue
                    distance = abs(cx-preferred_x) + 2*abs(cy-preferred_y)
                    candidates.append((distance, row, column, vertical, cx, cy))
        chosen = None
        for _, _, _, _, cx, cy in sorted(candidates):
            box = Bbox.from_bounds(cx-width/2, cy-height/2, width, height)
            collision_box = box.padded(gap/2)
            if (not any(collision_box.overlaps(previous) for previous in occupied)
                    and not any(collision_box.overlaps(obstacle.padded(gap/2))
                                for obstacle in obstacle_boxes)):
                chosen = (cx, cy, box)
                break
        if chosen is None:
            artist.remove()
            raise ValueError("No non-overlapping space for branch-support labels; increase the figure dimensions")
        cx, cy, box = chosen
        occupied.append(box.padded(gap/2))
        label_x, label_y = inverse.transform((cx, cy))
        artist.set_position((label_x, label_y))
        displaced = not fits_branch or abs(cx-anchor[0]) > point/10 or abs(cy-preferred_y) > point/10
        leader_end = _nearest_edge(box, anchor) if displaced else None
        if leader_end is not None:
            end_x, end_y = inverse.transform(leader_end)
            ax.plot([branch_x, end_x], [branch_y, end_y], color="#777777",
                    linewidth=0.45, solid_capstyle="butt", zorder=4, clip_on=True)
        else:
            end_x = end_y = ""
        audits.append(dict(node_index=index, node_name=clade.name or "", support=support,
            label=label, side=side, parent_x=float(xcoords[parent]), parent_y=float(ycoords[parent]),
            node_x=float(xcoords[clade]), node_y=float(ycoords[clade]),
            branch_midpoint_x=float(branch_x), branch_y=float(branch_y),
            label_x=float(label_x), label_y=float(label_y),
            label_display_x=float(cx), label_display_y=float(cy),
            label_bbox_x0=float(box.x0), label_bbox_y0=float(box.y0),
            label_bbox_x1=float(box.x1), label_bbox_y1=float(box.y1),
            displaced=bool(displaced), leader=leader_end is not None,
            leader_end_x=float(end_x) if leader_end is not None else "",
            leader_end_y=float(end_y) if leader_end is not None else ""))
    return audits
