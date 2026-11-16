"""Display-only tree views with linear, unchanged ingroup branch lengths."""
from __future__ import annotations

from collections.abc import Iterable
import copy

from Bio.Phylo.BaseTree import Tree


def ingroup_view(tree: Tree, ingroup_ids: Iterable[str]) -> tuple[Tree, dict]:
    """Show an exact ingroup crown, or safely retain the complete tree.

    This is extraction for visualization, not rerooting or a scientific tree
    rewrite. Only the copied crown's incoming branch becomes zero: there is no
    branch compression, nonlinear coordinate transform, or change to any
    below-crown branch. An ingroup whose MRCA contains other tips cannot be
    extracted honestly and therefore falls back to the complete tree.
    """
    if isinstance(ingroup_ids, (str, bytes)):
        raise ValueError("ingroup_ids must be an iterable of complete tip IDs, not a string")
    requested = set(ingroup_ids)
    if not requested or any(not isinstance(name, str) or not name for name in requested):
        raise ValueError("At least one nonempty ingroup tip ID is required")
    source_tips = [tip.name for tip in tree.get_terminals()]
    if len(source_tips) != len(set(source_tips)):
        raise ValueError("Tree tip IDs must be unique for an unambiguous ingroup view")
    missing = requested - set(source_tips)
    if missing:
        raise ValueError(f"Ingroup tip IDs absent from tree: {', '.join(sorted(missing))}")

    crown = tree.common_ancestor(sorted(requested))
    crown_tips = {tip.name for tip in crown.get_terminals()}
    crown_depth = float(tree.depths()[crown])
    root_to_crown = float(tree.distance(tree.root, crown))
    audit = dict(
        requested_view="ingroup_zoom",
        effective_view="full",
        requested_ingroup_tip_ids=sorted(requested),
        original_crown_depth=crown_depth,
        original_root_to_crown_length=root_to_crown,
        original_root_branch_length=float(tree.root.branch_length or 0.0),
        displayed_tip_ids=sorted(source_tips),
        omitted_tip_ids=[],
        omitted_stem_length=0.0,
        warning=None,
        note="Display-only copy; scientific Newick files are unchanged. "
             "All displayed below-crown branches retain their original substitution lengths.",
    )
    result = copy.deepcopy(tree)
    if crown_tips != requested:
        audit["warning"] = (
            "The requested ingroup is not an exclusive clade: its MRCA also "
            "contains other tips. Showing the full tree without pruning or rerooting."
        )
        return result, audit
    if requested == set(source_tips):
        audit["warning"] = (
            "Every tree tip is ingroup; there are no outgroup tips to omit. "
            "Showing the full tree unchanged."
        )
        return result, audit

    result.root = result.common_ancestor(sorted(requested))
    result.root.branch_length = 0.0
    audit.update(
        effective_view="ingroup_zoom",
        displayed_tip_ids=sorted(requested),
        omitted_tip_ids=sorted(set(source_tips) - requested),
        omitted_stem_length=root_to_crown,
    )
    return result, audit
