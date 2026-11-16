"""Ingroup plotting must not distort any retained branch or tree distance."""
import copy
import importlib
from io import StringIO
import json

from Bio import Phylo
import pytest

view = importlib.import_module("scripts.tree.04_visualization.tree_view")


def tree(newick):
    return Phylo.read(StringIO(newick), "newick")


def branch_map(value):
    return {tuple(sorted(t.name for t in c.get_terminals())): c.branch_length
            for c in value.find_clades()}


def distance_map(value, names):
    return {(a, b): value.distance(a, b) for a in names for b in names}


def test_zoom_has_zero_crown_origin_and_preserves_lengths_supports_and_distances():
    source = tree("(Out:0,((A:0.01,B:0.02)97:0.03,C:0.04)88:4.5):0.7;")
    original = copy.deepcopy(source)
    wanted = ["A", "B", "C"]
    result, audit = view.ingroup_view(source, wanted)

    assert result is not source
    assert result.root is not source.common_ancestor(wanted)
    assert result.depths()[result.root] == 0
    assert result.root.branch_length == 0
    assert result.root.confidence == 88
    assert distance_map(result, wanted) == distance_map(source, wanted)
    for key, length in branch_map(result).items():
        if key != tuple(sorted(wanted)):
            assert length == branch_map(source)[key]
    assert branch_map(source) == branch_map(original)
    assert source.root.branch_length == 0.7
    assert source.common_ancestor(wanted).branch_length == 4.5
    assert audit["effective_view"] == "ingroup_zoom"
    assert audit["original_crown_depth"] == pytest.approx(5.2)
    assert audit["original_root_to_crown_length"] == 4.5
    assert audit["original_root_branch_length"] == 0.7
    assert audit["omitted_stem_length"] == 4.5
    assert audit["displayed_tip_ids"] == wanted
    assert audit["omitted_tip_ids"] == ["Out"]
    assert audit["warning"] is None
    json.dumps(audit)


def test_zero_length_ingroup_stem_is_still_a_valid_linear_zoom():
    source = tree("(Out:2,(A:0.1,B:0.2)90:0):0;")
    result, audit = view.ingroup_view(source, {"A", "B"})
    assert audit["effective_view"] == "ingroup_zoom"
    assert audit["omitted_stem_length"] == 0
    assert result.distance("A", "B") == source.distance("A", "B")


def test_nonexclusive_ingroup_falls_back_to_full_tree_without_pruning():
    source = tree("((A:0.1,Out:0.2):0.3,B:0.4):0.7;")
    result, audit = view.ingroup_view(source, ["A", "B"])
    assert audit["effective_view"] == "full"
    assert "not an exclusive clade" in audit["warning"]
    assert audit["omitted_tip_ids"] == []
    assert audit["displayed_tip_ids"] == ["A", "B", "Out"]
    assert branch_map(result) == branch_map(source)
    assert result.root is not source.root
    assert result.root.branch_length == 0.7


def test_all_tips_requested_keeps_complete_tree_and_root_offset():
    source = tree("(A:0.1,B:0.2):0.5;")
    result, audit = view.ingroup_view(source, ["B", "A"])
    assert audit["effective_view"] == "full"
    assert "no outgroup tips" in audit["warning"]
    assert result.root.branch_length == 0.5
    assert branch_map(result) == branch_map(source)
    assert audit["omitted_tip_ids"] == []


def test_single_ingroup_tip_is_supported_without_mutating_its_terminal_branch():
    source = tree("(A:0.1,Out:0.2):0.5;")
    result, audit = view.ingroup_view(source, ["A"])
    assert [tip.name for tip in result.get_terminals()] == ["A"]
    assert result.root.name == "A"
    assert result.root.branch_length == 0
    assert source.find_any(name="A").branch_length == 0.1
    assert audit["effective_view"] == "ingroup_zoom"
    assert audit["original_root_to_crown_length"] == 0.1


@pytest.mark.parametrize("requested", [[], ["Missing"], "A", [""]])
def test_invalid_ingroup_ids_are_rejected(requested):
    with pytest.raises(ValueError):
        view.ingroup_view(tree("(A:0.1,B:0.2);"), requested)


def test_duplicate_tip_names_are_ambiguous_and_rejected():
    with pytest.raises(ValueError, match="unique"):
        view.ingroup_view(tree("(A:0.1,A:0.2,Out:0.3);"), ["A"])
