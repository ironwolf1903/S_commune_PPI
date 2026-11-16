"""Rerooting must not change the association between support and branch splits."""
import copy
import importlib
from io import StringIO

from Bio import Phylo
import pytest

plot = importlib.import_module("scripts.tree.04_visualization.plot_trees")


def annotation_map(tree):
    tips = frozenset(t.name for t in tree.get_terminals())
    return {plot.branch_split(c, tips): c.confidence if c.confidence is not None else c.name
            for c in tree.find_clades() if c is not tree.root and c.clades
            and (c.confidence is not None or c.name is not None)}


def test_supports_restored_to_same_splits_after_rerooting():
    original = Phylo.read(StringIO("((A:1,B:1)91:1,(C:1,D:1)82:1,(E:1,F:1)73:1);"), "newick")
    rooted = copy.deepcopy(original)
    rooted.root_with_outgroup("A")
    before = annotation_map(original)
    assert annotation_map(rooted) != before  # Reproduces Bio.Phylo attribute movement.
    distances = {(a.name,b.name):rooted.distance(a,b) for a in rooted.get_terminals() for b in rooted.get_terminals()}
    audit = plot.restore_branch_supports(rooted, original)
    assert annotation_map(rooted) == before
    assert audit["reassigned_annotations"] > 0
    assert rooted.root.confidence is None
    assert {(a.name,b.name):rooted.distance(a,b) for a in rooted.get_terminals() for b in rooted.get_terminals()} == distances
    assert len(rooted.get_terminals()) == 6


def test_compound_support_strings_and_missing_support():
    original = Phylo.read(StringIO("((A:1,B:1)'98.1/100':1,(C:1,D:1):1,E:1);"), "newick")
    rooted = copy.deepcopy(original)
    rooted.root_with_outgroup("C")
    plot.restore_branch_supports(rooted, original)
    assert annotation_map(rooted) == annotation_map(original)
    assert "98.1/100" in annotation_map(rooted).values()


def test_mismatched_leaf_sets_rejected():
    first = Phylo.read(StringIO("(A:1,B:1,C:1);"), "newick")
    second = Phylo.read(StringIO("(A:1,B:1,D:1);"), "newick")
    with pytest.raises(ValueError, match="different leaves"):
        plot.restore_branch_supports(first, second)
