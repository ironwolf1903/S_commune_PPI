"""Regression tests for query-based genomic-group consolidation."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"
MODULE = SRC / "hd_gene_prediction/05_rename_and_save/consolidate_instances.py"
SPEC = importlib.util.spec_from_file_location("hd_consolidate_instances", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


def group(sample: str, identifier: str, scaffold: str, start: int, kind: str):
    """Build one minimal classified group."""
    candidate = STAGE.CandidateRecord(
        identifier + ".cand", sample, scaffold, identifier + ".unit",
        start, start + 100, frozenset({kind + "1_query"}),
    )
    value = STAGE.GenomicGroup(sample, identifier, scaffold, [candidate], [])
    value.aa_queries, value.ab_queries, value.unknown_queries, value.inferred_sublocus = STAGE.classify_query_ids(candidate.query_ids)
    return value


class InstanceConsolidationTests(unittest.TestCase):
    """Exercise classification, grouping, pairing, and sequence preservation."""

    def test_query_count_assignment_and_unique_counting(self) -> None:
        """Assign by unique Aa/Ab counts and retain equal counts as ambiguous."""
        cases = (
            (["Aa1", "Aa1"], (1, 0, "mat_Aa")),
            (["Ab1"], (0, 1, "mat_Ab")),
            (["Aa1", "Aa2", "Ab1"], (2, 1, "mat_Aa")),
            (["Aa1", "Ab1", "Ab2"], (1, 2, "mat_Ab")),
            (["Aa1", "Ab1"], (1, 1, "ambiguous")),
            ([], (0, 0, "ambiguous")),
        )
        for query_ids, expected in cases:
            with self.subTest(query_ids=query_ids):
                aa, ab, _, inferred = STAGE.classify_query_ids(query_ids)
                self.assertEqual((len(aa), len(ab), inferred), expected)

    def test_extraction_suffix_does_not_hide_same_scaffold(self) -> None:
        """Treat scaffold:region as an extracted interval of the scaffold."""
        self.assertEqual(
            STAGE.canonical_scaffold_id("BCGZ01000002.1:1092960-1728741"),
            "BCGZ01000002.1",
        )
        self.assertEqual(STAGE.canonical_scaffold_id("BCGZ01000002.1"), "BCGZ01000002.1")

    def test_true_pair_precedes_arbitrary_with_shared_numbering(self) -> None:
        """Create ti1 on one scaffold and ai2 from remaining scaffolds."""
        groups = [
            group("S", "aa1", "scaf1", 10, "Aa"),
            group("S", "ab1", "scaf1", 200, "Ab"),
            group("S", "aa2", "scaf2", 10, "Aa"),
            group("S", "ab2", "scaf4", 10, "Ab"),
        ]
        instances = STAGE.construct_instances(groups)
        self.assertEqual([item.instance_id for item in instances], ["S_ti1", "S_ai2"])
        self.assertEqual([item.instance_type for item in instances], ["true", "arbitrary"])
        self.assertEqual(len({g.assigned_instance_id for g in groups}), 2)

    def test_partial_cardinalities_are_valid(self) -> None:
        """Retain excess or missing subloci as partial arbitrary instances."""
        cases = (
            (2, 1, ["complete", "partial_missing_Ab"]),
            (1, 2, ["complete", "partial_missing_Aa"]),
            (1, 0, ["simple_passthrough"]),
            (0, 1, ["simple_passthrough"]),
            (0, 2, ["partial_missing_Aa", "partial_missing_Aa"]),
        )
        for aa_count, ab_count, statuses in cases:
            with self.subTest(aa=aa_count, ab=ab_count):
                groups = [group("S", f"aa{i}", f"a{i}", i, "Aa") for i in range(aa_count)]
                groups += [group("S", f"ab{i}", f"b{i}", i, "Ab") for i in range(ab_count)]
                self.assertEqual([item.status for item in STAGE.construct_instances(groups)], statuses)

    def test_simple_samples_have_no_instance_suffix(self) -> None:
        """Bypass reconstruction for at most one Aa and at most one Ab."""
        for aa_count, ab_count in ((1, 1), (1, 0), (0, 1), (0, 0)):
            with self.subTest(aa=aa_count, ab=ab_count):
                groups = [group("S", "aa", "a", 1, "Aa")] if aa_count else []
                groups += [group("S", "ab", "b", 1, "Ab")] if ab_count else []
                instances = STAGE.construct_instances(groups)
                if groups:
                    self.assertEqual(len(instances), 1)
                    self.assertEqual(instances[0].instance_suffix, "")
                    self.assertEqual(instances[0].instance_type, "")
                    self.assertEqual(instances[0].instance_id, "")

    def test_arbitrary_pairing_is_deterministic(self) -> None:
        """Input order cannot change scaffold/coordinate sorted pairing."""
        groups = [
            group("S", "aa_z", "z", 5, "Aa"), group("S", "ab_b", "b", 5, "Ab"),
            group("S", "aa_a", "a", 5, "Aa"), group("S", "ab_y", "y", 5, "Ab"),
        ]
        first = STAGE.construct_instances(groups)
        for item in groups:
            item.assigned_instance_id = ""
        second = STAGE.construct_instances(reversed(groups))
        pairs = lambda values: [(x.aa_group.group_id, x.ab_group.group_id) for x in values]
        self.assertEqual(pairs(first), pairs(second))
        self.assertEqual(pairs(first), [("aa_a", "ab_b"), ("aa_z", "ab_y")])

    def test_multiple_same_scaffold_combinations_are_not_claimed_true(self) -> None:
        """Flag non-unique same-scaffold phase and use arbitrary bookkeeping."""
        groups = [
            group("S", "aa1", "x", 1, "Aa"), group("S", "aa2", "x", 20, "Aa"),
            group("S", "ab1", "x", 40, "Ab"),
        ]
        instances = STAGE.construct_instances(groups)
        self.assertTrue(all(item.instance_type == "arbitrary" for item in instances))
        self.assertTrue(all("same_scaffold_pairing_ambiguous" in g.warning for g in groups))

    def test_neighborhood_groups_multiple_candidate_proteins(self) -> None:
        """Keep HD1 and HD2 candidates in one physical neighborhood group."""
        candidates = {
            "c1": STAGE.CandidateRecord("c1", "S", "scaf", "u", 1, 10, frozenset({"Aa1"})),
            "c2": STAGE.CandidateRecord("c2", "S", "scaf", "u", 20, 30, frozenset({"Aa2"})),
        }
        def protein(pid: str, cid: str, hd: str):
            metadata = {"sample": "S", "locus": "mat_Ab", "contig": "scaf", "work_unit_id": "u", "hd_type": hd, "candidate_ids": cid}
            return STAGE.ProteinRecord(pid, pid, "MPEPTIDE", metadata)
        groups = STAGE.build_genomic_groups(
            [protein("p1", "c1", "HD1"), protein("p2", "c2", "HD2")],
            candidates, {"c1": "n1", "c2": "n1"},
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual({p.protein_id for p in groups[0].proteins}, {"p1", "p2"})
        self.assertEqual(groups[0].inferred_sublocus, "mat_Aa")

    def test_distinct_neighborhoods_on_one_scaffold_stay_distinct(self) -> None:
        """Never collapse physical groups merely because scaffold matches."""
        candidates = {
            key: STAGE.CandidateRecord(key, "S", "scaf", "u", index, index + 5, frozenset({"Aa1"}))
            for index, key in enumerate(("c1", "c2"))
        }
        proteins = [
            STAGE.ProteinRecord("p1", "p1", "AAA", {"sample": "S", "locus": "mat_Aa", "contig": "scaf", "work_unit_id": "u", "hd_type": "HD1", "candidate_ids": "c1"}),
            STAGE.ProteinRecord("p2", "p2", "BBB", {"sample": "S", "locus": "mat_Aa", "contig": "scaf", "work_unit_id": "u", "hd_type": "HD2", "candidate_ids": "c2"}),
        ]
        groups = STAGE.build_genomic_groups(proteins, candidates, {"c1": "n1", "c2": "n2"})
        self.assertEqual([g.group_id for g in groups], ["n1", "n2"])

    def test_output_preserves_sequence_and_separates_ambiguous_review(self) -> None:
        """Write unchanged clear proteins and audit ambiguous proteins separately."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clear = group("S", "clear", "x", 1, "Aa")
            ambiguous = group("S", "amb", "y", 1, "Aa")
            ambiguous.aa_queries = {"Aa1"}; ambiguous.ab_queries = {"Ab1"}; ambiguous.inferred_sublocus = "ambiguous"
            metadata = {"sample": "S", "locus": "mat_Ab", "contig": "x", "work_unit_id": "u", "hd_type": "HD1", "candidate_ids": "clear.cand"}
            clear.proteins = [STAGE.ProteinRecord("p1", "p1 sample=S", "M-X*", metadata)]
            ambiguous.proteins = [STAGE.ProteinRecord("p2", "p2 sample=S", "QQQ", metadata)]
            instances = STAGE.construct_instances([clear, ambiguous])
            STAGE.write_outputs(root / "out", clear.proteins + ambiguous.proteins, [clear, ambiguous], instances, False)
            self.assertIn("M-X*", (root / "out/final_HD_all.cleaned.faa").read_text())
            self.assertIn("QQQ", (root / "out/ambiguous_sublocus_review.faa").read_text())
            self.assertNotIn("QQQ", (root / "out/final_HD_all.cleaned.faa").read_text())


if __name__ == "__main__":
    unittest.main()
