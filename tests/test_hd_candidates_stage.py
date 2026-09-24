"""Tests for modular HD candidate and neighborhood stage 02."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).parents[1] / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hd_gene_prediction.common.models import (
    CandidateNeighborhood,
    GeneCandidate,
    MiniprotAlignment,
)
from hd_gene_prediction.common.provenance import (
    ManifestValidationError,
    atomic_write_json,
    sha256_file,
    validate_upstream_manifest,
)

MODULE = SRC / "hd_gene_prediction/02_candidates/build_candidates.py"
SPEC = importlib.util.spec_from_file_location("hd_candidates_stage", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class CandidateStageTests(unittest.TestCase):
    """Exercise grouping, selection, coordinates, resume, and wrapper contracts."""

    def setUp(self) -> None:
        """Create isolated test state and representative configuration."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.record = {
            "record_key": "record_key", "sample": "S", "locus": "mat_Aa",
            "source_fasta": str(self.root / "source.fasta"),
            "original_id": "ctg", "region_type": "full_scaffold",
            "sequence_length": "2000", "sequence_sha256": "sequence-hash",
            "source_record_index": "1",
        }
        self.config = {
            "sublocus_reassignment": {"enabled": True},
            "candidate_grouping": {
                "require_same_strand": True, "minimum_overlap_bp": 1,
                "minimum_overlap_fraction": 0.0, "maximum_gap_bp": 50,
                "grouping_strategy": "constrained_connected_components",
                "maximum_candidate_span_bp": 1000,
                "maximum_distinct_queries": 8,
                "maximum_single_alignment_expansion_bp": 500,
                "split_overbroad_components": True,
                "best_alignment": {"primary_metric": "evidence_score", "tie_breakers": []},
            },
            "candidate_neighborhoods": {
                "maximum_candidate_distance_bp": 100,
                "maximum_neighborhood_span_bp": 2000,
                "maximum_candidates_per_neighborhood": 8,
                "strand_policy": "allow_mixed",
                "merge_strategy": "constrained_proximity",
            },
            "full_scaffold_selection": {
                "enabled": True,
                "policies": {"mat_Aa": "leftmost", "mat_Ab": "rightmost"},
                "unknown_locus_policy": "keep_all",
                "unknown_region_type_policy": "keep_all",
                "maximum_expected_neighborhoods": 10,
                "on_excess_neighborhoods": "apply_policy_and_alert",
            },
        }

    def vote(
        self, query_ids: tuple[str, ...], original: str = "mat_Ab",
        enabled: bool = True, suffix: str = "1",
    ) -> dict[str, object]:
        """Run one neighborhood-level unique-query vote fixture."""
        record = dict(self.record, locus=original)
        candidate = GeneCandidate(
            candidate_id=f"cand{suffix}", work_unit_id="record_key",
            record_key="record_key", sample="S", locus=original,
            source_fasta=self.root / "source.fasta", source_record="ctg",
            scaffold="ctg", region_type="full_scaffold", strand="+",
            start=100, end=200, span_bp=100, alignment_ids=("a",),
            query_ids=query_ids, alignment_count=1,
            distinct_query_count=len(set(query_ids)), best_alignment_id="a",
            best_evidence_score=0.8, maximum_query_coverage=0.8,
            maximum_identity=0.8, maximum_aligned_query_aa=80,
            minimum_frameshifts=0, minimum_stop_codons=0,
        )
        neighborhood = CandidateNeighborhood(
            neighborhood_id=f"nbhd{suffix}", work_unit_id="record_key",
            record_key="record_key", sample="S", locus=original,
            source_fasta=self.root / "source.fasta", source_record="ctg",
            scaffold="ctg", region_type="full_scaffold", strand_summary="+",
            start=100, end=200, span_bp=100,
            candidate_ids=(candidate.candidate_id,), candidate_count=1,
            distinct_query_ids=query_ids, best_evidence_score=0.8,
            selected=True,
        )
        return STAGE.classify_selected_neighborhood_sublocus(
            record, neighborhood, {candidate.candidate_id: candidate}, enabled
        )[0]

    def tearDown(self) -> None:
        """Remove isolated test state."""
        self.temporary.cleanup()

    def alignment(
        self,
        identifier: str,
        start: int,
        end: int,
        strand: str = "+",
        query: str | None = None,
        score: float = 0.8,
    ) -> MiniprotAlignment:
        """Build one passing alignment using 1-based inclusive coordinates.

        Args:
            identifier: Alignment ID.
            start: One-based genomic start.
            end: One-based genomic end.
            strand: Alignment strand.
            query: Optional query ID.
            score: Upstream normalized evidence score.

        Returns:
            Test alignment.
        """
        return MiniprotAlignment(
            alignment_id=identifier, work_unit_id="record_key", sample="S",
            locus=self.record["locus"], source_fasta=self.root / "source.fasta",
            source_record="ctg", scaffold="ctg", query_id=query or identifier,
            target_start=start, target_end=end, strand=strand, query_start=0,
            query_end=80, query_length=100, aligned_query_aa=80, matches=70,
            mismatches=None, identity=0.7, query_coverage=0.8,
            alignment_score=100.0, mapping_quality=60, frameshifts=0,
            stop_codons=0, intron_count=0, maximum_intron_bp=0,
            raw_attributes="", raw_line="", evidence_score=score,
            filter_status="PASS",
        )

    def test_manifest_contract_valid_wrong_and_missing(self) -> None:
        """Accept a valid manifest and reject wrong-stage or missing manifests."""
        stage = self.root
        table = stage / "tables/passed.tsv"
        table.parent.mkdir(parents=True)
        table.write_text("header\n", encoding="utf-8")
        manifest = stage / "manifests/01_miniprot.json"
        payload = {
            "schema_version": "2.0",
            "layout_version": "sample_centric_v1",
            "stage": "01_miniprot",
            "status": "completed", "work_units": [],
            "outputs": {"required_files": [{
                "path": "tables/passed.tsv", "sha256": sha256_file(table),
                "size_bytes": table.stat().st_size,
            }]},
        }
        atomic_write_json(manifest, payload)
        self.assertEqual(validate_upstream_manifest(manifest, "01_miniprot")["stage"], "01_miniprot")
        payload["stage"] = "wrong"
        atomic_write_json(manifest, payload)
        with self.assertRaises(ManifestValidationError):
            validate_upstream_manifest(manifest, "01_miniprot")
        with self.assertRaises(ManifestValidationError):
            validate_upstream_manifest(self.root / "missing.json", "01_miniprot")

    def test_no_hit_entries_are_ignored_without_per_contig_files(self) -> None:
        """Keep Stage-02 eligibility independent of Stage-01 file cleanup."""
        manifest_path = self.root / "manifests/01_miniprot.json"
        absent = "samples/S/mat_Aa/absent/contig_manifest.json"
        retained = self.root / "samples/S/mat_Aa/retained/contig_manifest.json"
        retained.parent.mkdir(parents=True)
        # Deliberately invalid content proves the no-hit entry is skipped before
        # Stage 02 attempts to load optional retained debugging files.
        retained.write_text("not read for a no-hit entry\n", encoding="utf-8")
        manifest = {
            "work_units": [
                {
                    "work_unit_id": "cleaned",
                    "status": "no_hit",
                    "contig_manifest": absent,
                },
                {
                    "work_unit_id": "debug-retained",
                    "status": "no_hit",
                    "contig_manifest": str(retained.relative_to(self.root)),
                },
                {
                    "work_unit_id": "errored",
                    "status": "failed",
                    "contig_manifest": str(retained.relative_to(self.root)),
                },
                {
                    "work_unit_id": "interrupted",
                    "status": "interrupted",
                    "contig_manifest": str(retained.relative_to(self.root)),
                },
            ]
        }
        records, alignments = STAGE.load_sample_centric_upstream(
            manifest, manifest_path
        )
        self.assertEqual(records, {})
        self.assertEqual(alignments, {})

    def test_empty_record_and_empty_selection_are_safe(self) -> None:
        """Return successful empty state without calling min or max."""
        result = STAGE.process_record(self.record, [], self.config)
        self.assertEqual(result.status, "empty")
        selection = STAGE.select_neighborhoods(
            self.record, [], self.config["full_scaffold_selection"]
        )
        self.assertEqual(selection.selected_neighborhood_ids, ())

    def test_candidate_grouping_strand_distance_and_singletons(self) -> None:
        """Group overlap, split opposite/distant evidence, and retain singletons."""
        alignments = [
            self.alignment("a", 101, 200, "+"),
            self.alignment("b", 180, 260, "+"),
            self.alignment("c", 180, 260, "-"),
            self.alignment("d", 1000, 1050, "+"),
        ]
        candidates, members, _ = STAGE.build_gene_candidates(
            self.record, alignments, self.config["candidate_grouping"]
        )
        self.assertEqual(len(candidates), 3)
        self.assertEqual(candidates[0].alignment_count, 2)
        self.assertEqual(sum(item.alignment_count for item in candidates), len(members))
        self.assertIn(1, [item.alignment_count for item in candidates])

    def test_unique_query_sublocus_votes_and_outgroup_exclusion(self) -> None:
        """Reassign by unique Aa/Ab IDs while excluding every outgroup hit."""
        cases = (
            (("Aa1_x",) * 5, "mat_Ab", "mat_Aa"),
            (("Ab1_x",) * 4, "mat_Aa", "mat_Ab"),
            (("Aa1", "Aa2", "Aa3", "Aa4", "Aa5", "Ab1"), "mat_Ab", "mat_Aa"),
            (("Aa1", "Ab1", "Ab2", "Ab3", "Ab4", "Ab5"), "mat_Aa", "mat_Ab"),
        )
        for query_ids, original, expected in cases:
            with self.subTest(query_ids=query_ids, original=original):
                row = self.vote(query_ids, original)
                self.assertEqual(row["inferred_sublocus"], expected)

        duplicated = self.vote(
            ("Aa1_x", "Aa1_x", "Aa2_x", "Coprinus_beta", "Coprinus_beta"),
            "mat_Ab",
        )
        self.assertEqual(duplicated["aa_query_count"], 2)
        self.assertEqual(duplicated["ab_query_count"], 0)
        self.assertEqual(duplicated["outgroup_query_count"], 1)
        self.assertEqual(duplicated["inferred_sublocus"], "mat_Aa")
        self.assertIn("outgroup_support_present", duplicated["warning"])

        outgroup_only = self.vote(
            ("Coprinus_alpha", "Coprinus_beta"), "mat_Aa"
        )
        self.assertEqual(outgroup_only["inferred_sublocus"], "mat_Aa")
        self.assertIn(
            "no_schizophyllum_support_original_retained",
            outgroup_only["warning"],
        )

        tied = self.vote(("Aa1_x", "Ab1_x"), "mat_Ab")
        self.assertEqual(tied["inferred_sublocus"], "mat_Ab")
        self.assertFalse(tied["reassigned"] == "true")
        self.assertIn("ambiguous_equal_support", tied["warning"])

        disabled = self.vote(("Aa1_x", "Aa2_x"), "mat_Ab", False)
        self.assertEqual(disabled["inferred_sublocus"], "mat_Ab")
        self.assertIn("reassignment_disabled", disabled["warning"])

    def test_two_neighborhoods_on_one_scaffold_vote_independently(self) -> None:
        """Do not move a complete scaffold when neighborhoods disagree."""
        aa = self.vote(("Aa1_x", "Aa2_x"), "mat_Ab", suffix="aa")
        ab = self.vote(("Ab1_x", "Ab2_x"), "mat_Ab", suffix="ab")
        self.assertEqual(aa["scaffold"], ab["scaffold"])
        self.assertEqual(aa["inferred_sublocus"], "mat_Aa")
        self.assertEqual(ab["inferred_sublocus"], "mat_Ab")

    def test_bridge_cannot_exceed_candidate_span(self) -> None:
        """Prevent transitive proximity from violating the hard span bound."""
        settings = dict(self.config["candidate_grouping"])
        settings["maximum_gap_bp"] = 500
        settings["maximum_candidate_span_bp"] = 500
        alignments = [
            self.alignment("a", 1, 200),
            self.alignment("b", 180, 400),
            self.alignment("c", 390, 900),
        ]
        candidates, _, alerts = STAGE.build_gene_candidates(
            self.record, alignments, settings
        )
        self.assertGreaterEqual(len(candidates), 2)
        self.assertTrue(all(item.span_bp <= 500 or item.alignment_count == 1 for item in candidates))
        self.assertTrue(any(item["alert_code"] == "candidate_component_split" for item in alerts))

    def test_candidate_and_neighborhood_ids_are_deterministic(self) -> None:
        """Make IDs independent of alignment input order."""
        alignments = [self.alignment("b", 500, 550), self.alignment("a", 100, 150)]
        first, _, _ = STAGE.build_gene_candidates(
            self.record, alignments, self.config["candidate_grouping"]
        )
        second, _, _ = STAGE.build_gene_candidates(
            self.record, list(reversed(alignments)), self.config["candidate_grouping"]
        )
        self.assertEqual([item.candidate_id for item in first], [item.candidate_id for item in second])
        neighborhoods_a, _, _ = STAGE.build_neighborhoods(
            self.record, first, self.config["candidate_neighborhoods"]
        )
        neighborhoods_b, _, _ = STAGE.build_neighborhoods(
            self.record, list(reversed(second)), self.config["candidate_neighborhoods"]
        )
        self.assertEqual([item.neighborhood_id for item in neighborhoods_a], [item.neighborhood_id for item in neighborhoods_b])

    def test_nearby_and_distant_neighborhoods(self) -> None:
        """Group nearby candidates and separate distant candidates."""
        alignments = [
            self.alignment("a", 100, 150), self.alignment("b", 220, 250),
            self.alignment("c", 1000, 1050),
        ]
        candidates, _, _ = STAGE.build_gene_candidates(
            self.record, alignments, self.config["candidate_grouping"]
        )
        neighborhoods, members, _ = STAGE.build_neighborhoods(
            self.record, candidates, self.config["candidate_neighborhoods"]
        )
        self.assertEqual(len(neighborhoods), 2)
        self.assertEqual(len(members), len(candidates))

    def test_region_and_locus_selection_policies(self) -> None:
        """Keep clipped/unknown and apply Aa-left/Ab-right only to full records."""
        alignments = [self.alignment("a", 100, 150), self.alignment("b", 1000, 1050)]
        candidates, _, _ = STAGE.build_gene_candidates(
            self.record, alignments, self.config["candidate_grouping"]
        )
        neighborhoods, _, _ = STAGE.build_neighborhoods(
            self.record, candidates, self.config["candidate_neighborhoods"]
        )
        clipped = dict(self.record, region_type="clipped")
        unknown = dict(self.record, region_type="unknown")
        aa = STAGE.select_neighborhoods(
            self.record, neighborhoods, self.config["full_scaffold_selection"]
        )
        ab = STAGE.select_neighborhoods(
            dict(self.record, locus="mat_Ab"), neighborhoods,
            self.config["full_scaffold_selection"],
        )
        clipped_result = STAGE.select_neighborhoods(
            clipped, neighborhoods, self.config["full_scaffold_selection"]
        )
        unknown_result = STAGE.select_neighborhoods(
            unknown, neighborhoods, self.config["full_scaffold_selection"]
        )
        self.assertEqual(aa.selected_neighborhood_ids, (neighborhoods[0].neighborhood_id,))
        self.assertEqual(ab.selected_neighborhood_ids, (neighborhoods[-1].neighborhood_id,))
        self.assertEqual(len(clipped_result.selected_neighborhood_ids), 2)
        self.assertEqual(len(unknown_result.selected_neighborhood_ids), 2)
        self.assertTrue(unknown_result.alerts)

    def test_complete_tables_retain_unselected_and_write_no_windows(self) -> None:
        """Retain unselected rows while producing no sequence/window outputs."""
        alignments = [self.alignment("a", 100, 150), self.alignment("b", 1000, 1050)]
        result = STAGE.process_record(self.record, alignments, self.config)
        self.assertEqual(sum(item.selected for item in result.neighborhoods), 1)
        STAGE.write_record_outputs(
            self.root / "02_candidates", self.record, result, "upstream", "config",
            STAGE.alignment_signature(alignments), False,
        )
        directory = STAGE.per_record_dir(self.root / "02_candidates", self.record)
        rows = STAGE.read_tsv(directory / "neighborhoods.tsv")
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["selected"] for row in rows}, {"true", "false"})
        forbidden = [path for path in directory.rglob("*") if "window" in path.name.lower() or path.suffix in {".fa", ".fasta", ".fna"}]
        self.assertEqual(forbidden, [])

    def test_coordinate_conversion(self) -> None:
        """Report correct half-open and inclusive candidate coordinates."""
        candidates, _, _ = STAGE.build_gene_candidates(
            self.record, [self.alignment("a", 101, 200)],
            self.config["candidate_grouping"],
        )
        row = STAGE.gene_row(candidates[0], self.root)
        self.assertEqual((row["start_0based"], row["end_0based_exclusive"]), (100, 200))
        self.assertEqual((row["start_1based"], row["end_1based_inclusive"]), (101, 200))

    def test_resume_invalidates_upstream_or_configuration_change(self) -> None:
        """Invalidate cached records after upstream or relevant config changes."""
        result = STAGE.process_record(self.record, [], self.config)
        root = self.root / "02_candidates"
        STAGE.write_record_outputs(root, self.record, result, "up1", "cfg1", "sig", True)
        status = STAGE.per_record_dir(root, self.record).parent / "contig_manifest.json"
        self.assertTrue(STAGE.resume_valid(status, root, "up1", "cfg1", "sig", True))
        self.assertTrue(STAGE.resume_valid(status, root, "up2", "cfg1", "sig", True))
        self.assertFalse(STAGE.resume_valid(status, root, "up1", "cfg2", "sig", True))

    def test_records_are_processed_independently(self) -> None:
        """Never group equivalent alignments from separate record invocations."""
        first, _, _ = STAGE.build_gene_candidates(
            self.record, [self.alignment("a", 100, 150)], self.config["candidate_grouping"]
        )
        other = dict(self.record, record_key="other", original_id="ctg2")
        alignment = self.alignment("b", 100, 150)
        alignment.work_unit_id = "other"
        second, _, _ = STAGE.build_gene_candidates(
            other, [alignment], self.config["candidate_grouping"]
        )
        self.assertNotEqual(first[0].candidate_id, second[0].candidate_id)

    def test_wrapper_sources_environment_before_project_root_use(self) -> None:
        """Keep the fixed no-argument Slurm wrapper environment ordering."""
        wrapper = SRC / "hd_gene_prediction/02_candidates/run_candidates.sh"
        text = wrapper.read_text(encoding="utf-8")
        source_position = text.index('source "${ENV_FILE}"')
        config_position = text.index('CONFIG_PATH="${PROJECT_ROOT}')
        self.assertLess(source_position, config_position)
        self.assertIn('if [[ $# -ne 0 ]]', text)
        self.assertNotIn('"$@"', text)
        self.assertNotIn("augustus", text.lower())


if __name__ == "__main__":
    unittest.main()
