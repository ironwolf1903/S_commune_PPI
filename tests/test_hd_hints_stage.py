"""Focused Stage-03 tests for minimal AUGUSTUS structural evidence."""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import yaml
import test_hd_candidates_stage as candidates_fixture

ROOT = Path(__file__).parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

MODULE = SCRIPTS / "hd_gene_prediction/03_hints/build_hints.py"
SPEC = importlib.util.spec_from_file_location("hd_hints_stage", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class HintStageTests(unittest.TestCase):
    """Exercise selection, minimal output, configuration, and resume."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_fasta = self.root / "source.fasta"
        self.sequence = "C" * 30 + "ATG" + "C" * 467
        self.source_fasta.write_text(
            f">ctg1 sample=S1 locus=mat_Aa\n{self.sequence}\n",
            encoding="utf-8",
        )
        self.record = {
            "record_key": "record1",
            "sample": "S1",
            "locus": "mat_Aa",
            "source_fasta": str(self.source_fasta),
            "original_id": "ctg1",
            "source_record": "ctg1",
            "source_record_index": "1",
            "region_type": "full_scaffold",
            "sequence_length": str(len(self.sequence)),
            "sequence_sha256": "fixture-sequence-sha",
        }
        self.candidate = {
            "candidate_id": "cand1",
            "record_key": "record1",
            "scaffold": "ctg1",
            "strand": "+",
            "start_0based": "30",
            "end_0based_exclusive": "160",
            "best_evidence_score": "0.9",
            "original_sublocus": "mat_Aa",
            "inferred_sublocus": "mat_Aa",
            "reassigned": "false",
        }
        self.config = copy.deepcopy(STAGE.DEFAULT_CONFIG)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def alignment(
        self,
        identifier: str = "aln1",
        *,
        score: float = 0.9,
        strand: str = "+",
        query_start: int = 0,
        identity: float = 0.9,
        frameshifts: int = 0,
        stops: int = 0,
        stop_interval: tuple[int, int] | None = None,
        blocks: tuple[tuple[int, int, str], ...] = (
            (30, 60, "0"), (100, 160, "0")
        ),
    ) -> object:
        features = tuple(
            STAGE.NativeCdsFeature(
                f"mp_{identifier}", f"mp_{identifier}.cds{index}", "ctg1",
                start, end, strand, phase, index,
            )
            for index, (start, end, phase) in enumerate(blocks, 1)
        )
        return STAGE.AlignmentRecord(
            alignment_id=identifier,
            record_key="record1",
            scaffold="ctg1",
            strand=strand,
            evidence_score=score,
            query_id="ref1",
            query_start=query_start,
            query_end=100,
            query_length=100,
            query_coverage=1.0,
            identity=identity,
            aligned_query_aa=100,
            alignment_score=200.0,
            frameshifts=frameshifts,
            stop_codons=stops,
            filter_status="PASS",
            raw_attributes=f"ID=mp_{identifier}",
            cds_intervals=tuple((start, end) for start, end, _ in blocks),
            cds_features=features,
            stop_codon_feature=(
                STAGE.NativeStopFeature(
                    f"mp_{identifier}", "ctg1", stop_interval[0],
                    stop_interval[1], strand, len(features) + 1,
                )
                if stop_interval is not None else None
            ),
        )

    def process(
        self,
        *,
        selected: dict[str, str] | None = None,
        members: tuple[str, ...] = ("aln1",),
        alignments: dict[str, object] | None = None,
        status: str = "completed",
        record: dict[str, str] | None = None,
    ) -> object:
        if selected is None:
            selected = {"cand1": "nbhd1"}
        if alignments is None:
            alignments = {"aln1": self.alignment()}
        return STAGE.process_record(
            record or self.record,
            status,
            {"cand1": self.candidate},
            {"cand1": members},
            selected,
            alignments,
            {"ref1": "M" + "A" * 99},
            self.sequence,
            self.config,
        )

    def test_only_selected_candidates_produce_hints(self) -> None:
        result = self.process()
        self.assertEqual(result.status, "completed")
        self.assertEqual(
            [item.feature_type for item in result.hints],
            ["CDSpart", "intron", "CDSpart"],
        )
        unselected = self.process(selected={})
        self.assertEqual(unselected.status, "empty")
        self.assertEqual(unselected.hints, [])

    def test_configured_minimum_intron_length_controls_emission(self) -> None:
        self.assertEqual(
            [(hint.start, hint.end) for hint in self.process().hints
             if hint.feature_type == "intron"],
            [(60, 100)],
        )
        self.config["hints"]["minimum_intron_length_bp"] = 41
        self.assertFalse(any(
            hint.feature_type == "intron" for hint in self.process().hints
        ))

    def test_candidate_rescue_never_creates_a_bridge_intron_or_shared_group(self) -> None:
        """Keep rescued Miniprot parents structurally independent in GFF3."""
        candidate = dict(
            self.candidate,
            end_0based_exclusive="380",
        )
        alignments = {
            "left": self.alignment(
                "left", blocks=((30, 50, "0"), (90, 110, "0"))
            ),
            "right": self.alignment(
                "right", blocks=((300, 320, "0"), (360, 380, "0"))
            ),
        }
        result = STAGE.process_record(
            self.record,
            "completed",
            {"cand1": candidate},
            {"cand1": ("left", "right")},
            {"cand1": "nbhd1"},
            alignments,
            {"ref1": "M" * 100},
            self.sequence,
            self.config,
        )
        group_by_alignment = {
            alignment_id: {hint.group_id for hint in result.hints
                           if hint.alignment_id == alignment_id}
            for alignment_id in alignments
        }
        self.assertEqual(len(group_by_alignment["left"]), 1)
        self.assertEqual(len(group_by_alignment["right"]), 1)
        self.assertNotEqual(
            group_by_alignment["left"], group_by_alignment["right"]
        )
        introns = {
            (hint.start, hint.end, hint.alignment_id)
            for hint in result.hints if hint.feature_type == "intron"
        }
        self.assertEqual(introns, {
            (50, 90, "left"),
            (320, 360, "right"),
        })
        self.assertNotIn((110, 300, "left"), introns)
        self.assertNotIn((110, 300, "right"), introns)

    def test_flank_hits_use_isolated_groups_and_rank_one_only(self) -> None:
        self.config["hints"]["flank_evidence"].update({
            "enabled": True,
            "maximum_distance_rank": 1,
            "maximum_distance_from_candidate_bp": 1000,
            "introns": True,
            "minimum_intron_length_bp": 40,
            "start_codon": {"enabled": False},
            "stop_codon": {"enabled": False},
        })
        rank1 = self.alignment(
            "flank1", blocks=((170, 200, "0"), (240, 270, "0"))
        )
        rank1.query_id = "flank_rank1"
        rank1.target_start, rank1.target_end = 170, 270
        rank2 = self.alignment(
            "flank2", blocks=((275, 305, "0"), (345, 375, "0"))
        )
        rank2.query_id = "flank_rank2"
        rank2.target_start, rank2.target_end = 275, 375
        result = STAGE.process_record(
            self.record, "completed", {"cand1": self.candidate},
            {"cand1": ("aln1",)}, {"cand1": "nbhd1"},
            {"aln1": self.alignment()}, {"ref1": "M" + "A" * 99},
            self.sequence, self.config,
            flank_alignments={"flank1": rank1, "flank2": rank2},
            flank_proteins={
                "flank_rank1": "M" + "A" * 99,
                "flank_rank2": "M" + "A" * 99,
            },
            flank_metadata={
                "flank_rank1": {"locus": "mat_Aa", "side": "right", "rank": 1},
                "flank_rank2": {"locus": "mat_Aa", "side": "right", "rank": 2},
            },
        )
        flank_hints = [item for item in result.hints if item.evidence_role == "flank"]
        self.assertTrue(flank_hints)
        self.assertEqual({item.alignment_id for item in flank_hints}, {"flank1"})
        self.assertTrue(all(item.group_id.endswith(".flank1") for item in flank_hints))
        selected = {
            row["query_id"]: row["selected_for_hints"]
            for row in result.flank_rankings
        }
        self.assertEqual(selected, {"flank_rank1": "true", "flank_rank2": "false"})

    def test_native_miniprot_stops_are_attached_on_both_strands(self) -> None:
        plus = self.alignment(
            "plus",
            blocks=((30, 60, "0"), (100, 163, "0")),
        )
        minus = self.alignment(
            "minus", strand="-",
            blocks=((200, 233, "0"), (270, 330, "0")),
        )
        gff = self.root / "native.gff3"
        gff.write_text(
            "##gff-version 3\n"
            "ctg1\tminiprot\tmRNA\t31\t163\t.\t+\t.\tID=mp_plus\n"
            "ctg1\tminiprot\tCDS\t31\t60\t.\t+\t0\tParent=mp_plus\n"
            "ctg1\tminiprot\tCDS\t101\t163\t.\t+\t0\tParent=mp_plus\n"
            "ctg1\tminiprot\tstop_codon\t161\t163\t0\t+\t0\tParent=mp_plus\n"
            "ctg1\tminiprot\tmRNA\t201\t330\t.\t-\t.\tID=mp_minus\n"
            "ctg1\tminiprot\tCDS\t271\t330\t.\t-\t0\tParent=mp_minus\n"
            "ctg1\tminiprot\tCDS\t201\t233\t.\t-\t0\tParent=mp_minus\n"
            "ctg1\tminiprot\tstop_codon\t201\t203\t0\t-\t0\tParent=mp_minus\n",
            encoding="utf-8",
        )
        STAGE.attach_native_cds_features(gff, [plus, minus])
        self.assertEqual(
            (plus.stop_codon_feature.start, plus.stop_codon_feature.end),
            (160, 163),
        )
        self.assertEqual(
            (minus.stop_codon_feature.start, minus.stop_codon_feature.end),
            (200, 203),
        )

    def test_stop_feature_is_part_of_record_resume_signature(self) -> None:
        alignment = self.alignment()
        data = STAGE.UpstreamData(
            records={"record1": self.record},
            sequences={"record1": self.sequence},
            stage02_status={"record1": "completed"},
            candidates={"cand1": self.candidate},
            candidate_members={"cand1": ("aln1",)},
            selected_candidate_neighborhood={"cand1": "nbhd1"},
            alignments={"aln1": alignment},
            reference_proteins={"ref1": "M" + "A" * 99},
            flank_alignments={},
            flank_proteins={},
            flank_metadata={},
            stage01_manifest_path=self.root / "01_miniprot.json",
        )
        without_stop = STAGE.record_signature("record1", data)
        alignment.stop_codon_feature = STAGE.NativeStopFeature(
            "mp_aln1", "ctg1", 157, 160, "+", 4,
        )
        with_stop = STAGE.record_signature("record1", data)
        self.assertNotEqual(without_stop, with_stop)

    def test_rescued_candidate_top_n_represents_both_components(self) -> None:
        """Do not spend every parent slot on only one rescued piece."""
        self.config["hints"]["selection"]["mat_Aa"]["top_n"] = 3
        candidate = dict(
            self.candidate,
            candidate_flags="fragment_gap_rescued",
            fragment_component_alignment_ids=(
                '[["left1","left2","left3"],'
                '["right1","right2","right3"]]'
            ),
        )
        alignments = {
            "left1": self.alignment("left1", identity=.99),
            "left2": self.alignment("left2", identity=.98),
            "left3": self.alignment("left3", identity=.97),
            "right1": self.alignment(
                "right1", identity=.80, blocks=((300, 330, "0"),)
            ),
            "right2": self.alignment(
                "right2", identity=.79, blocks=((300, 330, "0"),)
            ),
            "right3": self.alignment(
                "right3", identity=.78, blocks=((300, 330, "0"),)
            ),
        }
        result = STAGE.process_record(
            self.record,
            "completed",
            {"cand1": candidate},
            {"cand1": tuple(alignments)},
            {"cand1": "nbhd1"},
            alignments,
            {"ref1": "M" * 100},
            self.sequence,
            self.config,
        )
        selected = {
            row["parent_alignment_id"]
            for row in result.alignment_rankings
            if row["selected_for_hints"] == "true"
        }
        self.assertEqual(selected, {"left1", "left2", "right1"})
        self.assertEqual(len({hint.group_id for hint in result.hints}), 3)

    def test_empty_upstream_record_remains_empty(self) -> None:
        result = self.process(selected={}, members=(), alignments={}, status="empty")
        self.assertEqual(result.status, "empty")
        self.assertEqual(result.statistics["hint_count"], 0)

    def test_clipped_record_keeps_exact_coordinates(self) -> None:
        clipped = dict(self.record, region_type="clipped")
        result = self.process(record=clipped)
        cdsparts = [item for item in result.hints if item.feature_type == "CDSpart"]
        self.assertEqual(
            [(item.start, item.end) for item in cdsparts],
            [(30, 60), (100, 160)],
        )

    def test_frameshift_retains_location_but_not_phase(self) -> None:
        result = self.process(alignments={"aln1": self.alignment(frameshifts=1)})
        self.assertTrue(all(
            item.phase == "." for item in result.hints
            if item.feature_type == "CDSpart"
        ))

    def test_start_diagnostic_records_acceptance_and_rejection(self) -> None:
        self.config["hints"]["start_codon"]["enabled"] = True
        accepted = self.process()
        self.assertEqual(accepted.start_diagnostics[0]["reason"], "accepted")
        self.assertTrue(any(item.feature_type == "start" for item in accepted.hints))
        rejected = self.process(
            alignments={"aln1": self.alignment(query_start=1)}
        )
        self.assertEqual(
            rejected.start_diagnostics[0]["reason"],
            "query_does_not_start_at_residue_1",
        )
        self.assertFalse(any(item.feature_type == "start" for item in rejected.hints))

    def test_default_top_five_uses_weighted_parent_ranking(self) -> None:
        alignments = {
            f"aln{index}": self.alignment(
                f"aln{index}", identity=0.99 - index / 100
            )
            for index in range(1, 8)
        }
        result = self.process(
            members=tuple(alignments), alignments=alignments
        )
        selected = [
            row for row in result.alignment_rankings
            if row["selected_for_hints"] == "true"
        ]
        excluded = [
            row for row in result.alignment_rankings
            if row["selected_for_hints"] == "false"
        ]
        self.assertEqual(len(selected), 5)
        self.assertEqual(len(excluded), 2)
        self.assertTrue(all(
            row["exclusion_reason"] == "outside_top_n" for row in excluded
        ))

    def test_selection_mode_switches_between_fixed_and_adaptive_caps(self) -> None:
        alignments = {
            f"aln{index}": replace(
                self.alignment(f"aln{index}", identity=.99 - index / 100),
                query_coverage=1.0 - index / 100,
            )
            for index in range(5)
        }
        rule = self.config["hints"]["selection"]["mat_Aa"]
        rule.update(mode="fixed_top_n", top_n=3)
        fixed = self.process(members=tuple(alignments), alignments=alignments)
        self.assertEqual(
            sum(row["selected_for_hints"] == "true"
                for row in fixed.alignment_rankings),
            3,
        )
        self.assertTrue(all(
            row["selection_bin"] == "fixed_top_n"
            and row["selection_parent_limit"] == 3
            for row in fixed.alignment_rankings
        ))

        rule.update(mode="adaptive_bins", top_n=5)
        adaptive = self.process(members=tuple(alignments), alignments=alignments)
        self.assertEqual(
            sum(row["selected_for_hints"] == "true"
                for row in adaptive.alignment_rankings),
            1,
        )
        self.assertTrue(all(
            row["selection_bin"] == "high"
            and row["selection_parent_limit"] == 1
            for row in adaptive.alignment_rankings
        ))
        self.assertTrue(all(
            row["exclusion_reason"] == "outside_adaptive_bin"
            for row in adaptive.alignment_rankings[1:]
        ))

    def test_adaptive_bins_use_best_parent_identity_and_coverage_boundaries(self) -> None:
        rule = self.config["hints"]["selection"]["mat_Aa"]
        rule.update(mode="adaptive_bins", top_n=5)
        cases = (
            ("high", .90, .95, 1),
            ("medium", .899, .95, 2),
            ("medium", .95, .949, 2),
            ("medium", .70, .85, 2),
            ("moderate", .50, .70, 3),
            ("fallback", .499, .699, 5),
        )
        for expected_bin, best_identity, best_coverage, expected_count in cases:
            with self.subTest(
                expected_bin=expected_bin,
                identity=best_identity,
                coverage=best_coverage,
            ):
                alignments = {
                    f"aln{index}": replace(
                        self.alignment(
                            f"aln{index}",
                            identity=max(0.0, best_identity - index / 100),
                        ),
                        query_coverage=max(0.0, best_coverage - index / 100),
                    )
                    for index in range(5)
                }
                result = self.process(
                    members=tuple(alignments), alignments=alignments
                )
                self.assertEqual(
                    sum(row["selected_for_hints"] == "true"
                        for row in result.alignment_rankings),
                    expected_count,
                )
                self.assertTrue(all(
                    row["selection_bin"] == expected_bin
                    and row["selection_parent_limit"] == expected_count
                    for row in result.alignment_rankings
                ))

    def test_adaptive_bin_keeps_fragment_component_representatives(self) -> None:
        rule = self.config["hints"]["selection"]["mat_Aa"]
        rule.update(mode="adaptive_bins", top_n=5)
        candidate = dict(
            self.candidate,
            candidate_flags="fragment_gap_rescued",
            fragment_component_alignment_ids='[["left"],["right"]]',
        )
        alignments = {
            "left": self.alignment("left", identity=.99),
            "right": self.alignment(
                "right", identity=.80, blocks=((300, 330, "0"),)
            ),
        }
        result = STAGE.process_record(
            self.record, "completed", {"cand1": candidate},
            {"cand1": tuple(alignments)}, {"cand1": "nbhd1"}, alignments,
            {"ref1": "M" * 100}, self.sequence, self.config,
        )
        self.assertEqual(
            {row["parent_alignment_id"] for row in result.alignment_rankings
             if row["selected_for_hints"] == "true"},
            {"left", "right"},
        )
        self.assertTrue(all(
            row["selection_bin"] == "high+fragment_components"
            and row["selection_parent_limit"] == 2
            for row in result.alignment_rankings
        ))

    def test_identity_coverage_weights_change_selected_hits(self) -> None:
        alignments = {
            "identity": replace(self.alignment("identity", identity=.95), query_coverage=.4),
            "coverage": replace(self.alignment("coverage", identity=.7), query_coverage=.9),
        }
        rule = self.config["hints"]["selection"]["mat_Aa"]
        rule["top_n"] = 1
        result = self.process(members=tuple(alignments), alignments=alignments)
        self.assertEqual(result.alignment_rankings[0]["parent_alignment_id"], "coverage")
        self.assertAlmostEqual(result.alignment_rankings[0]["selection_score"], .8)
        rule.update(identity_weight=.9, coverage_weight=.1)
        result = self.process(members=tuple(alignments), alignments=alignments)
        self.assertEqual(result.alignment_rankings[0]["parent_alignment_id"], "identity")
        self.assertAlmostEqual(result.alignment_rankings[0]["selection_score"], .895)
        rule.update(identity_weight=90, coverage_weight=10)
        scaled = self.process(members=tuple(alignments), alignments=alignments)
        self.assertEqual(result.alignment_rankings, scaled.alignment_rankings)

    def test_each_sublocus_has_independent_limit_and_weights_after_reassignment(self) -> None:
        voter = candidates_fixture.CandidateStageTests()
        voter.setUp()
        try:
            for original, expected, query in (("mat_Aa", "mat_Ab", "Ab1_ref"),
                                               ("mat_Ab", "mat_Aa", "Aa1_ref")):
                with self.subTest(original=original):
                    vote = voter.vote((query, query, "Coprinus_alpha"), original)
                    self.record["locus"] = original
                    self.candidate.update({key: vote[key] for key in (
                        "original_sublocus", "inferred_sublocus", "reassigned")})
                    snapshot = copy.deepcopy(self.candidate)
                    self.config["hints"]["selection"]["mat_Aa"].update(
                        top_n=1, identity_weight=1, coverage_weight=0)
                    self.config["hints"]["selection"]["mat_Ab"].update(
                        top_n=2, identity_weight=0, coverage_weight=1)
                    alignments = {
                        "id": replace(self.alignment("id", identity=.95), query_coverage=.5),
                        "cov": replace(self.alignment("cov", identity=.6), query_coverage=.95),
                        "other": replace(self.alignment("other", identity=.55), query_coverage=.8),
                    }
                    result = self.process(members=tuple(alignments), alignments=alignments)
                    chosen = [r["parent_alignment_id"] for r in result.alignment_rankings
                              if r["selected_for_hints"] == "true"]
                    self.assertEqual(chosen, ["id"] if expected == "mat_Aa" else ["cov", "other"])
                    self.assertEqual(result.candidate_metadata[0]["inferred_sublocus"], expected)
                    self.assertEqual(result.candidate_metadata[0]["reassigned"], "true")
                    self.assertTrue(all(h.locus == expected for h in result.hints))
                    self.assertEqual(self.candidate, snapshot)
        finally:
            voter.tearDown()

    def test_top_n_does_not_make_two_genes_compete(self) -> None:
        candidates = {"cand1": self.candidate, "cand2": dict(self.candidate, candidate_id="cand2")}
        self.config["hints"]["selection"]["mat_Aa"]["top_n"] = 1
        result = STAGE.process_record(
            self.record, "completed", candidates,
            {"cand1": ("a2", "a1"), "cand2": ("b2", "b1")},
            {"cand1": "nbhd1", "cand2": "nbhd1"},
            {key: self.alignment(key) for key in ("b2", "a2", "b1", "a1")},
            {"ref1": "M" * 100}, self.sequence, self.config)
        self.assertEqual([r["selected_parent_alignment_ids"] for r in result.candidate_metadata], ["a1", "b1"])
        self.assertEqual({h.alignment_id for h in result.hints}, {"a1", "b1"})

    def test_weighted_score_precedes_frameshift_tiebreak(self) -> None:
        self.config["hints"]["selection"]["mat_Aa"]["top_n"] = 1
        alignments = {"clean": self.alignment("clean", identity=.6),
                      "shifted": self.alignment("shifted", identity=.9, frameshifts=1)}
        result = self.process(members=tuple(alignments), alignments=alignments)
        self.assertEqual(result.alignment_rankings[0]["parent_alignment_id"], "shifted")
        self.assertTrue(all(h.phase == "." for h in result.hints if h.feature_type == "CDSpart"))

    def test_selection_yaml_rejects_invalid_limits_and_weights(self) -> None:
        path = self.root / "hints.yaml"
        payload = {"pipeline": {"output_root": "out"}, "upstream": {"candidates_manifest": "02.json"}}
        for locus in ("mat_Aa", "mat_Ab"):
            for bad in ({"top_n": 0}, {"top_n": True}, {"top_n": 1.5},
                        {"identity_weight": -.1}, {"identity_weight": True},
                        {"coverage_weight": float("nan")}, {"identity_weight": float("inf")},
                        {"identity_weight": 0, "coverage_weight": 0}):
                with self.subTest(locus=locus, invalid=bad):
                    payload["hints"] = {"selection": {locus: bad}}
                    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
                    with self.assertRaisesRegex(STAGE.HintConfigurationError, f"hints.selection.{locus}"):
                        STAGE.load_hint_config(path)

    def test_selection_yaml_rejects_invalid_modes_and_adaptive_bins(self) -> None:
        path = self.root / "hints.yaml"
        payload = {
            "pipeline": {"output_root": "out"},
            "upstream": {"candidates_manifest": "02.json"},
        }
        invalid_rules = (
            {"mode": "unknown"},
            {"mode": "adaptive_bins", "adaptive_bins": []},
            {
                "mode": "adaptive_bins",
                "adaptive_bins": [{
                    "name": "not_fallback", "minimum_identity": .5,
                    "minimum_query_coverage": .5, "maximum_parents": 1,
                }],
            },
            {
                "mode": "adaptive_bins",
                "adaptive_bins": [{
                    "name": "fallback", "minimum_identity": 0,
                    "minimum_query_coverage": 0, "maximum_parents": 0,
                }],
            },
            {
                "mode": "adaptive_bins", "top_n": 2,
                "adaptive_bins": [{
                    "name": "fallback", "minimum_identity": 0,
                    "minimum_query_coverage": 0, "maximum_parents": 3,
                }],
            },
        )
        for invalid in invalid_rules:
            with self.subTest(invalid=invalid):
                payload["hints"] = {"selection": {"mat_Aa": invalid}}
                path.write_text(yaml.safe_dump(payload), encoding="utf-8")
                with self.assertRaisesRegex(
                    STAGE.HintConfigurationError, "hints.selection.mat_Aa"
                ):
                    STAGE.load_hint_config(path)

    def test_missing_identity_is_conservative_and_nonfractional_metrics_fail(self) -> None:
        selection = STAGE.HintSelection()
        self.assertEqual(selection.score(None, .8), .4)
        for identity, coverage in ((80, .8), (.8, float("nan")), (.8, 1.1)):
            with self.subTest(identity=identity, coverage=coverage):
                with self.assertRaises(ValueError):
                    selection.score(identity, coverage)

    def test_production_yaml_keeps_both_subloci_and_start_setting(self) -> None:
        config = STAGE.load_hint_config(ROOT / "configs/hd_gene_prediction/stage_yamls/hints.yaml")
        expected_parent_caps = {
            "mat_Aa": [1, 2, 4, 7],
            "mat_Ab": [1, 3, 5, 7],
        }
        for locus, expected_caps in expected_parent_caps.items():
            rule = config["hints"]["selection"][locus]
            self.assertEqual(rule["mode"], "adaptive_bins")
            self.assertEqual(rule["top_n"], 7)
            self.assertEqual(rule["identity_weight"], .5)
            self.assertEqual(rule["coverage_weight"], .5)
            self.assertEqual(
                [item["maximum_parents"] for item in rule["adaptive_bins"]],
                expected_caps,
            )
        self.assertTrue(config["hints"]["start_codon"]["enabled"])
        self.assertEqual(config["hints"]["minimum_intron_length_bp"], 40)

    def test_minimum_intron_length_must_be_a_positive_integer(self) -> None:
        for value in (0, -1, True, 39.5, "40"):
            with self.subTest(value=value):
                config_path = self.root / f"hints-{value!s}.yaml"
                payload = {
                    "pipeline": {"output_root": "out"},
                    "upstream": {"candidates_manifest": "02.json"},
                    "hints": {"minimum_intron_length_bp": value},
                }
                config_path.write_text(
                    yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    STAGE.HintConfigurationError,
                    "minimum_intron_length_bp must be a positive integer",
                ):
                    STAGE.load_hint_config(config_path)

    def test_resume_invalidates_for_each_sublocus_selection_setting(self) -> None:
        root = self.root / "hd_gene_prediction"
        digest = STAGE.relevant_config_hash(self.config)
        STAGE.write_record_outputs(root, self.record, self.process(), "upstream", digest, "signature")
        status = STAGE.per_record_dir(root, self.record).parent / "contig_manifest.json"
        for locus in ("mat_Aa", "mat_Ab"):
            for name, value in (("top_n", 3), ("identity_weight", .7), ("coverage_weight", .7)):
                with self.subTest(locus=locus, setting=name):
                    changed = copy.deepcopy(self.config)
                    changed["hints"]["selection"][locus][name] = value
                    new_digest = STAGE.relevant_config_hash(changed)
                    self.assertNotEqual(digest, new_digest)
                    self.assertFalse(STAGE.resume_valid(status, root, "upstream", new_digest, "signature"))

    def test_gff_has_single_source_and_no_priority_attribute(self) -> None:
        rendered = STAGE.render_hints_gff(self.process().hints)
        feature_lines = [line for line in rendered.splitlines() if not line.startswith("#")]
        self.assertTrue(feature_lines)
        self.assertTrue(all(line.split("\t")[1] == "P" for line in feature_lines))
        self.assertNotIn("pri=", rendered)
        self.assertNotIn("genicpart", rendered)
        self.assertNotIn("irpart", rendered)

    def test_candidate_metadata_no_longer_expands_boundaries(self) -> None:
        row = self.process().candidate_metadata[0]
        self.assertEqual(row["core_start_0based"], row["expanded_start_0based"])
        self.assertEqual(
            row["core_end_0based_exclusive"],
            row["expanded_end_0based_exclusive"],
        )

    def test_candidate_evidence_qc_summarizes_all_hits_and_splice_consensus(self) -> None:
        """Report robust parent metrics and exact multi-parent intron support."""
        alignments = {
            "a1": self.alignment("a1", identity=.9),
            "a2": self.alignment("a2", identity=.8),
            "a3": self.alignment(
                "a3", identity=.7, frameshifts=1,
                blocks=((30, 60, "0"), (100, 130, "0"), (170, 200, "0")),
            ),
        }
        result = self.process(
            members=tuple(alignments), alignments=alignments
        )
        rows = STAGE.build_candidate_evidence_rows(
            result.candidate_metadata, result.alignment_rankings
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["all_parent_count"], 3)
        self.assertEqual(row["selected_parent_count"], 3)
        self.assertEqual(row["selection_mode"], "fixed_top_n")
        self.assertEqual(row["selection_bin"], "fixed_top_n")
        self.assertEqual(row["selection_parent_limit"], 5)
        self.assertEqual(row["best_parent_identity"], .9)
        self.assertEqual(row["best_parent_query_coverage"], 1.0)
        self.assertAlmostEqual(row["all_identity_mean"], .8)
        self.assertAlmostEqual(row["all_identity_median"], .8)
        self.assertEqual(row["all_frameshift_free_count"], 2)
        self.assertAlmostEqual(row["all_frameshift_free_fraction"], 2 / 3)
        self.assertEqual(row["selected_intron_hint_instances"], 4)
        self.assertEqual(row["multi_parent_supported_intron_instances"], 3)
        self.assertEqual(row["singleton_intron_instances"], 1)
        self.assertAlmostEqual(row["multi_parent_intron_support_fraction"], .75)
        self.assertEqual(row["distinct_splice_chain_count"], 2)
        self.assertEqual(row["identical_splice_chains"], "false")
        self.assertEqual(row["splice_chain_status"], "shared_with_variation")

        summaries = STAGE.build_locus_evidence_summary(rows)
        self.assertEqual([item["locus"] for item in summaries], ["mat_Aa", "all"])
        self.assertEqual(summaries[0]["candidate_count"], 1)
        self.assertAlmostEqual(
            summaries[0]["multi_parent_intron_support_fraction"], .75
        )

        identical_result = self.process(
            members=("a1", "a2"),
            alignments={key: alignments[key] for key in ("a1", "a2")},
        )
        identical = STAGE.build_candidate_evidence_rows(
            identical_result.candidate_metadata,
            identical_result.alignment_rankings,
        )[0]
        self.assertEqual(identical["identical_splice_chains"], "true")
        self.assertEqual(identical["splice_chain_status"], "identical")

    def test_candidate_evidence_qc_plots_are_generated(self) -> None:
        """Write all four Stage-03 summary figures as valid PNG files."""
        try:
            import matplotlib  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"matplotlib unavailable: {exc}")
        result = self.process()
        rows = STAGE.build_candidate_evidence_rows(
            result.candidate_metadata, result.alignment_rankings
        )
        paths = STAGE.plot_candidate_evidence_qc(rows, self.root / "summaries/plots")
        self.assertEqual(
            {path.name for path in paths},
            {
                "candidate_identity_coverage.png",
                "adaptive_hint_selection.png",
                "parent_evidence_counts.png",
                "splice_chain_concordance.png",
            },
        )
        for path in paths:
            self.assertGreater(path.stat().st_size, 1000)
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_minimal_yaml_rejects_removed_priority_options(self) -> None:
        config_path = self.root / "hints.yaml"
        payload = {
            "pipeline": {"output_root": "out"},
            "upstream": {"candidates_manifest": "02.json"},
            "hints": {
                "introns": True,
                "start_codon": {"enabled": False},
                "priority_bins": [],
            },
        }
        config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(STAGE.HintConfigurationError, "priority_bins"):
            STAGE.load_hint_config(config_path)

    def test_minimal_yaml_resolves_paths(self) -> None:
        config_path = self.root / "configs/hints.yaml"
        config_path.parent.mkdir()
        config_path.write_text(
            "pipeline:\n  output_root: ../results\n"
            "upstream:\n  candidates_manifest: ../02.json\n"
            "hints:\n  introns: false\n  start_codon:\n    enabled: true\n",
            encoding="utf-8",
        )
        loaded = STAGE.load_hint_config(config_path)
        self.assertEqual(
            Path(loaded["pipeline"]["output_root"]), self.root / "results"
        )
        self.assertFalse(loaded["hints"]["introns"])
        self.assertTrue(loaded["hints"]["start_codon"]["enabled"])

    def test_resume_invalidates_when_hint_config_changes(self) -> None:
        result = self.process()
        stage_root = self.root / "hd_gene_prediction"
        upstream_hash = "upstream-sha"
        signature = "record-signature"
        STAGE.write_record_outputs(
            stage_root,
            self.record,
            result,
            upstream_hash,
            "introns-on-config-sha",
            signature,
        )
        status = STAGE.per_record_dir(stage_root, self.record).parent / "contig_manifest.json"
        self.assertTrue(STAGE.resume_valid(
            status, stage_root, upstream_hash, "introns-on-config-sha", signature
        ))
        self.assertFalse(STAGE.resume_valid(
            status, stage_root, upstream_hash, "introns-off-config-sha", signature
        ))

    def test_written_outputs_are_deterministic_and_auditable(self) -> None:
        result = self.process()
        stage_root = self.root / "hd_gene_prediction"
        paths = STAGE.write_record_outputs(
            stage_root, self.record, result, "upstream", "config", "signature"
        )
        names = {path.name for path in paths}
        self.assertEqual(names, {
            "hints.gff3", "hints.tsv", "candidate_metadata.tsv",
            "alignment_hint_ranking.tsv", "start_hint_diagnostics.tsv",
        })
        gff = next(path for path in paths if path.name == "hints.gff3")
        first = gff.read_text(encoding="utf-8")
        STAGE.write_record_outputs(
            stage_root, self.record, result, "upstream", "config", "signature"
        )
        self.assertEqual(gff.read_text(encoding="utf-8"), first)

        manifest_path = (
            STAGE.per_record_dir(stage_root, self.record).parent
            / "contig_manifest.json"
        )
        manifest = STAGE.load_contig_manifest(manifest_path)
        outputs = manifest["stages"]["03_hints"]["outputs"]
        self.assertTrue(outputs["hints"]["path"].endswith("/hints.gff3"))
        self.assertTrue(outputs["hints_table"]["path"].endswith("/hints.tsv"))
        self.assertNotEqual(outputs["hints"]["sha256"], outputs["hints_table"]["sha256"])

    def test_wrapper_keeps_stage_job_workflow(self) -> None:
        wrapper = MODULE.parent / "run_hints.sh"
        text = wrapper.read_text(encoding="utf-8")
        self.assertIn("#SBATCH", text)
        self.assertIn("build_hints.py", text)
        self.assertNotIn("augustus", text.lower().replace("augustus-compatible", ""))


if __name__ == "__main__":
    unittest.main()
