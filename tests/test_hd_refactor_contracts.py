"""Focused contracts for simplified HD hints, prediction, validation, and plots."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from hd_gene_prediction.common.logging import configure_stage_logging


def load_stage_module(name: str, relative_path: str):
    """Load a stage-local module whose parent directory begins with a digit."""
    path = SCRIPTS / "hd_gene_prediction" / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class SharedLoggingContractTests(unittest.TestCase):
    """Keep interactive and Slurm runs on the same durable log stream."""

    def test_slurm_selected_pipeline_log_receives_python_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "logs/04_prediction/run_42.log"
            with patch.dict(
                os.environ, {"HD_PIPELINE_LOG": str(log_path)}, clear=False
            ):
                configured = configure_stage_logging(
                    Path(directory), "04_prediction", "INFO"
                )
                logging.getLogger("hd_gene_prediction.contract").info(
                    "structured logging contract"
                )
                for handler in logging.getLogger().handlers:
                    handler.flush()
            self.assertEqual(configured, log_path.resolve())
            content = log_path.read_text(encoding="utf-8")
            logging.shutdown()
            logging.basicConfig(level=logging.WARNING, force=True)
            self.assertIn("structured logging contract", content)


class MinimalHintContractTests(unittest.TestCase):
    """Specify CDSpart, exact intron, and strict start-codon behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hints = load_stage_module(
            "hd_augustus_hints_contract",
            "03_hints/augustus_hints.py",
        )

    def alignment(self, **overrides):
        values = {
            "alignment_id": "aln1",
            "query_id": "Aa1_ref",
            "candidate_id": "cand1",
            "neighborhood_id": "nbhd1",
            "record_key": "record1",
            "sample": "sample1",
            "locus": "mat_Aa",
            "scaffold": "ctg1",
            "strand": "+",
            "score": 0.9,
            "query_start": 0,
            "reference_protein": "M" + "A" * 99,
            "frameshifts": 0,
            "stop_codons": 0,
            "high_confidence": True,
            "disruption_near_start": False,
            "cds_blocks": (
                self.hints.CdsBlock(6, 36, "0"),
                self.hints.CdsBlock(50, 80, "0"),
            ),
        }
        values.update(overrides)
        return self.hints.AlignmentEvidence(**values)

    @staticmethod
    def sequence(length: int = 120, codon_start: int = 6) -> str:
        sequence = ["C"] * length
        sequence[codon_start:codon_start + 3] = list("ATG")
        return "".join(sequence)

    def test_forward_exon_chain_produces_cdspart_and_exact_intron(self) -> None:
        result = self.hints.build_alignment_hints(
            self.alignment(), self.sequence(), introns=True,
            minimum_intron_length_bp=1,
            start_codon_enabled=False,
        )
        self.assertEqual(
            [(hint.feature_type, hint.start, hint.end, hint.strand, hint.phase)
             for hint in result.hints],
            [
                ("CDSpart", 6, 36, "+", "0"),
                ("intron", 36, 50, "+", "."),
                ("CDSpart", 50, 80, "+", "0"),
            ],
        )

    def test_reverse_exon_chain_produces_cdspart_and_exact_intron(self) -> None:
        sequence = list("C" * 120)
        # Reverse complement of CAT is ATG at the translation-oriented start.
        sequence[77:80] = list("CAT")
        alignment = self.alignment(
            strand="-",
            cds_blocks=(
                self.hints.CdsBlock(6, 36, "0"),
                self.hints.CdsBlock(50, 80, "0"),
            ),
        )
        result = self.hints.build_alignment_hints(
            alignment, "".join(sequence), introns=True,
            minimum_intron_length_bp=1,
            start_codon_enabled=True,
        )
        self.assertEqual(
            [(hint.feature_type, hint.start, hint.end, hint.strand)
             for hint in result.hints],
            [
                ("CDSpart", 6, 36, "-"),
                ("intron", 36, 50, "-"),
                ("CDSpart", 50, 80, "-"),
                ("start", 77, 80, "-"),
            ],
        )
        self.assertEqual(result.start_decision.reason, "accepted")

    def test_adjacent_blocks_do_not_create_zero_length_intron(self) -> None:
        alignment = self.alignment(cds_blocks=(
            self.hints.CdsBlock(6, 36, "0"),
            self.hints.CdsBlock(36, 66, "0"),
        ))
        result = self.hints.build_alignment_hints(
            alignment, self.sequence(), introns=True,
            minimum_intron_length_bp=1,
            start_codon_enabled=False,
        )
        self.assertEqual(
            [hint.feature_type for hint in result.hints],
            ["CDSpart", "CDSpart"],
        )

    def test_clipped_region_edges_are_validated_without_coordinate_shift(self) -> None:
        alignment = self.alignment(cds_blocks=(
            self.hints.CdsBlock(0, 15, "0"),
            self.hints.CdsBlock(25, 40, "0"),
        ))
        result = self.hints.build_alignment_hints(
            alignment, "ATG" + "C" * 37, introns=True,
            minimum_intron_length_bp=1,
            start_codon_enabled=True,
        )
        self.assertEqual((result.hints[0].start, result.hints[-1].end), (0, 3))
        self.assertIn(
            ("intron", 15, 25),
            [(hint.feature_type, hint.start, hint.end) for hint in result.hints],
        )
        with self.assertRaises(ValueError):
            self.hints.build_alignment_hints(
                self.alignment(cds_blocks=(self.hints.CdsBlock(-1, 20, "0"),)),
                self.sequence(), introns=True, minimum_intron_length_bp=1,
                start_codon_enabled=False,
            )

    def test_minimum_intron_length_keeps_40_bp_and_omits_39_bp(self) -> None:
        alignment = self.alignment(cds_blocks=(
            self.hints.CdsBlock(0, 10, "0"),
            self.hints.CdsBlock(49, 59, "0"),
            self.hints.CdsBlock(99, 109, "0"),
        ))
        result = self.hints.build_alignment_hints(
            alignment, self.sequence(), introns=True,
            minimum_intron_length_bp=40,
            start_codon_enabled=False,
        )
        self.assertEqual(
            [(hint.start, hint.end) for hint in result.hints
             if hint.feature_type == "intron"],
            [(59, 99)],
        )

    def test_clean_start_hint_is_accepted(self) -> None:
        result = self.hints.build_alignment_hints(
            self.alignment(), self.sequence(), introns=False,
            minimum_intron_length_bp=1,
            start_codon_enabled=True,
        )
        start = [hint for hint in result.hints if hint.feature_type == "start"]
        self.assertEqual([(hint.start, hint.end, hint.strand) for hint in start], [(6, 9, "+")])
        self.assertEqual(result.start_decision.reason, "accepted")

    def test_start_hint_rejection_reasons_are_explicit(self) -> None:
        cases = (
            ({"query_start": 1}, self.sequence(), "query_does_not_start_at_residue_1"),
            ({"reference_protein": "A" * 100}, self.sequence(), "reference_does_not_begin_with_methionine"),
            ({}, "C" * 120, "genomic_start_codon_is_not_atg"),
            ({"frameshifts": 1}, self.sequence(), "frameshift_or_disruption_near_start"),
            ({"disruption_near_start": True}, self.sequence(), "frameshift_or_disruption_near_start"),
            ({"high_confidence": False}, self.sequence(), "alignment_not_high_confidence"),
            ({"cds_blocks": (self.hints.CdsBlock(6, 36, "1"),)}, self.sequence(), "start_frame_is_not_compatible"),
        )
        for changes, sequence, reason in cases:
            with self.subTest(reason=reason):
                result = self.hints.build_alignment_hints(
                    self.alignment(**changes), sequence, introns=False,
                    minimum_intron_length_bp=1,
                    start_codon_enabled=True,
                )
                self.assertFalse(any(
                    hint.feature_type == "start" for hint in result.hints
                ))
                self.assertEqual(result.start_decision.reason, reason)

    def test_frameshifted_alignment_locates_gene_but_does_not_assert_phase(self) -> None:
        result = self.hints.build_alignment_hints(
            self.alignment(frameshifts=1), self.sequence(), introns=True,
            minimum_intron_length_bp=1,
            start_codon_enabled=True,
        )
        self.assertTrue(any(hint.feature_type == "CDSpart" for hint in result.hints))
        self.assertTrue(all(
            hint.phase == "." for hint in result.hints
            if hint.feature_type == "CDSpart"
        ))
        self.assertFalse(any(hint.feature_type == "start" for hint in result.hints))

    def test_strict_stop_hint_requires_complete_undamaged_query(self) -> None:
        sequence = list(self.sequence())
        sequence[80:83] = list("TAA")
        alignment = self.alignment(
            query_end=100,
            cds_blocks=(
                self.hints.CdsBlock(6, 36, "0"),
                self.hints.CdsBlock(50, 83, "0"),
            ),
            stop_codon_interval=(80, 83),
        )
        result = self.hints.build_alignment_hints(
            alignment, "".join(sequence), introns=True,
            minimum_intron_length_bp=1, start_codon_enabled=False,
            stop_codon_enabled=True,
        )
        self.assertTrue(result.stop_decision.emitted)
        self.assertEqual(
            [(hint.start, hint.end) for hint in result.hints
             if hint.feature_type == "stop"],
            [(80, 83)],
        )
        partial = self.hints.build_alignment_hints(
            self.alignment(
                query_end=99,
                cds_blocks=alignment.cds_blocks,
                stop_codon_interval=(80, 83),
            ),
            "".join(sequence), introns=True,
            minimum_intron_length_bp=1, start_codon_enabled=False,
            stop_codon_enabled=True,
        )
        self.assertFalse(partial.stop_decision.emitted)
        self.assertEqual(
            partial.stop_decision.reason, "query_does_not_reach_reference_end"
        )

    def test_reverse_stop_uses_explicit_terminal_cds_child(self) -> None:
        sequence = list(self.sequence())
        # Reverse complement of CTA is the translation-oriented TAG stop.
        sequence[6:9] = list("CTA")
        result = self.hints.build_alignment_hints(
            self.alignment(
                strand="-",
                query_end=100,
                cds_blocks=(
                    self.hints.CdsBlock(6, 39, "0"),
                    self.hints.CdsBlock(50, 80, "0"),
                ),
                stop_codon_interval=(6, 9),
            ),
            "".join(sequence), introns=True,
            minimum_intron_length_bp=1, start_codon_enabled=False,
            stop_codon_enabled=True,
        )
        self.assertEqual(result.stop_decision.genomic_codon, "TAG")
        self.assertEqual(
            [(hint.start, hint.end, hint.strand) for hint in result.hints
             if hint.feature_type == "stop"],
            [(6, 9, "-")],
        )

    def test_stop_is_not_guessed_without_explicit_miniprot_feature(self) -> None:
        sequence = list(self.sequence())
        sequence[80:83] = list("TAA")
        result = self.hints.build_alignment_hints(
            self.alignment(
                query_end=100,
                cds_blocks=(
                    self.hints.CdsBlock(6, 36, "0"),
                    self.hints.CdsBlock(50, 83, "0"),
                ),
            ),
            "".join(sequence), introns=True,
            minimum_intron_length_bp=1, start_codon_enabled=False,
            stop_codon_enabled=True,
        )
        self.assertFalse(result.stop_decision.emitted)
        self.assertEqual(
            result.stop_decision.reason, "native_stop_codon_not_reported"
        )
        self.assertEqual(
            [hint.feature_type for hint in result.hints],
            ["CDSpart", "intron", "CDSpart"],
        )

    def test_native_stop_must_match_terminal_cds_and_genomic_triplet(self) -> None:
        blocks = (
            self.hints.CdsBlock(6, 36, "0"),
            self.hints.CdsBlock(50, 83, "0"),
        )
        wrong_boundary = self.hints.build_alignment_hints(
            self.alignment(
                query_end=100,
                cds_blocks=blocks,
                stop_codon_interval=(77, 80),
            ),
            self.sequence(), introns=True, minimum_intron_length_bp=1,
            start_codon_enabled=False, stop_codon_enabled=True,
        )
        self.assertEqual(
            wrong_boundary.stop_decision.reason,
            "native_stop_codon_not_at_terminal_cds_boundary",
        )
        wrong_triplet = self.hints.build_alignment_hints(
            self.alignment(
                query_end=100,
                cds_blocks=blocks,
                stop_codon_interval=(80, 83),
            ),
            self.sequence(), introns=True, minimum_intron_length_bp=1,
            start_codon_enabled=False, stop_codon_enabled=True,
        )
        self.assertEqual(
            wrong_triplet.stop_decision.reason,
            "native_stop_codon_triplet_is_not_stop",
        )
        self.assertEqual(wrong_triplet.stop_decision.genomic_codon, "CCC")


class AugustusCommandContractTests(unittest.TestCase):
    """Specify one AUGUSTUS invocation and direct strand mapping."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.augustus = load_stage_module(
            "hd_augustus_command_contract",
            "04_prediction/augustus.py",
        )

    def command(self, strand: str, evidence: bool = False) -> list[str]:
        options = self.augustus.AugustusOptions(
            species="schco3",
            strand=strand,
            extrinsic_config=Path("/tmp/extrinsic.cfg"),
            alternatives_from_evidence=evidence,
        )
        return self.augustus.build_augustus_command(
            Path("/usr/bin/augustus"),
            Path("/tmp/input.fasta"),
            Path("/tmp/hints.gff3"),
            options,
            use_hints=True,
        )

    def test_strands_map_directly_and_both_is_one_command(self) -> None:
        for strand in ("both", "forward", "backward"):
            with self.subTest(strand=strand):
                command = self.command(strand)
                self.assertEqual(command.count(f"--strand={strand}"), 1)
                self.assertEqual(command[0], "/usr/bin/augustus")

    def test_sampling_is_disabled_and_evidence_boolean_is_mapped(self) -> None:
        disabled = self.command("both", False)
        enabled = self.command("both", True)
        self.assertIn("--alternatives-from-sampling=false", disabled)
        self.assertIn("--alternatives-from-evidence=false", disabled)
        self.assertIn("--alternatives-from-evidence=true", enabled)

    def test_invalid_strand_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.command("reverse")

    def test_schco3_resolves_case_only_installation_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "species" / "Schco3").mkdir(parents=True)
            self.assertEqual(
                self.augustus.resolve_installed_species("schco3", root),
                "Schco3",
            )
            self.assertEqual(
                self.augustus.resolve_installed_species("another", root),
                "another",
            )


class HmmValidationContractTests(unittest.TestCase):
    """Specify thresholded HD assignment and class-specific QC validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.validation = load_stage_module(
            "hd_prediction_validation_contract",
            "04_prediction/validation.py",
        )
        cls.thresholds = cls.validation.FullLengthThresholds(
            hd1=20.0, hd2=25.0
        )

    def assign(self, hd1_score, hd2_score):
        return self.validation.assign_hd_type(
            hd1_score, hd2_score, self.thresholds
        )

    def test_full_length_threshold_assignment(self) -> None:
        cases = (
            (19.9, 24.9, "HD_unk"),
            (20.0, 24.9, "HD1"),
            (19.9, 25.0, "HD2"),
            (30.0, 26.0, "HD1"),
            (21.0, 40.0, "HD2"),
        )
        for hd1_score, hd2_score, expected in cases:
            with self.subTest(hd1=hd1_score, hd2=hd2_score):
                self.assertEqual(
                    self.assign(hd1_score, hd2_score).assignment, expected
                )

    def test_missing_hits_and_weak_winner_are_unresolved(self) -> None:
        self.assertEqual(self.assign(None, None).assignment, "HD_unk")
        self.assertEqual(self.assign(19.0, 18.0).assignment, "HD_unk")

    def test_exact_valid_tie_is_explicitly_unresolved(self) -> None:
        result = self.assign(30.0, 30.0)
        self.assertEqual(result.assignment, "HD_unk")
        self.assertIn("full_length_score_tie", result.flags)

    def test_full_sequence_evalue_thresholds_are_independent_gates(self) -> None:
        thresholds = self.validation.FullLengthThresholds(
            hd1=1e-15, hd2=1e-15, metric="evalue"
        )
        result = self.validation.assign_hd_type(
            1.0,
            500.0,
            thresholds,
            ranking_metric="evalue",
            hd1_evalue=1e-30,
            hd2_evalue=1e-10,
        )
        self.assertEqual(result.assignment, "HD1")
        self.assertTrue(result.hd1_valid)
        self.assertFalse(result.hd2_valid)
        self.assertEqual(result.threshold_metric, "evalue")

    def test_final_class_and_auxiliary_validation_matrix(self) -> None:
        general = ("homeodomain_cath", "homeodomain_pfam", "homeodomain_smart", "homeodomain_superfamily")
        all_domains = tuple(sorted(general + ("homeodomain_kn",)))
        expected = {
            ("mat_Aa", "HD1"): (
                "AaHD1", ("aa_hd1_nterm", "degenerate_hd1_homeodomain")
            ),
            ("mat_Aa", "HD2"): ("AaHD2", ("aa_hd2_nterm",) + general),
            ("mat_Ab", "HD1"): ("AbHD1", all_domains),
            ("mat_Ab", "HD2"): ("AbHD2", all_domains),
            ("mat_Aa", "HD_unk"): ("AaHD_unk", ()),
            ("mat_Ab", "HD_unk"): ("AbHD_unk", ()),
        }
        for (locus, assignment), (final_name, models) in expected.items():
            with self.subTest(locus=locus, assignment=assignment):
                self.assertEqual(
                    self.validation.final_class(locus, assignment), final_name
                )
                self.assertEqual(
                    self.validation.auxiliary_model_keys(locus, assignment),
                    models,
                )

    def test_auxiliary_evidence_warns_but_never_reassigns(self) -> None:
        assignment = self.assign(40.0, 10.0)
        passing = self.validation.validation_status(
            assignment, (True, True)
        )
        warning = self.validation.validation_status(
            assignment, (True, False)
        )
        self.assertEqual(passing, "PASS")
        self.assertEqual(warning, "PASS_WITH_WARNINGS")
        self.assertEqual(assignment.assignment, "HD1")
        self.assertEqual(
            self.validation.validation_status(self.assign(1.0, 2.0), ()),
            "UNRESOLVED",
        )

    def test_contiguous_degenerate_hd1_fragments_are_merged(self) -> None:
        fragments = (
            self.validation.DomainFragment(111, 142, 12.0),
            self.validation.DomainFragment(143, 180, 15.0),
            self.validation.DomainFragment(220, 240, 8.0),
        )
        merged = self.validation.merge_adjacent_fragments(fragments)
        self.assertEqual(
            [(item.start, item.end, item.fragment_count) for item in merged],
            [(111, 180, 2), (220, 240, 1)],
        )


class PlotContractTests(unittest.TestCase):
    """Generate the requested AUGUSTUS-versus-Miniprot diagnostic PNG."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import matplotlib  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("matplotlib is unavailable") from exc
        cls.plotting = load_stage_module(
            "hd_prediction_plotting_contract",
            "04_prediction/plotting.py",
        )

    def test_minimal_plot_is_generated(self) -> None:
        context = self.plotting.PlotContext(
            sample="S1", locus="mat_Aa", contig="ctg1",
            interval_start=0, interval_end=1000, orientation="genomic",
        )
        genes = [self.plotting.TrackFeature(
            label="HD1", strand="+", blocks=((100, 180), (260, 330)),
            highlighted=True,
        )]
        alignments = [self.plotting.TrackFeature(
            label="Aa1_ref", strand="+", blocks=((105, 180), (260, 325)),
        )]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plots" / "S1.mat_Aa.nbhd1.png"
            self.plotting.plot_diagnostic(context, genes, alignments, output)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1000)
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_reverse_axis_flips_arrow_once(self) -> None:
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots()
        try:
            feature = self.plotting.TrackFeature(
                label="minus", strand="-", blocks=((20, 40), (60, 80))
            )
            self.plotting._draw_feature(axis, feature, 1.0, "#000000")
            axis.set_xlim(100, 0)
            polygon = axis.patches[-1]
            vertices = polygon.get_xy()
            tip = min(vertices, key=lambda v: v[0])
            base = max(vertices, key=lambda v: v[0])
            tip_display = axis.transData.transform(tip)[0]
            base_display = axis.transData.transform(base)[0]
            self.assertGreater(tip_display, base_display)
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
