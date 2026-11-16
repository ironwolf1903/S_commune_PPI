"""Focused tests for deterministic AUGUSTUS execution and HMM validation."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

MODULE = SCRIPTS / "hd_gene_prediction/04_prediction/run_prediction.py"
SPEC = importlib.util.spec_from_file_location("hd_prediction_stage", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)

QC_MODULE = SCRIPTS / "hd_gene_prediction/04_prediction/qc_plots.py"
QC_SPEC = importlib.util.spec_from_file_location("hd_prediction_qc", QC_MODULE)
assert QC_SPEC and QC_SPEC.loader
QC = importlib.util.module_from_spec(QC_SPEC)
sys.modules[QC_SPEC.name] = QC
QC_SPEC.loader.exec_module(QC)


class PredictionStageTests(unittest.TestCase):
    """Exercise parsing, association, validation output, plots, and resume."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.sequence = "ATG" * 500
        self.source = self.root / "complete.fasta"
        self.source.write_text(
            f">scaffold1 sample=S locus=mat_Aa\n{self.sequence}\n",
            encoding="utf-8",
        )
        self.hints = self.root / "hints.gff3"
        self.hints.write_text(
            "##gff-version 3\n"
            "scaffold1\tP\tCDSpart\t101\t150\t0.9\t+\t0\t"
            "src=P;grp=aln1;alignment_id=aln1;candidate_id=cand1\n",
            encoding="utf-8",
        )
        candidate = {
            "candidate_id": "cand1",
            "neighborhood_id": "nbhd1",
            "contig": "scaffold1",
            "strand": "+",
            "start": 90,
            "end": 250,
            "original_sublocus": "mat_Aa",
            "inferred_sublocus": "mat_Aa",
            "reassigned": "false",
        }
        neighborhood = {
            "neighborhood_id": "nbhd1",
            "candidate_ids": "cand1",
            "candidate_id_set": {"cand1"},
            "start": 80,
            "end": 300,
        }
        miniprot = {
            "candidate_id": "cand1",
            "neighborhood_id": "nbhd1",
            "parent_alignment_id": "aln1",
            "query_id": "AaHD1_ref",
            "rank": "1",
            "selected_for_hints": "true",
            "strand": "+",
            "cds_intervals": "101-150,181-240",
            "identity": "0.91",
            "query_coverage": "0.84",
        }
        self.unit = STAGE.PredictionWorkUnit(
            record_key="record_key",
            sample="S",
            locus="mat_Aa",
            region_type="full_scaffold",
            source_fasta=self.source,
            source_record="scaffold1",
            source_record_index=1,
            sequence_length=len(self.sequence),
            sequence_sha256=hashlib.sha256(
                self.sequence.encode("utf-8")
            ).hexdigest(),
            input_fasta=self.root / ".input.fasta",
            hints_gff=self.hints,
            hint_count=1,
            candidates=(candidate,),
            neighborhoods=(neighborhood,),
            miniprot_alignments=(miniprot,),
            sequence=self.sequence,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def prediction(
        self,
        identifier: str = "p1",
        *,
        start: int = 100,
        end: int = 220,
        strand: str = "+",
        protein: str = "M" * 120,
    ) -> object:
        return STAGE.AugustusPrediction(
            prediction_id=identifier,
            gene_id=f"{identifier}.g",
            transcript_id=f"{identifier}.t",
            protein_id=identifier,
            original_augustus_gene_id="g1",
            original_augustus_transcript_id="g1.t1",
            record_key="record_key",
            sample="S",
            locus="mat_Aa",
            region_type="full_scaffold",
            scaffold="scaffold1",
            strand=strand,
            gene_start=start,
            gene_end=end,
            cds_parts=((start, end, 0),),
            exon_count=1,
            intron_count=0,
            protein=protein,
            cds_sequence="ATG" * len(protein),
            start_codon_complete=True,
            stop_codon_complete=True,
            internal_stop_count=protein.count("*"),
            source_fasta=self.source,
            source_record="scaffold1",
        )

    def validated(
        self,
        prediction_id: str = "p1",
        *,
        assignment: str = "HD1",
        status: str = "PASS",
        included: bool = True,
    ) -> object:
        validation = STAGE.ProteinValidation(
            sample="S",
            contig="scaffold1",
            candidate_id="cand1",
            protein_id=prediction_id,
            mat_sublocus="mat_Aa",
            hd_assignment=assignment,
            final_class=f"Aa{assignment}",
            full_hd1_score=40.0,
            full_hd1_threshold=20.0,
            full_hd1_valid=assignment == "HD1",
            full_hd2_score=10.0,
            full_hd2_threshold=20.0,
            full_hd2_valid=assignment == "HD2",
            validation_status=status,
        )
        return STAGE.ValidatedPrediction(
            prediction_id=prediction_id,
            primary_candidate_id="cand1",
            original_sublocus="mat_Aa",
            inferred_sublocus="mat_Aa",
            validation=validation,
            included_in_final_results=included,
        )

    def test_production_yaml_loads_reduced_schema(self) -> None:
        path = ROOT / "configs/hd_gene_prediction/stage_yamls/prediction.yaml"
        loaded = STAGE.load_config(path)
        self.assertEqual(loaded["augustus"]["species"].lower(), "schco3")
        self.assertEqual(loaded["augustus"]["strand"], "both")
        self.assertFalse(loaded["augustus"]["alternatives_from_evidence"])
        self.assertEqual(
            set(loaded["hmmer"]["models"]),
            {
                "full_hd1", "full_hd2", "aa_hd1_nterm", "aa_hd2_nterm",
            },
        )
        models = STAGE.model_configs(loaded)
        self.assertEqual(len(models), 10)
        self.assertIsNone(models["full_hd1"].minimum_score)
        self.assertEqual(
            models["full_hd1"].maximum_full_sequence_evalue, 1.0e-5
        )
        thresholds = STAGE.full_length_thresholds(models)
        self.assertEqual(thresholds.metric, "evalue")
        self.assertEqual((thresholds.hd1, thresholds.hd2), (1.0e-5, 1.0e-5))
        self.assertTrue(loaded["augustus"]["softmasking"])

    def test_full_hmm_evalue_gate_precedes_evalue_ranking(self) -> None:
        thresholds = STAGE.FullLengthThresholds(
            hd1=1.0e-15, hd2=1.0e-15, metric="evalue"
        )
        gated = STAGE.assign_hd_type(
            40.0,
            100.0,
            thresholds,
            ranking_metric="evalue",
            hd1_evalue=1.0e-30,
            hd2_evalue=1.0e-10,
        )
        self.assertEqual(gated.assignment, "HD1")
        self.assertTrue(gated.hd1_valid)
        self.assertFalse(gated.hd2_valid)
        self.assertEqual(gated.threshold_metric, "evalue")

        ranked = STAGE.assign_hd_type(
            100.0,
            40.0,
            thresholds,
            ranking_metric="evalue",
            hd1_evalue=1.0e-20,
            hd2_evalue=1.0e-40,
        )
        self.assertEqual(ranked.assignment, "HD2")
        self.assertTrue(ranked.hd1_valid and ranked.hd2_valid)

    def test_full_hmms_require_one_shared_threshold_metric(self) -> None:
        production = ROOT / "configs/hd_gene_prediction/stage_yamls/prediction.yaml"
        payload = yaml.safe_load(production.read_text(encoding="utf-8"))
        payload["hmmer"]["homeodomain_directory"] = str(
            ROOT / "hmmer/hmms/component/Homeodomain"
        )
        cases = []

        both = copy.deepcopy(payload)
        both["hmmer"]["models"]["full_hd1"]["minimum_score"] = 20.0
        cases.append(("both", both, "exactly one"))

        neither = copy.deepcopy(payload)
        neither["hmmer"]["models"]["full_hd1"]["maximum_evalue"] = None
        cases.append(("neither", neither, "exactly one"))

        mixed = copy.deepcopy(payload)
        mixed["hmmer"]["models"]["full_hd2"]["minimum_score"] = 20.0
        mixed["hmmer"]["models"]["full_hd2"]["maximum_evalue"] = None
        cases.append(("mixed", mixed, "same threshold metric"))

        invalid = copy.deepcopy(payload)
        invalid["hmmer"]["models"]["full_hd1"]["maximum_evalue"] = 0
        cases.append(("invalid", invalid, "must be positive"))

        for name, changed, error in cases:
            with self.subTest(name=name):
                path = self.root / f"{name}.yaml"
                path.write_text(yaml.safe_dump(changed), encoding="utf-8")
                with self.assertRaisesRegex(
                    STAGE.PredictionConfigurationError, error
                ):
                    STAGE.load_config(path)

    def test_removed_selector_and_sampling_keys_are_strictly_rejected(self) -> None:
        production = ROOT / "configs/hd_gene_prediction/stage_yamls/prediction.yaml"
        payload = yaml.safe_load(production.read_text(encoding="utf-8"))
        for key, value in (
            ("candidate_selection", {"scoring_weights": {}}),
            ("classification", {"ambiguity_margin": 2}),
        ):
            with self.subTest(key=key):
                changed = copy.deepcopy(payload)
                changed[key] = value
                path = self.root / f"{key}.yaml"
                path.write_text(yaml.safe_dump(changed), encoding="utf-8")
                with self.assertRaisesRegex(
                    STAGE.PredictionConfigurationError, key
                ):
                    STAGE.load_config(path)
        changed = copy.deepcopy(payload)
        changed["augustus"]["alternatives_from_sampling"] = True
        path = self.root / "sampling.yaml"
        path.write_text(yaml.safe_dump(changed), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.PredictionConfigurationError, "alternatives_from_sampling"
        ):
            STAGE.load_config(path)

    def test_augustus_multiexon_parsing_retains_support_metrics(self) -> None:
        gff = self.root / "augustus.gff3"
        gff.write_text(
            "##gff-version 3\n"
            "scaffold1\tAUGUSTUS\tgene\t1\t15\t.\t+\t.\tID=g1\n"
            "scaffold1\tAUGUSTUS\tmRNA\t1\t15\t0.73\t+\t.\tID=g1.t1;Parent=g1\n"
            "scaffold1\tAUGUSTUS\tstart_codon\t1\t3\t.\t+\t0\tParent=g1.t1\n"
            "scaffold1\tAUGUSTUS\tCDS\t1\t4\t.\t+\t0\tParent=g1.t1\n"
            "scaffold1\tAUGUSTUS\tCDS\t11\t15\t.\t+\t2\tParent=g1.t1\n"
            "scaffold1\tAUGUSTUS\tstop_codon\t13\t15\t.\t+\t0\tParent=g1.t1\n"
            "# % of transcript supported by hints (any source) : 44\n"
            "# CDS exons: 5 / 7\n"
            "# CDS introns: 1 / 1\n"
            "# hint groups fully obeyed: 3\n"
            "# incompatible hint groups: 2\n"
            "scaffold1\tAUGUSTUS\tgene\t101\t115\t.\t-\t.\tID=g2\n"
            "scaffold1\tAUGUSTUS\tmRNA\t101\t115\t.\t-\t.\tID=g2.t1;Parent=g2\n"
            "scaffold1\tAUGUSTUS\tCDS\t111\t115\t.\t-\t0\tParent=g2.t1\n"
            "scaffold1\tAUGUSTUS\tCDS\t101\t104\t.\t-\t1\tParent=g2.t1\n",
            encoding="utf-8",
        )
        predictions = STAGE.parse_augustus_gff(gff, self.unit, self.sequence)
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0].protein_id, "record_key.aug.protein.001")
        self.assertEqual(predictions[1].strand, "-")
        self.assertEqual(predictions[0].hint_support_percent, 44.0)
        self.assertEqual(predictions[0].supported_cds_exons, 5)
        self.assertEqual(predictions[0].total_cds_exons, 7)
        self.assertEqual(predictions[0].supported_cds_introns, 1)
        self.assertEqual(predictions[0].total_cds_introns, 1)
        self.assertEqual(predictions[0].fully_obeyed_hint_groups, 3)
        self.assertEqual(predictions[0].incompatible_hint_groups, 2)

    def test_augustus_hint_contract_rejects_the_old_tsv_collision(self) -> None:
        self.assertEqual(
            STAGE.validate_augustus_hints(
                self.hints, expected_count=1, expected_sequence="scaffold1"
            ),
            1,
        )
        table = self.root / "hints.tsv"
        table.write_text(
            "candidate_id\tfeature_type\tstart_1based\n"
            "cand1\tCDSpart\t101\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(STAGE.AugustusHintError, "must be GFF3"):
            STAGE.validate_augustus_hints(table, expected_count=1)

    def test_augustus_stderr_hint_parse_errors_are_fatal(self) -> None:
        stderr = self.root / "augustus.stderr.txt"
        stderr.write_text(
            "Error in hint line: Unknown hint feature\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(STAGE.AugustusHintError, "rejected"):
            STAGE.validate_augustus_stderr(stderr)

    def test_candidate_recovery_audit_reports_hint_use_and_missing_models(self) -> None:
        recovered = self.prediction("recovered")
        recovered.supported_cds_exons = 2
        recovered.supported_cds_introns = 1
        STAGE.associate_predictions([recovered], self.unit.candidates)
        rows = STAGE.build_candidate_prediction_qc(
            {self.unit.record_key: self.unit}, [recovered]
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["selected_parent_count"], 1)
        self.assertEqual(rows[0]["maximum_selected_identity"], .91)
        self.assertEqual(
            rows[0]["recovery_status"], "prediction_with_protein_support"
        )
        missing = STAGE.build_candidate_prediction_qc(
            {self.unit.record_key: self.unit}, []
        )
        self.assertEqual(missing[0]["recovery_status"], "no_prediction")

    def test_domtblout_preserves_domain_bit_scores_and_coordinates(self) -> None:
        domtbl = self.root / "hits.domtblout"
        domtbl.write_text(
            "p1 - 120 HD1 - 100 1e-20 40 0 1 2 1e-20 1e-20 30 0 "
            "11 60 21 80 20 82 0.95 strong domain\n"
            "p1 - 120 HD1 - 100 1e-20 40 0 2 2 1e-5 1e-5 5 0 "
            "61 90 81 110 80 112 0.80 weak domain\n",
            encoding="utf-8",
        )
        hits = STAGE.parse_domtblout(domtbl, "full_hd1")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].domain_score, 30.0)
        self.assertEqual((hits[0].alignment_start, hits[0].alignment_end), (21, 80))
        self.assertEqual(STAGE.full_sequence_metrics(hits), (40.0, 1e-20))

    def test_qc_histogram_bins_keep_integer_lengths_and_100_percent_visible(self) -> None:
        values = [146] * 11 + [147] * 39 + [148] * 34 + [149] * 38
        bins = QC._histogram_bins(values)
        self.assertEqual(bins[0], 145.5)
        self.assertEqual(bins[-1], 149.5)
        self.assertEqual(len(bins) - 1, 4)
        self.assertEqual(QC.HINT_SUPPORT_BINS[0], 0)
        self.assertEqual(QC.HINT_SUPPORT_BINS[-1], 100)

    def test_full_hmm_qc_retains_one_sided_and_missing_hits(self) -> None:
        rows = [
            {"final_class": "AaHD2", "full_hd1_evalue": 1e-10,
             "full_hd2_evalue": 1e-30},
            {"final_class": "AaHD2", "full_hd1_evalue": 1e-12,
             "full_hd2_evalue": ""},
            {"final_class": "AaHD2", "full_hd1_evalue": "",
             "full_hd2_evalue": 1e-40},
            {"final_class": "AaHD2", "full_hd1_evalue": "",
             "full_hd2_evalue": ""},
        ]
        points, counts, no_hit, _, _ = QC._full_hmm_plot_data(
            rows, evalues=True
        )
        self.assertEqual(len(points["AaHD2"]), 4)
        self.assertEqual(
            counts["AaHD2"],
            {"both": 1, "hd1_only": 1, "hd2_only": 1, "neither": 1},
        )
        self.assertEqual(points["AaHD2"][1][1], no_hit)
        self.assertEqual(points["AaHD2"][2][0], no_hit)

    def test_degenerate_auxiliary_merges_contiguous_fragments(self) -> None:
        model = STAGE.HmmModel("degenerate_hd1_homeodomain", Path("deg.hmm"), 20.0)
        common = {
            "protein_id": "p1", "model_key": model.key,
            "model_name": "deg_hd1", "full_sequence_evalue": 1e-20,
            "full_sequence_score": 30.0, "independent_domain_evalue": 1e-8,
            "domain_count": 2, "hmm_start": 1, "hmm_end": 40,
            "target_length": 300, "hmm_length": 92,
        }
        hits = [
            STAGE.HmmHit(
                **common, domain_score=12.0, domain_index=1,
                alignment_start=111, alignment_end=142,
            ),
            STAGE.HmmHit(
                **common, domain_score=15.0, domain_index=2,
                alignment_start=143, alignment_end=180,
            ),
        ]
        evidence = STAGE.auxiliary_evidence(
            model, hits, merge_fragments=True
        )
        self.assertEqual(evidence.score, 27.0)
        self.assertTrue(evidence.valid)
        self.assertEqual(
            [(item.start, item.end, item.fragment_count) for item in evidence.regions],
            [(111, 180, 2)],
        )

    def test_every_overlapping_alternative_is_associated_independently(self) -> None:
        predictions = [
            self.prediction("p1", start=100, end=200),
            self.prediction("p2", start=110, end=210),
            self.prediction("neighbor", start=400, end=500),
            self.prediction("wrong", start=100, end=200, strand="-"),
        ]
        primary = STAGE.associate_predictions(predictions, self.unit.candidates)
        self.assertEqual(set(primary), {"p1", "p2"})
        self.assertEqual(predictions[0].associated_candidate_ids, ("cand1",))
        self.assertEqual(predictions[1].associated_candidate_ids, ("cand1",))
        self.assertEqual(predictions[2].associated_candidate_ids, ())
        self.assertEqual(predictions[3].associated_candidate_ids, ())

    def test_auxiliary_warning_does_not_exclude_valid_primary_assignment(self) -> None:
        prediction = self.prediction()
        warning = self.validated(status="PASS_WITH_WARNINGS", included=False)
        collected = STAGE.apply_final_collection(
            [warning], {"p1": prediction},
            {"minimum_protein_length_aa": 100, "maximum_internal_stop_codons": 0},
        )
        self.assertTrue(collected[0].included_in_final_results)
        self.assertEqual(collected[0].validation.hd_assignment, "HD1")

    def test_unresolved_short_and_disrupted_models_are_not_collected(self) -> None:
        unresolved = self.validated(assignment="HD_unk", status="UNRESOLVED", included=False)
        short_prediction = self.prediction(protein="M" * 20)
        short = self.validated(included=False)
        stopped_prediction = self.prediction(protein="M" * 110 + "*")
        stopped = self.validated(included=False)
        cases = (
            (unresolved, self.prediction(), "unresolved_hd_assignment"),
            (short, short_prediction, "protein_below_minimum_length"),
            (stopped, stopped_prediction, "too_many_internal_stop_codons"),
        )
        for item, prediction, expected in cases:
            with self.subTest(expected=expected):
                result = STAGE.apply_final_collection(
                    [item], {"p1": prediction},
                    {"minimum_protein_length_aa": 100, "maximum_internal_stop_codons": 0},
                )[0]
                self.assertFalse(result.included_in_final_results)
                self.assertIn(expected, result.final_flags)

    def test_stage05_header_contract_and_final_names_are_stable(self) -> None:
        prediction = self.prediction()
        prediction.associated_candidate_ids = ("cand1",)
        prediction.associated_neighborhood_ids = ("nbhd1",)
        validated = self.validated()
        header = STAGE.final_fasta_header(prediction, validated)
        for field in (
            "source=augustus", "sample=S", "locus=mat_Aa", "hd_type=HD1",
            "strand=+", "gene_id=p1.g", "candidate_ids=cand1",
            "reassigned=false",
        ):
            self.assertIn(field, header)
        fasta = STAGE.render_final_fasta([prediction], {"p1": validated})
        self.assertTrue(fasta.startswith(">p1 source=augustus"))

    def test_reassignment_provenance_reaches_stage05_header(self) -> None:
        prediction = self.prediction()
        prediction.associated_candidate_ids = ("cand1",)
        validated = self.validated()
        validated = STAGE.replace(validated, reassigned=True)
        header = STAGE.final_fasta_header(prediction, validated)
        self.assertIn("original_sublocus=mat_Aa", header)
        self.assertIn("inferred_sublocus=mat_Aa", header)
        self.assertIn("reassigned=true", header)

    def test_signature_includes_upstream_manifest_and_plot_alignments(self) -> None:
        arguments = (self.unit, "upstream-a", "config", "extrinsic", {"m": "h"})
        baseline = STAGE.work_unit_signature(*arguments)
        changed_upstream = STAGE.work_unit_signature(
            self.unit, "upstream-b", "config", "extrinsic", {"m": "h"}
        )
        changed_unit = STAGE.replace(
            self.unit,
            miniprot_alignments=({**self.unit.miniprot_alignments[0], "query_id": "changed"},),
        )
        changed_plot_evidence = STAGE.work_unit_signature(
            changed_unit, "upstream-a", "config", "extrinsic", {"m": "h"}
        )
        self.assertNotEqual(baseline, changed_upstream)
        self.assertNotEqual(baseline, changed_plot_evidence)

    def test_record_outputs_include_plot_support_metrics_and_validation(self) -> None:
        try:
            import matplotlib  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"matplotlib unavailable: {exc}")
        prediction = self.prediction()
        prediction.associated_candidate_ids = ("cand1",)
        prediction.associated_neighborhood_ids = ("nbhd1",)
        prediction.hint_support_percent = 80.0
        result = STAGE.PredictionWorkUnitResult(
            record_key="record_key",
            status="completed",
            predictions=[prediction],
            validations=[self.validated()],
        )
        output_root = self.root / "out/hd_gene_prediction"
        paths = STAGE.write_record_outputs(
            output_root, self.unit, result, "input-signature", "config-sha",
            "AUGUSTUS 3.5", "HMMER 3.4",
        )
        names = {path.name for path in paths}
        self.assertIn("protein_validation.tsv", names)
        self.assertIn("augustus_predictions.tsv", names)
        plots = [path for path in paths if path.suffix == ".png"]
        self.assertEqual(len(plots), 1)
        self.assertGreater(plots[0].stat().st_size, 1000)
        prediction_table = (
            STAGE.record_dir(output_root, self.unit) / "augustus_predictions.tsv"
        ).read_text(encoding="utf-8")
        self.assertIn("hint_support_percent", prediction_table.splitlines()[0])
        self.assertIn("80.0", prediction_table)

    def test_resume_invalidates_input_or_configuration_change(self) -> None:
        result = STAGE.PredictionWorkUnitResult(
            record_key="record_key", status="skipped_no_hints"
        )
        output_root = self.root / "resume/hd_gene_prediction"
        STAGE.write_record_outputs(
            output_root, self.unit, result, "input-a", "config-a",
            "AUGUSTUS 3.5", "HMMER 3.4",
        )
        manifest = STAGE.record_dir(output_root, self.unit).parent / "contig_manifest.json"
        self.assertTrue(STAGE.resume_valid(
            manifest, output_root, "input-a", "config-a"
        ))
        self.assertFalse(STAGE.resume_valid(
            manifest, output_root, "input-b", "config-a"
        ))
        self.assertFalse(STAGE.resume_valid(
            manifest, output_root, "input-a", "config-b"
        ))

    def test_aggregation_preserves_final_stage05_input_filename(self) -> None:
        prediction = self.prediction()
        prediction.associated_candidate_ids = ("cand1",)
        prediction.associated_neighborhood_ids = ("nbhd1",)
        result = STAGE.PredictionWorkUnitResult(
            "record_key", "completed", [prediction], [self.validated()]
        )
        output_root = self.root / "aggregate/hd_gene_prediction"
        STAGE.write_record_outputs(
            output_root, self.unit, result, "input", "config", "aug", "hmm"
        )
        outputs = STAGE.aggregate_outputs(output_root, {"record_key": self.unit})
        self.assertIn(output_root / "final/final_HD_all.faa", outputs)
        text = (output_root / "final/final_HD_all.faa").read_text(encoding="utf-8")
        self.assertIn("candidate_ids=cand1", text)
        self.assertTrue((output_root / "final/final_HD_genes.gff3").is_file())

    def test_wrapper_keeps_sbatch_and_visible_stage_command(self) -> None:
        wrapper = MODULE.parent / "run_prediction.sh"
        text = wrapper.read_text(encoding="utf-8")
        self.assertIn("#SBATCH", text)
        self.assertIn("run_prediction.py", text)
        self.assertIn("python", text)
        self.assertNotIn("getopts", text)


if __name__ == "__main__":
    unittest.main()
