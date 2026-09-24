"""Tests for final modular HD prediction and collection stage 04."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC = Path(__file__).parents[1] / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hd_gene_prediction.common.execution import resolve_cpu_allocation  # noqa: E402
from hd_gene_prediction.common.provenance import (  # noqa: E402
    ManifestValidationError,
    atomic_write_json,
    configuration_hash,
    sha256_file,
    validate_upstream_manifest,
    create_contig_manifest,
)

MODULE = SRC / "hd_gene_prediction/04_prediction/run_prediction.py"
SPEC = importlib.util.spec_from_file_location("hd_final_stage", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class FinalPredictionStageTests(unittest.TestCase):
    """Exercise command, parsing, classification, association, and collection."""

    def setUp(self) -> None:
        """Create isolated complete-record and model fixtures."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.sequence = "ATG" * 500
        self.input_fasta = self.root / "complete.fasta"
        self.input_fasta.write_text(
            f">scaffold1 sample=S locus=mat_Aa\n{self.sequence}\n",
            encoding="utf-8",
        )
        self.hints = self.root / "hints.gff3"
        self.hints.write_text(
            "##gff-version 3\n"
            "scaffold1\tP\tCDSpart\t101\t150\t0.735\t+\t.\t"
            "src=P;grp=aln1;pri=4\n",
            encoding="utf-8",
        )
        self.unit = STAGE.PredictionWorkUnit(
            "record_key", "S", "mat_Aa", "full_scaffold",
            self.input_fasta, "scaffold1", len(self.sequence),
            self.input_fasta, self.hints, 1,
            ({
                "candidate_id": "cand1", "record_key": "record_key",
                "scaffold": "scaffold1", "strand": "+", "start": 90,
                "end": 250, "core_start": 90, "core_end": 250,
                "expanded_start": 50, "expanded_end": 300,
                "selected": True,
            },),
            ({
                "neighborhood_id": "nbhd1", "record_key": "record_key",
                "scaffold": "scaffold1", "start": 50, "end": 400,
                "candidate_id_set": {"cand1"},
            },),
        )
        self.config = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        self.config["pipeline"]["output_root"] = str(self.root / "output")
        self.config["augustus"]["extrinsic_config"] = str(self.root / "extrinsic.cfg")
        self.config["hmmer"]["hd1_model"] = str(self.root / "hd1.hmm")
        self.config["hmmer"]["hd2_model"] = str(self.root / "hd2.hmm")
        self.config["hmmer"]["interpro_homeodomain"]["profiles"] = {
            name: {
                "hmm": str(self.root / f"{name}.hmm"),
                "threshold_mode": "evalue",
                "maximum_domain_evalue": 1e-5,
            }
            for name in ("pfam", "kn", "cath", "superfamily")
        }
        self.config["hmmer"]["aa_nterminal"] = {
            "HD1": {
                "hmm": str(self.root / "z_nterm.hmm"),
                "threshold_mode": "cut_ga", "maximum_domain_evalue": None,
            },
            "HD2": {
                "hmm": str(self.root / "y_nterm.hmm"),
                "threshold_mode": "cut_ga", "maximum_domain_evalue": None,
            },
        }
        for path in (
            Path(self.config["augustus"]["extrinsic_config"]),
            Path(self.config["hmmer"]["hd1_model"]),
            Path(self.config["hmmer"]["hd2_model"]),
            *(Path(rule["hmm"]) for rule in self.config["hmmer"]["interpro_homeodomain"]["profiles"].values()),
            *(Path(rule["hmm"]) for rule in self.config["hmmer"]["aa_nterminal"].values()),
        ):
            path.write_text("model\n", encoding="utf-8")

    def tearDown(self) -> None:
        """Remove isolated fixtures."""
        self.temporary.cleanup()

    def prediction(
        self,
        identifier: str = "p1",
        start: int = 100,
        end: int = 220,
        strand: str = "+",
        protein: str = "M" * 120,
    ) -> object:
        """Create one complete parsed prediction fixture."""
        return STAGE.AugustusPrediction(
            identifier, f"{identifier}.g", f"{identifier}.t", identifier,
            "g1", "g1.t1", "record_key", "S", "mat_Aa",
            "full_scaffold", "scaffold1", strand, start, end,
            ((start, end, 0),), 1, 0, protein, "ATG" * len(protein),
            True, True, protein.count("*"), "hints", self.input_fasta,
            "scaffold1",
        )

    def unit_with_candidates(self, candidates: tuple[dict[str, object], ...]) -> object:
        """Return the fixture work unit with replacement candidate metadata."""
        return STAGE.PredictionWorkUnit(
            self.unit.record_key, self.unit.sample, self.unit.locus,
            self.unit.region_type, self.unit.source_fasta,
            self.unit.source_record, self.unit.sequence_length,
            self.unit.input_fasta, self.unit.hints_gff, self.unit.hint_count,
            candidates, self.unit.neighborhoods, self.unit.sequence,
        )

    def hit(
        self,
        model: str,
        score: float,
        evalue: float = 1e-10,
        coverage: float = 0.8,
        domain_index: int = 1,
        alignment_start: int = 1,
        alignment_end: int = 80,
    ) -> object:
        """Create one qualifying HMM domain fixture."""
        return STAGE.HMMHit(
            "p1", "p1", "record_key", "S", "mat_Aa", model, model,
            120, evalue, score, 0.0, domain_index, 1, evalue, evalue,
            score, 0.0, 1, int(100 * coverage),
            alignment_start, alignment_end, alignment_start, alignment_end, 100,
            coverage, 80 / 120, "", True, (),
        )

    def test_manifest_validation_accepts_stage03_and_rejects_wrong_stage(self) -> None:
        """Require the authoritative completed stage-03 manifest."""
        stage = self.root
        output = stage / "tables/hints.tsv"
        output.parent.mkdir(parents=True)
        output.write_text("header\n", encoding="utf-8")
        manifest = stage / "manifests/03_hints.json"
        payload = {
            "schema_version": "2.0",
            "layout_version": "sample_centric_v1",
            "stage": "03_hints",
            "status": "completed", "work_units": [],
            "outputs": {"required_files": [{
                "path": "tables/hints.tsv", "sha256": sha256_file(output),
            }]},
        }
        atomic_write_json(manifest, payload)
        self.assertEqual(
            validate_upstream_manifest(manifest, "03_hints")["stage"],
            "03_hints",
        )
        payload["stage"] = "02_candidates"
        atomic_write_json(manifest, payload)
        with self.assertRaises(ManifestValidationError):
            validate_upstream_manifest(manifest, "03_hints")

    def test_production_prediction_yaml_loads_strictly(self) -> None:
        """Keep production schema synchronized and reject obsolete sections."""
        path = (
            SRC.parents[0]
            / "configs/hd_gene_prediction/stage_yamls/prediction.yaml"
        )
        loaded = STAGE.load_config(path)
        self.assertIs(loaded["augustus"]["alternatives_from_evidence"], True)
        self.assertIn("candidate_selection", loaded)
        self.assertNotIn("protein_signatures", loaded)
        expected = {
            "hint_support": 0.35, "interpro_homeodomain": 0.35,
            "n_terminal": 0.2, "protein_length": 0.1,
        }
        self.assertEqual(
            loaded["candidate_selection"]["scoring_weights"]["mat_Aa"],
            expected,
        )
        self.assertEqual(
            loaded["candidate_selection"]["scoring_weights"]["mat_Ab"],
            expected,
        )
        payload = STAGE.yaml.safe_load(path.read_text(encoding="utf-8"))
        payload["association"] = {"minimum_overlap_bp": 1}
        invalid = self.root / "prediction.invalid.yaml"
        invalid.write_text(STAGE.yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.PredictionConfigurationError, "unknown keys: association"
        ):
            STAGE.load_config(invalid)

    def test_alternatives_boolean_and_owned_command_options_are_strict(self) -> None:
        """Reject truthy strings and duplicate stage-owned AUGUSTUS options."""
        production = (
            SRC.parents[0]
            / "configs/hd_gene_prediction/stage_yamls/prediction.yaml"
        )
        base = STAGE.yaml.safe_load(production.read_text(encoding="utf-8"))
        invalid_cases = (
            (
                "alternatives-string",
                lambda payload: payload["augustus"].__setitem__(
                    "alternatives_from_evidence", "false"
                ),
                "augustus.alternatives_from_evidence must be true or false",
            ),
            (
                "duplicate-species",
                lambda payload: payload["augustus"].__setitem__(
                    "extra_args", ["--species=other"]
                ),
                "must not override stage-owned options: --species",
            ),
            (
                "duplicate-alternatives",
                lambda payload: payload["augustus"].__setitem__(
                    "extra_args", ["--alternatives-from-evidence=true"]
                ),
                "must not override stage-owned options: "
                "--alternatives-from-evidence",
            ),
            (
                "string-overlap",
                lambda payload: payload["candidate_selection"].__setitem__(
                    "minimum_overlap_bp", "1"
                ),
                "candidate_selection.minimum_overlap_bp must be an integer",
            ),
        )
        for name, mutate, expected in invalid_cases:
            with self.subTest(name=name):
                payload = copy.deepcopy(base)
                mutate(payload)
                path = self.root / f"{name}.yaml"
                path.write_text(STAGE.yaml.safe_dump(payload), encoding="utf-8")
                with self.assertRaisesRegex(
                    STAGE.PredictionConfigurationError, expected
                ):
                    STAGE.load_config(path)

    def test_clean_scoring_schema_rejects_obsolete_and_invalid_weights(self) -> None:
        """Reject deleted signature keys and require four non-negative weights."""
        production = (
            SRC.parents[0]
            / "configs/hd_gene_prediction/stage_yamls/prediction.yaml"
        )
        base = STAGE.yaml.safe_load(production.read_text(encoding="utf-8"))
        obsolete = copy.deepcopy(base)
        obsolete["protein_signatures"] = {"profiles": {}}
        path = self.root / "obsolete-signatures.yaml"
        path.write_text(STAGE.yaml.safe_dump(obsolete), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.PredictionConfigurationError,
            "unknown keys: protein_signatures",
        ):
            STAGE.load_config(path)

        for value in (-0.1, None, "0.4"):
            with self.subTest(value=value):
                invalid = copy.deepcopy(base)
                invalid["candidate_selection"]["scoring_weights"]["mat_Aa"][
                    "hint_support"
                ] = value
                path = self.root / f"invalid-weight-{value}.yaml"
                path.write_text(
                    STAGE.yaml.safe_dump(invalid), encoding="utf-8"
                )
                with self.assertRaises(STAGE.PredictionConfigurationError):
                    STAGE.load_config(path)

        invalid = copy.deepcopy(base)
        invalid["hmmer"]["interpro_homeodomain"]["aggregation"] = "sum"
        path = self.root / "invalid-interpro-aggregation.yaml"
        path.write_text(STAGE.yaml.safe_dump(invalid), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.PredictionConfigurationError, "must be max or mean"
        ):
            STAGE.load_config(path)

        obsolete = copy.deepcopy(base)
        first_profile = next(iter(
            obsolete["hmmer"]["interpro_homeodomain"]["profiles"].values()
        ))
        first_profile["low_reference_bitscore"] = 20
        path = self.root / "obsolete-calibration.yaml"
        path.write_text(STAGE.yaml.safe_dump(obsolete), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.PredictionConfigurationError,
            "unknown keys: low_reference_bitscore",
        ):
            STAGE.load_config(path)

    def test_ranking_table_exposes_only_transparent_scoring_terms(self) -> None:
        """Publish the four raw/relative metrics without old composite clutter."""
        required = {
            "candidate_id", "gene_id", "transcript_id", "eligible",
            "rejection_reason",
            "hint_support_percent", "relative_hint_support",
            "structural_hd_type", "assigned_hd_type",
            "bart_hd_domain_bitscore",
            "interpro_homeodomain_raw", "interpro_homeodomain_relative",
            "interpro_profile_diagnostics", "n_terminal_metric_type",
            "best_interpro_hd_bitscore", "best_interpro_hd_start",
            "best_interpro_hd_end", "best_interpro_hd_profile",
            "n_terminal_profile_name", "n_terminal_raw",
            "n_terminal_relative", "protein_length_aa",
            "protein_length_relative", "final_score", "selected",
            "best_nterm_domain_bitscore", "best_nterm_domain_evalue",
            "best_nterm_start", "best_nterm_end",
        }
        self.assertTrue(required <= set(STAGE.MODEL_SELECTION_COLUMNS))
        obsolete = {
            "absolute_hint_support_norm", "expected_signature_score",
            "opposite_signature_score", "signature_delta",
            "signature_component_scores", "weighted_miniprot_capture",
            "score_cds_exon_support_fraction",
            "score_cds_intron_support_fraction",
        }
        self.assertFalse(obsolete & set(STAGE.MODEL_SELECTION_COLUMNS))
        selection = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "r", "s", "cand", "+", 1, 2, 1, 2,
            augustus_transcript_id="g1.t1", selected_final=True,
        )
        row = STAGE.model_selection_row(selection)
        self.assertEqual(set(row), set(STAGE.MODEL_SELECTION_COLUMNS))
        self.assertEqual(row["transcript_id"], "g1.t1")
        self.assertEqual(row["selected"], "true")
        STAGE.atomic_write_tsv(
            self.root / "ranking.tsv", STAGE.MODEL_SELECTION_COLUMNS, [row]
        )

    def test_configuration_hash_sorts_set_members_deterministically(self) -> None:
        """Hash equal sets identically regardless of insertion order."""
        forward: set[str] = set()
        reverse: set[str] = set()
        for value in ("alpha", "beta", "gamma"):
            forward.add(value)
        for value in ("gamma", "beta", "alpha"):
            reverse.add(value)
        self.assertEqual(
            configuration_hash({"members": forward}),
            configuration_hash({"members": reverse}),
        )

    def test_configuration_hash_preserves_json_compatible_digest(self) -> None:
        """Keep the pre-fix digest for an ordinary nested configuration."""
        config = {
            "z": None,
            "a": [1, 2.5, True, False, "ä"],
            "nested": {"tuple": ("x", 3)},
        }
        self.assertEqual(
            configuration_hash(config),
            "51e1888f828d24d5a53910f1c60d4fe1852886b55a9331a851d8358322245edf",
        )

    def test_relevant_signature_hashes_loaded_neighborhood_sets(self) -> None:
        """Hash the actual stage-04 association payload without a crash."""
        signature = STAGE.relevant_signature(
            self.unit,
            "upstream",
            self.config,
            Path("/tools/augustus"),
            "3.5.0",
            Path("/tools/hmmsearch"),
            "3.4",
        )
        self.assertEqual(len(signature["association_input_sha256"]), 64)
        self.assertEqual(
            signature,
            STAGE.relevant_signature(
                self.unit,
                "upstream",
                self.config,
                Path("/tools/augustus"),
                "3.5.0",
                Path("/tools/hmmsearch"),
                "3.4",
            ),
        )

    def test_missing_or_non_single_complete_fasta_is_rejected(self) -> None:
        """Reject missing, multi-record, or metadata-inconsistent AUGUSTUS input."""
        with self.assertRaises(FileNotFoundError):
            STAGE.validate_single_record_fasta(self.root / "missing.fa", "x", 1)
        multi = self.root / "multi.fa"
        multi.write_text(">a\nAAA\n>b\nAAA\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            STAGE.validate_single_record_fasta(multi, "a", 3)

    def test_augustus_command_uses_complete_fasta_and_unchanged_hints(self) -> None:
        """Pass the complete record and original normalized hints without windows."""
        command = STAGE.build_augustus_command(
            Path("/tools/augustus"), self.unit, self.input_fasta, self.hints,
            Path(self.config["augustus"]["extrinsic_config"]),
            self.config["augustus"], True,
        )
        self.assertEqual(command[-1], str(self.input_fasta))
        self.assertIn(f"--hintsfile={self.hints}", command)
        self.assertNotIn("codingseq", " ".join(command))
        self.assertIn("\t0.735\t", self.hints.read_text(encoding="utf-8"))
        self.assertIn("--alternatives-from-evidence=false", command)
        enabled = copy.deepcopy(self.config["augustus"])
        enabled["alternatives_from_evidence"] = True
        alternative_command = STAGE.build_augustus_command(
            Path("/tools/augustus"), self.unit, self.input_fasta, self.hints,
            Path(self.config["augustus"]["extrinsic_config"]), enabled, True,
        )
        self.assertIn("--alternatives-from-evidence=true", alternative_command)

    def test_executables_resolve_from_named_conda_environments(self) -> None:
        """Resolve AUGUSTUS and hmmsearch from their respective environments."""
        conda = self.root / "conda"
        augustus = conda / "envs/aug_env/bin/augustus"
        hmmsearch = conda / "envs/hmm_env/bin/hmmsearch"
        for path in (augustus, hmmsearch):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#!/bin/sh\n", encoding="utf-8")
            path.chmod(0o755)
        environ = {
            "CONDA_ROOT": str(conda), "AUGUSTUS_ENV": "aug_env",
            "HMMER_ENV": "hmm_env", "PATH": "",
        }
        self.assertEqual(
            STAGE.resolve_executable(None, "AUGUSTUS_ENV", "augustus", environ),
            augustus,
        )
        self.assertEqual(
            STAGE.resolve_executable(None, "HMMER_ENV", "hmmsearch", environ),
            hmmsearch,
        )

    def test_missing_hints_skip_and_error_policies(self) -> None:
        """Skip without tools or fail according to records_without_hints."""
        unit = STAGE.PredictionWorkUnit(
            *self.unit.__dict__.values()
        )
        object.__setattr__(unit, "hint_count", 0)
        with patch.object(STAGE.subprocess, "run") as mocked:
            result = STAGE.process_work_unit(
                unit, self.root / "stage", self.config, Path("augustus"),
                Path("hmmsearch"), self.root,
            )
        self.assertEqual(result.status, "skipped_no_hints")
        self.assertEqual(len(result.model_selections), 1)
        self.assertEqual(
            result.model_selections[0].rejection_reason,
            "no_eligible_augustus_transcript",
        )
        self.assertTrue(
            (self.root / "stage/hd_gene_prediction/samples/S/mat_Aa/"
             "record_key/04_prediction/candidate_model_ranking.tsv").is_file()
        )
        mocked.assert_not_called()
        self.config["augustus"]["records_without_hints"] = "error"
        result = STAGE.process_work_unit(
            unit, self.root / "stage2", self.config, Path("augustus"),
            Path("hmmsearch"), self.root,
        )
        self.assertEqual(result.status, "failed_collection")

    def test_augustus_failure_and_zero_predictions_statuses(self) -> None:
        """Distinguish nonzero AUGUSTUS failure from successful empty output."""
        with patch.object(
            STAGE.subprocess, "run", return_value=SimpleNamespace(returncode=9)
        ):
            failed = STAGE.process_work_unit(
                self.unit, self.root / "failed", self.config, Path("augustus"),
                Path("hmmsearch"), self.root,
            )
        self.assertEqual(failed.status, "failed_augustus")
        with patch.object(
            STAGE.subprocess, "run", return_value=SimpleNamespace(returncode=0)
        ):
            empty = STAGE.process_work_unit(
                self.unit, self.root / "empty", self.config, Path("augustus"),
                Path("hmmsearch"), self.root,
            )
        self.assertEqual(empty.status, "no_augustus_predictions")
        self.assertIsNone(empty.error)

    def test_augustus_multiexon_plus_and_minus_parsing_and_ids(self) -> None:
        """Parse phase-consistent multi-exon genes on both strands deterministically."""
        gff = self.root / "augustus.gff3"
        gff.write_text(
            "##gff-version 3\n"
            "scaffold1\tAUGUSTUS\tgene\t1\t15\t.\t+\t.\tID=g1\n"
            "scaffold1\tAUGUSTUS\tmRNA\t1\t15\t0.73\t+\t.\tID=g1.t1;Parent=g1\n"
            "scaffold1\tAUGUSTUS\tstart_codon\t1\t3\t.\t+\t0\tParent=g1.t1\n"
            "scaffold1\tAUGUSTUS\tCDS\t1\t4\t.\t+\t0\tParent=g1.t1\n"
            "scaffold1\tAUGUSTUS\tCDS\t11\t15\t.\t+\t2\tParent=g1.t1\n"
            "scaffold1\tAUGUSTUS\tstop_codon\t13\t15\t.\t+\t0\tParent=g1.t1\n"
            "# Evidence for and against this transcript:\n"
            "#   % of transcript supported by hints (any source) : 44\n"
            "# CDS exons: 5 / 7\n"
            "# CDS introns: 0/0\n"
            "# hint groups fully obeyed: 3\n"
            "# incompatible hint groups: 2\n"
            "scaffold1\tAUGUSTUS\tgene\t101\t115\t.\t-\t.\tID=g2\n"
            "scaffold1\tAUGUSTUS\tmRNA\t101\t115\t.\t-\t.\tID=g2.t1;Parent=g2\n"
            "scaffold1\tAUGUSTUS\tCDS\t111\t115\t.\t-\t0\tParent=g2.t1\n"
            "scaffold1\tAUGUSTUS\tCDS\t101\t104\t.\t-\t1\tParent=g2.t1\n",
            encoding="utf-8",
        )
        predictions = STAGE.parse_augustus_gff(
            gff, self.unit, self.sequence, "hints"
        )
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0].intron_count, 1)
        self.assertEqual(predictions[1].strand, "-")
        self.assertEqual(
            [item.protein_id for item in predictions],
            [
                "record_key.aug.protein.001",
                "record_key.aug.protein.002",
            ],
        )
        self.assertTrue(predictions[0].protein)
        self.assertTrue(predictions[0].cds_sequence)
        self.assertEqual(predictions[0].hint_support_percent, 44.0)
        self.assertEqual(predictions[0].supported_cds_exons, 5)
        self.assertEqual(predictions[0].total_cds_exons, 7)
        self.assertEqual(predictions[0].supported_cds_introns, 0)
        self.assertEqual(predictions[0].total_cds_introns, 0)
        self.assertEqual(predictions[0].fully_obeyed_hint_groups, 3)
        self.assertEqual(predictions[0].incompatible_hint_groups, 2)
        self.assertEqual(predictions[0].augustus_probability, 0.73)

    def test_domtblout_parser_calculates_coverage_and_preserves_rejections(self) -> None:
        """Parse every domain and calculate HMM and target coverage correctly."""
        dom = self.root / "hits.domtblout"
        dom.write_text(
            "p1 - 120 HD1 - 100 1e-20 40 0 1 1 1e-20 1e-20 30 0 "
            "11 60 21 80 20 82 0.95 domain description\n",
            encoding="utf-8",
        )
        hits = STAGE.parse_domtblout(
            dom, "HD1", {"p1": self.prediction()},
            self.config["classification"]["hd1"],
        )
        self.assertAlmostEqual(hits[0].hmm_coverage, 0.50)
        self.assertAlmostEqual(hits[0].target_coverage, 0.50)
        self.assertTrue(hits[0].qualifying)

    def test_hd_classification_all_outcomes_and_margin(self) -> None:
        """Classify HD1, HD2, clear winners, ambiguity, and no qualifying hit."""
        cases = [
            ([self.hit("HD1", 30)], "HD1"),
            ([self.hit("HD2", 30)], "HD2"),
            ([self.hit("HD1", 35), self.hit("HD2", 30)], "HD1"),
            ([self.hit("HD1", 30), self.hit("HD2", 35)], "HD2"),
            ([self.hit("HD1", 30), self.hit("HD2", 29)], "ambiguous"),
            ([], "unclassified"),
        ]
        for hits, expected in cases:
            with self.subTest(expected=expected):
                prediction = self.prediction()
                STAGE.classify_prediction(
                    prediction, hits, self.config["classification"]
                )
                self.assertEqual(prediction.assigned_hd_type, expected)

    def test_multiple_domains_raise_alert_without_dropping_hits(self) -> None:
        """Preserve multiple qualifying domains and flag the protein."""
        prediction = self.prediction()
        alerts = STAGE.classify_prediction(
            prediction,
            [self.hit("HD1", 30, domain_index=1), self.hit("HD1", 25, domain_index=2)],
            self.config["classification"],
        )
        self.assertIn("multiple_HD1_domains", alerts)
        self.assertEqual(prediction.best_hd1_score, 30)

    def test_aa_nterminal_uses_highest_class_appropriate_domain_score(self) -> None:
        """Keep raw Aa N-terminal bit-score differences and best diagnostics."""
        prediction = self.prediction()
        prediction.assigned_hd_type = "HD2"
        hits = [
            self.hit("AA_NTERM_HD2", 45, domain_index=1),
            self.hit("AA_NTERM_HD2", 90, domain_index=2),
            self.hit("AA_NTERM_HD1", 120, domain_index=1),
        ]
        STAGE.assign_aa_nterminal_diagnostics(
            prediction, hits, "Y_protein_n_term"
        )
        self.assertEqual(prediction.best_nterm_domain_bitscore, 90)
        self.assertEqual(prediction.nterm_n_accepted_hits, 2)
        self.assertEqual(prediction.nterm_profile_name, "Y_protein_n_term")
        self.assertEqual(
            STAGE.n_terminal_metric(prediction),
            ("aa_nterminal_hmm_bitscore", 90.0),
        )

        hd1 = self.prediction("hd1")
        hd1.assigned_hd_type = "HD1"
        STAGE.assign_aa_nterminal_diagnostics(
            hd1,
            [self.hit("AA_NTERM_HD1", 70), self.hit("AA_NTERM_HD2", 99)],
            "Z_protein_n_term",
        )
        self.assertEqual(hd1.best_nterm_domain_bitscore, 70)
        self.assertEqual(hd1.nterm_profile_name, "Z_protein_n_term")

    def test_interpro_profile_best_domain_and_component_aggregation(self) -> None:
        """Keep each profile's best domain and aggregate raw scores directly."""
        prediction = self.prediction()
        hits = [
            self.hit("INTERPRO:pfam", score, domain_index=index)
            for index, score in enumerate((32, 51, 44), 1)
        ]
        STAGE.assign_interpro_homeodomain_diagnostics(
            prediction, hits, "max", ("pfam",)
        )
        self.assertEqual(
            prediction.interpro_profile_summaries["pfam"]["best_domain_bitscore"],
            51,
        )
        self.assertEqual(prediction.interpro_homeodomain_raw, 51)

        boundary_hits = [
            self.hit("INTERPRO:profile1", 60, alignment_start=40),
            self.hit(
                "INTERPRO:profile2", 85,
                alignment_start=92, alignment_end=110,
            ),
        ]
        STAGE.assign_interpro_homeodomain_diagnostics(
            prediction, boundary_hits, "mean", ("profile1", "profile2")
        )
        self.assertEqual(prediction.best_interpro_hd_bitscore, 85)
        self.assertEqual(prediction.best_interpro_hd_start, 92)
        self.assertEqual(prediction.best_interpro_hd_profile, "profile2")

        component_hits = [
            self.hit(f"INTERPRO:{name}", score)
            for name, score in zip(
                ("a", "b", "c", "d"), (42, 68, 51, 50)
            )
            if name != "c"
        ]
        STAGE.assign_interpro_homeodomain_diagnostics(
            prediction, component_hits, "max", ("a", "b", "c", "d")
        )
        self.assertEqual(prediction.interpro_homeodomain_raw, 68)
        STAGE.assign_interpro_homeodomain_diagnostics(
            prediction, component_hits, "mean", ("a", "b", "c", "d")
        )
        self.assertEqual(prediction.interpro_homeodomain_raw, 40)

    def test_ab_nterminal_metric_uses_pre_interpro_hd_length(self) -> None:
        """Use residues preceding the strongest InterPro HD domain for Ab."""
        prediction = self.prediction()
        prediction.locus = "mat_Ab"
        prediction.pre_hd_aa = 7
        prediction.best_interpro_hd_start = 92
        prediction.best_nterm_domain_bitscore = 999
        self.assertEqual(
            STAGE.n_terminal_metric(prediction),
            ("pre_interpro_hd_aa", 91.0),
        )
        prediction.best_interpro_hd_start = None
        self.assertEqual(
            STAGE.n_terminal_metric(prediction),
            ("pre_interpro_hd_unavailable", 0.0),
        )
        rows = []
        for identifier, pre_hd in (("a", 100), ("b", 50)):
            row = STAGE.CandidateModelSelection(
                "S", "mat_Ab", "r", "s", "cand", "+",
                1, 2, 1, 2, prediction_id=identifier,
                n_terminal_metric_type="pre_interpro_hd_aa",
                n_terminal_raw=pre_hd,
                protein_length_aa=100,
            )
            rows.append(row)
        STAGE.normalize_candidate_metrics(
            rows, self.config["candidate_selection"]["scoring_weights"]
        )
        self.assertEqual(
            [row.n_terminal_relative for row in rows], [1.0, 0.5]
        )

    def test_candidate_relative_four_term_normalization_and_score(self) -> None:
        """Normalize raw InterPro, N-terminal, and length values per candidate."""
        first = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "record_key", "scaffold1", "cand1", "+",
            1, 2, 1, 2, prediction_id="a",
            relative_hint_support=0.90, interpro_homeodomain_raw=80,
            n_terminal_raw=90, protein_length_aa=500,
        )
        second = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "record_key", "scaffold1", "cand1", "+",
            1, 2, 1, 2, prediction_id="b",
            relative_hint_support=0.50, interpro_homeodomain_raw=60,
            n_terminal_raw=45, protein_length_aa=400,
        )
        STAGE.normalize_candidate_metrics(
            [first, second], self.config["candidate_selection"]["scoring_weights"]
        )
        self.assertEqual(first.interpro_homeodomain_relative, 1.0)
        self.assertEqual(second.interpro_homeodomain_relative, 0.75)
        self.assertEqual(first.n_terminal_relative, 1.0)
        self.assertEqual(second.n_terminal_relative, 0.5)
        self.assertEqual(first.protein_length_relative, 1.0)
        self.assertEqual(second.protein_length_relative, 0.8)

        score_fixture = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "record_key", "scaffold1", "cand2", "+",
            1, 2, 1, 2, relative_hint_support=0.90,
            interpro_homeodomain_raw=100, n_terminal_raw=80,
            protein_length_aa=450,
        )
        maxima_fixture = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "record_key", "scaffold1", "cand2", "+",
            1, 2, 1, 2, relative_hint_support=0,
            interpro_homeodomain_raw=100, n_terminal_raw=100,
            protein_length_aa=500,
        )
        STAGE.normalize_candidate_metrics(
            [score_fixture, maxima_fixture],
            self.config["candidate_selection"]["scoring_weights"],
        )
        self.assertAlmostEqual(score_fixture.interpro_homeodomain_relative, 1.0)
        self.assertAlmostEqual(score_fixture.n_terminal_relative, 0.8)
        self.assertAlmostEqual(score_fixture.protein_length_relative, 0.9)
        self.assertAlmostEqual(
            score_fixture.final_score,
            0.35 * 0.90 + 0.35 * 1.0 + 0.20 * 0.8 + 0.10 * 0.9,
        )

    def test_candidate_normalization_is_independent(self) -> None:
        """Give each stage-03 candidate its own normalization maxima."""
        first = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "r", "s", "cand1", "+", 1, 2, 1, 2,
            interpro_homeodomain_raw=20, n_terminal_raw=10,
            protein_length_aa=100,
        )
        second = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "r", "s", "cand2", "+", 3, 4, 3, 4,
            interpro_homeodomain_raw=200, n_terminal_raw=100,
            protein_length_aa=1000,
        )
        weights = self.config["candidate_selection"]["scoring_weights"]
        STAGE.normalize_candidate_metrics([first], weights)
        STAGE.normalize_candidate_metrics([second], weights)
        self.assertEqual(first.interpro_homeodomain_relative, 1.0)
        self.assertEqual(second.interpro_homeodomain_relative, 1.0)

    def test_hard_filtered_alternative_does_not_set_relative_maxima(self) -> None:
        """Exclude wrong-strand models from candidate-relative denominators."""
        valid = self.prediction("valid", strand="+")
        valid.assigned_hd_type = "HD1"
        valid.best_hd1_score = 80
        valid.interpro_homeodomain_raw = 80
        valid.best_nterm_domain_bitscore = 90
        valid.hint_support_percent = 80
        rejected = self.prediction(
            "rejected", strand="-", protein="M" * 1000
        )
        rejected.assigned_hd_type = "HD1"
        rejected.best_hd1_score = 800
        rejected.interpro_homeodomain_raw = 800
        rejected.best_nterm_domain_bitscore = 900
        rejected.hint_support_percent = 100
        rows = STAGE.select_candidate_models(
            [rejected, valid], self.unit,
            self.config["candidate_selection"], self.config["classification"],
        )
        by_id = {row.prediction_id: row for row in rows if row.prediction_id}
        self.assertFalse(by_id["rejected"].eligible)
        self.assertEqual(by_id["valid"].interpro_homeodomain_relative, 1.0)
        self.assertEqual(by_id["valid"].n_terminal_relative, 1.0)
        self.assertEqual(by_id["valid"].protein_length_relative, 1.0)
        self.assertTrue(by_id["valid"].selected_final)

    def test_final_eligibility_precedes_ranking_and_outputs_are_separate(self) -> None:
        """Reject an otherwise strong short model before scoring its sibling."""
        valid = self.prediction("valid", protein="M" * 120)
        valid.assigned_hd_type = "HD1"
        valid.hint_support_percent = 30
        valid.interpro_homeodomain_raw = 30
        valid.best_nterm_domain_bitscore = 30
        short = self.prediction("short", protein="M" * 20)
        short.assigned_hd_type = "HD1"
        short.hint_support_percent = 100
        short.interpro_homeodomain_raw = 1000
        short.best_nterm_domain_bitscore = 1000
        rows = STAGE.select_candidate_models(
            [short, valid], self.unit,
            self.config["candidate_selection"], self.config["classification"],
            self.config["final_collection"],
        )
        by_id = {row.prediction_id: row for row in rows if row.prediction_id}
        self.assertFalse(by_id["short"].eligible)
        self.assertIn("protein_below_minimum_length", by_id["short"].rejection_reason)
        self.assertIsNone(by_id["short"].selected_rank)
        self.assertTrue(by_id["valid"].eligible)
        self.assertEqual(by_id["valid"].selected_rank, 1)
        self.assertTrue(by_id["valid"].selected_final)
        self.assertEqual(by_id["valid"].interpro_homeodomain_relative, 1.0)

        directory = self.root / "separated"
        directory.mkdir()
        result = STAGE.PredictionWorkUnitResult(
            "record_key", "completed", "hints", [short, valid],
            model_selections=rows,
        )
        STAGE.write_parsed_record_outputs(directory, result)
        with (directory / "candidate_model_ranking.tsv").open(
            encoding="utf-8", newline=""
        ) as handle:
            ranked = list(csv.DictReader(handle, delimiter="\t"))
        with (directory / "candidate_model_rejections.tsv").open(
            encoding="utf-8", newline=""
        ) as handle:
            rejected = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual([row["prediction_id"] for row in ranked], ["valid"])
        self.assertIn("short", [row["prediction_id"] for row in rejected])
        self.assertTrue(all(row["selected_rank"] for row in ranked))

    def test_inferred_sublocus_selects_aa_or_ab_weight_block(self) -> None:
        """Use reconciled candidate locus rather than extraction directory."""
        weights = self.config["candidate_selection"]["scoring_weights"]
        weights["mat_Aa"] = {
            "hint_support": 1.0, "interpro_homeodomain": 0.0,
            "n_terminal": 0.0, "protein_length": 0.0,
        }
        weights["mat_Ab"] = {
            "hint_support": 0.0, "interpro_homeodomain": 0.0,
            "n_terminal": 0.0, "protein_length": 1.0,
        }
        high_hint = self.prediction("high_hint", protein="M" * 120)
        high_hint.hint_support_percent = 90
        long_model = self.prediction("long", protein="M" * 200)
        long_model.hint_support_percent = 10
        candidate = dict(self.unit.candidates[0])
        candidate.update({
            "original_sublocus": "mat_Ab", "inferred_sublocus": "mat_Aa",
        })
        rows = STAGE.select_candidate_models(
            [long_model, high_hint],
            self.unit_with_candidates((candidate,)),
            self.config["candidate_selection"],
        )
        winner = next(row for row in rows if row.selected_final)
        self.assertEqual(winner.prediction_id, "high_hint")
        self.assertEqual(winner.original_sublocus, "mat_Ab")
        self.assertEqual(winner.inferred_sublocus, "mat_Aa")
        self.assertEqual(winner.weight_hint_support, 1.0)
        self.assertEqual(winner.weight_protein_length, 0.0)

        candidate["inferred_sublocus"] = "mat_Ab"
        for prediction in (high_hint, long_model):
            prediction.selected_model = False
        rows = STAGE.select_candidate_models(
            [long_model, high_hint],
            self.unit_with_candidates((candidate,)),
            self.config["candidate_selection"],
        )
        winner = next(row for row in rows if row.selected_final)
        self.assertEqual(winner.prediction_id, "long")
        self.assertEqual(winner.weight_protein_length, 1.0)

    def test_candidate_selection_rejects_wrong_strand_and_nonoverlap(self) -> None:
        """Apply hard candidate eligibility before probability ranking."""
        inside = self.prediction(start=100, end=220)
        inside.hint_support_percent = 40.0
        wrong = self.prediction("wrong", start=100, end=220, strand="-")
        wrong.augustus_probability = 1.0
        outside = self.prediction("p2", start=800, end=900)
        rows = STAGE.select_candidate_models(
            [inside, wrong, outside], self.unit,
            self.config["candidate_selection"],
        )
        by_transcript = {
            row.prediction_id: row for row in rows if row.prediction_id
        }
        self.assertEqual(by_transcript["p1"].core_overlap_bp, 120)
        self.assertTrue(by_transcript["p1"].selected_final)
        self.assertIn("wrong_strand", by_transcript["wrong"].rejection_reason)
        self.assertIn(
            "insufficient_candidate_overlap", by_transcript["p2"].rejection_reason
        )

    def test_candidate_ranking_prefers_four_term_score(self) -> None:
        """Use relative hint support rather than exon/intron support metrics."""
        supported = self.prediction("supported", 100, 220)
        supported.original_augustus_transcript_id = "g1.supported"
        supported.hint_support_percent = 80.0
        supported.supported_cds_exons = 4
        supported.total_cds_exons = 5
        supported.supported_cds_introns = 0
        supported.total_cds_introns = 0
        supported.augustus_probability = 0.2
        probable = self.prediction("probable", 100, 220)
        probable.original_augustus_transcript_id = "g1.probable"
        probable.hint_support_percent = 20.0
        probable.augustus_probability = 0.99
        rows = STAGE.select_candidate_models(
            [probable, supported], self.unit,
            self.config["candidate_selection"],
        )
        ranked = [row for row in rows if row.eligible]
        self.assertEqual(ranked[0].prediction_id, "supported")
        self.assertAlmostEqual(ranked[0].relative_hint_support, 0.8)
        self.assertTrue(ranked[0].selected_final)

    def test_old_augustus_support_details_do_not_affect_ranking(self) -> None:
        """Ignore exon, intron, and incompatible-group details during ranking."""
        clean = self.prediction("clean", 100, 220)
        missing = self.prediction("missing", 100, 220)
        conflicted = self.prediction("conflicted", 100, 220)
        for prediction in (clean, missing, conflicted):
            prediction.hint_support_percent = 60.0
            prediction.supported_cds_exons = 2
            prediction.total_cds_exons = 2
            prediction.fully_obeyed_hint_groups = 2
        clean.incompatible_hint_groups = 0
        conflicted.incompatible_hint_groups = 3
        clean.original_augustus_transcript_id = "z.clean"
        conflicted.original_augustus_transcript_id = "m.conflicted"
        missing.original_augustus_transcript_id = "a.missing"
        rows = STAGE.select_candidate_models(
            [missing, conflicted, clean], self.unit,
            self.config["candidate_selection"],
        )
        ranked = [row.prediction_id for row in rows if row.eligible]
        self.assertEqual(ranked, ["missing", "conflicted", "clean"])

    def test_four_candidates_receive_four_independent_decisions(self) -> None:
        """Select one model per candidate rather than globally across a locus."""
        candidates = []
        predictions = []
        for index in range(4):
            start = 100 + index * 250
            candidates.append({
                "candidate_id": f"cand{index + 1}", "record_key": "record_key",
                "scaffold": "scaffold1", "strand": "+",
                "core_start": start, "core_end": start + 100,
                "expanded_start": start - 20, "expanded_end": start + 120,
                "start": start, "end": start + 100, "selected": True,
            })
            prediction = self.prediction(
                f"p{index + 1}", start=start, end=start + 100
            )
            prediction.original_augustus_transcript_id = f"g{index + 1}.t1"
            prediction.hint_support_percent = 50.0 + index
            predictions.append(prediction)
        rows = STAGE.select_candidate_models(
            predictions, self.unit_with_candidates(tuple(candidates)),
            self.config["candidate_selection"],
        )
        selected = [row for row in rows if row.selected_final]
        self.assertEqual(len(selected), 4)
        self.assertEqual(
            {row.candidate_id for row in selected},
            {"cand1", "cand2", "cand3", "cand4"},
        )

    def test_ambiguous_alternatives_are_flagged_and_deterministic(self) -> None:
        """Flag equal major evidence metrics while choosing by stable ID."""
        first = self.prediction("first", 100, 220)
        second = self.prediction("second", 100, 220)
        first.original_augustus_transcript_id = "g1.a"
        second.original_augustus_transcript_id = "g1.b"
        for prediction in (first, second):
            prediction.hint_support_percent = 70.0
            prediction.supported_cds_exons = 2
            prediction.total_cds_exons = 2
            prediction.fully_obeyed_hint_groups = 2
            prediction.incompatible_hint_groups = 0
            prediction.augustus_probability = 0.8
        rows = STAGE.select_candidate_models(
            [second, first], self.unit, self.config["candidate_selection"]
        )
        tied = [row for row in rows if row.selection_ambiguous]
        self.assertEqual(len(tied), 2)
        winner = next(row for row in rows if row.selected_final)
        self.assertEqual(winner.augustus_transcript_id, "g1.a")

    def test_exact_tie_break_prefers_raw_interpro_then_nterminal(self) -> None:
        """Apply the documented raw-evidence tie-break order exactly."""
        prediction = self.prediction()
        weaker = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "r", "s", "cand", "+", 1, 2, 1, 2,
            augustus_transcript_id="a", final_score=0.8,
            relative_hint_support=0.7, interpro_homeodomain_raw=40,
            n_terminal_raw=90,
        )
        stronger = STAGE.CandidateModelSelection(
            "S", "mat_Aa", "r", "s", "cand", "+", 1, 2, 1, 2,
            augustus_transcript_id="z", final_score=0.8,
            relative_hint_support=0.7, interpro_homeodomain_raw=50,
            n_terminal_raw=10,
        )
        ranked = sorted(
            (weaker, stronger),
            key=lambda row: STAGE._selection_rank_key(row, prediction),
        )
        self.assertIs(ranked[0], stronger)

    def test_final_collection_quality_rejections_and_duplicate_retention(self) -> None:
        """Record short/internal-stop exclusions and retain multiple same-type genes."""
        accepted = []
        for identifier in ("p1", "p2", "p3"):
            prediction = self.prediction(identifier)
            prediction.assigned_hd_type = "HD1"
            prediction.selected_model = True
            STAGE.collect_prediction(prediction, self.config["final_collection"])
            accepted.append(prediction)
        self.assertTrue(all(item.included_in_final_results for item in accepted))
        short = self.prediction("short", protein="M" * 20)
        short.assigned_hd_type = "HD2"
        short.selected_model = True
        STAGE.collect_prediction(short, self.config["final_collection"])
        self.assertEqual(short.final_status, "rejected_short_protein")
        stopped = self.prediction("stop", protein="M" * 100 + "*" + "M" * 20)
        stopped.assigned_hd_type = "HD2"
        stopped.selected_model = True
        STAGE.collect_prediction(stopped, self.config["final_collection"])
        self.assertEqual(stopped.final_status, "rejected_internal_stop")

    def test_aggregation_preserves_audit_and_partitions_final_outputs(self) -> None:
        """Keep excluded models in audit while restricting final FASTA and GFF."""
        final = self.prediction("p1")
        final.assigned_hd_type = "HD1"
        final.included_in_final_results = True
        final.final_status = "final_HD1"
        excluded = self.prediction("p2", start=500, end=620)
        excluded.assigned_hd_type = "no_HD_hit"
        excluded.final_status = "no_HD_hit"
        result = STAGE.PredictionWorkUnitResult(
            "record_key", "completed", "hints", [final, excluded]
        )
        root = self.root / "aggregate/hd_gene_prediction"
        manifest_path = STAGE.record_dir(root, self.unit).parent / "contig_manifest.json"
        identity = {
            "work_unit_id": "record_key", "sample": "S", "locus": "mat_Aa",
            "source_fasta": str(self.input_fasta), "source_record": "scaffold1",
            "source_record_index": 1, "contig_id": "scaffold1",
            "contig_key": "record_key", "region_type": "full_scaffold",
            "sequence_length": len(self.sequence), "sequence_sha256": "hash",
        }
        payload = create_contig_manifest(identity)
        payload["stages"]["01_miniprot"].update({
            "status": "completed", "alignment_count_total": 1,
            "alignment_count_passing": 1,
        })
        payload["stages"]["02_candidates"].update({
            "status": "completed", "candidate_count": 1,
            "neighborhood_count": 1, "selected_neighborhood_count": 1,
            "selection_policy": "leftmost",
        })
        payload["stages"]["03_hints"].update({
            "status": "completed", "hint_count": 1, "hint_group_count": 1,
        })
        atomic_write_json(manifest_path, payload)
        STAGE.write_parsed_record_outputs(STAGE.record_dir(root, self.unit), result)
        signatures = {
            "settings_sha256": "settings", "augustus_version": "3.5.0",
            "hmmsearch_version": "3.4",
        }
        STAGE.write_status(root, self.unit, result, signatures, False)
        STAGE.aggregate_outputs(root, {"record_key": self.unit}, [result])
        final_fasta = (root / "final/final_HD_all.faa").read_text()
        final_gff = (root / "final/final_HD_genes.gff3").read_text()
        self.assertIn("p1", final_fasta)
        self.assertNotIn("p2", final_fasta)
        self.assertIn("p1.g", final_gff)
        self.assertNotIn("p2.g", final_gff)

    def test_resume_invalidates_all_biological_dependencies(self) -> None:
        """Invalidate reuse after hints, extrinsic, HMM, or threshold changes."""
        signatures = {
            "sequence_sha256": "fasta",
            "hints_sha256": "hints", "extrinsic_config_sha256": "ext",
            "hd1_hmm_sha256": "h1", "hd2_hmm_sha256": "h2",
            "settings_sha256": "settings", "augustus_version": "3.5.0",
            "hmmsearch_version": "3.4",
        }
        result = STAGE.PredictionWorkUnitResult(
            "record_key", "skipped_no_hints", "skipped"
        )
        root = self.root / "resume/hd_gene_prediction"
        directory = STAGE.record_dir(root, self.unit)
        directory.mkdir(parents=True)
        identity = {
            "work_unit_id": "record_key", "sample": "S", "locus": "mat_Aa",
            "source_fasta": str(self.input_fasta), "source_record": "scaffold1",
            "source_record_index": 1, "contig_id": "scaffold1",
            "contig_key": "record_key", "region_type": "full_scaffold",
            "sequence_length": len(self.sequence), "sequence_sha256": "hash",
        }
        atomic_write_json(directory.parent / "contig_manifest.json", create_contig_manifest(identity))
        STAGE.write_status(root, self.unit, result, signatures, True)
        status = directory.parent / "contig_manifest.json"
        self.assertTrue(STAGE.resume_valid(status, root, signatures, True))
        for key in (
            "hints_sha256", "extrinsic_config_sha256", "hd1_hmm_sha256",
            "settings_sha256",
        ):
            changed = dict(signatures)
            changed[key] += "x"
            self.assertFalse(STAGE.resume_valid(status, root, changed, True))

    def test_cpu_planning_accounts_for_parallel_hmmer_models(self) -> None:
        """Avoid oversubscription when two HMMER processes run per record."""
        allocation = resolve_cpu_allocation(8, 4, None, 10, environ={})
        self.assertEqual(allocation.maximum_parallel_work_units, 2)
        with self.assertRaises(ValueError):
            resolve_cpu_allocation(1, 2, None, 1, environ={})

    def test_aa_runs_dedicated_nterminal_models_but_ab_does_not(self) -> None:
        """Limit class-specific N-terminal searches to mat_Aa work units."""
        directory = self.root / "hmmer-panel"
        directory.mkdir()
        proteins = directory / "proteins.faa"
        proteins.write_text(">p1\n" + "M" * 120 + "\n", encoding="utf-8")

        def fake_run(
            stage: str, command: list[str], stdout: Path, stderr: Path,
            command_path: Path | None, environment: dict[str, str] | None = None,
        ) -> dict[str, object]:
            """Create an empty domtblout for one mocked successful search."""
            domtblout = Path(command[command.index("--domtblout") + 1])
            domtblout.write_text("# no hits\n", encoding="utf-8")
            return {"stage": stage, "command": command}

        aa = self.prediction()
        with patch.object(STAGE, "run_command", side_effect=fake_run):
            commands, _ = STAGE.run_hmmer_panel(
                directory, proteins, [aa], self.config, Path("hmmsearch")
            )
        self.assertEqual(
            {command["stage"] for command in commands},
            {
                "hd1", "hd2", "interpro:pfam", "interpro:kn",
                "interpro:cath", "interpro:superfamily",
                "aa_nterm_hd1", "aa_nterm_hd2",
            },
        )

        ab = self.prediction()
        ab.locus = "mat_Ab"
        with patch.object(STAGE, "run_command", side_effect=fake_run):
            commands, _ = STAGE.run_hmmer_panel(
                directory, proteins, [ab], self.config, Path("hmmsearch")
            )
        self.assertEqual(
            {command["stage"] for command in commands},
            {
                "hd1", "hd2", "interpro:pfam", "interpro:kn",
                "interpro:cath", "interpro:superfamily",
            },
        )

    def test_wrapper_contract_and_no_window_outputs(self) -> None:
        """Keep wrapper environment ordering, one activation, and no windows."""
        wrapper = SRC / "hd_gene_prediction/04_prediction/run_prediction.sh"
        text = wrapper.read_text(encoding="utf-8")
        self.assertLess(
            text.index('source "${ENV_FILE}"'),
            text.index('CONFIG_PATH="${PROJECT_ROOT}'),
        )
        self.assertIn('if [[ $# -ne 0 ]]', text)
        self.assertNotIn('"$@"', text)
        self.assertNotIn("getopts", text)
        self.assertEqual(text.count("conda activate"), 1)
        generated = self.root / "aggregate"
        forbidden = [path for path in generated.rglob("*") if "window" in path.name.lower()]
        self.assertEqual(forbidden, [])


if __name__ == "__main__":
    unittest.main()
