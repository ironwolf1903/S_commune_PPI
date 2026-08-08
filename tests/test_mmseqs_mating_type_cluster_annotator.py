from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/preprocessing/clustering/mmseqs_mating_type_cluster_annotator.py"
SPEC = importlib.util.spec_from_file_location("mmseqs_mating_type_cluster_annotator", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
clusterer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = clusterer
SPEC.loader.exec_module(clusterer)


class MMseqsClusterAnnotatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_fasta(self, path: Path, content: str) -> None:
        path.write_text(content, encoding="utf-8")

    def test_multiple_input_fasta_files(self) -> None:
        fasta1 = self.root / "one.faa"
        fasta2 = self.root / "two.faa"
        self.write_fasta(fasta1, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        self.write_fasta(fasta2, ">Aa4_HD2_ref_ncbi_Y4_ScH4-8_XP_003038722.1\nBBBB\n")
        args = clusterer.parse_args([
            "--input-fasta", str(fasta1),
            "--input-fasta", str(fasta2),
            "--output-dir", str(self.root / "out"),
        ])
        input_files = clusterer.collect_input_paths(args)
        self.assertEqual(len(input_files), 2)

    def test_mixed_a_alpha_and_a_beta_input(self) -> None:
        fasta = self.root / "mixed.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n>Abx_HD2_pred_augustus_g166_ScH4-8_F_SAMN02585339\nBBBB\n")
        records, _report, summary = clusterer.load_and_deduplicate_records([fasta], unittest.mock.ANY)  # type: ignore[attr-defined]
        self.assertEqual(summary["valid_records"], 2)

    def test_a_alpha_only_input(self) -> None:
        fasta = self.root / "aa_only.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        records, _report, _summary = clusterer.load_and_deduplicate_records([fasta], unittest.mock.ANY)  # type: ignore[attr-defined]
        self.assertTrue(all(record.metadata.locus == "mat_Aa" for record in records))

    def test_a_beta_only_input(self) -> None:
        fasta = self.root / "ab_only.faa"
        self.write_fasta(fasta, ">Abx_HD2_pred_augustus_g166_ScH4-8_F_SAMN02585339\nBBBB\n")
        records, _report, _summary = clusterer.load_and_deduplicate_records([fasta], unittest.mock.ANY)  # type: ignore[attr-defined]
        self.assertTrue(all(record.metadata.locus == "mat_Ab" for record in records))

    def test_absent_locus_outputs_not_created(self) -> None:
        fasta = self.root / "aa_only.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        output_dir = self.root / "out"
        args = clusterer.parse_args(["--input-fasta", str(fasta), "--output-dir", str(output_dir)])
        with patch.object(clusterer, "run_mmseqs_clustering", return_value=[("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475"])]) as _mock:
            status = clusterer.main(["--input-fasta", str(fasta), "--output-dir", str(output_dir)])
        self.assertEqual(status, 0)
        self.assertTrue((output_dir / "mat_Aa_cluster_assignments.tsv").exists())
        self.assertFalse((output_dir / "mat_Ab_cluster_assignments.tsv").exists())

    def test_parsing_new_augustus_prediction(self) -> None:
        parsed = clusterer.parse_identifier("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475")
        self.assertEqual(parsed.locus, "mat_Aa")
        self.assertEqual(parsed.strain, "F1-3")
        self.assertEqual(parsed.header_format, "prediction")

    def test_parsing_gca_without_breaking_at_underscore(self) -> None:
        parsed = clusterer.parse_identifier("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475")
        self.assertEqual(parsed.strain, "F1-3")

    def test_parsing_curated_reference(self) -> None:
        parsed = clusterer.parse_identifier("Aa4_HD2_ref_ncbi_Y4_ScH4-8_XP_003038722.1")
        self.assertEqual(parsed.locus, "mat_Aa")
        self.assertEqual(parsed.strain, "ScH4-8")

    def test_parsing_curated_candidate(self) -> None:
        parsed = clusterer.parse_identifier("Aa4_HD2_cand_manual_Y4_Sc20R-7-F01S4y_JBMBGP010000310.1")
        self.assertEqual(parsed.locus, "mat_Aa")
        self.assertEqual(parsed.strain, "Sc20R-7-F01S4y")

    def test_curated_headers_without_strand_are_supported(self) -> None:
        parsed = clusterer.parse_identifier("Aa4_HD2_ref_ncbi_Y4_ScH4-8_XP_003038722.1")
        self.assertEqual(parsed.header_format, "curated_reference")
        parsed_candidate = clusterer.parse_identifier("Aa4_HD2_cand_manual_Y4_Sc20R-7-F01S4y_JBMBGP010000310.1")
        self.assertEqual(parsed_candidate.header_format, "curated_candidate")

    def test_suffixes_containing_multiple_underscores(self) -> None:
        parsed = clusterer.parse_identifier("Aa4_HD2_cand_manual_Y4_Sc20R-7-F01S4y_contig_123")
        self.assertEqual(parsed.strain, "Sc20R-7-F01S4y")

    def test_ab_curated_header(self) -> None:
        parsed = clusterer.parse_identifier("Ab7_HD1_ref_uniprot_Z3_Sc8_Q12345")
        self.assertEqual(parsed.locus, "mat_Ab")
        self.assertEqual(parsed.strain, "Sc8")

    def test_assignment_tsv_preserves_full_original_header(self) -> None:
        assignments = [("Aa001", ["Aa4_HD2_ref_ncbi_Y4_ScH4-8_XP_003038722.1"])]
        temp_path = self.root / "assign.tsv"
        clusterer.write_assignment_tsv(temp_path, assignments, [])
        content = temp_path.read_text(encoding="utf-8")
        self.assertIn("Aa4_HD2_ref_ncbi_Y4_ScH4-8_XP_003038722.1", content)

    def test_new_and_curated_headers_from_same_strain(self) -> None:
        records = [
            clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA"),
            clusterer.ProteinRecord(Path("b.faa"), clusterer.ParsedHeader("Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1", "mat_Aa", "F1-3", "curated_reference"), "BBBB"),
        ]
        rows = clusterer.build_gene_consistency_rows(records, [("Aa001", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475"]), ("Aa002", ["Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1"])])
        self.assertEqual(rows[0]["strain"], "F1-3")
        self.assertEqual(rows[0]["total_gene_number"], 2)

    def test_multiple_genes_for_one_strain(self) -> None:
        records = [
            clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA"),
            clusterer.ProteinRecord(Path("b.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g128_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "BBBB"),
            clusterer.ProteinRecord(Path("c.faa"), clusterer.ParsedHeader("Aax_HD2_pred_augustus_g129_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "CCCC"),
        ]
        rows = clusterer.build_gene_consistency_rows(records, [("Aa001", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "Aax_HD1_pred_augustus_g128_F1-3_R_GCA_001599475"]), ("Aa002", ["Aax_HD2_pred_augustus_g129_F1-3_R_GCA_001599475"])])
        self.assertEqual(rows[0]["total_gene_number"], 3)
        self.assertEqual(rows[0]["unique_gene_number"], 2)

    def test_exact_duplicate_identifier_and_sequence(self) -> None:
        fasta = self.root / "dup.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n>Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        records, _report, summary = clusterer.load_and_deduplicate_records([fasta], unittest.mock.ANY)  # type: ignore[attr-defined]
        self.assertEqual(summary["valid_records"], 1)
        self.assertEqual(summary["identical_duplicates_skipped"], 1)

    def test_conflicting_sequences_under_one_identifier(self) -> None:
        fasta = self.root / "conflict.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n>Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nBBBB\n")
        with self.assertRaises(ValueError):
            clusterer.load_and_deduplicate_records([fasta], unittest.mock.ANY)  # type: ignore[attr-defined]

    def test_different_identifiers_with_identical_sequences(self) -> None:
        fasta = self.root / "same_seq.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n>Aax_HD2_pred_augustus_g128_F1-3_R_GCA_001599475\nAAAA\n")
        records, _report, summary = clusterer.load_and_deduplicate_records([fasta], unittest.mock.ANY)  # type: ignore[attr-defined]
        self.assertEqual(summary["valid_records"], 2)

    def test_invalid_header_prefix(self) -> None:
        with self.assertRaises(clusterer.HeaderValidationError):
            clusterer.parse_identifier("NotAHeader")

    def test_empty_protein_sequence(self) -> None:
        with self.assertRaises(clusterer.SequenceValidationError):
            clusterer.validate_sequence("")

    def test_invalid_amino_acid_symbols(self) -> None:
        with self.assertRaises(clusterer.SequenceValidationError):
            clusterer.validate_sequence("ACGT")

    def test_mocked_successful_mmseqs_execution(self) -> None:
        with patch.object(clusterer.shutil, "which", return_value="/usr/bin/mmseqs"), patch.object(clusterer.subprocess, "run") as mocked_run:
            mocked_run.return_value = unittest.mock.Mock(stdout="ok", stderr="", returncode=0)
            self.assertIsNotNone(clusterer.run_mmseqs_clustering("mat_Aa", [clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA")], self.root, clusterer.parse_args(["--input-fasta", str(self.root / "a.faa"), "--output-dir", str(self.root)]), unittest.mock.ANY))  # type: ignore[attr-defined]

    def test_mocked_mmseqs_failure(self) -> None:
        with patch.object(clusterer.shutil, "which", return_value="/usr/bin/mmseqs"), patch.object(clusterer.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["mmseqs"])):
            with self.assertRaises(subprocess.CalledProcessError):
                clusterer.run_mmseqs_clustering(
                    "mat_Aa",
                    [
                        clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA"),
                        clusterer.ProteinRecord(Path("b.faa"), clusterer.ParsedHeader("Aax_HD2_pred_augustus_g128_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "BBBB"),
                    ],
                    self.root,
                    clusterer.parse_args(["--input-fasta", str(self.root / "a.faa"), "--output-dir", str(self.root)]),
                    unittest.mock.Mock(),
                )

    def test_missing_member_in_raw_clustering_output(self) -> None:
        raw_path = self.root / "raw.tsv"
        raw_path.write_text("rep\tmember\nrep\tA\n", encoding="utf-8")
        with self.assertRaises(clusterer.ClusterValidationError):
            clusterer.parse_raw_cluster_tsv(raw_path, ["A"], unittest.mock.ANY)  # type: ignore[attr-defined]

    def test_one_member_assigned_to_multiple_representatives(self) -> None:
        raw_path = self.root / "raw.tsv"
        raw_path.write_text("rep\tmember\nA\tX\nB\tX\n", encoding="utf-8")
        with self.assertRaises(clusterer.ClusterValidationError):
            clusterer.parse_raw_cluster_tsv(raw_path, ["X"], unittest.mock.ANY)  # type: ignore[attr-defined]

    def test_deterministic_cluster_numbering(self) -> None:
        clusters = [("rep1", ["b", "a"]), ("rep2", ["d", "c"])]
        assignments = clusterer.assign_stable_cluster_ids(clusters, "Aa", "Ab", "mat_Aa")
        self.assertEqual(assignments[0][0], "Aa001")
        self.assertEqual(assignments[1][0], "Aa002")

    def test_correct_a_alpha_cluster_prefix(self) -> None:
        assignments = clusterer.assign_stable_cluster_ids([("rep", ["a"])], "Aa", "Ab", "mat_Aa")
        self.assertEqual(assignments[0][0], "Aa001")

    def test_correct_a_beta_cluster_prefix(self) -> None:
        assignments = clusterer.assign_stable_cluster_ids([("rep", ["a"])], "Aa", "Ab", "mat_Ab")
        self.assertEqual(assignments[0][0], "Ab001")

    def test_correct_cluster_set(self) -> None:
        records = [
            clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA"),
            clusterer.ProteinRecord(Path("b.faa"), clusterer.ParsedHeader("Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1", "mat_Aa", "F1-3", "curated_reference"), "BBBB"),
        ]
        rows = clusterer.build_gene_consistency_rows(records, [("Aa001", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475"]), ("Aa002", ["Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1"])])
        self.assertEqual(rows[0]["cluster_set"], "Aa001;Aa002")

    def test_correct_total_gene_number(self) -> None:
        records = [
            clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA"),
            clusterer.ProteinRecord(Path("b.faa"), clusterer.ParsedHeader("Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1", "mat_Aa", "F1-3", "curated_reference"), "BBBB"),
        ]
        rows = clusterer.build_gene_consistency_rows(records, [("Aa001", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475"]), ("Aa002", ["Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1"])])
        self.assertEqual(rows[0]["total_gene_number"], 2)

    def test_correct_unique_gene_number(self) -> None:
        records = [
            clusterer.ProteinRecord(Path("a.faa"), clusterer.ParsedHeader("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "mat_Aa", "F1-3", "prediction"), "AAAA"),
            clusterer.ProteinRecord(Path("b.faa"), clusterer.ParsedHeader("Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1", "mat_Aa", "F1-3", "curated_reference"), "BBBB"),
        ]
        rows = clusterer.build_gene_consistency_rows(records, [("Aa001", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", "Aa4_HD2_ref_ncbi_Y4_F1-3_XP_003038722.1"])])
        self.assertEqual(rows[0]["unique_gene_number"], 1)

    def test_one_sequence_locus(self) -> None:
        assignments = clusterer.assign_stable_cluster_ids([("rep", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475"])], "Aa", "Ab", "mat_Aa")
        self.assertEqual(assignments[0][0], "Aa001")

    def test_atomic_cleanup_after_failure(self) -> None:
        fasta = self.root / "bad.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        output_dir = self.root / "out"
        output_dir.mkdir()
        with patch.object(clusterer, "run_mmseqs_clustering", side_effect=RuntimeError("boom")):
            status = clusterer.main(["--input-fasta", str(fasta), "--output-dir", str(output_dir)])
        self.assertEqual(status, 1)
        self.assertFalse((output_dir / "mat_Aa_cluster_assignments.tsv").exists())

    def test_stale_absent_locus_outputs_under_overwrite(self) -> None:
        output_dir = self.root / "out"
        output_dir.mkdir()
        (output_dir / "mat_Ab_cluster_assignments.tsv").write_text("stale\n", encoding="utf-8")
        fasta = self.root / "aa_only.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        args = clusterer.parse_args(["--input-fasta", str(fasta), "--output-dir", str(output_dir), "--overwrite"])
        with patch.object(clusterer, "run_mmseqs_clustering", return_value=[("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", ["Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475"])]) as _mock:
            status = clusterer.main(["--input-fasta", str(fasta), "--output-dir", str(output_dir), "--overwrite"])
        self.assertEqual(status, 0)
        self.assertEqual((output_dir / "mat_Ab_cluster_assignments.tsv").read_text(encoding="utf-8"), "stale\n")

    @unittest.skipUnless(shutil.which("mmseqs") is not None, "mmseqs is not installed")
    def test_integration_requires_mmseqs(self) -> None:
        fasta = self.root / "integration.faa"
        self.write_fasta(fasta, ">Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475\nAAAA\n")
        output_dir = self.root / "integration_out"
        status = clusterer.main(["--input-fasta", str(fasta), "--output-dir", str(output_dir)])
        self.assertEqual(status, 0)


if __name__ == "__main__":
    unittest.main()
