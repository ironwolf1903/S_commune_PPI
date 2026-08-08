from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/preprocessing/01_rename/mating_type_fasta_renamer.py"
SPEC = importlib.util.spec_from_file_location("mating_type_fasta_renamer", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
renamer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = renamer
SPEC.loader.exec_module(renamer)


class RenamerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.lookup_path = self.root / "lookup.tsv"
        self.lookup_path.write_text(
            "Strain_name\tsample_accession\nF1-3\tGCA_001599475\n",
            encoding="utf-8",
        )
        self.lookup = renamer.load_lookup(self.lookup_path)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_mat_aa_identifier_uses_hd_type_and_strand(self) -> None:
        header = ">g127 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1 strand=-"
        identifier, metadata = renamer.renamed_identifier(header, self.lookup)
        self.assertEqual(
            identifier,
            "Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475",
        )
        self.assertEqual(metadata["normalized_hd_type"], "HD1")
        self.assertEqual(metadata["raw_hd_type"], "HD1")
        self.assertEqual(metadata["raw_strand"], "-")
        self.assertEqual(metadata["strand_code"], "R")

    def test_mat_ab_identifier_uses_hd2_and_forward_strand(self) -> None:
        header = ">g128 source=augustus sample=GCA_001599475 locus=mat_Ab hd_type=HD2 strand=+"
        identifier, _ = renamer.renamed_identifier(header, self.lookup)
        self.assertEqual(
            identifier,
            "Abx_HD2_pred_augustus_g128_F1-3_F_GCA_001599475",
        )

    def test_hd_subtypes_are_preserved_and_normalized(self) -> None:
        cases = [
            (">g129 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1.1 strand=+", "HD1.1"),
            (">g130 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1.2 strand=-", "HD1.2"),
            (">g131 source=augustus sample=GCA_001599475 locus=mat_Ab hd_type=HD2.1 strand=+", "HD2.1"),
            (">g132 source=augustus sample=GCA_001599475 locus=mat_Ab hd_type=Hd2.2 strand=-", "HD2.2"),
        ]
        for header, expected in cases:
            identifier, metadata = renamer.renamed_identifier(header, self.lookup)
            self.assertEqual(metadata["normalized_hd_type"], expected)
            self.assertIn(expected, identifier)

    def test_leading_g_is_preserved(self) -> None:
        header = ">g127 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1 strand=-"
        identifier, _ = renamer.renamed_identifier(header, self.lookup)
        self.assertIn("_g127_", identifier)
        self.assertNotIn("_127_", identifier)

    def test_invalid_hd_type_and_strand_and_missing_fields_are_rejected(self) -> None:
        with self.assertRaises(renamer.RecordError) as context:
            renamer.renamed_identifier(
                ">g133 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD3 strand=-",
                self.lookup,
            )
        self.assertIn("invalid HD type", str(context.exception))

        with self.assertRaises(renamer.RecordError) as context:
            renamer.renamed_identifier(
                ">g134 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1 strand=left",
                self.lookup,
            )
        self.assertIn("unsupported strand", str(context.exception))

        with self.assertRaises(renamer.RecordError) as context:
            renamer.renamed_identifier(
                ">g135 source=augustus sample=GCA_001599475 locus=mat_Aa strand=-",
                self.lookup,
            )
        self.assertIn("missing or empty required field", str(context.exception))

    def test_multiple_HD_records_from_same_locus_are_retained(self) -> None:
        fasta = self.root / "multiple.fasta"
        fasta.write_text(
            ">g127 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1 strand=-\nAAAA\n"
            ">g128 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1.2 strand=+\nBBBB\n"
            ">g129 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD2 strand=-\nCCCC\n",
            encoding="utf-8",
        )
        output_dir = self.root / "multiple-output"

        with contextlib.redirect_stdout(io.StringIO()):
            status = renamer.main([
                "--lookup-table", str(self.lookup_path),
                "--input-fasta", str(fasta),
                "--output-dir", str(output_dir),
                "--skip-invalid",
            ])

        self.assertEqual(status, 0)
        aa_output = (output_dir / "mat_Aa.renamed.faa").read_text(encoding="utf-8")
        self.assertIn("Aax_HD1_pred_augustus_g127_F1-3_R_GCA_001599475", aa_output)
        self.assertIn("Aax_HD1.2_pred_augustus_g128_F1-3_F_GCA_001599475", aa_output)
        self.assertIn("Aax_HD2_pred_augustus_g129_F1-3_R_GCA_001599475", aa_output)

    def test_same_strain_can_appear_in_both_loci(self) -> None:
        fasta_a = self.root / "aa.fasta"
        fasta_b = self.root / "ab.fasta"
        fasta_a.write_text(
            ">g127 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1 strand=-\nAAAA\n",
            encoding="utf-8",
        )
        fasta_b.write_text(
            ">g128 source=augustus sample=GCA_001599475 locus=mat_Ab hd_type=HD2 strand=+\nBBBB\n",
            encoding="utf-8",
        )
        output_dir = self.root / "multi-locus-output"
        status = renamer.main([
            "--lookup-table", str(self.lookup_path),
            "--input-fasta", str(fasta_a),
            "--input-fasta", str(fasta_b),
            "--output-dir", str(output_dir),
        ])
        self.assertEqual(status, 0)
        self.assertTrue((output_dir / "mat_Aa.renamed.faa").is_file())
        self.assertTrue((output_dir / "mat_Ab.renamed.faa").is_file())

    def test_lookup_tables_remain_reusable_and_reports_include_normalized_fields(self) -> None:
        fasta = self.root / "report.fasta"
        fasta.write_text(
            ">g127 source=augustus sample=GCA_001599475 locus=mat_Aa hd_type=HD1.1 strand=-\nAAAA\n",
            encoding="utf-8",
        )
        output_dir = self.root / "report-output"
        status = renamer.main([
            "--lookup-table", str(self.lookup_path),
            "--input-fasta", str(fasta),
            "--output-dir", str(output_dir),
            "--write-report",
        ])
        self.assertEqual(status, 0)
        self.assertEqual(self.lookup.accession_to_strain["GCA_001599475"], "F1-3")
        report = (output_dir / "rename_report.tsv").read_text(encoding="utf-8")
        self.assertIn("normalized_hd_type", report)
        self.assertIn("strand_code", report)
        self.assertIn("HD1.1", report)
        self.assertIn("R", report)


if __name__ == "__main__":
    unittest.main()
