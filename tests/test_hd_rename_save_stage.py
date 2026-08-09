"""Focused tests for the Stage-05 final rename/export contract."""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MODULE = SRC / "hd_gene_prediction/05_rename_and_save/run_rename_and_save.py"
SPEC = importlib.util.spec_from_file_location("hd_rename_save_stage", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class RenameAndSaveStageTests(unittest.TestCase):
    """Exercise standardized parsing, lookup resolution, naming, and export."""

    def setUp(self) -> None:
        """Create one isolated Stage-04 FASTA and lookup table."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.protein_id = (
            "BCGZ01000002.1__r000001__5c255b2b64ac.aug.protein.1832"
        )
        self.gene_id = (
            "BCGZ01000002.1__r000001__5c255b2b64ac.aug.gene.1832"
        )
        self.header = " ".join((
            self.protein_id,
            "source=augustus", "sample=GCA_001599475", "locus=mat_Ab",
            "contig=BCGZ01000002.1",
            "work_unit_id=BCGZ01000002.1__r000001__5c255b2b64ac",
            "hd_type=HD1", "strand=-", f"gene_id={self.gene_id}",
            "transcript_id=BCGZ01000002.1__r000001__5c255b2b64ac.aug.tx.1832",
            "record_key=BCGZ01000002.1__r000001__5c255b2b64ac",
            "candidate_ids=cand.003", "neighborhood_ids=.",
        ))
        self.fasta = self.root / "final_HD_all.faa"
        self.fasta.write_text(f">{self.header}\nMAAQL\n", encoding="utf-8")
        self.lookup_path = self.root / "lookup.tsv"
        self.lookup_path.write_text(
            "Strain_name\tsample_accession\n"
            "JCM 22674\tGCA_001599475\n"
            "Unused\tSAMN00000001\n",
            encoding="utf-8",
        )
        self.lookup = STAGE.load_lookup(
            self.lookup_path, "Strain_name", "sample_accession"
        )

    def tearDown(self) -> None:
        """Remove temporary fixtures."""
        self.temporary.cleanup()

    def config(self, output: Path | None = None) -> dict[str, object]:
        """Return a complete in-memory Stage-05 configuration."""
        return {
            "input": {"fasta": str(self.fasta)},
            "lookup": {
                "table": str(self.lookup_path),
                "strain_column": "Strain_name",
                "accession_column": "sample_accession",
            },
            "output": {"repository": str(output or self.root / "repository")},
            "execution": {"overwrite": False},
            "logging": {"level": "INFO"},
        }

    def test_standard_stage04_header_and_short_ids(self) -> None:
        """Parse the supplied header and shorten protein and gene separately."""
        protein_id, metadata = STAGE.parse_stage04_header(self.header)
        self.assertEqual(protein_id, self.protein_id)
        self.assertEqual(metadata["gene_id"], self.gene_id)
        self.assertEqual(STAGE.short_protein_id(protein_id), "p1832")
        self.assertEqual(STAGE.short_gene_id(metadata["gene_id"]), "g1832")

    def test_fixed_locus_and_strand_mappings(self) -> None:
        """Use Aax/Abx and F/R fixed mappings in final identifiers."""
        records, _ = STAGE.prepare_records(
            self.fasta, self.lookup, self.root / "repository"
        )
        self.assertEqual(
            records[0].new_id,
            "Abx_HD1_pred_augustus_g1832_p1832_"
            "ScJCM22674_R_GCA_001599475",
        )
        aa = self.root / "aa.faa"
        aa.write_text(
            f">{self.header.replace('locus=mat_Ab', 'locus=mat_Aa').replace('strand=-', 'strand=+')}\nMAAQL\n",
            encoding="utf-8",
        )
        records, _ = STAGE.prepare_records(
            aa, self.lookup, self.root / "repository"
        )
        self.assertTrue(records[0].new_id.startswith("Aax_"))
        self.assertIn("_F_GCA_001599475", records[0].new_id)

    def test_cleanup_instance_suffix_and_inferred_locus_are_used(self) -> None:
        """Qualify strain by ti/ai and route by query-inferred sublocus."""
        fasta = self.root / "cleaned.faa"
        fasta.write_text(
            f">{self.header} inferred_sublocus=mat_Aa "
            "instance_id=GCA_001599475_ti2 instance_type=true "
            "instance_status=complete\nMAAQL\n",
            encoding="utf-8",
        )
        records, _ = STAGE.prepare_records(
            fasta, self.lookup, self.root / "repository"
        )
        self.assertTrue(records[0].new_id.startswith("Aax_"))
        self.assertIn("_ScJCM22674ti2_R_GCA_001599475", records[0].new_id)
        self.assertNotIn("ScJCM22674_ti2", records[0].new_id)
        self.assertEqual(records[0].report["instance_type"], "true")
        self.assertEqual(records[0].report["base_strain"], "ScJCM22674")
        self.assertEqual(records[0].report["instance_suffix"], "ti2")
        self.assertEqual(records[0].report["final_strain"], "ScJCM22674ti2")

    def test_direct_strain_instance_suffix_is_preserved(self) -> None:
        """Accept ScBN26ai2 as an already instance-qualified strain token."""
        fasta = self.root / "qualified.faa"
        fasta.write_text(
            f">{self.header.replace('sample=GCA_001599475', 'sample=ScBN26ai2')}\nMAAQL\n",
            encoding="utf-8",
        )
        records, _ = STAGE.prepare_records(fasta, self.lookup, self.root / "repository")
        self.assertIn("_ScBN26ai2_R", records[0].new_id)
        self.assertNotIn("ScScBN26", records[0].new_id)

    def test_strain_normalization_removes_not_replaces_whitespace(self) -> None:
        """Delete strain whitespace and avoid duplicate Sc prefixes."""
        cases = {
            "JCM 22674": "ScJCM22674",
            " CBS 301.32 ": "ScCBS301.32",
            "France, n3": "ScFrance_n3",
            "Schizophyllum commune_A": "Schizophyllumcommune_A",
            "ScTJ1441": "ScTJ1441",
            "ScAKM3": "ScAKM3",
            "MG53": "ScMG53",
            "NL-1724": "ScNL-1724",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                normalized = STAGE.normalize_strain(raw)
                self.assertEqual(normalized, expected)
                self.assertNotIn("_22674", normalized)

    def test_lookup_duplicate_unused_and_conflict_handling(self) -> None:
        """Deduplicate exact rows, allow unused accessions, and reject conflicts."""
        duplicate = self.root / "duplicate.tsv"
        duplicate.write_text(
            "Strain_name\tsample_accession\n"
            "JCM 22674\tGCA_001599475\n"
            "JCM 22674\tGCA_001599475\n"
            "NL-1724\tSAMN99999999\n",
            encoding="utf-8",
        )
        lookup = STAGE.load_lookup(
            duplicate, "Strain_name", "sample_accession"
        )
        self.assertEqual(lookup.rows_loaded, 3)
        self.assertEqual(lookup.identical_duplicate_rows, 1)
        records, summary = STAGE.prepare_records(
            self.fasta, lookup, self.root / "repository"
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(summary.lookup_accessions_unused, 1)

        conflict = self.root / "conflict.tsv"
        conflict.write_text(
            "Strain_name\tsample_accession\n"
            "A\tGCA_1\nB\tGCA_1\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(STAGE.RenameStageError, "Conflicting lookup"):
            STAGE.load_lookup(conflict, "Strain_name", "sample_accession")

    def test_supplied_strain_omits_duplicate_sample_component(self) -> None:
        """Accept ScBN26 directly and do not fabricate a trailing accession."""
        fasta = self.root / "strain.faa"
        fasta.write_text(
            f">{self.header.replace('sample=GCA_001599475', 'sample=ScBN26')}\nMAAQL\n",
            encoding="utf-8",
        )
        records, summary = STAGE.prepare_records(
            fasta, self.lookup, self.root / "repository"
        )
        self.assertEqual(records[0].report["lookup_status"], "supplied_strain_name")
        self.assertTrue(records[0].new_id.endswith("_ScBN26_R"))
        self.assertFalse(records[0].new_id.endswith("_ScBN26_R_ScBN26"))
        self.assertEqual(summary.records_using_supplied_strain_name, 1)

    def test_unmapped_accession_is_warned_and_preserved(self) -> None:
        """Use an explicit accession fallback instead of aborting or guessing."""
        fasta = self.root / "unmapped.faa"
        fasta.write_text(
            f">{self.header.replace('GCA_001599475', 'SAMD00001234')}\nMAAQL\n",
            encoding="utf-8",
        )
        records, summary = STAGE.prepare_records(
            fasta, self.lookup, self.root / "repository"
        )
        record = records[0]
        self.assertEqual(
            record.report["lookup_status"], "unresolved_accession_fallback"
        )
        self.assertEqual(record.report["warning"], "lookup_accession_unresolved")
        self.assertIn("_ScSAMD00001234_R_SAMD00001234", record.new_id)
        self.assertEqual(summary.unresolved_accession_fallback_records, 1)

    def test_routing_report_and_sequence_preservation(self) -> None:
        """Write locus directories, complete report, and unchanged sequences."""
        aa_header = self.header.replace("locus=mat_Ab", "locus=mat_Aa")
        aa_header = aa_header.replace(".protein.1832", ".protein.1833")
        aa_header = aa_header.replace(".gene.1832", ".gene.1833")
        fasta = self.root / "both.faa"
        fasta.write_text(
            f">{aa_header}\nM-X*Q\n>{self.header}\nMAAQL\n",
            encoding="utf-8",
        )
        config = self.config()
        config["input"]["fasta"] = str(fasta)
        summary = STAGE.run(config)
        repository = Path(config["output"]["repository"])
        aa = repository / "matAa/mat_Aa.renamed.faa"
        ab = repository / "matAb/mat_Ab.renamed.faa"
        report = repository / "rename_report.tsv"
        self.assertTrue(aa.is_file())
        self.assertTrue(ab.is_file())
        self.assertTrue(report.is_file())
        self.assertIn("M-X*Q", aa.read_text(encoding="utf-8"))
        self.assertIn("MAAQL", ab.read_text(encoding="utf-8"))
        self.assertEqual(summary.aa_records_written, 1)
        self.assertEqual(summary.ab_records_written, 1)
        with report.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["input_fasta"], str(fasta))

    def test_identical_duplicate_is_reported_once_in_fasta(self) -> None:
        """Deduplicate equal final IDs/sequences while retaining both report rows."""
        fasta = self.root / "duplicate.faa"
        fasta.write_text(
            f">{self.header}\nMAAQL\n>{self.header}\nMAAQL\n",
            encoding="utf-8",
        )
        config = self.config()
        config["input"]["fasta"] = str(fasta)
        summary = STAGE.run(config)
        repository = Path(config["output"]["repository"])
        output = (repository / "matAb/mat_Ab.renamed.faa").read_text()
        self.assertEqual(output.count(">"), 1)
        self.assertEqual(summary.identical_duplicates_skipped, 1)
        report = (repository / "rename_report.tsv").read_text()
        self.assertIn("identical_duplicate_skipped", report)

    def test_same_final_id_different_sequence_is_fatal_before_output(self) -> None:
        """Reject collisions without installing any of the three output files."""
        self.fasta.write_text(
            f">{self.header}\nMAAQL\n>{self.header}\nDIFFERENT\n",
            encoding="utf-8",
        )
        repository = self.root / "repository"
        with self.assertRaisesRegex(STAGE.RenameStageError, "different sequences"):
            STAGE.run(self.config(repository))
        self.assertFalse(repository.exists())

    def test_malformed_ids_and_header_fields_are_fatal(self) -> None:
        """Reject nonstandard identifiers and required metadata errors."""
        with self.assertRaisesRegex(STAGE.RenameStageError, "protein ID"):
            STAGE.short_protein_id("protein1832")
        with self.assertRaisesRegex(STAGE.RenameStageError, "gene ID"):
            STAGE.short_gene_id("gene1832")
        with self.assertRaisesRegex(STAGE.RenameStageError, "missing required"):
            STAGE.parse_stage04_header(self.header.replace(" source=augustus", ""))
        for old, new, expected in (
            ("locus=mat_Ab", "locus=other", "unsupported locus"),
            ("strand=-", "strand=?", "unsupported strand"),
            ("hd_type=HD1", "hd_type=HD3", "unsupported hd_type"),
        ):
            with self.subTest(field=old):
                with self.assertRaisesRegex(STAGE.RenameStageError, expected):
                    STAGE.parse_stage04_header(self.header.replace(old, new))

    def test_yaml_paths_resolve_relative_to_configuration(self) -> None:
        """Load only supported keys and resolve all three configured paths."""
        config_path = self.root / "config/rename.yaml"
        config_path.parent.mkdir()
        config_path.write_text(
            "input:\n  fasta: ../final_HD_all.faa\n"
            "lookup:\n  table: ../lookup.tsv\n"
            "  strain_column: Strain_name\n"
            "  accession_column: sample_accession\n"
            "output:\n  repository: ../export\n"
            "execution:\n  overwrite: false\n"
            "logging:\n  level: INFO\n",
            encoding="utf-8",
        )
        loaded = STAGE.load_config(config_path)
        self.assertEqual(Path(loaded["input"]["fasta"]), self.fasta)
        self.assertEqual(Path(loaded["output"]["repository"]), self.root / "export")

        payload = STAGE.yaml.safe_load(config_path.read_text(encoding="utf-8"))
        payload["biological_filter"] = {"enabled": True}
        invalid = self.root / "config/invalid.yaml"
        invalid.write_text(STAGE.yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(STAGE.RenameStageError, "unknown keys"):
            STAGE.load_config(invalid)


if __name__ == "__main__":
    unittest.main()
