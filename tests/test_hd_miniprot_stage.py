"""Unit tests for the modular, independently runnable miniprot stage."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

REPOSITORY = Path(__file__).parents[1]
SRC = REPOSITORY / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hd_gene_prediction.common.config import load_config
from hd_gene_prediction.common.fasta import parse_fasta_records, write_single_fasta
from hd_gene_prediction.common.models import MiniprotAlignment, WorkUnit, WorkUnitResult
from hd_gene_prediction.common.provenance import (
    ManifestValidationError,
    atomic_write_json,
    sha256_file,
    validate_upstream_manifest,
)

MODULE_PATH = SRC / "hd_gene_prediction/01_miniprot/run_miniprot.py"
SPEC = importlib.util.spec_from_file_location("hd_miniprot_stage", MODULE_PATH)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class MiniprotStageTests(unittest.TestCase):
    """Test record parsing, filtering, manifests, and safe resume behavior."""

    def setUp(self) -> None:
        """Create an isolated temporary test directory."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        """Remove the isolated temporary directory."""
        self.temporary.cleanup()

    def make_unit(self) -> WorkUnit:
        """Create a representative record and work unit.

        Returns:
            Test work unit with a writable raw directory.
        """
        fasta = self.root / "regions.fasta"
        fasta.write_text(
            ">ctg sample=S locus=mat_Aa type=full_scaffold strand=+\nAAAA\n",
            encoding="utf-8",
        )
        record = parse_fasta_records(fasta)[0]
        pipeline_root = self.root / "hd_gene_prediction"
        work_dir = STAGE.PipelinePaths(pipeline_root).contig(
            record.sample, record.locus, record.record_key
        ).miniprot_dir
        return WorkUnit(
            record.record_key, record, work_dir, work_dir / ".input_record.fasta"
        )

    def test_multirecord_parsing_metadata_and_deterministic_keys(self) -> None:
        """Parse every record and keep strand/type metadata record-local."""
        fasta = self.root / "multi.fasta"
        fasta.write_text(
            ">same sample=S locus=mat_Aa type=full_scaffold strand=+\nAAAA\n"
            ">same sample=S locus=mat_Ab clipped strand=-\nCCCC\n",
            encoding="utf-8",
        )
        first = parse_fasta_records(fasta)
        second = parse_fasta_records(fasta)
        self.assertEqual(len(first), 2)
        self.assertEqual([item.region_type for item in first], ["full_scaffold", "clipped"])
        self.assertEqual([item.strand for item in first], ["+", "-"])
        self.assertNotEqual(first[0].record_key, first[1].record_key)
        self.assertEqual(
            [item.record_key for item in first],
            [item.record_key for item in second],
        )

    def test_no_hit_output_is_valid(self) -> None:
        """Treat successful GFF output without transcripts as zero alignments."""
        unit = self.make_unit()
        output = unit.work_dir / "miniprot.gff3"
        output.parent.mkdir(parents=True)
        output.write_text("##gff-version 3\n", encoding="utf-8")
        self.assertEqual(STAGE.parse_miniprot_output(output, unit), [])

    def test_mocked_no_hit_work_unit_completes(self) -> None:
        """Complete all no-hit work-unit outputs without requiring miniprot."""
        unit = self.make_unit()
        query = self.root / "query.faa"
        query.write_text(">q\nAAAA\n", encoding="utf-8")
        config = {
            "miniprot": {
                "threads": 1,
                "splice_model": 1,
                "maximum_intron_bp": 1000,
                "maximum_secondary_alignments": 50,
                "maximum_output_alignments": 50,
                "minimum_relative_score": 0.8,
                "minimum_query_coverage_for_output": 0.2,
                "frameshift_stop_penalty": 23,
                "extra_args": [],
            },
            "alignment_filter": {
                "minimum_identity": 0.25,
                "minimum_query_coverage": 0.2,
                "minimum_aligned_query_aa": 50,
                "maximum_frameshifts": 2,
                "maximum_stop_codons": 0,
                "maximum_intron_bp": 1000,
            },
            "provenance": {"hash_outputs": True},
        }

        def fake_command(command, stdout_path, stderr_path, cwd=None):
            """Write deterministic fake command outputs."""
            del cwd
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            stdout_path.write_text(
                "##gff-version 3\n" if "--gff" in command else "",
                encoding="utf-8",
            )
            stderr_path.write_text("", encoding="utf-8")

        with patch.object(STAGE, "run_subprocess", side_effect=fake_command):
            result = STAGE.process_work_unit(
                unit,
                Path("/mock/miniprot"),
                query,
                {str(query): sha256_file(query)},
                config,
                self.root / "hd_gene_prediction",
            )
        self.assertEqual(result.status, "no_hit")
        self.assertEqual(result.error, None)
        self.assertTrue((unit.work_dir / "miniprot.gff").is_file())
        self.assertTrue((unit.work_dir / "miniprot.log").is_file())
        self.assertFalse((unit.work_dir / "alignments.tsv").exists())
        self.assertTrue((unit.work_dir.parent / "contig_manifest.json").is_file())
        self.assertFalse((self.root / "hd_gene_prediction/status").exists())

    def test_parsing_one_passing_alignment(self) -> None:
        """Parse Target coordinates, PAF metrics, and a passing transcript."""
        unit = self.make_unit()
        output = unit.work_dir / "miniprot.gff3"
        output.parent.mkdir(parents=True)
        output.write_text(
            "##gff-version 3\n"
            "##PAF\tq1\t100\t0\t100\t+\tctg\t1000\t99\t300\t90\t100\t60"
            "\tAS:i:120\tfs:i:0\tst:i:0\n"
            "ctg\tminiprot\tmRNA\t100\t300\t.\t+\t.\tID=m1;Target=q1 1 100;"
            "Identity=90%;Frameshift=0;StopCodon=0\n"
            "ctg\tminiprot\tCDS\t100\t300\t.\t+\t0\tParent=m1\n",
            encoding="utf-8",
        )
        alignments = STAGE.parse_miniprot_output(output, unit)
        STAGE.calculate_evidence_scores(
            alignments,
            STAGE.DEFAULT_CONFIG["alignment_evidence_score"],
        )
        STAGE.apply_filters(
            alignments,
            {
                "minimum_identity": 0.25,
                "minimum_query_coverage": 0.2,
                "minimum_aligned_query_aa": 50,
                "maximum_frameshifts": 2,
                "maximum_stop_codons": 0,
                "maximum_intron_bp": 1000,
            },
        )
        self.assertEqual(len(alignments), 1)
        self.assertEqual(alignments[0].query_coverage, 1.0)
        self.assertEqual(alignments[0].matches, 90)
        self.assertIsNone(alignments[0].mismatches)
        self.assertEqual(alignments[0].filter_status, "PASS")
        self.assertTrue(0.0 <= alignments[0].evidence_score <= 1.0)

    def test_rejected_alignment_preserves_multiple_reasons(self) -> None:
        """Retain every independently failing filter reason."""
        alignment = MiniprotAlignment(
            alignment_id="a",
            work_unit_id="u",
            sample="S",
            locus="mat_Aa",
            source_fasta=self.root / "x.fa",
            source_record="ctg",
            scaffold="ctg",
            query_id="q",
            target_start=1,
            target_end=10,
            strand="+",
            query_start=0,
            query_end=10,
            query_length=100,
            aligned_query_aa=10,
            matches=5,
            mismatches=None,
            identity=0.05,
            query_coverage=0.1,
            alignment_score=0.05,
            mapping_quality=10,
            frameshifts=3,
            stop_codons=4,
            intron_count=1,
            maximum_intron_bp=5000,
            raw_attributes="",
            raw_line="",
            cds_intervals=((1, 10),),
        )
        result = STAGE.filter_alignment(
            alignment,
            {
                "minimum_identity": 0.25,
                "minimum_query_coverage": 0.2,
                "minimum_aligned_query_aa": 50,
                "maximum_frameshifts": 2,
                "maximum_stop_codons": 0,
                "maximum_intron_bp": 1000,
            },
        )
        self.assertEqual(result.filter_status, "REJECT")
        self.assertGreaterEqual(len(result.rejection_reasons), 6)

    def test_atomic_manifest_write_and_validation(self) -> None:
        """Atomically write and validate an authoritative upstream manifest."""
        stage = self.root
        output = stage / "tables/all.tsv"
        output.parent.mkdir(parents=True)
        output.write_text("header\n", encoding="utf-8")
        manifest_path = stage / "manifests/01_miniprot.json"
        payload = {
            "schema_version": "2.0",
            "layout_version": "sample_centric_v1",
            "stage": "01_miniprot",
            "status": "completed",
            "outputs": {"required_files": [{
                "path": "tables/all.tsv",
                "sha256": sha256_file(output),
                "size_bytes": output.stat().st_size,
            }]},
            "work_units": [],
        }
        atomic_write_json(manifest_path, payload)
        validated = validate_upstream_manifest(manifest_path, "01_miniprot")
        self.assertEqual(validated["status"], "completed")
        output.write_text("changed\n", encoding="utf-8")
        with self.assertRaises(ManifestValidationError):
            validate_upstream_manifest(manifest_path, "01_miniprot")

    def test_resume_invalidates_after_input_hash_change(self) -> None:
        """Reject resume when the generated single-record FASTA changes."""
        unit = self.make_unit()
        paths = STAGE.work_unit_paths(unit)
        for key in ("gff", "stderr"):
            paths[key].parent.mkdir(parents=True, exist_ok=True)
            paths[key].write_text("", encoding="utf-8")
        config = {
            "miniprot": {"threads": 1},
            "alignment_filter": {"minimum_identity": 0.25},
            "provenance": {"hash_outputs": True},
        }
        query_hashes = {"query.faa": "abc"}
        result = WorkUnitResult(unit, "no_hit")
        pipeline_root = self.root / "hd_gene_prediction"
        status = unit.work_dir.parent / "contig_manifest.json"
        STAGE.write_unit_status(
            unit, result, pipeline_root, status, query_hashes,
            STAGE.relevant_config_hash(config), True,
        )
        self.assertTrue(STAGE.resume_status_valid(
            unit, status, query_hashes, STAGE.relevant_config_hash(config), True
        ))
        unit.record.source_fasta.write_text(
            ">ctg sample=S locus=mat_Aa type=full_scaffold strand=+\nTTTT\n",
            encoding="utf-8",
        )
        changed_record = parse_fasta_records(unit.record.source_fasta)[0]
        changed = WorkUnit(
            unit.work_unit_id, changed_record, unit.work_dir, unit.input_record_fasta
        )
        self.assertFalse(STAGE.resume_status_valid(
            changed, status, query_hashes, STAGE.relevant_config_hash(config), True
        ))

    def test_yaml_paths_resolve_relative_to_source(self) -> None:
        """Resolve output and query paths relative to the YAML directory."""
        config_dir = self.root / "configs"
        data_dir = self.root / "data"
        config_dir.mkdir()
        data_dir.mkdir()
        query = data_dir / "query.faa"
        query.write_text(">q\nAAAA\n", encoding="utf-8")
        config_path = config_dir / "miniprot.yaml"
        config_path.write_text(
            yaml.safe_dump({
                "inputs": {
                    "fasta_globs": ["../data/*.fasta"],
                    "query_fastas": ["../data/query.faa"],
                },
                "pipeline": {"output_root": "../results/hd_gene_prediction"},
            }),
            encoding="utf-8",
        )
        config = load_config(config_path)
        self.assertEqual(Path(config["inputs"]["query_fastas"][0]), query.resolve())
        self.assertEqual(
            Path(config["pipeline"]["output_root"]),
            (self.root / "results/hd_gene_prediction").resolve(),
        )


if __name__ == "__main__":
    unittest.main()
