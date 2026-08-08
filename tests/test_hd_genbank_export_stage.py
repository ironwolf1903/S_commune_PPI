"""Tests for the read-only sample-and-locus GenBank curation export stage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from Bio import SeqIO
from Bio.SeqFeature import CompoundLocation

SRC = Path(__file__).parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hd_gene_prediction.common.paths import LAYOUT_VERSION, SCHEMA_VERSION
from hd_gene_prediction.common.provenance import atomic_write_json, sha256_file

MODULE_PATH = SRC / "hd_gene_prediction/05_genbank_export/run_genbank_export.py"
SPEC = importlib.util.spec_from_file_location("genbank_export_stage", MODULE_PATH)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class GenBankExportStageTests(unittest.TestCase):
    """Validate recorded-input conversion without invoking upstream tools."""

    def setUp(self) -> None:
        """Create retained Aa/Ab records plus one skipped Aa record."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "hd_gene_prediction"
        self.root.mkdir()
        self.source = Path(self.temporary.name) / "source.fasta"
        self.sequence_one = "ATG" * 20
        self.sequence_two = "GCA" * 20
        self.sequence_three = "TGC" * 20
        self.source.write_text(
            f">contig1 complete original header\n{self.sequence_one}\n"
            f">contig2 second original header\n{self.sequence_two}\n"
            f">contig3 Ab original header\n{self.sequence_three}\n",
            encoding="utf-8",
        )
        self.units = [
            self._write_contig(
                "record1", "contig1", 1, self.sequence_one, "mat_Aa", True
            ),
            self._write_contig(
                "record2", "contig2", 2, self.sequence_two, "mat_Aa", False
            ),
            self._write_contig(
                "record3", "contig3", 3, self.sequence_three, "mat_Ab", True
            ),
        ]
        summary = self.root / "summaries/contig_summary.tsv"
        summary.parent.mkdir()
        summary.write_text(
            "work_unit_id\tpassing_miniprot_alignment_count\t"
            "gene_candidate_count\taugustus_gene_prediction_count\n"
            "record1\t1\t1\t1\n"
            "record2\t0\t0\t0\n"
            "record3\t1\t1\t1\n",
            encoding="utf-8",
        )
        self.manifest = self.root / "manifests/04_prediction.json"
        self.manifest.parent.mkdir()
        atomic_write_json(
            self.manifest,
            {
                "schema_version": SCHEMA_VERSION,
                "layout_version": LAYOUT_VERSION,
                "pipeline_name": "hd_gene_prediction",
                "stage": "04_prediction",
                "status": "completed",
                "work_unit_count": 3,
                "work_units": self.units,
                "outputs": {
                    "root": str(self.root),
                    "required_files": [
                        {
                            "path": "summaries/contig_summary.tsv",
                            "sha256": sha256_file(summary),
                            "size_bytes": summary.stat().st_size,
                        }
                    ],
                },
            },
        )
        self.config = Path(self.temporary.name) / "export.yaml"
        self.config.write_text(
            "pipeline:\n"
            f"  output_root: {self.root}\n"
            "upstream:\n"
            f"  prediction_manifest: {self.manifest}\n"
            "  verify_hashes: true\n"
            "filtering:\n"
            "  skip_contigs_when_all_counts_zero: true\n"
            "execution:\n"
            "  overwrite: false\n"
            "logging:\n"
            "  level: INFO\n"
            "provenance:\n"
            "  hash_outputs: true\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        """Remove isolated inputs and exports."""
        self.temporary.cleanup()

    def _write_contig(
        self,
        work_unit_id: str,
        source_record: str,
        source_index: int,
        sequence: str,
        locus: str,
        with_evidence: bool,
    ) -> dict[str, object]:
        """Write one compact per-contig manifest and optional stage outputs."""
        relative = Path("samples/sampleA") / locus / work_unit_id
        directory = self.root / relative
        directory.mkdir(parents=True)
        identity = {
            "work_unit_id": work_unit_id,
            "sample": "sampleA",
            "locus": locus,
            "source_fasta": str(self.source),
            "source_record": source_record,
            "source_record_index": source_index,
            "contig_id": source_record,
            "contig_key": work_unit_id,
            "region_type": "full_scaffold",
            "sequence_length": len(sequence),
            "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
        }
        stages = {
            "01_miniprot": {"status": "no_hit", "outputs": {}},
            "02_candidates": {"status": "empty", "outputs": {}},
            "03_hints": {"status": "empty", "outputs": {}},
            "04_prediction": {
                "status": "skipped_no_hints",
                "outputs": {},
                "cached_result": {"predictions": []},
            },
        }
        if with_evidence:
            stages = self._write_evidence_files(
                directory, relative, source_record
            )
        atomic_write_json(
            directory / "contig_manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "layout_version": LAYOUT_VERSION,
                "pipeline_name": "hd_gene_prediction",
                "work_unit": identity,
                "overall_status": "completed" if with_evidence else "skipped",
                "stages": stages,
                "alerts": [],
            },
        )
        return {
            "work_unit_id": work_unit_id,
            "contig_key": work_unit_id,
            "sample": "sampleA",
            "locus": locus,
            "status": "completed" if with_evidence else "skipped_no_hints",
            "contig_manifest": (relative / "contig_manifest.json").as_posix(),
            "error": None,
        }

    def _write_evidence_files(
        self, directory: Path, relative: Path, source_record: str
    ) -> dict[str, dict[str, object]]:
        """Write minimal genuine GFF and TSV evidence for one record."""
        stage01 = directory / "01_miniprot"
        stage02 = directory / "02_candidates"
        stage04 = directory / "04_prediction"
        for path in (stage01, stage02, stage04):
            path.mkdir()
        (stage01 / "miniprot.gff").write_text(
            "##gff-version 3\n"
            f"{source_record}\tminiprot\tmRNA\t4\t24\t80\t+\t.\t"
            "ID=MP1;Target=query1 1 7;Identity=0.8\n"
            f"{source_record}\tminiprot\tCDS\t4\t12\t40\t+\t0\tParent=MP1\n"
            f"{source_record}\tminiprot\tCDS\t19\t24\t40\t+\t0\tParent=MP1\n",
            encoding="utf-8",
        )
        (stage01 / "alignments.tsv").write_text(
            "alignment_id\tquery_id\tquery_coverage\tidentity\talignment_score\t"
            "evidence_score\tfilter_status\traw_attributes\n"
            "aln1\tquery1\t1.0\t0.8\t80\t0.9\tPASS\tID=MP1\n",
            encoding="utf-8",
        )
        (stage02 / "candidates.tsv").write_text(
            "candidate_id\tstart_0based\tend_0based_exclusive\tstrand\t"
            "alignment_count\tquery_ids\n"
            "cand1\t2\t26\t+\t1\tquery1\n",
            encoding="utf-8",
        )
        (stage02 / "neighborhoods.tsv").write_text(
            "neighborhood_id\tcandidate_ids\tselected\tselection_policy\n"
            "nb1\tcand1\ttrue\tleftmost\n",
            encoding="utf-8",
        )
        (stage04 / "augustus.gff3").write_text(
            "##gff-version 3\n"
            f"{source_record}\tAUGUSTUS\tgene\t3\t27\t0.9\t+\t.\tID=g1\n"
            f"{source_record}\tAUGUSTUS\ttranscript\t3\t27\t0.9\t+\t.\t"
            "ID=g1.t1;Parent=g1\n"
            f"{source_record}\tAUGUSTUS\tCDS\t3\t11\t1\t+\t0\t"
            "ID=g1.t1.cds;Parent=g1.t1\n"
            f"{source_record}\tAUGUSTUS\tCDS\t18\t27\t1\t+\t0\t"
            "ID=g1.t1.cds;Parent=g1.t1\n",
            encoding="utf-8",
        )
        def entry(path: Path) -> dict[str, object]:
            return {
                "path": (relative / path.relative_to(directory)).as_posix(),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        return {
            "01_miniprot": {
                "status": "completed",
                "outputs": {
                    "miniprot_gff": entry(stage01 / "miniprot.gff"),
                    "alignments": entry(stage01 / "alignments.tsv"),
                },
            },
            "02_candidates": {
                "status": "completed",
                "outputs": {
                    "candidates": entry(stage02 / "candidates.tsv"),
                    "neighborhoods": entry(stage02 / "neighborhoods.tsv"),
                },
            },
            "03_hints": {"status": "completed", "outputs": {}},
            "04_prediction": {
                "status": "completed",
                "outputs": {"augustus.gff3": entry(stage04 / "augustus.gff3")},
                "cached_result": {
                    "predictions": [
                        {
                            "original_augustus_gene_id": "g1",
                            "original_augustus_transcript_id": "g1.t1",
                            "prediction_id": "pred1",
                            "gene_id": "gene1",
                            "transcript_id": "tx1",
                            "assigned_hd_type": "HD1",
                            "assignment_reason": "HD1_profile_only",
                            "final_status": "final_HD1",
                            "included_in_final_results": True,
                            "association_status": "overlaps_selected_candidate",
                        }
                    ]
                },
            },
        }

    def test_export_preserves_sequences_tracks_and_upstream_files(self) -> None:
        """Write flat, locus-separated files with three annotation tracks."""
        upstream_hashes = {
            path: sha256_file(path)
            for path in self.root.rglob("*")
            if path.is_file()
        }
        arguments = argparse.Namespace(
            overwrite=None, dry_run=False, limit_samples=None
        )
        self.assertEqual(STAGE.run_stage(self.config, arguments), 0)
        output_dir = self.root / "genbank"
        aa_output = output_dir / "sampleA_mat_Aa.gbk"
        ab_output = output_dir / "sampleA_mat_Ab.gbk"
        with aa_output.open(encoding="utf-8") as handle:
            records = list(SeqIO.parse(handle, "genbank"))
        with ab_output.open(encoding="utf-8") as handle:
            ab_records = list(SeqIO.parse(handle, "genbank"))
        self.assertEqual([record.id for record in records], ["contig1"])
        self.assertEqual([record.id for record in ab_records], ["contig3"])
        self.assertEqual(str(records[0].seq), self.sequence_one)
        self.assertEqual(str(ab_records[0].seq), self.sequence_three)
        self.assertIn("locus=mat_Aa", records[0].annotations["comment"])
        self.assertIn("locus=mat_Ab", ab_records[0].annotations["comment"])
        self.assertEqual(list(output_dir.glob("*/*.gbk")), [])
        tracks = [
            feature.qualifiers.get("track", [None])[0]
            for feature in records[0].features
        ]
        self.assertIn("AUGUSTUS", tracks)
        self.assertIn("MINIPROT_HIT", tracks)
        self.assertIn("MINIPROT_CANDIDATE", tracks)
        augustus_cds = next(
            feature for feature in records[0].features
            if feature.type == "CDS" and feature.qualifiers["track"] == ["AUGUSTUS"]
        )
        self.assertIsInstance(augustus_cds.location, CompoundLocation)
        augustus_gene = next(
            feature for feature in records[0].features
            if feature.type == "gene" and feature.qualifiers["track"] == ["AUGUSTUS"]
        )
        self.assertEqual(augustus_gene.qualifiers["assigned_hd_type"], ["HD1"])
        self.assertEqual(augustus_gene.qualifiers["final_status"], ["final_HD1"])
        candidate = next(
            feature for feature in records[0].features
            if feature.type == "gene_candidate"
        )
        self.assertEqual(candidate.qualifiers["selected"], ["true"])
        self.assertEqual(candidate.qualifiers["neighborhood_ids"], ["nb1"])
        with (output_dir / "genbank_index.tsv").open(
            encoding="utf-8", newline=""
        ) as handle:
            index = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(
            [(row["sample"], row["locus"]) for row in index],
            [("sampleA", "mat_Aa"), ("sampleA", "mat_Ab")],
        )
        self.assertEqual(index[0]["genbank_file"], "genbank/sampleA_mat_Aa.gbk")
        self.assertEqual(index[0]["contig_count"], "1")
        self.assertEqual(index[0]["skipped_contig_count"], "1")
        self.assertEqual(index[1]["skipped_contig_count"], "0")
        for path, digest in upstream_hashes.items():
            self.assertEqual(sha256_file(path), digest)

    def test_filter_can_be_disabled(self) -> None:
        """Retain all summary rows when all-zero filtering is disabled."""
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        units, skipped, _ = STAGE.load_export_units(
            manifest, self.manifest, skip_all_zero=False
        )
        self.assertEqual(
            [unit.work_unit_id for unit in units],
            ["record1", "record2", "record3"],
        )
        self.assertEqual(skipped, [])

    def test_malformed_gff_coordinates_are_rejected(self) -> None:
        """Reject GFF coordinates outside the complete original sequence."""
        path = Path(self.temporary.name) / "bad.gff3"
        path.write_text(
            "contig1\ttest\tgene\t1\t100\t.\t+\t.\tID=x\n",
            encoding="utf-8",
        )
        with self.assertRaises(STAGE.GenBankExportError):
            STAGE.parse_gff(path, "contig1", 60)


if __name__ == "__main__":
    unittest.main()
