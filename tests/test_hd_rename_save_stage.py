"""Focused tests for the Stage-05 final rename/export contract."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

SRC = Path(__file__).parents[1] / "scripts"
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
            "inferred_sublocus=mat_Ab", "original_sublocus=mat_Ab",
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
        self.candidates_manifest = self.root / "manifests/02_candidates.json"
        self.candidates_manifest.parent.mkdir()
        self.candidates_manifest.write_text(json.dumps({
            "stage": "02_candidates", "status": "completed", "work_units": [],
        }), encoding="utf-8")

    def tearDown(self) -> None:
        """Remove temporary fixtures."""
        self.temporary.cleanup()

    def config(self, output: Path | None = None) -> dict[str, object]:
        """Return a complete in-memory Stage-05 configuration."""
        return {
            "input": {
                "fasta": str(self.fasta),
                "candidates_manifest": str(self.candidates_manifest),
            },
            "lookup": {
                "table": str(self.lookup_path),
                "strain_column": "Strain_name",
                "accession_column": "sample_accession",
            },
            "output": {"repository": str(output or self.root / "repository")},
            "execution": {"overwrite": False},
            "logging": {"level": "INFO"},
        }

    def protein(
        self, number: int, locus: str, contig: str, candidate_id: str,
        hd_type: str, sample: str = "GCA_001599475", strand: str = "+",
    ) -> object:
        """Create one final Stage-04 protein fixture with standardized metadata."""
        prefix = f"{contig}__r000001__hash"
        return STAGE.Stage04Protein(
            f"{prefix}.aug.protein.{number}", "", f"MSEQ{number}", {
                "source": "augustus", "sample": sample, "locus": locus,
                "original_sublocus": locus, "inferred_sublocus": locus,
                "reassigned": "false", "contig": contig,
                "work_unit_id": prefix, "record_key": prefix,
                "hd_type": hd_type, "strand": strand,
                "gene_id": f"{prefix}.aug.gene.{number}",
                "candidate_ids": candidate_id, "neighborhood_ids": ".",
            },
        )

    def candidate(
        self, identifier: str, sample: str, locus: str, contig: str,
        neighborhood: str, start: int,
    ) -> object:
        """Create one selected Stage-02 candidate-provenance fixture."""
        return STAGE.CandidateProvenance(
            identifier, sample, locus, contig, f"record_{identifier}",
            start, start + 100, neighborhood,
        )

    def write_proteins(self, path: Path, proteins: list[object]) -> None:
        """Serialize Stage04Protein fixtures as standardized FASTA records."""
        lines = []
        for protein in proteins:
            metadata = " ".join(
                f"{key}={value}" for key, value in protein.metadata.items()
            )
            lines.extend((f">{protein.protein_id} {metadata}", protein.sequence))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_standard_stage04_header_and_short_ids(self) -> None:
        """Parse the supplied header and shorten protein and gene separately."""
        protein_id, metadata = STAGE.parse_stage04_header(self.header)
        self.assertEqual(protein_id, self.protein_id)
        self.assertEqual(metadata["gene_id"], self.gene_id)
        self.assertEqual(STAGE.short_protein_id(protein_id), "p1832")
        self.assertEqual(STAGE.short_gene_id(metadata["gene_id"]), "g1832")

    def test_hd1_hd2_siblings_do_not_make_a_simple_sample_complex(self) -> None:
        """Count selected neighborhoods rather than four final proteins."""
        sample = "GCA_001599475"
        proteins = [
            self.protein(1, "mat_Aa", "NODE_11", "aa1", "HD1"),
            self.protein(2, "mat_Aa", "NODE_11", "aa2", "HD2"),
            self.protein(3, "mat_Ab", "NODE_11", "ab1", "HD1"),
            self.protein(4, "mat_Ab", "NODE_11", "ab2", "HD2"),
        ]
        candidates = {
            "aa1": self.candidate("aa1", sample, "mat_Aa", "NODE_11", "aa_nbhd", 100),
            "aa2": self.candidate("aa2", sample, "mat_Aa", "NODE_11", "aa_nbhd", 300),
            "ab1": self.candidate("ab1", sample, "mat_Ab", "NODE_11", "ab_nbhd", 500),
            "ab2": self.candidate("ab2", sample, "mat_Ab", "NODE_11", "ab_nbhd", 700),
        }
        groups = STAGE.build_genomic_instances(proteins, candidates)
        STAGE.assign_instance_labels(groups)
        self.assertEqual(len(groups), 2)
        self.assertEqual(
            {(group.n_aa_instances, group.n_ab_instances) for group in groups},
            {(1, 1)},
        )
        self.assertTrue(all(not group.sample_is_complex for group in groups))
        self.assertTrue(all(group.instance_label == "" for group in groups))
        self.assertEqual(sorted(len(group.proteins) for group in groups), [2, 2])

    def test_dot_header_neighborhood_is_recovered_from_stage02_manifest(self) -> None:
        """Join candidate IDs to the selected upstream neighborhood when header is '.'."""
        stage_dir = self.root / "samples/S/mat_Aa/unit/02_candidates"
        stage_dir.mkdir(parents=True)
        candidates_path = stage_dir / "candidates.tsv"
        candidates_path.write_text(
            "candidate_id\tsample\tinferred_sublocus\tscaffold\trecord_key\t"
            "start_0based\tend_0based_exclusive\n"
            "cand.003\tS\tmat_Aa\tNODE_11_length_1000_cov_5\trecord\t100\t200\n",
            encoding="utf-8",
        )
        neighborhoods_path = stage_dir / "neighborhoods.tsv"
        neighborhoods_path.write_text(
            "neighborhood_id\tcandidate_ids\tselected\n"
            "nbhd.001\tcand.003\ttrue\n",
            encoding="utf-8",
        )
        contig_manifest = self.root / "samples/S/mat_Aa/unit/contig_manifest.json"
        contig_manifest.write_text(json.dumps({
            "stages": {"02_candidates": {
                "status": "completed",
                "outputs": {
                    "candidates": {"path": str(candidates_path.relative_to(self.root))},
                    "neighborhoods": {"path": str(neighborhoods_path.relative_to(self.root))},
                },
            }},
        }), encoding="utf-8")
        self.candidates_manifest.write_text(json.dumps({
            "stage": "02_candidates", "status": "completed",
            "work_units": [{
                "work_unit_id": "unit",
                "contig_manifest": str(contig_manifest.relative_to(self.root)),
            }],
        }), encoding="utf-8")
        loaded = STAGE.load_candidate_provenance(self.candidates_manifest)
        self.assertEqual(loaded["cand.003"].neighborhood_id, "nbhd.001")

    def test_node_complex_case_assigns_one_true_pair_and_ai_singleton(self) -> None:
        """Propagate ti1/ai2 at genomic-group level in the required NODE case."""
        sample = "SAMN19768580"
        node11 = "NODE_11_length_418207_cov_37.987822"
        node63 = "NODE_63_length_175677_cov_37.938986"
        proteins = [
            self.protein(1, "mat_Aa", node11, "aa11a", "HD1", sample),
            self.protein(2, "mat_Aa", node11, "aa11b", "HD2", sample),
            self.protein(3, "mat_Aa", node63, "aa63", "HD1", sample),
            self.protein(4, "mat_Ab", node11, "ab11a", "HD1", sample),
            self.protein(5, "mat_Ab", node11, "ab11b", "HD2", sample),
        ]
        candidates = {
            key: self.candidate(key, sample, locus, contig, neighborhood, start)
            for key, locus, contig, neighborhood, start in (
                ("aa11a", "mat_Aa", node11, "aa11", 100),
                ("aa11b", "mat_Aa", node11, "aa11", 300),
                ("aa63", "mat_Aa", node63, "aa63", 100),
                ("ab11a", "mat_Ab", node11, "ab11", 600),
                ("ab11b", "mat_Ab", node11, "ab11", 800),
            )
        }
        groups = STAGE.build_genomic_instances(proteins, candidates)
        STAGE.assign_instance_labels(groups)
        by_key = {
            (group.inferred_sublocus, group.canonical_contig): group
            for group in groups
        }
        self.assertEqual(by_key[("mat_Aa", node11)].instance_label, "ti1")
        self.assertEqual(by_key[("mat_Ab", node11)].instance_label, "ti1")
        self.assertEqual(by_key[("mat_Aa", node63)].instance_label, "ai2")
        self.assertEqual(len(by_key[("mat_Aa", node11)].proteins), 2)
        self.assertEqual(len(by_key[("mat_Ab", node11)].proteins), 2)

        fasta = self.root / "complex.faa"
        self.write_proteins(fasta, proteins)
        renamed, _, _ = STAGE.prepare_records(
            fasta, self.lookup, self.root / "repository", candidates
        )
        by_old = {item.report["old_protein_id"]: item for item in renamed}
        for protein in proteins:
            expected = "ai2" if protein.metadata["contig"] == node63 else "ti1"
            self.assertEqual(
                by_old[protein.protein_id].report["instance_label"], expected
            )
            self.assertIn(
                f"ScSAMN19768580{expected}", by_old[protein.protein_id].new_id
            )
            self.assertRegex(
                by_old[protein.protein_id].new_id,
                r"_[FR]_SAMN19768580$",
            )

    def test_canonical_contig_fallback_preserves_internal_underscores(self) -> None:
        """Strip only anchored work-unit and clipped-region suffixes."""
        self.assertEqual(
            STAGE.canonical_contig_id(
                None, "BCGZ01000002.1__r000001__5c255b2b64ac"
            ),
            "BCGZ01000002.1",
        )
        self.assertEqual(
            STAGE.canonical_contig_id(
                None,
                "BCGZ01000002.1_1092960-1728741__r000001__81e78a94bafb",
            ),
            "BCGZ01000002.1",
        )
        node = "NODE_11_length_418207_cov_37.987822"
        self.assertEqual(
            STAGE.canonical_contig_id(
                None, f"{node}__r000001__76e3217ec0f9"
            ),
            node,
        )

    def test_distinct_neighborhoods_on_one_contig_remain_distinct_instances(self) -> None:
        """Do not collapse two Aa regions merely because contig IDs match."""
        sample = "SAMN19768580"
        contig = "NODE_11_length_418207_cov_37.987822"
        proteins = [
            self.protein(1, "mat_Aa", contig, "aa1", "HD1", sample),
            self.protein(2, "mat_Aa", contig, "aa1b", "HD2", sample),
            self.protein(3, "mat_Aa", contig, "aa2", "HD1", sample),
        ]
        candidates = {
            "aa1": self.candidate("aa1", sample, "mat_Aa", contig, "near", 100),
            "aa1b": self.candidate("aa1b", sample, "mat_Aa", contig, "near", 200),
            "aa2": self.candidate("aa2", sample, "mat_Aa", contig, "far", 900000),
        }
        groups = STAGE.build_genomic_instances(proteins, candidates)
        STAGE.assign_instance_labels(groups)
        self.assertEqual(len(groups), 2)
        self.assertEqual(sorted(len(group.proteins) for group in groups), [1, 2])
        self.assertTrue(all(group.n_aa_instances == 2 for group in groups))
        self.assertTrue(all(group.sample_is_complex for group in groups))

    def test_multiple_same_contig_neighborhoods_pair_by_local_position(self) -> None:
        """Resolve two unambiguous mutual-nearest Aa/Ab pairs on one contig."""
        sample = "SAMN19768580"
        contig = "NODE_11_length_418207_cov_37.987822"
        specifications = (
            ("aa1", "mat_Aa", "aa_near", 100000),
            ("ab1", "mat_Ab", "ab_near", 120000),
            ("aa2", "mat_Aa", "aa_far", 900000),
            ("ab2", "mat_Ab", "ab_far", 930000),
        )
        proteins = [
            self.protein(index, locus, contig, identifier, "HD1", sample)
            for index, (identifier, locus, _, _) in enumerate(specifications, 1)
        ]
        candidates = {
            identifier: self.candidate(
                identifier, sample, locus, contig, neighborhood, start
            )
            for identifier, locus, neighborhood, start in specifications
        }
        groups = STAGE.build_genomic_instances(proteins, candidates)
        STAGE.assign_instance_labels(groups)
        by_neighborhood = {group.neighborhood_id: group for group in groups}
        self.assertEqual(by_neighborhood["aa_near"].instance_label, "ti1")
        self.assertEqual(by_neighborhood["ab_near"].instance_label, "ti1")
        self.assertEqual(by_neighborhood["aa_far"].instance_label, "ti2")
        self.assertEqual(by_neighborhood["ab_far"].instance_label, "ti2")
        self.assertTrue(all(
            group.pairing_basis == "same_contig_neighborhood_pair"
            for group in groups
        ))

    def test_reassigned_node_header_uses_inferred_ab_and_forward_strand(self) -> None:
        """Honor the exact reassigned NODE header fixture from the prompt."""
        header = (
            "NODE_11_length_418207_cov_37.987822__r000001__76e3217ec0f9.aug.protein.290 "
            "source=augustus sample=SAMN19768580 locus=mat_Ab "
            "original_sublocus=mat_Aa inferred_sublocus=mat_Ab reassigned=true "
            "contig=NODE_11_length_418207_cov_37.987822 "
            "work_unit_id=NODE_11_length_418207_cov_37.987822__r000001__76e3217ec0f9 "
            "hd_type=HD2 strand=+ "
            "gene_id=NODE_11_length_418207_cov_37.987822__r000001__76e3217ec0f9.aug.gene.290 "
            "transcript_id=NODE_11_length_418207_cov_37.987822__r000001__76e3217ec0f9.aug.tx.290 "
            "record_key=NODE_11_length_418207_cov_37.987822__r000001__76e3217ec0f9 "
            "candidate_ids=NODE_11_length_418207_cov_37.987822__r000001__76e3217ec0f9.cand.002 "
            "neighborhood_ids=."
        )
        _, metadata = STAGE.parse_stage04_header(header)
        self.assertEqual(metadata["inferred_sublocus"], "mat_Ab")
        self.assertEqual(
            STAGE.canonical_contig_id(metadata["contig"]),
            "NODE_11_length_418207_cov_37.987822",
        )
        self.assertEqual(metadata["hd_type"], "HD2")
        self.assertEqual({"+": "F", "-": "R"}[metadata["strand"]], "F")
        fasta = self.root / "reassigned.faa"
        fasta.write_text(f">{header}\nMSEQ\n", encoding="utf-8")
        records, _, _ = STAGE.prepare_records(
            fasta, self.lookup, self.root / "repository"
        )
        self.assertTrue(records[0].new_id.startswith("Abx_HD2_"))
        self.assertIn("_F_SAMN19768580", records[0].new_id)

    def test_fixed_locus_and_strand_mappings(self) -> None:
        """Use Aax/Abx and F/R fixed mappings in final identifiers."""
        records, _, _ = STAGE.prepare_records(
            self.fasta, self.lookup, self.root / "repository"
        )
        self.assertEqual(
            records[0].new_id,
            "Abx_HD1_pred_augustus_g1832_p1832_"
            "ScJCM22674_R_GCA_001599475",
        )
        aa = self.root / "aa.faa"
        aa_header = self.header.replace("locus=mat_Ab", "locus=mat_Aa")
        aa_header = aa_header.replace(
            "inferred_sublocus=mat_Ab", "inferred_sublocus=mat_Aa"
        )
        aa_header = aa_header.replace("strand=-", "strand=+")
        aa.write_text(
            f">{aa_header}\nMAAQL\n",
            encoding="utf-8",
        )
        records, _, _ = STAGE.prepare_records(
            aa, self.lookup, self.root / "repository"
        )
        self.assertTrue(records[0].new_id.startswith("Aax_"))
        self.assertIn("_F_GCA_001599475", records[0].new_id)

    def test_inferred_locus_is_used_and_legacy_metadata_is_ignored(self) -> None:
        """Route by inferred sublocus without reconstructing instances."""
        fasta = self.root / "cleaned.faa"
        fasta.write_text(
            f">{self.header.replace('inferred_sublocus=mat_Ab', 'inferred_sublocus=mat_Aa')} "
            "legacy_instance=2\nMAAQL\n",
            encoding="utf-8",
        )
        records, _, _ = STAGE.prepare_records(
            fasta, self.lookup, self.root / "repository"
        )
        self.assertTrue(records[0].new_id.startswith("Aax_"))
        self.assertIn("_ScJCM22674_R_GCA_001599475", records[0].new_id)
        self.assertNotIn("legacy_instance", records[0].report)
        self.assertEqual(records[0].report["strain_normalized"], "ScJCM22674")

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
        records, summary, _ = STAGE.prepare_records(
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
        records, summary, _ = STAGE.prepare_records(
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
        records, summary, _ = STAGE.prepare_records(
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
        aa_header = aa_header.replace(
            "inferred_sublocus=mat_Ab", "inferred_sublocus=mat_Aa"
        )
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
        instances = repository / "instance_assignments.tsv"
        self.assertTrue(aa.is_file())
        self.assertTrue(ab.is_file())
        self.assertTrue(report.is_file())
        self.assertTrue(instances.is_file())
        self.assertIn("M-X*Q", aa.read_text(encoding="utf-8"))
        self.assertIn("MAAQL", ab.read_text(encoding="utf-8"))
        self.assertEqual(summary.aa_records_written, 1)
        self.assertEqual(summary.ab_records_written, 1)
        with report.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["input_fasta"], str(fasta))

    def test_stage05_writes_shared_provenance_manifest(self) -> None:
        pipeline = self.root / "pipeline/hd_gene_prediction"
        paths = STAGE.PipelinePaths(pipeline)
        paths.resolved_config.parent.mkdir(parents=True)
        paths.resolved_config.write_text("schema_version: '2.0'\n", encoding="utf-8")
        config_path = self.root / "rename.yaml"
        config_path.write_text("logging: {level: INFO}\n", encoding="utf-8")
        config = self.config(pipeline / "renamed_final")
        outputs = []
        for relative in (
            "matAa/mat_Aa.renamed.faa", "matAb/mat_Ab.renamed.faa",
            "rename_report.tsv", "instance_assignments.tsv",
        ):
            path = Path(config["output"]["repository"]) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n", encoding="utf-8")
            outputs.append(path)
        manifest_path = STAGE.write_stage_manifest(
            config,
            config_path,
            paths,
            STAGE.RunSummary(samples_processed=1, fasta_records_read=1),
            outputs,
            "2026-01-01T00:00:00Z",
        )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["stage"], "05_rename_and_save")
        self.assertEqual(payload["summary"]["samples_processed"], 1)
        self.assertTrue(all(
            entry["sha256"] for entry in payload["outputs"]["required_files"]
        ))

    def test_identical_final_id_collision_is_fatal_before_output(self) -> None:
        """Reject duplicate proposed IDs even when their sequences are equal."""
        fasta = self.root / "duplicate.faa"
        fasta.write_text(
            f">{self.header}\nMAAQL\n>{self.header}\nMAAQL\n",
            encoding="utf-8",
        )
        config = self.config()
        config["input"]["fasta"] = str(fasta)
        repository = Path(config["output"]["repository"])
        with self.assertRaisesRegex(
            STAGE.RenameStageError, "sequence_relation=identical_sequence"
        ):
            STAGE.run(config)
        self.assertFalse(repository.exists())

    def test_same_final_id_different_sequence_is_fatal_before_output(self) -> None:
        """Reject collisions without installing any Stage-05 output files."""
        self.fasta.write_text(
            f">{self.header}\nMAAQL\n>{self.header}\nDIFFERENT\n",
            encoding="utf-8",
        )
        repository = self.root / "repository"
        with self.assertRaisesRegex(
            STAGE.RenameStageError, "sequence_relation=different_sequence"
        ):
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
        """Load only supported keys and resolve every configured path."""
        config_path = self.root / "config/rename.yaml"
        config_path.parent.mkdir()
        config_path.write_text(
            "input:\n  fasta: ../final_HD_all.faa\n"
            "  candidates_manifest: ../manifests/02_candidates.json\n"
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

        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        payload["biological_filter"] = {"enabled": True}
        invalid = self.root / "config/invalid.yaml"
        invalid.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.RenameStageError, "unknown configuration key"
        ):
            STAGE.load_config(invalid)


if __name__ == "__main__":
    unittest.main()
