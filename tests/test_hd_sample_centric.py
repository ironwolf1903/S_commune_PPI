"""Storage-contract tests for the authoritative sample-centric HD pipeline."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).parents[1] / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hd_gene_prediction.common.paths import (
    LAYOUT_VERSION,
    SCHEMA_VERSION,
    STAGE_NAMES,
    PipelinePaths,
    SampleContigPaths,
    pipeline_root,
)
from hd_gene_prediction.common.config import write_resolved_config
from hd_gene_prediction.common.provenance import (
    ManifestValidationError,
    create_contig_manifest,
    load_contig_manifest,
    update_contig_manifest,
)


class SampleCentricContractTests(unittest.TestCase):
    """Verify hierarchy, collision safety, and single-manifest state."""

    def setUp(self) -> None:
        """Create an isolated pipeline root and immutable identity."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "hd_gene_prediction"
        self.identity = {
            "work_unit_id": "ctg__r000001__abc123",
            "sample": "sampleA",
            "locus": "mat_Aa",
            "source_fasta": "/data/regions.fasta",
            "source_record": "ctg",
            "source_record_index": 1,
            "contig_id": "ctg",
            "contig_key": "ctg__r000001__abc123",
            "region_type": "full_scaffold",
            "sequence_length": 1000,
            "sequence_sha256": "abc",
        }

    def tearDown(self) -> None:
        """Remove the isolated hierarchy."""
        self.temporary.cleanup()

    def test_paths_are_deterministic_and_loci_are_separate(self) -> None:
        """Keep each sample/locus/contig tuple in one deterministic tree."""
        first = SampleContigPaths(self.root, "sampleA", "mat_Aa", "ctg_key")
        second = SampleContigPaths(self.root, "sampleA", "mat_Aa", "ctg_key")
        ab = SampleContigPaths(self.root, "sampleA", "mat_Ab", "ctg_key")
        self.assertEqual(first.contig_root, second.contig_root)
        self.assertNotEqual(first.contig_root, ab.contig_root)
        self.assertEqual(first.miniprot_dir.parent, first.contig_root)
        self.assertEqual(first.prediction_dir.name, "04_prediction")

    def test_samples_and_unsafe_components_do_not_collide(self) -> None:
        """Distinguish samples and hash raw labels altered by sanitization."""
        first = SampleContigPaths(self.root, "sample/A", "mat_Aa", "ctg_key")
        second = SampleContigPaths(self.root, "sample?A", "mat_Aa", "ctg_key")
        other_sample = SampleContigPaths(self.root, "sampleB", "mat_Aa", "ctg_key")
        self.assertNotEqual(first.sample_root, second.sample_root)
        self.assertNotEqual(first.contig_root, other_sample.contig_root)
        self.assertNotIn("..", first.contig_root.parts)

    def test_one_manifest_preserves_prior_stage_sections(self) -> None:
        """Update one stage atomically without overwriting earlier state."""
        paths = PipelinePaths(self.root).contig(
            self.identity["sample"], self.identity["locus"],
            self.identity["contig_key"],
        )
        update_contig_manifest(
            paths.contig_manifest,
            self.identity,
            "01_miniprot",
            {"status": "no_hit", "alignment_count_total": 0},
        )
        update_contig_manifest(
            paths.contig_manifest,
            self.identity,
            "02_candidates",
            {"status": "empty", "candidate_count": 0},
        )
        payload = load_contig_manifest(paths.contig_manifest)
        self.assertEqual(payload["stages"]["01_miniprot"]["status"], "no_hit")
        self.assertEqual(payload["stages"]["02_candidates"]["status"], "empty")
        self.assertEqual(
            list(paths.contig_root.glob("*manifest*.json")),
            [paths.contig_manifest],
        )
        self.assertFalse((paths.contig_root / "status").exists())

    def test_incompatible_schema_is_rejected(self) -> None:
        """Refuse stage-centric schema state during resume."""
        paths = PipelinePaths(self.root).contig(
            self.identity["sample"], self.identity["locus"],
            self.identity["contig_key"],
        )
        payload = create_contig_manifest(self.identity)
        payload["schema_version"] = "1.0"
        paths.contig_manifest.parent.mkdir(parents=True)
        paths.contig_manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ManifestValidationError):
            load_contig_manifest(paths.contig_manifest)

    def test_only_one_final_stage_implementation_exists(self) -> None:
        """Ensure the in-place rename did not leave a duplicate final stage."""
        source_root = SRC / "hd_gene_prediction"
        self.assertTrue((source_root / "04_prediction/run_prediction.py").is_file())
        self.assertFalse((source_root / "04_predict_and_collect").exists())

    def test_sample_summary_exposes_three_biological_levels(self) -> None:
        """Keep candidates, AUGUSTUS genes, and final HD counts distinct."""
        module_path = SRC / "hd_gene_prediction/04_prediction/run_prediction.py"
        spec = importlib.util.spec_from_file_location("summary_contract", module_path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        columns = set(module.SAMPLE_SUMMARY_COLUMNS)
        self.assertTrue({
            "gene_candidate_count",
            "augustus_gene_prediction_count",
            "final_HD_count_total",
        } <= columns)

    def test_configured_parent_gets_one_pipeline_component(self) -> None:
        """Append the canonical directory when a parent output root is given."""
        parent = Path(self.temporary.name) / "results"
        self.assertEqual(pipeline_root(parent), parent / "hd_gene_prediction")

    def test_configured_pipeline_root_is_not_duplicated(self) -> None:
        """Avoid an accidental hd_gene_prediction/hd_gene_prediction tree."""
        self.assertEqual(pipeline_root(self.root), self.root)

    def test_global_paths_follow_the_authoritative_contract(self) -> None:
        """Place manifests, summaries, and final products at pipeline scope."""
        paths = PipelinePaths(self.root)
        self.assertEqual(paths.pipeline_manifest, self.root / "pipeline_manifest.json")
        self.assertEqual(
            paths.stage_manifest("03_hints"), self.root / "manifests/03_hints.json"
        )
        self.assertEqual(paths.summaries, self.root / "summaries")
        self.assertEqual(paths.final, self.root / "final")

    def test_contig_has_exactly_the_four_canonical_stage_directories(self) -> None:
        """Expose one local directory per authoritative computational stage."""
        paths = PipelinePaths(self.root).contig("S", "mat_Aa", "C")
        observed = (
            paths.miniprot_dir.name,
            paths.candidates_dir.name,
            paths.hints_dir.name,
            paths.prediction_dir.name,
        )
        self.assertEqual(observed, STAGE_NAMES)

    def test_path_construction_has_no_filesystem_side_effects(self) -> None:
        """Do not create empty records, status, candidate, or window trees."""
        paths = PipelinePaths(self.root).contig("S", "mat_Aa", "C")
        self.assertFalse(paths.contig_root.exists())
        self.assertFalse((self.root / "records").exists())
        self.assertFalse((self.root / "status").exists())

    def test_new_contig_manifest_has_versioned_stage_defaults(self) -> None:
        """Initialize every stage inside one schema-2 manifest."""
        payload = create_contig_manifest(self.identity)
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["layout_version"], LAYOUT_VERSION)
        self.assertEqual(tuple(payload["stages"]), STAGE_NAMES)
        self.assertTrue(all(
            section["status"] == "pending"
            for section in payload["stages"].values()
        ))

    def test_upstream_rerun_invalidates_downstream_sections(self) -> None:
        """Clear stale downstream success when stage 02 is rerun."""
        path = PipelinePaths(self.root).contig(
            "sampleA", "mat_Aa", self.identity["contig_key"]
        ).contig_manifest
        update_contig_manifest(path, self.identity, "01_miniprot", {"status": "completed"})
        update_contig_manifest(path, self.identity, "02_candidates", {"status": "completed"})
        update_contig_manifest(path, self.identity, "03_hints", {"status": "completed"})
        update_contig_manifest(path, self.identity, "04_prediction", {"status": "completed"})
        update_contig_manifest(path, self.identity, "02_candidates", {"status": "empty"})
        payload = load_contig_manifest(path)
        self.assertEqual(payload["stages"]["02_candidates"]["status"], "empty")
        self.assertEqual(payload["stages"]["03_hints"]["status"], "pending")
        self.assertEqual(payload["stages"]["04_prediction"]["status"], "pending")

    def test_prefixed_stage_failure_sets_overall_failure(self) -> None:
        """Recognize detailed stage-04 failure names as overall failure."""
        path = PipelinePaths(self.root).contig(
            "sampleA", "mat_Aa", self.identity["contig_key"]
        ).contig_manifest
        update_contig_manifest(
            path, self.identity, "04_prediction", {"status": "failed_augustus"}
        )
        self.assertEqual(load_contig_manifest(path)["overall_status"], "failed")

    def test_atomic_updates_leave_only_one_json_file(self) -> None:
        """Avoid temporary or per-stage JSON artifacts after atomic replacement."""
        paths = PipelinePaths(self.root).contig("sampleA", "mat_Aa", self.identity["contig_key"])
        for stage in STAGE_NAMES:
            update_contig_manifest(
                paths.contig_manifest, self.identity, stage, {"status": "empty"}
            )
        self.assertEqual(list(paths.contig_root.glob("*.json")), [paths.contig_manifest])

    def test_obsolete_monolithic_entry_point_is_removed(self) -> None:
        """Keep the modular four-stage implementation as the sole pipeline."""
        self.assertFalse((SRC / "hd_gene_prediction/predict_hd_genes.py").exists())

    def test_only_production_stage_config_names_are_active(self) -> None:
        """Use the renamed prediction YAML and no old final-stage YAML."""
        config_root = SRC.parent / "configs/hd_gene_prediction/stage_yamls"
        for name in (
            "miniprot.yaml", "candidates.yaml", "hints.yaml",
            "prediction.yaml", "rename_and_save.yaml",
        ):
            self.assertTrue((config_root / name).is_file())
        self.assertFalse((config_root / "predict_and_collect.yaml").exists())
        self.assertFalse((config_root / "consolidate_instances.yaml").exists())

    def test_wrappers_keep_fixed_configs_and_allow_array_phases(self) -> None:
        """Only compute-array wrappers forward phase/task arguments."""
        source_root = SRC / "hd_gene_prediction"
        wrappers = (
            source_root / "01_miniprot/run_miniprot.sh",
            source_root / "02_candidates/run_candidates.sh",
            source_root / "03_hints/run_hints.sh",
            source_root / "04_prediction/run_prediction.sh",
        )
        for wrapper in wrappers:
            text = wrapper.read_text(encoding="utf-8")
            if wrapper.parent.name in {"01_miniprot", "04_prediction"}:
                self.assertIn('"$@"', text)
                self.assertIn("SLURM_ARRAY_TASK_ID", text)
            else:
                self.assertNotIn('"$@"', text)
            self.assertNotIn("getopts", text)
            self.assertIn("configs/hd_gene_prediction/", text)

    def test_unsafe_contig_identifiers_receive_distinct_keys(self) -> None:
        """Prevent sanitization from merging different raw contig labels."""
        first = SampleContigPaths(self.root, "S", "mat_Aa", "ctg/A")
        second = SampleContigPaths(self.root, "S", "mat_Aa", "ctg?A")
        self.assertNotEqual(first.contig_root, second.contig_root)

    def test_resolved_config_preserves_every_stage(self) -> None:
        """Update the single resolved YAML without overwriting prior stages."""
        destination = self.root / "run_config.resolved.yaml"
        write_resolved_config({"value": 1}, destination, "01_miniprot")
        write_resolved_config({"value": 2}, destination, "02_candidates")
        text = destination.read_text(encoding="utf-8")
        self.assertIn("01_miniprot:", text)
        self.assertIn("02_candidates:", text)


if __name__ == "__main__":
    unittest.main()
