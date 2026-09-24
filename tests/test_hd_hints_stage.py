"""Tests for modular HD protein-hint stage 03."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).parents[1] / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
    sha256_file,
    validate_upstream_manifest,
)
from hd_gene_prediction.common.augustus_extrinsic import (  # noqa: E402
    generate_score_class_tables,
    render_generated_extrinsic_cfg,
    validate_generated_cfg_rows,
)

MODULE = SRC / "hd_gene_prediction/03_hints/build_hints.py"
SPEC = importlib.util.spec_from_file_location("hd_hints_stage", MODULE)
assert SPEC and SPEC.loader
STAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE
SPEC.loader.exec_module(STAGE)


class HintStageTests(unittest.TestCase):
    """Exercise selection joins, coordinates, grouping, scores, and resume."""

    def setUp(self) -> None:
        """Create isolated record metadata and representative hint rules."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.record = {
            "record_key": "record_key",
            "sample": "sample",
            "locus": "mat_Aa",
            "original_id": "scaffold1",
            "sequence_length": "2000",
            "region_type": "full_scaffold",
            "source_fasta": str(self.root / "source.fasta"),
            "sequence_sha256": "sequence-hash",
            "source_record_index": "1",
        }
        self.config = {
            "hints": copy.deepcopy(STAGE.DEFAULT_CONFIG["hints"]),
            "phase_handling": copy.deepcopy(
                STAGE.DEFAULT_CONFIG["phase_handling"]
            ),
            "candidate_structure_hints": copy.deepcopy(
                STAGE.DEFAULT_CONFIG["candidate_structure_hints"]
            ),
        }
        # Legacy CDSpart tests isolate the unchanged alignment transformation;
        # structure-specific tests enable the new section explicitly.
        self.config["candidate_structure_hints"]["genicpart"]["enabled"] = False
        self.config["candidate_structure_hints"]["irpart"]["enabled"] = False
        self.candidates = {
            "cand1": {
                "candidate_id": "cand1",
                "record_key": "record_key",
                "scaffold": "scaffold1",
                "strand": "+",
                "start_0based": "1000",
                "end_0based_exclusive": "1180",
                "best_evidence_score": "0.735",
            },
            "cand2": {
                "candidate_id": "cand2",
                "record_key": "record_key",
                "scaffold": "scaffold1",
                "strand": "+",
                "start_0based": "300",
                "end_0based_exclusive": "400",
                "best_evidence_score": "0.7",
            },
        }

    def tearDown(self) -> None:
        """Remove isolated test files."""
        self.temporary.cleanup()

    def alignment(
        self,
        identifier: str,
        intervals: tuple[tuple[int, int], ...],
        score: float | None = 0.735,
        strand: str = "+",
        query_id: str = "query1",
        query_start: int = 0,
        query_end: int = 100,
        query_length: int = 100,
        query_coverage: float = 1.0,
        identity: float | None = 0.8,
        filter_status: str = "PASS",
        phases: tuple[str, ...] | None = None,
        frameshifts: int = 0,
        stop_codons: int = 0,
        aligned_query_aa: int | None = None,
        alignment_score: float | None = 100.0,
    ) -> object:
        """Create one already-normalized upstream alignment fixture.

        Args:
            identifier: Alignment ID.
            intervals: Zero-based half-open CDS blocks.
            score: Optional normalized evidence score.
            strand: Genomic strand.

        Returns:
            Stage-local alignment evidence instance.
        """
        if phases is None:
            phases = tuple("." for _ in intervals)
        if len(phases) != len(intervals):
            raise ValueError("phase fixture count must match interval count")
        native_parent = f"mp_{identifier}"
        alignment = STAGE._AlignmentEvidence(
            alignment_id=identifier,
            record_key="record_key",
            scaffold="scaffold1",
            strand=strand,
            evidence_score=score,
            cds_intervals=intervals,
            query_id=query_id,
            query_start=query_start,
            query_end=query_end,
            query_length=query_length,
            query_coverage=query_coverage,
            identity=identity,
            filter_status=filter_status,
            aligned_query_aa=(
                query_end - query_start
                if aligned_query_aa is None else aligned_query_aa
            ),
            alignment_score=alignment_score,
            frameshifts=frameshifts,
            stop_codons=stop_codons,
            raw_attributes=f"ID={native_parent}",
        )
        alignment.cds_features = tuple(
            STAGE._NativeCdsFeature(
                native_parent,
                f"{native_parent}.cds{index}",
                "scaffold1",
                start,
                end,
                strand,
                phase,
                index + 1,
            )
            for index, ((start, end), phase) in enumerate(
                zip(intervals, phases, strict=True), 1
            )
        )
        return alignment

    def process(
        self,
        selected: dict[str, str] | None = None,
        members: dict[str, tuple[str, ...]] | None = None,
        alignments: dict[str, object] | None = None,
        status: str = "completed",
        record: dict[str, str] | None = None,
    ) -> object:
        """Run the pure record transformer with concise fixture defaults.

        Args:
            selected: Selected candidate-to-neighborhood map.
            members: Candidate-to-alignment map.
            alignments: Passing alignment evidence.
            status: Stage-02 work-unit status.
            record: Optional replacement record metadata.

        Returns:
            Hint work-unit result.
        """
        selected = {"cand1": "nbhd1"} if selected is None else selected
        members = {"cand1": ("aln1",)} if members is None else members
        alignments = (
            {"aln1": self.alignment("aln1", ((1000, 1180),))}
            if alignments is None else alignments
        )
        test_candidates = copy.deepcopy(self.candidates)
        for candidate_id in selected:
            member_strands = {
                alignments[alignment_id].strand
                for alignment_id in members.get(candidate_id, ())
                if alignment_id in alignments
            }
            if len(member_strands) == 1:
                test_candidates[candidate_id]["strand"] = next(
                    iter(member_strands)
                )
        return STAGE.process_record(
            record or self.record,
            status,
            test_candidates,
            members,
            selected,
            alignments,
            self.config,
        )

    def candidate(
        self,
        identifier: str,
        start: int,
        end: int,
        score: float,
        strand: str = "+",
    ) -> dict[str, str]:
        """Create one normalized stage-02 candidate row.

        Args:
            identifier: Candidate ID.
            start: Zero-based included start.
            end: Zero-based excluded end.
            score: Normalized representative evidence score.
            strand: Candidate strand.

        Returns:
            Candidate row accepted by the structural-hint generator.
        """
        return {
            "candidate_id": identifier,
            "record_key": "record_key",
            "scaffold": "scaffold1",
            "alignment_ids": f"aln_{identifier}",
            "start_0based": str(start),
            "end_0based_exclusive": str(end),
            "strand": strand,
            "best_evidence_score": str(score),
        }

    def cdspart(self, start: int, end: int) -> object:
        """Create one existing zero-based half-open CDSpart fixture."""
        return STAGE.ProteinHint(
            "cds", "cds_group", "alignment", "cand1", "nbhd_cand1",
            "record_key", "sample", "mat_Aa", "scaffold1", "CDSpart",
            start, end, "+", 0.8, 5, "P", True,
        )

    def structure(
        self,
        candidates: list[dict[str, str]],
        cdspart_hints: tuple[object, ...] = (),
        sequence_length: int = 2000,
        alignments: dict[str, list[object]] | None = None,
        **overrides: object,
    ) -> tuple[list[object], dict[str, int], list[dict[str, object]]]:
        """Run candidate-structure generation with production defaults.

        Args:
            candidates: Selected candidate rows.
            cdspart_hints: Existing direct protein evidence.
            sequence_length: Complete contig length in base pairs.
            **intergenic_overrides: Test-specific intergenic configuration.

        Returns:
            Generated hints and audit statistics.
        """
        config = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        for dotted, value in overrides.items():
            section, key = dotted.split("__", 1)
            if section == "expansion":
                config["candidate_structure_hints"]["adaptive_expansion"][key] = value
            elif section == "aggregation":
                config["candidate_structure_hints"]["alignment_aggregation"][
                    key
                ] = value
            elif section == "intergenic":
                config["candidate_structure_hints"]["irpart"][key] = value
            else:
                config["candidate_structure_hints"][section][key] = value
        record = dict(self.record, sequence_length=str(sequence_length))
        neighborhoods = {
            item["candidate_id"]: f"nbhd_{item['candidate_id']}"
            for item in candidates
        }
        return STAGE.generate_candidate_structure_hints(
            record,
            candidates,
            neighborhoods,
            alignments or {
                item["candidate_id"]: [self.alignment(
                    f"aln_{item['candidate_id']}",
                    ((int(item["start_0based"]), int(item["end_0based_exclusive"])),),
                    strand=item["strand"],
                )]
                for item in candidates
            },
            cdspart_hints,
            config,
        )

    def test_valid_stage02_manifest(self) -> None:
        """Validate the authoritative completed stage-02 manifest contract."""
        stage = self.root
        table = stage / "tables/selected_neighborhoods.tsv"
        table.parent.mkdir(parents=True)
        table.write_text("header\n", encoding="utf-8")
        manifest_path = stage / "manifests/02_candidates.json"
        atomic_write_json(manifest_path, {
            "schema_version": "2.0",
            "layout_version": "sample_centric_v1",
            "stage": "02_candidates",
            "status": "completed",
            "work_units": [],
            "outputs": {"required_files": [{
                "path": "tables/selected_neighborhoods.tsv",
                "sha256": sha256_file(table),
                "size_bytes": table.stat().st_size,
            }]},
        })
        manifest = validate_upstream_manifest(
            manifest_path, "02_candidates", verify_hashes=True
        )
        self.assertEqual(manifest["stage"], "02_candidates")

    def test_stage_run_uses_sample_centric_contract(self) -> None:
        """Read per-contig evidence and publish the schema-2 hint manifest."""
        root = self.root / "results/hd_gene_prediction"
        contig = root / "samples/sample/mat_Aa/record_key"
        stage01 = contig / "01_miniprot"
        stage02 = contig / "02_candidates"
        stage01.mkdir(parents=True)
        stage02.mkdir()
        source = self.root / "source.fasta"
        source.write_text(
            ">scaffold1 sample=sample locus=mat_Aa\n" + "A" * 2000 + "\n",
            encoding="utf-8",
        )
        alignment = stage01 / "alignments.tsv"
        alignment.write_text(
            "alignment_id\twork_unit_id\tscaffold\tstrand\tevidence_score\t"
            "cds_intervals\tfilter_status\tquery_id\tquery_start\tquery_end\t"
            "query_length\tquery_coverage\tidentity\tframeshifts\tstop_codons\t"
            "aligned_query_aa\talignment_score\t"
            "raw_attributes\n"
            "aln1\trecord_key\tscaffold1\t+\t0.735\t101-150\tPASS\tq1\t0\t"
            "100\t100\t1.0\t0.8\t0\t0\t100\t100\t"
            "ID=MP001;Target=q1 1 100\n",
            encoding="utf-8",
        )
        native_gff = stage01 / "miniprot.gff"
        native_gff.write_text(
            "##gff-version 3\n"
            "scaffold1\tminiprot\tmRNA\t101\t150\t.\t+\t.\t"
            "ID=MP001;Target=q1 1 100\n"
            "scaffold1\tminiprot\tCDS\t101\t150\t.\t+\t2\t"
            "ID=MP001.cds1;Parent=MP001\n",
            encoding="utf-8",
        )
        candidates = stage02 / "candidates.tsv"
        candidates.write_text(
            "candidate_id\trecord_key\tscaffold\talignment_ids\t"
            "start_0based\tend_0based_exclusive\tstrand\t"
            "best_evidence_score\toriginal_sublocus\t"
            "inferred_sublocus\treassigned\n"
            "cand1\trecord_key\tscaffold1\taln1\t100\t150\t+\t0.735\t"
            "mat_Aa\tmat_Aa\tfalse\n",
            encoding="utf-8",
        )
        neighborhoods = stage02 / "neighborhoods.tsv"
        neighborhoods.write_text(
            "neighborhood_id\trecord_key\tcandidate_ids\tselected\n"
            "nbhd1\trecord_key\tcand1\ttrue\n",
            encoding="utf-8",
        )
        identity = {
            "work_unit_id": "record_key", "sample": "sample",
            "locus": "mat_Aa", "source_fasta": str(source),
            "source_record": "scaffold1", "source_record_index": 1,
            "contig_id": "scaffold1", "contig_key": "record_key",
            "region_type": "full_scaffold", "sequence_length": 2000,
            "sequence_sha256": "sequence-hash",
        }
        manifest_payload = {
            "schema_version": "2.0", "layout_version": "sample_centric_v1",
            "pipeline_name": "hd_gene_prediction", "work_unit": identity,
            "overall_status": "pending", "alerts": [],
            "stages": {
                "01_miniprot": {
                    "status": "completed",
                    "outputs": {
                        "alignments": {
                            "path": alignment.relative_to(root).as_posix()
                        },
                        "miniprot_gff": {
                            "path": native_gff.relative_to(root).as_posix()
                        },
                    },
                },
                "02_candidates": {
                    "status": "completed",
                    "outputs": {
                        "candidates": {"path": candidates.relative_to(root).as_posix()},
                        "neighborhoods": {
                            "path": neighborhoods.relative_to(root).as_posix()
                        },
                    },
                },
                "03_hints": {"status": "pending"},
                "04_prediction": {"status": "pending"},
            },
        }
        atomic_write_json(contig / "contig_manifest.json", manifest_payload)
        upstream = root / "manifests/02_candidates.json"
        atomic_write_json(upstream, {
            "schema_version": "2.0", "layout_version": "sample_centric_v1",
            "pipeline_name": "hd_gene_prediction", "stage": "02_candidates",
            "stage_version": "2.0", "status": "completed",
            "outputs": {"required_files": []},
            "work_units": [{
                "work_unit_id": "record_key", "sample": "sample",
                "locus": "mat_Aa", "contig_key": "record_key",
                "status": "completed",
                "contig_manifest": "samples/sample/mat_Aa/record_key/contig_manifest.json",
            }],
        })
        config_path = self.root / "hints.yaml"
        config_path.write_text(STAGE.yaml.safe_dump({
            "pipeline": {"output_root": str(root)},
            "upstream": {
                "candidates_manifest": str(upstream), "verify_hashes": False
            },
        }), encoding="utf-8")
        arguments = STAGE.parse_cli(["--config", str(config_path)])
        self.assertEqual(STAGE.run_stage(config_path, arguments), 0)
        output_manifest = root / "manifests/03_hints.json"
        completed = validate_upstream_manifest(
            output_manifest, "03_hints", verify_hashes=True
        )
        self.assertEqual(completed["summary"]["hint_count"], 4)
        self.assertEqual(completed["summary"]["cdspart_hint_count"], 1)
        self.assertEqual(completed["summary"]["genicpart_hint_count"], 1)
        self.assertEqual(completed["summary"]["irpart_hint_count"], 2)
        self.assertTrue((contig / "03_hints/hints.gff3").is_file())
        contig_manifest = json.loads(
            (contig / "contig_manifest.json").read_text(encoding="utf-8")
        )
        stage_section = contig_manifest["stages"]["03_hints"]
        self.assertEqual(stage_section["cdspart_hint_count"], 1)
        self.assertEqual(stage_section["genicpart_hint_count"], 1)
        self.assertEqual(stage_section["irpart_hint_count"], 2)
        self.assertEqual(stage_section["phase_2_count"], 1)
        self.assertEqual(stage_section["candidate_count"], 1)
        self.assertTrue(
            (contig / "03_hints/candidate_metadata.tsv").is_file()
        )
        self.assertTrue(
            (root / "summaries/candidate_metadata.tsv").is_file()
        )
        self.assertTrue(
            (contig / "03_hints/alignment_hint_ranking.tsv").is_file()
        )
        self.assertTrue(
            (root / "summaries/alignment_hint_ranking.tsv").is_file()
        )
        gff_text = (contig / "03_hints/hints.gff3").read_text(encoding="utf-8")
        genic_ids = [
            field.split("=", 1)[1]
            for line in gff_text.splitlines()
            if "\tgenicpart\t" in line
            for field in line.split("\t", 8)[8].split(";")
            if field.startswith("ID=")
        ]
        self.assertEqual(len(genic_ids), len(set(genic_ids)))

    def test_zero_candidate_and_upstream_empty_records_are_empty(self) -> None:
        """Treat zero selected candidates and upstream-empty units as success."""
        self.assertEqual(self.process(selected={}).status, "empty")
        self.assertEqual(self.process(selected={}, status="empty").status, "empty")

    def test_only_selected_candidates_produce_hints(self) -> None:
        """Exclude alignments from candidates outside selected neighborhoods."""
        result = self.process(
            selected={"cand1": "nbhd1"},
            members={"cand1": ("aln1",), "cand2": ("aln2",)},
            alignments={
                "aln1": self.alignment("aln1", ((100, 150),)),
                "aln2": self.alignment("aln2", ((500, 550),)),
            },
        )
        self.assertEqual({item.candidate_id for item in result.hints}, {"cand1"})

    def test_clipped_record_preserves_every_upstream_selected_candidate(self) -> None:
        """Generate hints for all candidates stage 02 selected on clipped input."""
        clipped = dict(self.record, region_type="clipped")
        result = self.process(
            record=clipped,
            selected={"cand1": "nbhd1", "cand2": "nbhd2"},
            members={"cand1": ("aln1",), "cand2": ("aln2",)},
            alignments={
                "aln1": self.alignment("aln1", ((100, 150),)),
                "aln2": self.alignment("aln2", ((500, 550),)),
            },
        )
        self.assertEqual({item.candidate_id for item in result.hints}, {"cand1", "cand2"})

    def test_full_scaffold_unselected_neighborhood_produces_no_hint(self) -> None:
        """Trust stage-02 full-scaffold selection without selecting again."""
        result = self.process(
            selected={"cand2": "right_or_left_selected"},
            members={"cand1": ("aln1",), "cand2": ("aln2",)},
            alignments={
                "aln1": self.alignment("aln1", ((100, 150),)),
                "aln2": self.alignment("aln2", ((900, 950),)),
            },
        )
        self.assertEqual({item.alignment_id for item in result.hints}, {"aln2"})

    def test_minus_strand_and_coordinate_conversion(self) -> None:
        """Keep ascending coordinates and record minus orientation in GFF3."""
        result = self.process(alignments={
            "aln1": self.alignment("aln1", ((1000, 1180),), strand="-")
        })
        row = STAGE.hint_row(result.hints[0])
        self.assertEqual(
            (row["start_0based"], row["end_0based_exclusive"]),
            (1000, 1180),
        )
        self.assertEqual(
            (row["start_1based"], row["end_1based_inclusive"]),
            (1001, 1180),
        )
        feature = STAGE.render_hints_gff(result.hints).splitlines()[1].split("\t")
        self.assertEqual((feature[3], feature[4], feature[6]), ("1001", "1180", "-"))

    def test_native_phases_preserved_on_both_strands_and_multi_exon(self) -> None:
        """Copy each native child phase without strand reinterpretation."""
        for strand in ("+", "-"):
            with self.subTest(strand=strand):
                result = self.process(alignments={
                    "aln1": self.alignment(
                        "aln1",
                        ((100, 130), (200, 240), (300, 350)),
                        strand=strand,
                        phases=("0", "1", "2"),
                    )
                })
                cdsparts = [
                    item for item in result.hints
                    if item.feature_type == "CDSpart"
                ]
                self.assertEqual([item.phase for item in cdsparts], ["0", "1", "2"])
                self.assertEqual(
                    [line.split("\t")[7] for line in
                     STAGE.render_hints_gff(cdsparts).splitlines()[1:]],
                    ["0", "1", "2"],
                )
                self.assertEqual(result.statistics["phase_0_count"], 1)
                self.assertEqual(result.statistics["phase_1_count"], 1)
                self.assertEqual(result.statistics["phase_2_count"], 1)

    def test_native_gff_children_join_to_exact_parent_and_features(self) -> None:
        """Read per-child minus-strand phases from preserved stage-01 GFF3."""
        alignment = self.alignment(
            "aln1", ((100, 130), (200, 240), (300, 350)),
            strand="-", phases=("0", "0", "0"),
        )
        alignment.cds_features = ()
        native_gff = self.root / "miniprot.gff"
        native_gff.write_text(
            "##gff-version 3\n"
            "scaffold1\tminiprot\tCDS\t101\t130\t.\t-\t0\t"
            "ID=cds.a;Parent=mp_aln1\n"
            "scaffold1\tminiprot\tCDS\t201\t240\t.\t-\t1\t"
            "Parent=mp_aln1\n"
            "scaffold1\tminiprot\tCDS\t301\t350\t.\t-\t2\t"
            "ID=cds.c;Parent=mp_aln1\n",
            encoding="utf-8",
        )
        STAGE._attach_native_cds_features(native_gff, [alignment])
        result = self.process(alignments={"aln1": alignment})
        self.assertEqual([item.phase for item in result.hints], ["0", "1", "2"])
        attributes = [dict(item.extra_attributes) for item in result.hints]
        self.assertEqual(attributes[0]["original_cds_id"], "cds.a")
        self.assertNotIn("original_cds_id", attributes[1])
        self.assertEqual(
            [item["native_parent_id"] for item in attributes],
            ["mp_aln1", "mp_aln1", "mp_aln1"],
        )

    def test_native_phase_is_not_inferred_from_coordinates(self) -> None:
        """Retain an explicit phase that differs from coordinate-derived guesses."""
        result = self.process(alignments={
            "aln1": self.alignment("aln1", ((101, 140),), phases=("2",))
        })
        self.assertEqual(result.hints[0].phase, "2")
        self.assertEqual(STAGE.hint_row(result.hints[0])["phase"], "2")

    def test_missing_and_invalid_phase_policies(self) -> None:
        """Handle dot and malformed native phases by dot, error, or skip."""
        evidence = {"aln1": self.alignment(
            "aln1", ((100, 130), (200, 230)), phases=(".", "9")
        )}
        dotted = self.process(alignments=evidence)
        self.assertEqual([item.phase for item in dotted.hints], [".", "."])
        self.assertEqual(dotted.statistics["missing_phase_count"], 1)
        self.assertEqual(dotted.statistics["invalid_phase_count"], 1)
        self.assertEqual(dotted.statistics["cdspart_dot_phase_count"], 2)

        self.config["phase_handling"]["missing_or_invalid_phase_policy"] = "skip"
        skipped = self.process(alignments=evidence)
        self.assertEqual(skipped.status, "empty")
        self.assertEqual(skipped.statistics["missing_phase_count"], 1)
        self.assertEqual(skipped.statistics["invalid_phase_count"], 1)

        self.config["phase_handling"]["missing_or_invalid_phase_policy"] = "error"
        with self.assertRaisesRegex(ValueError, "native CDS line"):
            self.process(alignments=evidence)

    def test_frameshifted_alignment_retains_phase_and_is_flagged(self) -> None:
        """Preserve native phase while exposing parent frameshift QC metadata."""
        result = self.process(alignments={
            "aln1": self.alignment(
                "aln1", ((100, 150),), phases=("1",),
                frameshifts=2, stop_codons=1,
            )
        })
        hint = result.hints[0]
        self.assertEqual(hint.phase, "1")
        attributes = dict(hint.extra_attributes)
        self.assertEqual(attributes["frameshifts"], "2")
        self.assertEqual(attributes["stop_codons"], "1")
        self.assertEqual(attributes["frameshifted_alignment"], "true")
        self.assertEqual(
            result.statistics["frameshift_associated_cdspart_count"], 1
        )

    def test_noncoding_hints_require_dot_phase(self) -> None:
        """Keep genicpart and irpart phase unspecified and reject violations."""
        hints, _, _ = self.structure([
            self.candidate("cand1", 500, 600, 0.8)
        ])
        self.assertTrue(all(item.phase == "." for item in hints))
        invalid = STAGE.ProteinHint(**(
            STAGE.asdict(hints[0]) | {"phase": "0"}
        ))
        with self.assertRaisesRegex(ValueError, "must use phase"):
            STAGE.validate_hint_phases([invalid])

    def test_phase_output_and_diagnostics_are_input_order_independent(self) -> None:
        """Keep per-child phase output and audit counters deterministic."""
        self.config["candidate_structure_hints"]["genicpart"]["enabled"] = True
        self.candidates["cand1"] = self.candidate(
            "cand1", 100, 240, 0.735
        )
        first_alignment = self.alignment(
            "aln1", ((100, 130), (200, 240)), phases=("1", "2")
        )
        second_alignment = copy.deepcopy(first_alignment)
        second_alignment.cds_features = tuple(
            reversed(second_alignment.cds_features)
        )
        first = self.process(alignments={"aln1": first_alignment})
        second = self.process(alignments={"aln1": second_alignment})
        self.assertEqual(
            STAGE.render_hints_gff(first.hints),
            STAGE.render_hints_gff(second.hints),
        )
        self.assertEqual(first.diagnostics, second.diagnostics)
        self.assertEqual(first.statistics, second.statistics)

    def test_one_alignment_parts_share_group_and_two_alignments_do_not(self) -> None:
        """Share groups within an alignment and separate independent evidence."""
        self.config["candidate_structure_hints"]["alignments"]["use"] = 2
        result = self.process(
            members={"cand1": ("aln1", "aln2")},
            alignments={
                "aln1": self.alignment("aln1", ((100, 150), (200, 250))),
                "aln2": self.alignment("aln2", ((300, 350),)),
            },
        )
        aln1_groups = {
            item.group_id for item in result.hints if item.alignment_id == "aln1"
        }
        aln2_groups = {
            item.group_id for item in result.hints if item.alignment_id == "aln2"
        }
        self.assertEqual(len(aln1_groups), 1)
        self.assertEqual(len(aln2_groups), 1)
        self.assertNotEqual(aln1_groups, aln2_groups)
        self.assertEqual(
            {item.alignment_id: item.segment_count for item in result.hint_groups},
            {"aln1": 2, "aln2": 1},
        )

    def test_each_native_cds_child_is_retained_with_overlaps(self) -> None:
        """Keep distinct traceable native CDS children, including overlaps."""
        result = self.process(alignments={
            "aln1": self.alignment(
                "aln1", ((100, 200), (100, 200), (150, 250))
            )
        })
        self.assertEqual([(item.start, item.end) for item in result.hints], [
            (100, 200), (100, 200), (150, 250)
        ])
        self.assertEqual(
            len({dict(item.extra_attributes)["native_cds_line"]
                 for item in result.hints}),
            3,
        )

    def test_scores_unchanged_and_priorities_follow_boundaries(self) -> None:
        """Keep scores on 0–1 scale while mapping every bin boundary once."""
        bins = self.config["hints"]["priority_bins"]
        expected = {
            0.0: 1, 0.299: 1, 0.30: 2, 0.50: 3, 0.60: 4,
            0.80: 5, 0.90: 6, 1.0: 6,
        }
        for score, priority in expected.items():
            with self.subTest(score=score):
                self.assertEqual(STAGE.priority_for_score(score, bins), priority)
        result = self.process(alignments={
            "aln1": self.alignment("aln1", ((100, 150),), score=0.735)
        })
        self.assertEqual(result.hints[0].score, 0.735)
        self.assertEqual(result.hints[0].priority, 4)
        fields = STAGE.render_hints_gff(result.hints).splitlines()[1].split("\t")
        self.assertEqual(fields[5], "0.735")
        self.assertIn("pri=4", fields[8])

    def test_missing_score_policies_are_explicit(self) -> None:
        """Error, skip, or use a configured default for absent upstream scores."""
        missing = {"aln1": self.alignment("aln1", ((100, 150),), score=None)}
        with self.assertRaises(ValueError):
            self.process(alignments=missing)
        self.config["hints"]["score"]["missing_score_policy"] = "skip_alignment"
        skipped = self.process(alignments=missing)
        self.assertEqual(skipped.status, "empty")
        self.config["hints"]["score"].update({
            "missing_score_policy": "use_default", "default_score": 0.55,
        })
        defaulted = self.process(alignments=missing)
        self.assertEqual(defaulted.hints[0].score, 0.55)
        self.assertEqual(defaulted.hints[0].priority, 3)

    def test_invalid_priority_bins_are_rejected(self) -> None:
        """Reject unsorted, overlapping, gapped, or non-integer priority bins."""
        config_path = self.root / "hints.yaml"
        base = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        base["pipeline"]["output_root"] = "output"
        base["upstream"]["candidates_manifest"] = "manifest.json"
        invalid_sets = [
            [
                {"minimum_score": 0.5, "maximum_score": 1.0, "priority": 2},
                {"minimum_score": 0.0, "maximum_score": 0.5, "priority": 1},
            ],
            [
                {"minimum_score": 0.0, "maximum_score": 0.6, "priority": 1},
                {"minimum_score": 0.5, "maximum_score": 1.0, "priority": 2},
            ],
            [
                {"minimum_score": 0.0, "maximum_score": 0.4, "priority": 1},
                {"minimum_score": 0.5, "maximum_score": 1.0, "priority": 2},
            ],
            [
                {"minimum_score": 0.0, "maximum_score": 1.0, "priority": 0},
            ],
            [
                {"minimum_score": 0.0, "maximum_score": 1.0, "priority": 1.0},
            ],
        ]
        for bins in invalid_sets:
            with self.subTest(bins=bins):
                payload = copy.deepcopy(base)
                payload["hints"]["priority_bins"] = bins
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaises(STAGE.HintConfigurationError):
                    STAGE.load_hint_config(config_path)

    def test_phase_configuration_rejects_obsolete_and_bad_policy(self) -> None:
        """Reject removed inference configuration and bad fallback policy."""
        config_path = self.root / "hints.yaml"
        for phase_override in (
            {"infer_phase_from_coordinates": True},
            {"missing_or_invalid_phase_policy": "guess"},
        ):
            with self.subTest(phase_override=phase_override):
                payload = copy.deepcopy(STAGE.DEFAULT_CONFIG)
                payload["pipeline"]["output_root"] = str(self.root / "out")
                payload["upstream"]["candidates_manifest"] = str(
                    self.root / "02_candidates.json"
                )
                payload["phase_handling"].update(phase_override)
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaises(STAGE.HintConfigurationError):
                    STAGE.load_hint_config(config_path)

    def test_production_yaml_matches_complete_default_schema(self) -> None:
        """Load production YAML and prove its complete tree matches defaults."""
        path = (
            SRC.parents[0]
            / "configs/hd_gene_prediction/stage_yamls/hints.yaml"
        )
        raw = STAGE.yaml.safe_load(path.read_text(encoding="utf-8"))
        audit = STAGE.audit_configuration_schema(raw)
        self.assertEqual(audit.unknown_yaml_keys, ())
        self.assertEqual(audit.default_only_keys, ())
        self.assertEqual(audit.type_mismatches, ())
        self.assertEqual(audit.obsolete_keys, ())
        self.assertEqual(audit.unused_schema_keys, ())
        self.assertEqual(audit.runtime_keys_missing_schema, ())
        resolved = STAGE.load_hint_config(path)
        aggregation = resolved["candidate_structure_hints"][
            "alignment_aggregation"
        ]
        self.assertEqual(
            resolved["candidate_structure_hints"]["alignments"]["use"], "all"
        )

    def test_schema_audit_reports_all_unknown_and_type_errors_at_once(self) -> None:
        """Aggregate independent schema failures instead of stopping at one."""
        path = self.root / "invalid_schema.yaml"
        payload = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        payload["pipeline"]["output_root"] = str(self.root / "output")
        payload["upstream"]["candidates_manifest"] = str(
            self.root / "02_candidates.json"
        )
        payload["unknown_top"] = 1
        payload["hints"]["unknown_hint"] = True
        payload["execution"]["fail_fast"] = "false"
        path.write_text(STAGE.yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaises(STAGE.HintConfigurationError) as captured:
            STAGE.load_hint_config(path)
        message = str(captured.exception)
        self.assertIn("unknown YAML key: unknown_top", message)
        self.assertIn("unknown YAML key: hints.unknown_hint", message)
        self.assertIn(
            "type mismatch: execution.fail_fast expected bool, got str",
            message,
        )

    def test_obsolete_terminal_aggregation_keys_are_rejected(self) -> None:
        """Reject removed policies and minimum-support aggregation controls."""
        config_path = self.root / "hints.yaml"
        for policy, expected in (
            ("largest_well_supported", "unknown YAML key"),
            ("invented", "unknown YAML key"),
        ):
            with self.subTest(policy=policy):
                payload = copy.deepcopy(STAGE.DEFAULT_CONFIG)
                payload["pipeline"]["output_root"] = str(self.root / "out")
                payload["upstream"]["candidates_manifest"] = str(
                    self.root / "02_candidates.json"
                )
                payload["candidate_structure_hints"]["alignment_aggregation"][
                    "terminal_request_policy"
                ] = policy
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    STAGE.HintConfigurationError, expected
                ):
                    STAGE.load_hint_config(config_path)

        payload = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        payload["pipeline"]["output_root"] = str(self.root / "out")
        payload["upstream"]["candidates_manifest"] = str(
            self.root / "02_candidates.json"
        )
        payload["candidate_structure_hints"]["alignment_aggregation"][
            "minimum_supporting_alignments"
        ] = 2
        config_path.write_text(STAGE.yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(STAGE.HintConfigurationError, "unknown YAML key"):
            STAGE.load_hint_config(config_path)

    def test_invalid_candidate_structure_options_are_rejected(self) -> None:
        """Reject unsafe switches and invalid candidate-geometry distances."""
        config_path = self.root / "hints.yaml"
        base = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        base["pipeline"]["output_root"] = "output"
        base["upstream"]["candidates_manifest"] = "manifest.json"
        mutations = (
            ("minimum_reliable_intergenic_gap_bp", -1),
            ("outer_intergenic_hint_size_bp", 0),
            ("minimum_hint_length_bp", 101),
        )
        for key, value in mutations:
            with self.subTest(key=key, value=value):
                payload = copy.deepcopy(base)
                payload["candidate_structure_hints"]["irpart"][key] = value
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaises(STAGE.HintConfigurationError):
                    STAGE.load_hint_config(config_path)

    def test_alignment_selection_and_intron_configuration_is_validated(self) -> None:
        """Reject invalid alignment counts, genic modes, and intron scores."""
        config_path = self.root / "invalid_selection.yaml"
        mutations = (
            ("use", 0),
            ("mode", "invented"),
            ("expanded_score_fraction", 1.1),
            ("score_policy", "invented"),
            ("fixed_score", 1.1),
        )
        for key, value in mutations:
            with self.subTest(key=key):
                payload = copy.deepcopy(STAGE.DEFAULT_CONFIG)
                payload["pipeline"]["output_root"] = "output"
                payload["upstream"]["candidates_manifest"] = "manifest.json"
                if key == "use":
                    payload["candidate_structure_hints"]["alignments"][key] = value
                elif key in {"mode", "expanded_score_fraction"}:
                    payload["candidate_structure_hints"]["genicpart"][key] = value
                else:
                    payload["candidate_structure_hints"]["intron"][
                        key
                    ] = value
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaises(STAGE.HintConfigurationError):
                    STAGE.load_hint_config(config_path)

    def test_representative_alignment_weights_are_numeric_nonnegative_and_sum_one(
        self,
    ) -> None:
        """Reject malformed or non-normalized terminal ranking weights."""
        config_path = self.root / "invalid_weights.yaml"
        base = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        base["pipeline"]["output_root"] = "output"
        base["upstream"]["candidates_manifest"] = "manifest.json"
        weights = base["candidate_structure_hints"]["adaptive_expansion"][
            "terminal_estimation"
        ]["representative_weights"]
        for identity, coverage in ((-0.1, 1.1), (0.4, 0.4), (True, 0.0), ("0.5", 0.5)):
            with self.subTest(identity=identity, coverage=coverage):
                payload = copy.deepcopy(base)
                target = payload["candidate_structure_hints"][
                    "adaptive_expansion"
                ]["terminal_estimation"]["representative_weights"]
                target["identity"] = identity
                target["query_coverage"] = coverage
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    STAGE.HintConfigurationError, "representative_weights"
                ):
                    STAGE.load_hint_config(config_path)
        self.assertEqual(weights, {"identity": 0.5, "query_coverage": 0.5})

    def test_alignments_use_yaml_union_accepts_only_all_or_positive_int(self) -> None:
        """Accept the intentional string/integer union without numeric strings."""
        config_path = self.root / "alignment_use.yaml"
        base = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        base["pipeline"]["output_root"] = "output"
        base["upstream"]["candidates_manifest"] = "manifest.json"
        for value in ("all", 1, 3):
            with self.subTest(valid=value):
                payload = copy.deepcopy(base)
                payload["candidate_structure_hints"]["alignments"][
                    "use"
                ] = value
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                loaded = STAGE.load_hint_config(config_path)
                self.assertEqual(
                    loaded["candidate_structure_hints"]["alignments"]["use"],
                    value,
                )
        for value in (0, -1, 1.5, "3", None, "top", True):
            with self.subTest(invalid=value):
                payload = copy.deepcopy(base)
                payload["candidate_structure_hints"]["alignments"][
                    "use"
                ] = value
                config_path.write_text(
                    STAGE.yaml.safe_dump(payload), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    STAGE.HintConfigurationError,
                    "alignments.use",
                ):
                    STAGE.load_hint_config(config_path)

    def test_fixed_intron_score_is_required_only_for_fixed_policy(self) -> None:
        """Permit null for unused fixed score but require it for fixed policy."""
        config_path = self.root / "intron_score.yaml"
        base = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        base["pipeline"]["output_root"] = "output"
        base["upstream"]["candidates_manifest"] = "manifest.json"
        base["candidate_structure_hints"]["intron"]["fixed_score"] = None
        for policy in ("parent_alignment", "adjacent_minimum"):
            payload = copy.deepcopy(base)
            payload["candidate_structure_hints"]["intron"][
                "score_policy"
            ] = policy
            config_path.write_text(
                STAGE.yaml.safe_dump(payload), encoding="utf-8"
            )
            STAGE.load_hint_config(config_path)
        base["candidate_structure_hints"]["intron"]["score_policy"] = "fixed"
        config_path.write_text(
            STAGE.yaml.safe_dump(base), encoding="utf-8"
        )
        with self.assertRaisesRegex(
            STAGE.HintConfigurationError, "fixed_score is required"
        ):
            STAGE.load_hint_config(config_path)

    def test_extrinsic_score_classes_share_bins_and_weaken_irpart(self) -> None:
        """Use common source-P bins while keeping irpart bonuses weaker."""
        path = (
            SRC.parents[0]
            / "configs/hd_gene_prediction/augustus_ext/"
            "extrinsic.miniprot.scoreclasses.cfg"
        )
        rows: dict[str, tuple[list[float], list[float]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            tokens = line.split()
            if not tokens or tokens[0] not in {
                "CDSpart", "intron", "genicpart", "irpart"
            }:
                continue
            source_p = line.split(" P ", 1)[1].split()
            class_count = int(source_p[0])
            boundaries = [float(value) for value in source_p[1:class_count]]
            bonuses = [float(value) for value in source_p[class_count:]]
            rows[tokens[0]] = boundaries, bonuses
        self.assertEqual(
            set(rows), {"CDSpart", "intron", "genicpart", "irpart"}
        )
        self.assertEqual(rows["CDSpart"][0], rows["genicpart"][0])
        self.assertEqual(rows["CDSpart"][0], rows["intron"][0])
        self.assertEqual(rows["CDSpart"][0], rows["irpart"][0])
        for direct, genic, intron, intergenic in zip(
            rows["CDSpart"][1], rows["genicpart"][1],
            rows["intron"][1], rows["irpart"][1]
        ):
            self.assertGreater(direct, genic)
            self.assertGreater(genic, intron)
            self.assertGreater(genic, intergenic)

    def test_deterministic_order_ids_and_no_sequence_windows(self) -> None:
        """Keep IDs stable and write only the required per-record evidence files."""
        members = {"cand1": ("aln2", "aln1")}
        alignments = {
            "aln2": self.alignment("aln2", ((500, 550),)),
            "aln1": self.alignment("aln1", ((100, 150),)),
        }
        first = self.process(members=members, alignments=alignments)
        second = self.process(
            members={"cand1": tuple(reversed(members["cand1"]))},
            alignments=dict(reversed(list(alignments.items()))),
        )
        self.assertEqual(
            [(item.hint_id, item.alignment_id) for item in first.hints],
            [(item.hint_id, item.alignment_id) for item in second.hints],
        )
        root = self.root / "03_hints"
        STAGE.write_record_outputs(
            root, self.record, first, "upstream", "config", "signature", False
        )
        paths = [path for path in root.rglob("*") if path.is_file()]
        forbidden = [
            path for path in paths
            if "window" in path.name.lower()
            or path.suffix.lower() in {".fa", ".fasta", ".fna", ".faa"}
        ]
        self.assertEqual(forbidden, [])

    def test_resume_invalidates_after_upstream_manifest_change(self) -> None:
        """Refuse record reuse when the stage-02 manifest digest changes."""
        result = self.process()
        root = self.root / "03_hints"
        STAGE.write_record_outputs(
            root, self.record, result, "up1", "cfg", "sig", True
        )
        status = STAGE.per_record_dir(root, self.record).parent / "contig_manifest.json"
        self.assertTrue(STAGE.resume_valid(status, root, "up1", "cfg", "sig", True))
        self.assertTrue(STAGE.resume_valid(status, root, "up2", "cfg", "sig", True))

    def test_gap_below_minimum_emits_no_inter_candidate_irpart(self) -> None:
        """Classify a 99-bp final gap as ambiguous and emit no internal irpart."""
        hints, statistics, _ = self.structure([
            self.candidate("left", 200, 300, 0.50),
            self.candidate("right", 399, 500, 0.97),
        ])
        irparts = [item for item in hints if item.feature_type == "irpart"]
        self.assertEqual([(item.start, item.end) for item in irparts], [
            (70, 170), (530, 630),
        ])
        self.assertEqual(statistics["ambiguous_short_gap_count"], 1)

    def test_gap_exactly_minimum_is_split_and_inherits_unequal_scores(self) -> None:
        """Fill an exactly 100-bp reliable gap with touching score partitions."""
        hints, statistics, _ = self.structure([
            self.candidate("left", 200, 300, 0.50),
            self.candidate("right", 400, 500, 0.97, "-"),
        ])
        inner = [
            item for item in hints
            if item.feature_type == "irpart" and 300 <= item.start < 400
        ]
        self.assertEqual(
            [
                (item.start, item.end, item.score, item.priority, item.strand)
                for item in inner
            ],
            [(300, 350, 0.50, 3, "+"), (350, 400, 0.97, 6, "-")],
        )
        self.assertEqual(statistics["reliable_internal_intergenic_gap_count"], 1)

    def test_large_gap_is_fully_midpoint_partitioned_after_expansion(self) -> None:
        """Fill the complete reliable gap rather than leaving a central hole."""
        hints, _, _ = self.structure([
            self.candidate("left", 300, 400, 0.5),
            self.candidate("right", 1000, 1100, 0.9),
        ])
        inner = [
            (item.start, item.end)
            for item in hints
            if item.feature_type == "irpart" and 400 <= item.start < 1000
        ]
        self.assertEqual(inner, [(430, 700), (700, 970)])

    def test_odd_midpoint_assigns_central_base_left_without_gap(self) -> None:
        """Assign the central base of an odd reliable interval to the left."""
        hints, statistics, _ = self.structure(
            [
                self.candidate("left", 200, 300, 0.5),
                self.candidate("right", 501, 601, 0.9),
            ],
        )
        inner = [
            (item.start, item.end)
            for item in hints
            if item.feature_type == "irpart" and 300 <= item.start < 501
        ]
        self.assertEqual(inner, [(330, 401), (401, 471)])
        self.assertEqual(sum(end - start for start, end in inner), 141)

    def test_lone_candidate_gets_fixed_outer_flanks_not_edge_fills(self) -> None:
        """Give a lone candidate adaptive expansion and fixed outer irparts."""
        hints, statistics, _ = self.structure([
            self.candidate("only", 500, 600, 0.8, "-"),
        ])
        irparts = [item for item in hints if item.feature_type == "irpart"]
        self.assertEqual(
            [(item.start, item.end, item.score, item.strand) for item in irparts],
            [(370, 470, 0.8, "-"), (630, 730, 0.8, "-")],
        )
        expanded = [
            item for item in hints
            if item.feature_type == "genicpart" and item.extra_attributes
        ]
        self.assertEqual([(item.start, item.end) for item in expanded], [(470, 630)])
        self.assertNotEqual(irparts[0].start, 0)
        self.assertNotEqual(irparts[1].end, 2000)

    def test_short_contig_edges_shorten_outer_hints(self) -> None:
        """Clip both outer hints to a short contig and retain valid remnants."""
        hints, statistics, _ = self.structure(
            [self.candidate("only", 20, 280, 0.8)],
            sequence_length=300,
        )
        irparts = [item for item in hints if item.feature_type == "irpart"]
        self.assertEqual(irparts, [])
        self.assertEqual(statistics["expansions_clipped_by_contig_edge"], 2)

    def test_overlapping_candidates_emit_no_inter_candidate_hint(self) -> None:
        """Treat candidate overlap as an ineligible negative genomic gap."""
        hints, statistics, _ = self.structure([
            self.candidate("left", 200, 400, 0.5),
            self.candidate("right", 350, 500, 0.9),
        ])
        self.assertEqual(
            sum(item.feature_type == "genicpart" for item in hints), 2
        )
        self.assertEqual(
            [
                (item.start, item.end)
                for item in hints
                if item.feature_type == "irpart"
            ],
            [(70, 170), (530, 630)],
        )
        self.assertEqual(statistics["ambiguous_short_gap_count"], 1)

    def test_cdspart_overlap_shortens_or_omits_anchored_irpart(self) -> None:
        """Never move an irpart through stronger direct protein evidence."""
        hints, statistics, _ = self.structure(
            [self.candidate("only", 500, 600, 0.8)],
            cdspart_hints=(self.cdspart(430, 470),),
        )
        irparts = [item for item in hints if item.feature_type == "irpart"]
        self.assertEqual([(item.start, item.end) for item in irparts], [
            (370, 430), (630, 730),
        ])

    def test_minimum_length_filters_short_outer_hint(self) -> None:
        """Omit a contig-clipped outer irpart below its minimum length."""
        hints, statistics, _ = self.structure(
            [self.candidate("only", 50, 200, 0.5)],
            sequence_length=400,
            intergenic__minimum_hint_length_bp=30,
        )
        self.assertNotIn((0, 20), [
            (item.start, item.end) for item in hints if item.feature_type == "irpart"
        ])
        self.assertEqual(statistics["omitted_short_hints"], 1)

    def test_structure_output_is_deterministic_and_coordinates_convert(self) -> None:
        """Sort shuffled candidates stably and convert half-open GFF positions."""
        left = self.candidate("left", 100, 200, 0.5)
        right = self.candidate("right", 600, 700, 0.9)
        first, _, _ = self.structure([left, right])
        second, _, _ = self.structure([right, left])
        self.assertEqual(
            STAGE.render_hints_gff(first), STAGE.render_hints_gff(second)
        )
        genic = next(
            item for item in first
            if item.feature_type == "genicpart"
            and item.candidate_id == "left"
        )
        fields = STAGE.render_hints_gff([genic]).splitlines()[1].split("\t")
        self.assertEqual((fields[3], fields[4]), ("71", "230"))
        self.assertEqual(fields[1:3], ["P", "genicpart"])
        self.assertIn("grp=", fields[8])
        self.assertIn("pri=3", fields[8])

    def test_complete_and_partial_query_terminal_requests(self) -> None:
        """Use base uncertainty for complete queries and residues for partials."""
        candidate = self.candidate("only", 500, 600, 0.8)
        _, _, complete = self.structure([candidate])
        self.assertEqual(
            (complete[0]["n_additional_request_beyond_core_bp"],
             complete[0]["c_additional_request_beyond_core_bp"]),
            (30, 30),
        )
        partial = self.alignment(
            "partial", ((500, 600),), query_start=53, query_end=80,
            query_length=100, query_coverage=0.27,
        )
        _, _, rows = self.structure(
            [candidate], alignments={"only": [partial]}
        )
        self.assertEqual(rows[0]["missing_n_aa"], 53)
        self.assertEqual(rows[0]["missing_c_aa"], 20)
        self.assertEqual(rows[0]["n_projection_capped_bp"], 567)
        self.assertEqual(rows[0]["c_projection_capped_bp"], 281)

    def test_dynamic_intron_function_is_bounded_monotonic_and_audited(self) -> None:
        """Apply the normalized exponential independently and cap total space."""
        fractions = [index / 10 for index in range(11)]
        values = [STAGE.dynamic_intron_fraction(value, 2.0) for value in fractions]
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 1.0)
        self.assertEqual(values, sorted(values))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values))

        candidate = self.candidate("only", 500, 600, 0.8)
        internal = self.alignment(
            "internal", ((500, 600),), query_start=100, query_end=150,
            query_length=200, query_coverage=0.25,
        )
        _, _, rows = self.structure(
            [candidate], alignments={"only": [internal]},
            expansion__maximum_expansion_bp=300,
        )
        row = rows[0]
        self.assertEqual(row["n_missing_coding_bp"], 300)
        self.assertLessEqual(row["n_dynamic_intron_allowance_bp"], 500)
        self.assertGreater(
            row["n_projection_uncapped_bp"],
            row["n_missing_coding_bp"] + 30,
        )
        self.assertEqual(row["n_projection_capped_bp"], 300)
        self.assertEqual(row["n_projection_capped"], "true")

    def test_minus_complete_n_maps_base_request_to_genomic_right(self) -> None:
        """Map native query index 1 to a base-only reverse-strand right request."""
        candidate = self.candidate("only", 500, 600, 0.8, "-")
        alignment = self.alignment(
            "rev", ((500, 600),), strand="-", query_start=0,
            query_end=80, query_length=100,
        )
        with self.assertLogs(STAGE.LOGGER, level="DEBUG") as captured:
            _, _, rows = self.structure(
                [candidate], alignments={"only": [alignment]}
            )
        row = rows[0]
        self.assertEqual(row["minimum_reliable_query_start_0based"], 0)
        self.assertEqual(row["missing_n_aa"], 0)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 30)
        debug_text = "\n".join(captured.output)
        self.assertIn("strand=- min_qstart=1", debug_text)
        self.assertIn(
            "genomic_left_additional=281 genomic_right_additional=30",
            debug_text,
        )

    def test_minus_incomplete_c_expands_only_beyond_left_base_request(self) -> None:
        """Put reverse-strand missing-C extension on genomic left only."""
        candidate = self.candidate("only", 500, 600, 0.8, "-")
        alignment = self.alignment(
            "rev", ((500, 600),), strand="-", query_start=0,
            query_end=80, query_length=100,
        )
        _, _, rows = self.structure(
            [candidate], alignments={"only": [alignment]}
        )
        row = rows[0]
        self.assertEqual(row["missing_c_aa"], 20)
        self.assertEqual(row["c_additional_request_beyond_core_bp"], 281)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 30)

    def test_plus_incomplete_n_expands_only_beyond_left_base_request(self) -> None:
        """Put plus-strand missing-N extension on genomic left only."""
        candidate = self.candidate("only", 500, 600, 0.8, "+")
        alignment = self.alignment(
            "fwd", ((500, 600),), query_start=36,
            query_end=100, query_length=100,
        )
        _, _, rows = self.structure(
            [candidate], alignments={"only": [alignment]}
        )
        row = rows[0]
        self.assertEqual(row["missing_n_aa"], 36)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 435)
        self.assertEqual(row["c_additional_request_beyond_core_bp"], 30)

    def test_plus_incomplete_c_expands_only_beyond_right_base_request(self) -> None:
        """Put plus-strand missing-C extension on genomic right only."""
        candidate = self.candidate("only", 500, 600, 0.8, "+")
        alignment = self.alignment(
            "fwd", ((500, 600),), query_start=0,
            query_end=80, query_length=100,
        )
        _, _, rows = self.structure(
            [candidate], alignments={"only": [alignment]}
        )
        row = rows[0]
        self.assertEqual(row["missing_c_aa"], 20)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 30)
        self.assertEqual(row["c_additional_request_beyond_core_bp"], 281)

    def test_internal_gap_uses_only_two_facing_genomic_requests(self) -> None:
        """Exclude both candidates' outer-facing requests from competition."""
        left = self.candidate("left", 500, 600, 0.8, "-")
        right = self.candidate("right", 900, 1000, 0.8, "+")
        right_alignment = self.alignment(
            "right", ((900, 1000),), query_start=36,
            query_end=100, query_length=100,
        )

        def allocate(left_query_end: int) -> tuple[dict[str, object], dict[str, object]]:
            """Allocate the same gap with a variable outer-facing C request."""
            left_alignment = self.alignment(
                "left", ((500, 600),), strand="-", query_start=0,
                query_end=left_query_end, query_length=100,
            )
            _, _, rows = self.structure(
                [left, right],
                alignments={
                    "left": [left_alignment], "right": [right_alignment]
                },
            )
            by_id = {row["candidate_id"]: row for row in rows}
            return by_id["left"], by_id["right"]

        first_left, first_right = allocate(80)
        second_left, second_right = allocate(10)
        self.assertEqual(first_left["gap_facing_side"], "right")
        self.assertEqual(first_left["gap_facing_request_bp"], 30)
        self.assertEqual(first_right["gap_facing_side"], "left")
        self.assertEqual(first_right["gap_facing_request_bp"], 435)
        self.assertEqual(first_left["allocated_gap_facing_bp"], 12)
        self.assertEqual(first_right["allocated_gap_facing_bp"], 188)
        self.assertGreater(
            second_left["c_additional_request_beyond_core_bp"],
            first_left["c_additional_request_beyond_core_bp"],
        )
        self.assertEqual(
            (
                second_left["allocated_gap_facing_bp"],
                second_right["allocated_gap_facing_bp"],
            ),
            (12, 188),
        )

    def test_representative_alignment_not_extreme_start_controls_expansion(self) -> None:
        """Do not let a weaker query-start-one cross-hit suppress expansion."""
        candidate = self.candidate("only", 500, 600, 0.8)
        alignments = [
            self.alignment(
                "complete_n", ((500, 530),), query_start=0, query_end=70,
                identity=0.60,
            ),
            self.alignment(
                "later", ((540, 570),), query_start=25, query_end=90,
                identity=0.95,
            ),
            self.alignment(
                "weak_later", ((570, 600),), score=0.2,
                query_start=60, query_end=95,
            ),
        ]
        _, _, rows = self.structure(
            [candidate], alignments={"only": alignments}
        )
        row = rows[0]
        self.assertEqual(row["minimum_reliable_query_start_0based"], 0)
        self.assertEqual(row["maximum_reliable_query_end_exclusive"], 90)
        self.assertEqual(row["representative_alignment_id"], "later")
        self.assertEqual(row["missing_n_aa"], 25)
        self.assertGreater(row["n_projection_capped_bp"], 30)
        self.assertEqual(
            row["alignment_ids_used"], "complete_n;later"
        )

    def test_representative_parent_ranking_uses_complete_alignment_metrics(self) -> None:
        """Apply the documented parent-level ranking in deterministic order."""
        weights = {"identity": 0.5, "query_coverage": 0.5}
        alignments = [
            self.alignment(
                "identity_led", ((100, 150),), identity=0.90,
                query_coverage=0.45, aligned_query_aa=80, alignment_score=80,
            ),
            self.alignment(
                "coverage_led", ((100, 150),), identity=0.75,
                query_coverage=0.80, aligned_query_aa=70, alignment_score=70,
            ),
        ]
        self.assertEqual(
            STAGE._representative_terminal_alignment(alignments, weights).alignment_id,
            "coverage_led",
        )

        ranking_cases = (
            (
                self.alignment("damaged", ((100, 150),), stop_codons=1),
                self.alignment(
                    "intact", ((100, 150),), identity=0.1,
                    query_coverage=0.2,
                ),
                "intact",
            ),
            (
                self.alignment("frameshifted", ((100, 150),), frameshifts=1),
                self.alignment(
                    "unshifted", ((100, 150),), identity=0.1,
                    query_coverage=0.2,
                ),
                "unshifted",
            ),
            (
                self.alignment("short", ((100, 150),), aligned_query_aa=50),
                self.alignment("long", ((100, 150),), aligned_query_aa=80),
                "long",
            ),
            (
                self.alignment("low_score", ((100, 150),), alignment_score=20),
                self.alignment("high_score", ((100, 150),), alignment_score=30),
                "high_score",
            ),
            (
                self.alignment("z_parent", ((100, 150),)),
                self.alignment("a_parent", ((100, 150),)),
                "a_parent",
            ),
        )
        for first, second, expected in ranking_cases:
            with self.subTest(expected=expected):
                selected = STAGE._representative_terminal_alignment(
                    [first, second], weights
                )
                self.assertEqual(selected.alignment_id, expected)

    def test_plus_projection_uses_representative_cds_boundary_then_core_union(self) -> None:
        """Project from the parent CDS start and request only beyond-core bases."""
        candidate = self.candidate("only", 10000, 12000, 0.8, "+")
        alignment_a = self.alignment(
            "alignment_a", ((10000, 11500),), query_start=190,
            query_end=700, query_length=1000, query_coverage=0.45,
            identity=0.90,
        )
        alignment_b = self.alignment(
            "alignment_b", ((10150, 12000),), query_start=242,
            query_end=850, query_length=1000, query_coverage=0.80,
            identity=0.75,
        )
        hints, _, rows = self.structure(
            [candidate], sequence_length=20000,
            alignments={"only": [alignment_a, alignment_b]},
            expansion__base_boundary_uncertainty_bp=174,
            expansion__dynamic_intron_allowance={"shape": 2.0, "maximum_bp": 0},
        )
        row = rows[0]
        self.assertEqual(row["representative_alignment_id"], "alignment_b")
        self.assertAlmostEqual(row["representative_composite_score"], 0.775)
        self.assertEqual(row["representative_genomic_start_0based"], 10150)
        self.assertEqual(row["n_representative_anchor_0based"], 10150)
        self.assertEqual(row["n_projection_capped_bp"], 900)
        self.assertEqual(row["n_predicted_boundary_0based"], 9250)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 750)
        expanded = next(hint for hint in hints if hint.feature_type == "genicpart")
        self.assertEqual(expanded.start, 9250)

    def test_projection_contained_inside_core_requests_no_additional_space(self) -> None:
        """Do not double-count a representative projection already in the core."""
        candidate = self.candidate("only", 10000, 12000, 0.8, "+")
        representative = self.alignment(
            "representative", ((10300, 12000),), query_start=66,
            query_end=1000, query_length=1000, query_coverage=0.934,
        )
        hints, _, rows = self.structure(
            [candidate], sequence_length=20000,
            alignments={"only": [representative]},
            expansion__base_boundary_uncertainty_bp=2,
            expansion__dynamic_intron_allowance={"shape": 2.0, "maximum_bp": 0},
        )
        row = rows[0]
        self.assertEqual(row["n_projection_capped_bp"], 200)
        self.assertEqual(row["n_predicted_boundary_0based"], 10100)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 0)
        expanded = next(hint for hint in hints if hint.feature_type == "genicpart")
        self.assertEqual(expanded.start, 10000)

    def test_capped_projection_competes_only_for_part_beyond_core(self) -> None:
        """Convert a 1500-bp capped projection with 1200 bp in-core to 300 bp."""
        left = self.candidate("left", 7000, 8000, 0.8, "+")
        candidate = self.candidate("right", 9000, 12000, 0.8, "+")
        left_alignment = self.alignment(
            "left", ((7000, 8000),), query_start=0,
            query_end=1000, query_length=1000,
        )
        representative = self.alignment(
            "representative", ((10200, 12000),), query_start=600,
            query_end=1000, query_length=1000, query_coverage=0.40,
        )
        _, _, rows = self.structure(
            [left, candidate], sequence_length=20000,
            alignments={"left": [left_alignment], "right": [representative]},
            expansion__base_boundary_uncertainty_bp=0,
            expansion__dynamic_intron_allowance={"shape": 2.0, "maximum_bp": 0},
            expansion__maximum_expansion_bp=1500,
        )
        row = next(item for item in rows if item["candidate_id"] == "right")
        self.assertEqual(row["n_projection_capped_bp"], 1500)
        self.assertEqual(row["n_predicted_boundary_0based"], 8700)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 300)
        self.assertEqual(row["gap_facing_side"], "left")
        self.assertEqual(row["gap_facing_request_bp"], 300)
        self.assertEqual(row["n_allocated_additional_bp"], 300)

    def test_minus_projection_anchors_n_at_cds_end_and_c_at_cds_start(self) -> None:
        """Map representative biological termini to reverse genomic sides."""
        candidate = self.candidate("only", 10000, 12000, 0.8, "-")
        representative = self.alignment(
            "representative", ((10100, 11800),), strand="-", query_start=100,
            query_end=800, query_length=1000, query_coverage=0.70,
        )
        hints, _, rows = self.structure(
            [candidate], sequence_length=20000,
            alignments={"only": [representative]},
            expansion__base_boundary_uncertainty_bp=0,
            expansion__dynamic_intron_allowance={"shape": 2.0, "maximum_bp": 0},
        )
        row = rows[0]
        self.assertEqual(row["n_representative_anchor_0based"], 11800)
        self.assertEqual(row["n_predicted_boundary_0based"], 12100)
        self.assertEqual(row["n_additional_request_beyond_core_bp"], 100)
        self.assertEqual(row["c_representative_anchor_0based"], 10100)
        self.assertEqual(row["c_predicted_boundary_0based"], 9500)
        self.assertEqual(row["c_additional_request_beyond_core_bp"], 500)
        expanded = next(hint for hint in hints if hint.feature_type == "genicpart")
        self.assertEqual((expanded.start, expanded.end), (9500, 12100))

    def test_representative_projection_rejects_missing_or_invalid_cds_span(self) -> None:
        """Require authoritative nonempty, increasing representative CDS blocks."""
        candidate = self.candidate("only", 100, 200, 0.8, "+")
        for intervals in ((), ((150, 150),)):
            with self.subTest(intervals=intervals):
                alignment = self.alignment("bad", intervals)
                with self.assertRaisesRegex(ValueError, "CDS interval"):
                    self.structure(
                        [candidate], alignments={"only": [alignment]}
                    )

    def test_multiple_alignments_extend_boundaries_and_ignore_weak_outlier(self) -> None:
        """Aggregate min/max per query while excluding weak extreme evidence."""
        candidate = self.candidate("only", 500, 600, 0.8)
        alignments = [
            self.alignment("a", ((500, 540),), query_start=20, query_end=70),
            self.alignment("b", ((550, 600),), query_start=10, query_end=95),
            self.alignment(
                "weak", ((500, 600),), score=0.2, query_start=80,
                query_end=90,
            ),
        ]
        _, statistics, rows = self.structure(
            [candidate], alignments={"only": alignments}
        )
        self.assertEqual(rows[0]["minimum_reliable_query_start_0based"], 10)
        self.assertEqual(rows[0]["maximum_reliable_query_end_exclusive"], 95)
        self.assertEqual(rows[0]["reliable_alignment_count"], 2)
        self.assertEqual(statistics["supporting_alignment_count"], 2)

    def test_different_query_lengths_are_combined_per_query(self) -> None:
        """Never subtract a coordinate from an unrelated query length."""
        candidate = self.candidate("only", 500, 600, 0.8)
        alignments = [
            self.alignment(
                "short", ((500, 550),), query_id="short", query_start=5,
                query_end=90, query_length=100,
            ),
            self.alignment(
                "long", ((550, 600),), query_id="long", query_start=20,
                query_end=180, query_length=220,
            ),
        ]
        _, _, rows = self.structure(
            [candidate], alignments={"only": alignments}
        )
        self.assertEqual(rows[0]["representative_alignment_id"], "long")
        self.assertEqual(rows[0]["missing_n_aa"], 20)
        self.assertEqual(rows[0]["missing_c_aa"], 40)
        self.assertEqual(rows[0]["query_length_used"], "220")

    def test_reverse_strand_maps_n_and_c_to_opposite_genomic_sides(self) -> None:
        """Map reverse N expansion rightward and C expansion leftward."""
        candidate = self.candidate("only", 500, 600, 0.8, "-")
        alignment = self.alignment(
            "rev", ((500, 600),), strand="-", query_start=10,
            query_end=80, query_length=100,
        )
        hints, _, rows = self.structure(
            [candidate], alignments={"only": [alignment]}
        )
        expanded = next(
            item for item in hints
            if item.feature_type == "genicpart" and item.extra_attributes
        )
        self.assertEqual(expanded.start, 219)
        self.assertEqual(expanded.end, 765)
        self.assertEqual(rows[0]["n_allocated_additional_bp"], 165)
        self.assertEqual(rows[0]["c_allocated_additional_bp"], 281)

    def test_expansion_cap_and_proportional_rounding_preserve_gap(self) -> None:
        """Cap requests and floor the left proportional share deterministically."""
        left = self.candidate("left", 100, 200, 0.8)
        right = self.candidate("right", 401, 501, 0.8)
        left_alignment = self.alignment(
            "left_a", ((100, 200),), query_start=0, query_end=10,
            query_length=200, query_coverage=0.95,
        )
        right_alignment = self.alignment(
            "right_a", ((401, 501),), query_start=100, query_end=200,
            query_length=200, query_coverage=0.5,
        )
        _, statistics, rows = self.structure(
            [left, right],
            alignments={"left": [left_alignment], "right": [right_alignment]},
            expansion__maximum_expansion_bp=300,
        )
        by_id = {row["candidate_id"]: row for row in rows}
        # Available internal expansion is 101 bp; equal capped requests split
        # 50/51 with the deterministic remainder on the right.
        self.assertEqual(by_id["left"]["c_allocated_additional_bp"], 50)
        self.assertEqual(by_id["right"]["n_allocated_additional_bp"], 51)
        self.assertEqual(by_id["left"]["right_final_gap_bp"], 100)
        self.assertEqual(
            statistics["expansions_reduced_by_neighbor_competition"], 2
        )

    def test_one_final_interval_genicpart_preserves_candidate_score(self) -> None:
        """Emit one final-interval genicpart at the unchanged core score."""
        hints, _, _ = self.structure([
            self.candidate("only", 500, 600, 0.8)
        ])
        genic = [item for item in hints if item.feature_type == "genicpart"]
        self.assertEqual(len(genic), 1)
        self.assertEqual((genic[0].start, genic[0].end), (470, 630))
        self.assertEqual(genic[0].score, 0.8)
        self.assertEqual(genic[0].strand, "+")
        self.assertEqual(genic[0].source, "P")
        self.assertEqual(genic[0].group_id, "record_key.only.genicpart.expanded")
        gff = STAGE.render_hints_gff(genic)
        self.assertEqual(gff.count("ID="), 1)

    def test_core_and_expanded_genicpart_scores_are_exact(self) -> None:
        """Emit full-score core and exactly fraction-scaled expanded evidence."""
        hints, _, _ = self.structure(
            [self.candidate("only", 500, 600, 0.8)],
            genicpart__mode="core_and_expanded",
            genicpart__expanded_score_fraction=0.5,
        )
        genic = sorted(
            (item for item in hints if item.feature_type == "genicpart"),
            key=lambda item: (item.start, item.end),
        )
        self.assertEqual(len(genic), 2)
        self.assertEqual({item.score for item in genic}, {0.8, 0.4})
        self.assertEqual(
            {(item.start, item.end) for item in genic},
            {(500, 600), (470, 630)},
        )

    def test_genicpart_toggle_does_not_change_candidate_metadata(self) -> None:
        """Keep the authoritative candidate contract independent of GFF hints."""
        candidate = self.candidate("only", 500, 600, 0.8)
        _, _, enabled = self.structure([candidate])
        _, _, disabled = self.structure(
            [candidate], genicpart__enabled=False
        )
        self.assertEqual(enabled, disabled)
        disabled_hints, _, _ = self.structure(
            [candidate], genicpart__enabled=False
        )
        self.assertFalse(
            any(item.feature_type == "genicpart" for item in disabled_hints)
        )

    def test_top_n_one_ranks_identity_before_coverage(self) -> None:
        """Select the highest-identity parent before considering coverage."""
        self.config["candidate_structure_hints"]["alignments"]["use"] = 1
        alignments = {
            "coverage_best": self.alignment(
                "coverage_best", ((100, 150),), query_coverage=1.0,
                identity=0.95,
            ),
            "identity_best": self.alignment(
                "identity_best", ((200, 250),), query_coverage=0.9,
                identity=1.0,
            ),
        }
        result = self.process(
            members={"cand1": ("identity_best", "coverage_best")},
            alignments=alignments,
        )
        cdsparts = [
            item for item in result.hints if item.feature_type == "CDSpart"
        ]
        self.assertEqual(
            {item.alignment_id for item in cdsparts}, {"identity_best"}
        )
        rows = {
            row["parent_alignment_id"]: row
            for row in result.alignment_rankings
        }
        self.assertEqual(rows["identity_best"]["selected_rank"], 1)
        self.assertEqual(
            rows["identity_best"]["selected_for_structural_hints"], "true"
        )
        self.assertEqual(rows["coverage_best"]["selected_rank"], 2)
        self.assertEqual(rows["coverage_best"]["exclusion_reason"], "outside_top_n")

    def test_top_n_three_emits_three_independent_parent_groups(self) -> None:
        """Keep each of three selected parent alignments in its own group."""
        self.config["candidate_structure_hints"]["alignments"]["use"] = 3
        alignments = {
            f"aln{index}": self.alignment(
                f"aln{index}", ((100 * index, 100 * index + 50),),
                query_coverage=1.0 - index / 10,
            )
            for index in range(1, 4)
        }
        result = self.process(
            members={"cand1": tuple(reversed(tuple(alignments)))},
            alignments=alignments,
        )
        cdsparts = [
            item for item in result.hints if item.feature_type == "CDSpart"
        ]
        self.assertEqual(len(cdsparts), 3)
        self.assertEqual(len({item.group_id for item in cdsparts}), 3)
        self.assertEqual(
            [row["selected_rank"] for row in result.alignment_rankings],
            [1, 2, 3],
        )

    def test_all_and_top_n_change_written_cdspart_parent_groups(self) -> None:
        """Prove all/1/2/3 limits change complete-parent GFF emission."""
        alignments = {
            f"parent{index}": self.alignment(
                f"parent{index}",
                (
                    (1000 + index * 20, 1010 + index * 20),
                    (1100 + index * 20, 1110 + index * 20),
                ),
                identity=1.0 - index / 100,
                query_coverage=0.70 + index / 100,
                aligned_query_aa=100 - index,
                alignment_score=200.0 - index,
            )
            for index in range(1, 5)
        }
        members = {"cand1": tuple(reversed(tuple(alignments)))}
        observed_groups: dict[str, set[str]] = {}
        observed_cdspart_lines: dict[str, set[str]] = {}
        for configured_use, expected_count in (
            ("all", 4), (1, 1), (2, 2), (3, 3)
        ):
            with self.subTest(configured_use=configured_use):
                self.config["candidate_structure_hints"]["alignments"][
                    "use"
                ] = configured_use
                result = self.process(members=members, alignments=alignments)
                gff = STAGE.render_hints_gff(result.hints)
                label = str(configured_use)
                (self.root / f"hints.use_{label}.gff3").write_text(
                    gff, encoding="utf-8"
                )
                cdspart_lines = [
                    line.split("\t")
                    for line in gff.splitlines()
                    if line and not line.startswith("#")
                    and line.split("\t")[2] == "CDSpart"
                ]
                groups = {
                    STAGE._parse_gff_attributes(fields[8])["grp"]
                    for fields in cdspart_lines
                }
                observed_groups[label] = groups
                observed_cdspart_lines[label] = {
                    "\t".join(fields) for fields in cdspart_lines
                }
                self.assertEqual(len(groups), expected_count)
                # Every chosen parent contributes both complete CDS children.
                self.assertEqual(len(cdspart_lines), expected_count * 2)
                rows = result.alignment_rankings
                self.assertEqual(
                    sum(row["selected_for_hints"] == "true" for row in rows),
                    expected_count,
                )
                self.assertTrue(all(
                    row["configured_alignments_use"] == configured_use
                    and row["number_of_available_parent_alignments"] == 4
                    and row["number_of_selected_parent_alignments"]
                    == expected_count
                    for row in rows
                ))
        self.assertEqual(
            observed_groups["1"],
            {"record_key.parent1"},
        )
        self.assertEqual(
            observed_groups["3"],
            {
                "record_key.parent1", "record_key.parent2",
                "record_key.parent3",
            },
        )
        self.assertEqual(
            observed_groups["all"],
            {
                "record_key.parent1", "record_key.parent2",
                "record_key.parent3", "record_key.parent4",
            },
        )
        self.assertLessEqual(
            observed_cdspart_lines["1"], observed_cdspart_lines["3"]
        )
        self.assertLessEqual(
            observed_cdspart_lines["3"], observed_cdspart_lines["all"]
        )
        added_by_top_three = (
            observed_cdspart_lines["3"] - observed_cdspart_lines["1"]
        )
        self.assertEqual(len(added_by_top_three), 4)
        self.assertTrue(all(
            "grp=record_key.parent2" in line
            or "grp=record_key.parent3" in line
            for line in added_by_top_three
        ))
        added_by_all = (
            observed_cdspart_lines["all"] - observed_cdspart_lines["3"]
        )
        self.assertEqual(len(added_by_all), 2)
        self.assertTrue(all(
            "grp=record_key.parent4" in line for line in added_by_all
        ))

    def test_representative_parent_drives_expansion_after_top_n(self) -> None:
        """Keep all support provenance but use one parent for both termini."""
        self.config["candidate_structure_hints"]["genicpart"]["enabled"] = True
        self.config["candidate_structure_hints"]["alignments"]["use"] = 1
        self.candidates["cand1"] = self.candidate(
            "cand1", 500, 700, 0.8
        )
        alignments = {
            "n_complete": self.alignment(
                "n_complete", ((500, 550),), query_start=0, query_end=60,
                query_length=100, query_coverage=1.0,
            ),
            "c_complete": self.alignment(
                "c_complete", ((650, 700),), query_start=40, query_end=100,
                query_length=100, query_coverage=0.9,
            ),
        }
        result = self.process(
            members={"cand1": ("c_complete", "n_complete")},
            alignments=alignments,
        )
        self.assertEqual(
            {
                item.alignment_id for item in result.hints
                if item.feature_type == "CDSpart"
            },
            {"n_complete"},
        )
        diagnostic = result.diagnostics[0]
        self.assertEqual(
            diagnostic["alignment_ids_used"], "c_complete;n_complete"
        )
        self.assertEqual(diagnostic["missing_n_aa"], 0)
        self.assertEqual(diagnostic["missing_c_aa"], 40)
        self.assertEqual(diagnostic["representative_alignment_id"], "n_complete")

    def test_alignment_use_all_selects_every_parent(self) -> None:
        """Keep all independent parent groups without hidden hard filters."""
        alignments = [
            self.alignment("a", ((100, 150),), query_coverage=0.2),
            self.alignment("b", ((200, 250),), identity=0.3),
            self.alignment("c", ((300, 350),), frameshifts=2),
        ]
        ranked = STAGE.rank_parent_alignments(
            "cand1", "+", alignments, {"enabled": True, "use": "all"}
        )
        self.assertTrue(all(item.selected for item in ranked))
        self.assertEqual({item.alignment.alignment_id for item in ranked}, {"a", "b", "c"})

    def test_top_n_larger_than_available_selects_every_parent(self) -> None:
        """Treat N as an upper bound when fewer accepted parents exist."""
        alignments = [
            self.alignment("a", ((100, 150),)),
            self.alignment("b", ((200, 250),)),
        ]
        ranked = STAGE.rank_parent_alignments(
            "cand1", "+", alignments, {"enabled": True, "use": 3}
        )
        self.assertTrue(all(item.selected for item in ranked))
        self.assertTrue(all(
            item.number_of_available_parent_alignments == 2
            and item.number_of_selected_parent_alignments == 2
            for item in ranked
        ))

    def test_intron_hints_disabled_by_default(self) -> None:
        """Emit no introns when the optional mode remains disabled."""
        result = self.process(alignments={
            "aln1": self.alignment(
                "aln1", ((100, 150), (200, 250)), phases=("0", "0")
            )
        })
        self.assertFalse(any(item.feature_type == "intron" for item in result.hints))
        self.assertEqual(result.alignment_rankings[0]["emitted_intron_hints"], 0)

    def test_enabled_introns_are_exact_same_parent_gaps_on_both_strands(self) -> None:
        """Emit exact plus/minus gaps while retaining each parent strand."""
        self.config["candidate_structure_hints"]["genicpart"]["enabled"] = True
        self.config["candidate_structure_hints"]["intron"]["enabled"] = True
        self.candidates["cand1"] = self.candidate(
            "cand1", 100, 250, 0.8
        )
        for strand in ("+", "-"):
            with self.subTest(strand=strand):
                alignment = self.alignment(
                    "aln1", ((100, 150), (200, 250)), strand=strand,
                    phases=("0", "1"),
                )
                result = self.process(alignments={"aln1": alignment})
                introns = [
                    item for item in result.hints if item.feature_type == "intron"
                ]
                self.assertEqual(
                    [(item.start, item.end, item.strand) for item in introns],
                    [(150, 200, strand)],
                )
                cdspart_groups = {
                    item.group_id for item in result.hints
                    if item.feature_type == "CDSpart"
                }
                self.assertEqual({introns[0].group_id}, cdspart_groups)

    def test_introns_never_bridge_distinct_parent_groups(self) -> None:
        """Do not infer a gap between CDS children from different parents."""
        self.config["candidate_structure_hints"]["alignments"]["use"] = 2
        self.config["candidate_structure_hints"]["genicpart"]["enabled"] = True
        self.config["candidate_structure_hints"]["intron"]["enabled"] = True
        self.candidates["cand1"] = self.candidate(
            "cand1", 100, 250, 0.8
        )
        result = self.process(
            members={"cand1": ("left", "right")},
            alignments={
                "left": self.alignment("left", ((100, 150),)),
                "right": self.alignment("right", ((200, 250),)),
            },
        )
        self.assertFalse(any(item.feature_type == "intron" for item in result.hints))

    def test_every_intron_score_policy(self) -> None:
        """Resolve parent, adjacent-minimum, and fixed intron scores."""
        self.assertEqual(
            STAGE._intron_score("parent_alignment", 0.9, 0.7, 0.8, 0.5),
            0.9,
        )
        self.assertEqual(
            STAGE._intron_score("adjacent_minimum", 0.9, 0.7, 0.8, 0.5),
            0.7,
        )
        self.assertEqual(
            STAGE._intron_score("fixed", 0.9, 0.7, 0.8, 0.5),
            0.5,
        )

    def test_extrinsic_generator_class_counts_syntax_and_concavity(self) -> None:
        """Generate N classes with valid rows and concave log increments."""
        config = copy.deepcopy(STAGE.DEFAULT_CONFIG["extrinsic_score_classes"])
        tables = generate_score_class_tables(config)
        expected_classes = len(config["thresholds"]) + 1
        for table in tables.values():
            self.assertEqual(len(table.thresholds), expected_classes - 1)
            self.assertEqual(len(table.multipliers), expected_classes)
            self.assertTrue(all(
                right > left
                for left, right in zip(table.multipliers, table.multipliers[1:])
            ))
        template = (
            "[SOURCES]\nM RM E W P\n[GENERAL]\n"
            + "\n".join(
                f"{hint_type} 1 1 M 1 1 RM 1 1 E 1 1 W 1 1 P 1 1"
                for hint_type in ("CDSpart", "intron", "genicpart", "irpart")
            )
            + "\n"
        )
        rendered, rendered_tables = render_generated_extrinsic_cfg(
            template, config
        )
        validate_generated_cfg_rows(rendered, rendered_tables)
        cdspart_logs = tables["CDSpart"].log10_multipliers
        low_increment = cdspart_logs[1] - cdspart_logs[0]
        high_increment = cdspart_logs[-1] - cdspart_logs[-2]
        self.assertGreater(low_increment, high_increment)

    def test_deprecated_fixed_distance_options_are_strictly_rejected(self) -> None:
        """Reject obsolete settings instead of silently reinterpreting them."""
        path = self.root / "deprecated.yaml"
        payload = {
            "pipeline": {"output_root": "output"},
            "upstream": {"candidates_manifest": "manifest.json"},
            "candidate_structure_hints": {
                "intergenic": {"intergenic_hint_size_bp": 999}
            },
        }
        path.write_text(STAGE.yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(
            STAGE.HintConfigurationError, "unknown YAML key"
        ):
            STAGE.load_hint_config(path)

    def test_wrapper_is_fixed_argument_free_and_never_runs_augustus(self) -> None:
        """Keep the Slurm wrapper fixed, environment-first, and tool-free."""
        wrapper = SRC / "hd_gene_prediction/03_hints/run_hints.sh"
        text = wrapper.read_text(encoding="utf-8")
        self.assertLess(
            text.index('source "${ENV_FILE}"'),
            text.index('CONFIG_PATH="${PROJECT_ROOT}'),
        )
        self.assertIn('if [[ $# -ne 0 ]]', text)
        self.assertNotIn('"$@"', text)
        self.assertNotIn("getopts", text)
        executable_lines = [
            line for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertFalse(any("augustus" in line.lower() for line in executable_lines))


if __name__ == "__main__":
    unittest.main()
