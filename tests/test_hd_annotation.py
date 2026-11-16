"""Behavioral tests for the HPC homeodomain annotation pipeline."""

from __future__ import annotations

import tempfile
import unittest
import ssl
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from scripts.hd_annotation.clipping import choose_af3_construct, choose_construct
from scripts.hd_annotation.cli import (
    SUMMARY_COLUMNS,
    _prepare_output_directory,
    _selected_candidate_columns,
)
from scripts.hd_annotation.cnls_mapper import (
    CNLSHit,
    _MappedRecord,
    _summary_columns_by_key,
    _tls_context,
    merge_overlapping_hits,
    parse_cnls_html,
)
from scripts.hd_annotation.config import (
    ConfigError,
    DeepLocConfig,
    DomainConfig,
    HmmerConfig,
    InternalThresholdConfig,
    PlotConfig,
    PostFilterConfig,
    load_config,
)
from scripts.hd_annotation.deeploc import build_deeploc_command, parse_deeploc_table
from scripts.hd_annotation.fasta import (
    ProteinRecord,
    write_clipped_records_from_rows,
    write_records_from_rows,
)
from scripts.hd_annotation.hd_types import parse_standard_header
from scripts.hd_annotation.hmmer import (
    HmmerHit,
    build_hmmsearch_command,
    cluster_hd_candidates,
    parse_domtblout,
    read_hmm_metadata,
    select_best_candidate,
    validate_internal_threshold_metadata,
)
from scripts.hd_annotation.plotting import create_plots
from scripts.hd_annotation.summaries import build_nls_group_counts


class HDAnnotationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_standard_header_grouping_and_hd_normalization(self) -> None:
        parsed = parse_standard_header(
            "Aax_HD1_pred_augustus_g284_p284_ScJCM22674_F_GCA_001599475"
        )
        self.assertEqual(parsed.sublocus, "Aax")
        self.assertEqual(parsed.raw_header_hd_type, "HD1")
        self.assertEqual(parsed.normalized_hd_type, "HD1")
        self.assertEqual(parsed.analysis_group, "AaHD1")
        self.assertEqual(parse_standard_header("Ab7_HD2.2_x").analysis_group, "AbHD2")
        self.assertEqual(parse_standard_header("Aa3_HD1.1_x").analysis_group, "AaHD1")

    def test_named_hmm_routing_and_undefined_reference_validation(self) -> None:
        fasta = self.root / "proteins.faa"
        fasta.write_text(">Aax_HD1_x\nAAAA\n", encoding="utf-8")
        for name in ("pfam.hmm", "kn.hmm"):
            (self.root / name).write_text("HMMER3/f\n", encoding="utf-8")
        raw = {
            "inputs": [{"name": "all", "fasta": str(fasta)}],
            "hmms": {
                "pfam": {"path": str(self.root / "pfam.hmm"), "source": "PFAM"},
                "kn": {"path": str(self.root / "kn.hmm"), "source": "KN"},
            },
            "hmm_routing": {
                "AaHD1": ["pfam", "kn"],
                "AaHD2": ["kn"],
                "AbHD1": ["pfam"],
                "AbHD2": ["pfam"],
            },
            "hmmer": {"cpus": 2},
            "hd_candidates": {"overlap_fraction": 0.5},
            "output": {"outdir": str(self.root / "out")},
        }
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_config(path)
        self.assertEqual(config.hmm_routing["AaHD1"], ("pfam", "kn"))

        raw["hmm_routing"]["AaHD1"] = ["undefined"]
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "undefined HMM"):
            load_config(path)

    def test_domtbl_uses_alignment_coordinates_and_calculates_hmm_coverage(self) -> None:
        table = self.root / "hits.domtblout"
        table.write_text(
            "protein - 300 model PF00046 60 1e-20 50 0 1 1 1e-20 1e-20 45 0 "
            "2 55 101 153 90 170 0.99 example hit\n",
            encoding="utf-8",
        )
        profile = DomainConfig("pfam", self.root / "pfam.hmm", "PFAM")
        hits = parse_domtblout(table, "all", profile)
        hit = hits[0]
        self.assertEqual((hit.selected_hd_start, hit.selected_hd_end), (101, 153))
        self.assertEqual((hit.env_from, hit.env_to), (90, 170))
        self.assertEqual(hit.hmm_model_length, 60)
        self.assertEqual(hit.hmm_alignment_length, 54)
        self.assertAlmostEqual(hit.hmm_coverage, 0.9)
        self.assertEqual(hit.sequence_alignment_length, 53)

    def test_overlapping_profile_hits_form_one_candidate_with_representative_coordinates(self) -> None:
        broad = self.hit(80, 200, "broad", ievalue=1e-5, bitscore=40, coverage=0.95)
        best = self.hit(100, 150, "best", ievalue=1e-20, bitscore=35, coverage=0.8)
        other = self.hit(120, 170, "other", ievalue=1e-10, bitscore=60, coverage=0.9)
        candidates = cluster_hd_candidates([broad, best, other], 0.5)
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(candidate.number_of_supporting_hmms, 3)
        self.assertEqual(candidate.support_union_start, 80)
        self.assertEqual(candidate.support_union_end, 200)
        self.assertEqual((candidate.support_intersection_start, candidate.support_intersection_end), (120, 150))
        self.assertEqual(candidate.representative_hit.domain_id, "best")
        self.assertEqual(
            (candidate.representative_hit.selected_hd_start, candidate.representative_hit.selected_hd_end),
            (100, 150),
        )

    def test_separate_intervals_form_two_biological_candidates(self) -> None:
        candidates = cluster_hd_candidates(
            [self.hit(100, 150, "one"), self.hit(130, 170, "two"), self.hit(250, 300, "three")],
            0.5,
        )
        self.assertEqual(len(candidates), 2)

    def test_shortly_overlapping_domains_remain_separate_and_strongest_is_selected(self) -> None:
        weak_early = self.hit(100, 150, "early", ievalue=1e-8)
        strong_late = self.hit(145, 195, "late", ievalue=1e-20)
        candidates = cluster_hd_candidates([weak_early, strong_late], 0.5)
        self.assertEqual([(item.support_union_start, item.support_union_end) for item in candidates], [(100, 150), (145, 195)])
        self.assertIs(select_best_candidate(candidates), candidates[1])

    def test_selected_envelope_uses_only_selected_profile_fragments(self) -> None:
        selected = replace(
            self.hit(100, 150, "kn", ievalue=1e-20),
            env_from=98,
            env_to=152,
        )
        broad_support = replace(
            self.hit(105, 155, "hox", ievalue=1e-8),
            env_from=75,
            env_to=165,
        )
        candidate = cluster_hd_candidates([selected, broad_support], 0.5)[0]
        columns = _selected_candidate_columns(
            candidate,
            400,
            {
                "kn": DomainConfig("kn", self.root / "kn.hmm", expected_hd_types=("HD1",)),
                "hox": DomainConfig("hox", self.root / "hox.hmm", expected_hd_types=("HD1",)),
            },
            "HD1",
        )
        self.assertEqual((columns["selected_env_from"], columns["selected_env_to"]), (98, 152))
        self.assertEqual((columns["selected_hd_start"], columns["selected_hd_end"]), (100, 155))
        self.assertEqual((columns["selected_profile_ali_from"], columns["selected_profile_ali_to"]), (100, 150))
        self.assertEqual(columns["selected_env_minus_ali"], 4)

    def test_hmm_metadata_exposes_seed_build_provenance(self) -> None:
        profile = self.root / "pfam.hmm"
        profile.write_text(
            "HMMER3/f\nNAME  Homeodomain\nACC   PF00046.36\nLENG  57\n"
            "NSEQ  136\nBM    hmmbuild HMM.ann SEED.ann\nHMM          A C\n",
            encoding="utf-8",
        )
        metadata = read_hmm_metadata(profile)
        self.assertEqual(metadata["hmm_accession"], "PF00046.36")
        self.assertEqual(metadata["hmm_model_length"], 57)
        self.assertEqual(metadata["hmm_training_sequence_count"], 136)
        self.assertEqual(metadata["hmm_build_command"], "hmmbuild HMM.ann SEED.ann")

    def test_collinear_same_hmm_fragments_form_one_candidate_and_union_boundary(self) -> None:
        first = replace(
            self.hit(112, 142, "deg", coverage=0.31),
            hmm_from=2,
            hmm_to=32,
            hmm_alignment_length=31,
            hmm_coverage=0.31,
        )
        second = replace(
            self.hit(143, 189, "deg", coverage=0.41),
            hmm_from=52,
            hmm_to=92,
            hmm_alignment_length=41,
            hmm_coverage=0.41,
        )
        candidates = cluster_hd_candidates([first, second], 0.5, 100, 20)
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(candidate.selected_hmm_fragment_count, 2)
        self.assertAlmostEqual(candidate.selected_hmm_coverage, 0.72)
        self.assertEqual((candidate.support_union_start, candidate.support_union_end), (112, 189))
        self.assertEqual(candidate.to_dict()["selected_hd_end"], 189)

    def test_collinear_fragment_overlap_is_joined_but_tandem_hmm_restart_is_not(self) -> None:
        first = replace(self.hit(112, 161, "deg"), hmm_from=3, hmm_to=52)
        second = replace(self.hit(155, 182, "deg"), hmm_from=65, hmm_to=92)
        self.assertEqual(len(cluster_hd_candidates([first, second], 0.5, 100, 20)), 1)

        tandem = replace(second, ali_from=250, ali_to=300, hmm_from=3, hmm_to=52)
        self.assertEqual(len(cluster_hd_candidates([first, tandem], 0.5, 100, 20)), 2)

    def test_fragment_limits_are_strictly_validated(self) -> None:
        payload = self.minimal_config()
        payload["hd_candidates"] = {
            "overlap_fraction": 0.5,
            "fragment_max_sequence_gap": 100,
            "fragment_max_sequence_overlap": 20,
        }
        path = self.root / "fragment_config.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        config = load_config(path)
        self.assertEqual(config.hd_candidates.fragment_max_sequence_gap, 100)
        self.assertEqual(config.hd_candidates.fragment_max_sequence_overlap, 20)

        payload["hd_candidates"]["fragment_max_sequence_gap"] = -1
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "non-negative integer"):
            load_config(path)

    def test_representative_ties_use_bitscore_then_coverage_then_coordinates(self) -> None:
        low_bits = self.hit(100, 150, "low", ievalue=1e-10, bitscore=40, coverage=1.0)
        low_coverage = self.hit(101, 151, "lowcov", ievalue=1e-10, bitscore=50, coverage=0.7)
        winner = self.hit(99, 149, "winner", ievalue=1e-10, bitscore=50, coverage=0.9)
        candidate = cluster_hd_candidates([low_bits, low_coverage, winner], 0.5)[0]
        self.assertEqual(candidate.representative_hit.domain_id, "winner")

    def test_af3_post_hd_disorder_clipping(self) -> None:
        decision = choose_af3_construct(300, 100, 150, [(20, 30), (201, 250)])
        self.assertEqual(decision.clip_position, 200)
        self.assertEqual(decision.clipped_length, 200)
        self.assertEqual(decision.removed_length, 100)
        self.assertEqual(decision.clipping_reason, "first_post_hd_mobidb_disorder")

    def test_no_post_hd_disorder_keeps_full_length(self) -> None:
        decision = choose_af3_construct(300, 100, 150, [(20, 30)])
        self.assertEqual(decision.clipped_length, 300)
        self.assertEqual(decision.clipping_reason, "no_post_hd_disorder_keep_full_length")

    def test_disorder_overlapping_hd_never_truncates_hd(self) -> None:
        decision = choose_af3_construct(300, 100, 150, [(140, 240)])
        self.assertEqual(decision.clipped_length, 150)
        self.assertEqual(decision.clipping_reason, "disorder_overlaps_hd_retain_through_hd")

    def test_homeodomain_end_clipping_uses_inclusive_end_and_tunable_margin(self) -> None:
        exact = choose_construct(300, 100, 150, [(201, 250)], mode="homeodomain_end")
        plus_one = choose_construct(
            300,
            100,
            150,
            [(201, 250)],
            mode="homeodomain_end",
            post_hd_residues=1,
        )
        self.assertEqual(exact.clipped_length, 150)
        self.assertEqual(exact.clipping_reason, "homeodomain_end")
        self.assertEqual(plus_one.clipped_length, 151)
        self.assertEqual(plus_one.clipping_reason, "homeodomain_end_plus_margin")

    def test_pre_homeodomain_clipping_excludes_hmm_envelope(self) -> None:
        envelope = choose_construct(
            300,
            112,
            189,
            [],
            mode="pre_homeodomain",
            selected_hd_envelope_start=110,
        )
        fallback = choose_construct(300, 112, 189, [], mode="pre_homeodomain")
        self.assertEqual(envelope.clipped_length, 109)
        self.assertEqual(envelope.clipping_reason, "pre_homeodomain")
        self.assertEqual(fallback.clipped_length, 111)

    def test_pre_homeodomain_rejects_post_hd_margin(self) -> None:
        with self.assertRaisesRegex(ValueError, "post_hd_residues"):
            choose_construct(
                300,
                112,
                189,
                [],
                mode="pre_homeodomain",
                post_hd_residues=1,
            )

    def test_clipping_config_and_existing_output_archive(self) -> None:
        payload = self.minimal_config()
        payload["clipping"] = {"mode": "homeodomain_end", "post_hd_residues": 1}
        payload["execution"] = {"existing_output": "archive"}
        path = self.root / "archive_config.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        config = load_config(path)
        self.assertEqual(config.clipping.mode, "homeodomain_end")
        self.assertEqual(config.clipping.post_hd_residues, 1)

        config.output.outdir.mkdir(parents=True)
        (config.output.outdir / "old_result.txt").write_text("preserve me\n", encoding="utf-8")
        archived = _prepare_output_directory(config)
        self.assertIsNotNone(archived)
        self.assertTrue(config.output.outdir.exists())
        self.assertEqual(archived.parent, config.output.outdir / "archive")
        self.assertEqual((archived / "old_result.txt").read_text(encoding="utf-8"), "preserve me\n")

    def test_existing_output_reuse_preserves_completed_intermediates(self) -> None:
        payload = self.minimal_config()
        payload["execution"] = {"existing_output": "reuse"}
        path = self.root / "reuse_config.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        config = load_config(path)
        config.output.outdir.mkdir(parents=True)
        marker = config.output.outdir / "completed_intermediate.txt"
        marker.write_text("reuse me\n", encoding="utf-8")
        self.assertIsNone(_prepare_output_directory(config))
        self.assertEqual(marker.read_text(encoding="utf-8"), "reuse me\n")

    def test_cnls_certifi_ca_bundle_builds_verified_context(self) -> None:
        payload = self.minimal_config()
        payload["cnls_mapper"] = {"tls_ca_bundle": "certifi"}
        path = self.root / "certifi_config.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        config = load_config(path)
        self.assertEqual(config.cnls_mapper.tls_ca_bundle, "certifi")
        context = _tls_context(config.cnls_mapper.tls_ca_bundle)
        self.assertIsInstance(context, ssl.SSLContext)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_invalid_clipping_mode_is_rejected(self) -> None:
        payload = self.minimal_config()
        payload["clipping"] = {"mode": "unknown"}
        path = self.root / "invalid_clipping.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "unknown value `unknown`"):
            load_config(path)

    def test_no_hd_is_excluded_from_primary_fasta_and_header_is_exact(self) -> None:
        header = "Aax_HD1_pred_augustus_g284_p284_ScJCM22674_F_GCA_001599475 exact metadata"
        record = ProteinRecord("all", header.split()[0], header, "A" * 20, self.root / "in.faa")
        lookup = {(record.input_name, record.protein_id): record}
        no_hd_row = {"input_name": "all", "protein_id": record.protein_id, "clipped_length": None}
        primary = self.root / "primary.faa"
        without = self.root / "without.faa"
        write_clipped_records_from_rows([no_hd_row], lookup, primary)
        write_records_from_rows([no_hd_row], lookup, without)
        self.assertEqual(primary.read_text(encoding="utf-8"), "")
        self.assertEqual(without.read_text(encoding="utf-8").splitlines()[0], f">{header}")

    def test_cnls_monopartite_and_bipartite_are_retained_separately(self) -> None:
        record = ProteinRecord("all", "p1", "p1", "A" * 100, self.root / "in.faa")
        mapped = [_MappedRecord("CNLS_000001", record)]
        raw = [
            CNLSHit("CNLS_000001", "p1", "all", "monopartite", 10, 15, 7.0, "KKKKKK", ""),
            CNLSHit("CNLS_000001", "p1", "all", "bipartite", 40, 55, 8.0, "KRXXXXXXXXXXKR", ""),
        ]
        columns = _summary_columns_by_key(mapped, raw, merge_overlapping_hits(raw))[("all", "p1")]
        self.assertTrue(columns["cnls_monopartite_present"])
        self.assertTrue(columns["cnls_bipartite_present"])
        self.assertEqual(columns["cnls_monopartite_regions"], "10-15")
        self.assertEqual(columns["cnls_bipartite_regions"], "40-55")
        self.assertEqual(columns["cnls_category"], "both")

    def test_cnls_html_parser_retains_both_prediction_types(self) -> None:
        def table(kind: str, start: int, motif: str, score: float) -> str:
            return (
                f"<table><tr><th>Predicted {kind} NLS</th></tr>"
                "<tr><th>Position</th><th>Sequence</th><th>Score</th></tr>"
                f"<tr><td><code>{start}</code></td><td><code>{motif}</code></td>"
                f"<td><code>{score}</code></td></tr></table>"
            )

        result = parse_cnls_html(
            table("monopartite", 10, "KKKKKK", 7.0)
            + table("bipartite", 40, "KRSAAPAAAARK", 8.0),
            "CNLS_000001",
            "p1",
            "all",
        )
        self.assertEqual({hit.nls_type for hit in result.hits}, {"monopartite", "bipartite"})

    def test_deeploc_sequence_predictions_and_disagreement_are_not_collapsed(self) -> None:
        table = self.root / "deeploc.csv"
        table.write_text(
            "Protein_ID,Localizations,Signals,Nucleus\n"
            "p1,Nucleus,Nuclear localization signal,0.81\n",
            encoding="utf-8",
        )
        prediction = parse_deeploc_table(table, ["p1"])["p1"]
        self.assertTrue(prediction.deeploc_is_nuclear)
        self.assertTrue(prediction.deeploc_has_nls_signal)
        self.assertAlmostEqual(prediction.deeploc_nucleus_probability, 0.81)
        self.assertFalse(any("consensus" in column.lower() for column in SUMMARY_COLUMNS))

        frame = pd.DataFrame(
            [{
                "analysis_group": "AaHD1",
                "deeploc_has_nls_signal": True,
                "cnls_monopartite_present": False,
                "cnls_bipartite_present": False,
                "cnls_category": "none",
            }]
        )
        counts = build_nls_group_counts(frame)
        disagreement = counts[
            (counts["predictor"] == "disagreement")
            & (counts["category"] == "deeploc_yes_classical_no")
        ]
        self.assertEqual(int(disagreement.iloc[0]["count"]), 1)

    def test_current_deeploc_config_builds_table_only_command(self) -> None:
        config = DeepLocConfig(
            enabled=True,
            executable="/opt/deeploc2/bin/deeploc2",
            model="Fast",
            device="cpu",
            reuse_existing=True,
        )
        command = build_deeploc_command(
            self.root / "proteins.fasta",
            self.root / "deeploc_output",
            config,
        )
        self.assertEqual(
            command,
            [
                "/opt/deeploc2/bin/deeploc2",
                "-f",
                str(self.root / "proteins.fasta"),
                "-o",
                str(self.root / "deeploc_output"),
                "-m",
                "Fast",
                "-d",
                "cpu",
            ],
        )
        self.assertFalse(hasattr(config, "extra_args"))
        self.assertFalse(hasattr(config, "plot_attention"))

    def test_plotting_disabled_creates_no_files_or_directories(self) -> None:
        target = self.root / "plots_disabled"
        result = create_plots(pd.DataFrame(), PlotConfig(enabled=False), target)
        self.assertEqual(result, [])
        self.assertFalse(target.exists())

    def test_grouped_batch_plotting_creates_analysis_group_layout(self) -> None:
        frame = pd.DataFrame([self.plot_row()])
        target = self.root / "plots"
        config = PlotConfig(enabled=True, dpi=40, batch_size=10, formats=("png",))
        written = create_plots(frame, config, target)
        self.assertTrue(any("AaHD1" in str(path) for path in written))
        for group in ("AaHD1", "AaHD2", "AbHD1", "AbHD2"):
            self.assertTrue((target / "sequences" / group).is_dir())
        self.assertTrue((target / "aggregate" / "selected_hd_length_distribution.png").is_file())

    def test_per_hmm_internal_threshold_and_post_filter_are_independent(self) -> None:
        hmm = self.root / "with_ga.hmm"
        hmm.write_text("HMMER3/f\nNAME test\nGA 20.0 20.0;\nHMM A C\n//\n", encoding="utf-8")
        profile = DomainConfig(
            "pfam",
            hmm,
            "PFAM",
            internal_threshold=InternalThresholdConfig("cut_ga"),
            post_filter=PostFilterConfig("domain_bitscore", 25.0),
        )
        command = build_hmmsearch_command(
            "hmmsearch",
            self.root / "hits.domtblout",
            profile,
            self.root / "proteins.faa",
            HmmerConfig(cpus=4),
        )
        self.assertIn("--cut_ga", command)
        self.assertEqual(command[command.index("--cpu") + 1], "4")
        self.assertNotIn("--domT", command)

        table = self.root / "post_filter.domtblout"
        table.write_text(
            "protein - 300 model PF00046 60 1e-20 50 0 1 1 1e-20 1e-20 24 0 "
            "2 55 101 153 90 170 0.99 below post-filter\n",
            encoding="utf-8",
        )
        self.assertEqual(parse_domtblout(table, "all", profile), [])
        evalue_profile = DomainConfig(
            "custom",
            hmm,
            post_filter=PostFilterConfig("domain_evalue", 1e-5),
        )
        self.assertEqual(len(parse_domtblout(table, "all", evalue_profile)), 1)
        strict_profile = DomainConfig(
            "custom",
            hmm,
            post_filter=PostFilterConfig("domain_evalue", 1e-25),
        )
        self.assertEqual(parse_domtblout(table, "all", strict_profile), [])

    def test_hmm_threshold_validation_errors_are_explicit(self) -> None:
        base = self.minimal_config()
        cases = (
            ({"internal_threshold": {"mode": "mystery"}}, "unknown value `mystery`"),
            ({"post_filter": {"mode": "mystery"}}, "unknown value `mystery`"),
            ({"post_filter": {"mode": "domain_evalue"}}, "value` is required"),
            ({"post_filter": {"mode": "none", "value": 1}}, "must not be specified"),
        )
        for replacement, expected in cases:
            with self.subTest(replacement=replacement):
                payload = yaml.safe_load(yaml.safe_dump(base))
                payload["hmms"]["pfam"].update(replacement)
                path = self.root / "invalid.yaml"
                path.write_text(yaml.safe_dump(payload), encoding="utf-8")
                with self.assertRaisesRegex(ConfigError, expected):
                    load_config(path)

    def test_missing_curated_cutoff_metadata_fails_before_hmmsearch(self) -> None:
        hmm = self.root / "without_ga.hmm"
        hmm.write_text("HMMER3/f\nNAME test\nHMM A C\n//\n", encoding="utf-8")
        profile = DomainConfig(
            "custom",
            hmm,
            internal_threshold=InternalThresholdConfig("cut_ga"),
        )
        with self.assertRaisesRegex(RuntimeError, "lacks GA cutoff metadata"):
            validate_internal_threshold_metadata(profile)

    def test_obsolete_global_filter_mode_has_migration_error(self) -> None:
        payload = self.minimal_config()
        payload["hmmer"]["filter_mode"] = "evalue"
        path = self.root / "obsolete.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "Use per-HMM `post_filter.mode` instead"):
            load_config(path)

    def minimal_config(self) -> dict[str, object]:
        fasta = self.root / "minimal.faa"
        hmm = self.root / "minimal.hmm"
        fasta.write_text(">Aax_HD1_x\nAAAA\n", encoding="utf-8")
        hmm.write_text("HMMER3/f\n", encoding="utf-8")
        return {
            "inputs": [{"name": "all", "fasta": str(fasta)}],
            "hmms": {
                "pfam": {
                    "path": str(hmm),
                    "internal_threshold": {"mode": "default"},
                    "post_filter": {"mode": "none"},
                }
            },
            "hmm_routing": {group: ["pfam"] for group in ("AaHD1", "AaHD2", "AbHD1", "AbHD2")},
            "hmmer": {"cpus": 1},
            "output": {"outdir": str(self.root / "out")},
        }

    @staticmethod
    def hit(
        start: int,
        end: int,
        profile: str,
        ievalue: float = 1e-8,
        bitscore: float = 50,
        coverage: float = 0.8,
    ) -> HmmerHit:
        model_length = 100
        hmm_length = int(model_length * coverage)
        return HmmerHit(
            input_name="all",
            protein_id="Aax_HD1_test",
            domain_id=profile,
            hmm_name=profile,
            hmm_accession="-",
            hmm_source=profile.upper(),
            domain_color="#4C78A8",
            query_protein_id="Aax_HD1_test",
            target_hmm_id=profile,
            full_sequence_evalue=ievalue,
            full_sequence_bitscore=bitscore,
            full_sequence_bias=0,
            domain_cevalue=ievalue,
            domain_ievalue=ievalue,
            domain_bitscore=bitscore,
            bitscore=bitscore,
            bias=0,
            hmm_from=1,
            hmm_to=hmm_length,
            hmm_model_length=model_length,
            hmm_alignment_length=hmm_length,
            hmm_coverage=coverage,
            ali_from=start,
            ali_to=end,
            sequence_alignment_length=end - start + 1,
            env_from=max(1, start - 10),
            env_to=end + 10,
            ali_length=end - start + 1,
            env_length=end - start + 21,
            env_minus_ali=20,
            selected_hd_start=start,
            selected_hd_end=end,
            selected_coordinate_source="alignment",
            hmmer_target_length=400,
            domain_number=1,
            domain_count=1,
            accuracy=0.98,
            target_description="",
        )

    @staticmethod
    def plot_row() -> dict[str, object]:
        return {
            "input_name": "all",
            "protein_id": "Aax_HD1_plot",
            "analysis_group": "AaHD1",
            "protein_length": 300,
            "has_homeodomain": True,
            "selected_hmm": "pfam_homeodomain",
            "selected_hd_start": 100,
            "selected_hd_end": 150,
            "selected_hd_length": 51,
            "selected_env_from": 97,
            "selected_env_to": 153,
            "n_terminal_length_before_hd": 99,
            "clipped_length": 220,
            "retained_fraction": 220 / 300,
            "clip_position": 220,
            "disorder_regions": "221-280",
            "disorder_regions_json": "[[221, 280]]",
            "cnls_monopartite_regions": "40-45",
            "cnls_bipartite_regions": "60-75",
            "deeploc_localizations": "Nucleus",
            "deeploc_has_nls_signal": True,
        }


if __name__ == "__main__":
    unittest.main()
