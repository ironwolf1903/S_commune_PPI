"""Regression tests for the audited MAT reference-expansion workflow."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from hd_reference_expansion.common.analysis import (
    apply_similarity_filter, build_candidates, mark_cross_locus,
    resolve_cross_locus_reviews, sequence_hash,
)
from hd_reference_expansion.common.blast import aggregate_hsps, build_blast_command, parse_blast_tsv
from hd_reference_expansion.common.clustering import finalize_library_eligibility, run_locus_clustering
from hd_reference_expansion.common.contracts import load_candidate_contract, write_candidate_contract
from hd_reference_expansion.common.io_utils import OutputLayout, read_references
from hd_reference_expansion.common.hmm_validation import (
    FullLengthThresholds, _configured_model, _relevant_model_keys, assign_hd_type,
)
from hd_reference_expansion.common.models import (
    BlastHsp, CandidateProtein, DownloadedProtein, ReferenceProtein,
)
from hd_reference_expansion.common.plotting import (
    cleaned_blast_plot_rows, plot_blast_overview, plot_hd_assignment_pies,
)
from hd_reference_expansion.common.stage_config import load_blast_config, load_filter_config


def hsp(**changes):
    values = dict(
        locus="mat_Aa", query_id="Aa4_HD2_ref_Y4", accession="XP_1.1",
        all_sequence_ids="ref|XP_1.1|", identity_percent=85.0,
        alignment_length=100, identical_residues=85, query_start=1,
        query_end=100, subject_start=1, subject_end=100, evalue=1e-50,
        bit_score=250.0, query_length=100, subject_length=100,
        query_coverage_percent=100.0, taxids="5334",
        scientific_names="Schizophyllum commune", title="hypothetical protein",
    )
    values.update(changes)
    return BlastHsp(**values)


def candidate(locus="mat_Aa", accession="XP_1.1", sequence="M" + "A" * 99):
    return CandidateProtein(
        locus=locus, accession=accession, sequence=sequence,
        sequence_sha256=sequence_hash(sequence), description="hypothetical",
        organism="Schizophyllum commune", strain="", isolate="", coded_by="",
        all_accessions=(accession,), query_ids=("q",), query_count=1,
        alignment_count=1, best_identity_percent=90,
        best_query_coverage_percent=100, best_subject_coverage_percent=100,
        best_bit_score=300, best_evalue=1e-80, passes_similarity_filter=True,
    )


def test_reference_headers_map_to_expected_gene_and_hd_types():
    aa = read_references(
        ROOT / "data/sequences/reference/Schizophyllum_commune/matAa/mat_Aa_reference.faa",
        "mat_Aa",
    )
    ab = read_references(
        ROOT / "data/sequences/reference/Schizophyllum_commune/matAb/mat_Ab_reference.faa",
        "mat_Ab",
    )
    assert {(item.gene_label, item.hd_type) for item in aa} == {("Y", "HD2"), ("Z", "HD1")}
    assert {(item.gene_label, item.hd_type) for item in ab} == {
        ("Q", "HD1"), ("R", "HD2"), ("S", "HD1"), ("T", "HD1"),
        ("U", "HD1"), ("V", "HD2"),
    }


def test_remote_blast_command_uses_supported_remote_taxon_filter_and_not_parallel(tmp_path):
    command = build_blast_command("blastp", tmp_path / "q.faa", tmp_path / "out.tsv", {
        "database": "nr", "taxid": 5334, "evalue": 10.0,
        "max_target_sequences": 5000,
    })
    assert "-remote" in command
    assert "-taxids" not in command
    assert command[command.index("-entrez_query") + 1] == "txid5334[ORGN]"
    assert "-num_threads" not in command


def test_hsp_aggregation_computes_union_subject_coverage():
    matches = aggregate_hsps([
        hsp(subject_start=1, subject_end=60, query_coverage_percent=60),
        hsp(subject_start=51, subject_end=100, query_start=51, query_end=100,
            query_coverage_percent=60, bit_score=200),
    ])
    assert len(matches) == 1
    assert matches[0].subject_coverage_percent == 100
    assert matches[0].hsp_count == 2


def test_cleanup_removes_header_exact_and_blast_self_hits_and_deduplicates():
    reference = ReferenceProtein("mat_Aa", "Aa4_HD2_ref_Y4_XP_1.1", "Aa4_HD2_ref_Y4_XP_1.1", "MAAA", "Y", "HD2")
    proteins = {
        "XP_1.1": DownloadedProtein("XP_1.1", "same", "MAAA"),
        "XP_2.1": DownloadedProtein("XP_2.1", "duplicate", "MCCC"),
        "XP_3.1": DownloadedProtein("XP_3.1", "duplicate", "MCCC"),
    }
    matches = aggregate_hsps([
        hsp(accession="XP_1.1", query_length=4, subject_length=4,
            alignment_length=4, identical_residues=4, identity_percent=100,
            query_end=4, subject_end=4),
        hsp(accession="XP_2.1", query_id="q1", query_length=4, subject_length=4,
            alignment_length=4, query_end=4, subject_end=4),
        hsp(accession="XP_3.1", query_id="q2", query_length=4, subject_length=4,
            alignment_length=4, query_end=4, subject_end=4),
    ])
    results = build_candidates(
        "mat_Aa", matches, proteins, [reference],
    )
    assert len(results) == 2
    self_hit = next(item for item in results if item.accession == "XP_1.1")
    assert set(self_hit.self_hit_reasons) == {
        "reference_accession_in_query_header", "exact_reference_sequence",
        "blast_100_identity_and_coverage",
    }
    duplicate = next(item for item in results if item.accession == "XP_2.1")
    assert duplicate.all_accessions == ("XP_2.1", "XP_3.1") and duplicate.query_count == 2
    assert not duplicate.passes_similarity_filter
    apply_similarity_filter(results, matches, {
        "minimum_identity_percent": 80, "minimum_query_coverage_percent": 90,
        "minimum_subject_coverage_percent": 90, "score_metric": "bit_score",
        "score_threshold": 100,
    })
    assert duplicate.passes_similarity_filter
    assert not self_hit.passes_similarity_filter


def test_cleaned_plot_rows_remove_self_hits_deduplicate_and_mark_shared_queries():
    retained = candidate(accession="XP_2.1", sequence="MCCC")
    retained.all_accessions = ("XP_2.1", "XP_3.1")
    retained.query_ids = ("q1", "q2")
    retained.query_count = 2
    removed = candidate(accession="XP_1.1", sequence="MAAA")
    removed.self_hit_reasons = ("exact_reference_sequence",)
    matches = aggregate_hsps([
        hsp(accession="XP_1.1", query_id="q1"),
        hsp(accession="XP_2.1", query_id="q1", evalue=1e-40),
        hsp(accession="XP_3.1", query_id="q1", evalue=1e-50),
        hsp(accession="XP_2.1", query_id="q2", evalue=1e-45),
    ])
    rows = cleaned_blast_plot_rows(matches, [removed, retained])
    assert [(match.query_id, match.accession) for match, _ in rows] == [
        ("q1", "XP_3.1"), ("q2", "XP_2.1"),
    ]
    assert all(item.query_count > 1 for _, item in rows)


def test_cross_locus_conflict_is_excluded_from_library():
    aa = candidate("mat_Aa", "A.1")
    ab = candidate("mat_Ab", "B.1")
    aa.hd_assignment, aa.gene_label, aa.auxiliary_status = "HD2", "Y", "pass"
    ab.hd_assignment, ab.gene_label, ab.auxiliary_status = "HD2", "V", "pass"
    rows = mark_cross_locus([aa], [ab])
    assert len(rows) == 1 and aa.cross_locus and ab.cross_locus
    resolve_cross_locus_reviews(rows, [aa], [ab])
    assert rows[0]["review_status"] == "conflicting_gene_labels"
    finalize_library_eligibility([aa], [ab], include_hd_only=False, require_auxiliary=False)
    assert not aa.library_eligible and not ab.library_eligible
    assert "cross_locus_gene_label_conflict" in aa.library_exclusion_reasons


def test_auxiliary_hmms_are_routed_by_locus_and_full_length_hd_type():
    models = {
        "degenerate_hd1_homeodomain": object(),
        "homeodomain_kn": object(),
        "homeodomain_pfam": object(),
        "homeodomain_smart": object(),
    }
    aa_hd1 = candidate("mat_Aa", "A1")
    aa_hd1.hd_assignment = "HD1"
    aa_hd2 = candidate("mat_Aa", "A2")
    aa_hd2.hd_assignment = "HD2"
    ab_hd1 = candidate("mat_Ab", "B1")
    ab_hd1.hd_assignment = "HD1"
    unresolved = candidate("mat_Ab", "B2")

    assert _relevant_model_keys(aa_hd1, models) == (
        "aa_hd1_nterm", "degenerate_hd1_homeodomain"
    )
    assert _relevant_model_keys(aa_hd2, models) == (
        "aa_hd2_nterm", "homeodomain_pfam", "homeodomain_smart"
    )
    assert set(_relevant_model_keys(ab_hd1, models)) == {
        "homeodomain_kn", "homeodomain_pfam", "homeodomain_smart"
    }
    assert _relevant_model_keys(unresolved, models) == ()


def test_full_length_and_configured_auxiliary_hmms_accept_evalue_thresholds():
    thresholds = FullLengthThresholds(1e-25, 1e-25, metric="evalue")
    assignment = assign_hd_type(
        1.0, 500.0, thresholds, ranking_metric="evalue",
        hd1_evalue=1e-40, hd2_evalue=1e-10,
    )
    assert assignment.assignment == "HD1"
    assert assignment.hd1_valid and not assignment.hd2_valid
    model = _configured_model("aa_hd1_nterm", {
        "path": "/tmp/example.hmm", "minimum_score": None,
        "maximum_evalue": 1e-30,
    })
    assert model.minimum_score == 0.0
    assert model.maximum_domain_evalue == 1e-30


def test_blast_parser_rejects_out_of_bounds_coordinates(tmp_path):
    path = tmp_path / "invalid.tsv"
    row = hsp(query_length=4, query_end=5)
    from hd_reference_expansion.common.blast import BLAST_COLUMNS, hsp_row
    from hd_reference_expansion.common.io_utils import write_tsv_atomic
    write_tsv_atomic(path, BLAST_COLUMNS, [hsp_row(row)])
    with pytest.raises(ValueError, match="coordinates exceed"):
        parse_blast_tsv(path, "mat_Aa")


def test_mmseqs_requires_direct_match_pure_anchor_cluster_and_hmm_agreement(tmp_path):
    protein = candidate()
    protein.hd_assignment = "HD2"
    reference = ReferenceProtein("mat_Aa", "Aa4_HD2_ref_Y4", "Aa4_HD2_ref_Y4", protein.sequence, "Y", "HD2")

    def mmseqs(command, check):
        if command[1] == "easy-cluster":
            prefix = Path(command[3])
            prefix.with_name(prefix.name + "_cluster.tsv").write_text(
                f"reference__Aa4_HD2_ref_Y4\treference__Aa4_HD2_ref_Y4\n"
                f"reference__Aa4_HD2_ref_Y4\tcandidate__{protein.sequence_sha256[:20]}\n"
            )
        elif command[1] == "easy-search":
            Path(command[4]).write_text(
                f"candidate__{protein.sequence_sha256[:20]}\treference__Aa4_HD2_ref_Y4"
                "\t0.95\t1.0\t1.0\t1e-100\t500\n"
            )

    rules = dict(minimum_sequence_identity=0.8, coverage=0.9, coverage_mode=0,
                 cluster_mode=0, evalue=1e-20, sensitivity=7.5)
    with patch("hd_reference_expansion.common.clustering.subprocess.run", side_effect=mmseqs):
        _, clusters, annotations = run_locus_clustering(
            "mat_Aa", [protein], [reference], "mmseqs", rules, tmp_path, 2
        )
    assert protein.gene_label == "Y"
    assert protein.annotation_status == "homology_inferred"
    assert annotations[0]["assigned_gene_label"] == "Y"
    assert any(row["member_type"] == "candidate" for row in clusters)


def test_plots_and_clear_output_layout(tmp_path):
    layout = OutputLayout(tmp_path / "run")
    layout.create()
    assert {path.name for path in layout.root.iterdir()} == {
        "raw", "cleaned", "filtered", "tables", "plots", "library", "logs"
    }
    reference = ReferenceProtein("mat_Aa", "Aa4_HD2_ref_Y4", "Aa4_HD2_ref_Y4", "MAAA", "Y", "HD2")
    protein = candidate(sequence="MAAA")
    match = aggregate_hsps([hsp(query_length=4, subject_length=4, alignment_length=4)])[0]
    plot_config = {"score_metric": "bit_score", "formats": ["png"], "dpi": 100}
    paths = plot_blast_overview(
        "mat_Aa", [match], [reference], [protein], layout.plots / "blast", plot_config
    )
    protein.hd_assignment = "HD2"
    paths += plot_hd_assignment_pies(
        {"mat_Aa": [protein], "mat_Ab": []}, layout.plots / "hmm", plot_config
    )
    assert paths and all(path.is_file() and path.stat().st_size for path in paths)


def test_candidate_contract_round_trip_is_explicit_and_hash_checked(tmp_path):
    protein = candidate()
    protein.hd_assignment = "HD2"
    protein.full_hd2_score = 250.0
    protein.full_hd2_evalue = 1e-80
    protein.full_hd2_valid = True
    protein.auxiliary_status = "warnings"
    protein.auxiliary_flags = ("missing_component",)
    path = tmp_path / "candidate_contract.json"
    write_candidate_contract(path, [protein])
    restored = load_candidate_contract(path)["mat_Aa"][0]
    assert restored == protein
    payload = path.read_text()
    path.write_text(payload.replace(protein.sequence_sha256, "0" * 64))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_candidate_contract(path)


def test_three_stage_configs_and_direct_sbatch_wrappers(monkeypatch):
    config_dir = ROOT / "configs/hd_reference_expansion"
    script_dir = ROOT / "scripts/hd_reference_expansion"
    stages = (
        ("01_blast.yaml", "01_blast/run_blast.sh"),
        ("02_filter_validate.yaml", "02_filter_validate/run_filter_validate.sh"),
        ("03_cluster_export.yaml", "03_cluster_export/run_cluster_export.sh"),
    )
    for config_name, script_name in stages:
        assert (config_dir / config_name).is_file()
        wrapper = (script_dir / script_name).read_text()
        assert "#SBATCH --clusters=" not in wrapper
        assert "#SBATCH --partition=lrz-cpu" in wrapper
        assert "#SBATCH --qos=cpu" in wrapper
        assert "--dependency" not in wrapper
        assert "command=(python" in wrapper
        assert "submit.sh" not in wrapper
    stage1 = (script_dir / "01_blast/run_blast.py").read_text()
    assert "plot_blast_overview(" in stage1
    assert 'layout.plots / locus / "blast_hits_overview"' in stage1
    assert "cleanup_contract.json" in stage1
    assert (config_dir / "pipeline.yaml").is_file()
    for obsolete in (
        "setup_environment.sh", "submit_setup.sh", "submit.sh",
        "run_pipeline.py", "run_pipeline.sh", "environment.yml",
    ):
        assert not (script_dir / obsolete).exists()
    assert {path.name for path in script_dir.iterdir() if path.is_file()} == {
        "__init__.py", "README.md",
    }
    assert {
        path.name for path in script_dir.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    } == {"common", "01_blast", "02_filter_validate", "03_cluster_export"}

    monkeypatch.setenv("NCBI_EMAIL", "test@example.org")
    monkeypatch.setenv("CONDA_ROOT", "/dss/dsshome1/04/ra28fib/miniconda3")
    monkeypatch.setenv("HD_REFERENCE_EXPANSION_ENV", "hd-reference-expansion-v2")
    config = load_blast_config(config_dir / "01_blast.yaml")
    assert config["blast"]["taxid"] == 5334
    assert config["blast"]["reuse_existing_retrieval"] is True
    assert config["plots"]["score_metric"] == "evalue"
    assert Path(config["output_root"]) == ROOT / "data/reference_expansion"
    assert config["_pipeline_config_path"] == str(config_dir / "pipeline.yaml")
    filter_config = load_filter_config(config_dir / "02_filter_validate.yaml")
    assert filter_config["hmmer"]["full_hd1"]["minimum_score"] is None
    assert filter_config["hmmer"]["full_hd1"]["maximum_evalue"] == 1e-25
    assert filter_config["hmmer"]["auxiliary"]["aa_hd1_nterm"]["maximum_evalue"] == 1e-30
