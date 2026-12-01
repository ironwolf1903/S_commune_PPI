"""Tests for the YAML-driven multi-FASTA allele-definition utility."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "allele_definition" / "define_alleles.py"
SPEC = importlib.util.spec_from_file_location("define_alleles", SCRIPT)
assert SPEC and SPEC.loader
ALLELES = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ALLELES
SPEC.loader.exec_module(ALLELES)


def write_tsv(path: Path, columns: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def write_fasta(path: Path, identifiers: list[str]) -> None:
    path.write_text(
        "".join(f">{identifier} retained description\nMPEPTIDE\n" for identifier in identifiers),
        encoding="utf-8",
    )


def write_config(
    tmp_path: Path,
    cluster_path: Path,
    source_path: Path,
    fastas: list[Path],
    **overrides: object,
) -> Path:
    payload = {
        "inputs": {
            "cluster_assignments": str(cluster_path),
            "sources": str(source_path),
            "fastas": [str(path) for path in fastas],
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "write_combined_fasta": True,
            "write_sublocus_fastas": True,
        },
        "allele_assignment": {
            "require_complete_signature": True,
            "reject_noise_for_assignment": True,
            "novel_prefix": {"mat_Aa": "AaNOVEL", "mat_Ab": "AbNOVEL"},
            "novel_number_width": 3,
        },
        "validation": {
            "fail_on_missing_prediction_cluster_assignment": True,
            "fail_on_missing_reference_cluster_assignment": True,
            "fail_on_reference_class_conflict": True,
            "fail_on_duplicate_protein_id": True,
            "fail_on_final_id_collision": True,
        },
        "execution": {"overwrite": False, "resume": False},
        "logging": {"level": "INFO"},
    }
    for dotted, value in overrides.items():
        section, key = dotted.split("__", 1)
        payload[section][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def minimal_input_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    clusters = tmp_path / "clusters.tsv"
    sources = tmp_path / "sources.tsv"
    fasta = tmp_path / "predictions.faa"
    write_tsv(clusters, list(ALLELES.CLUSTER_COLUMNS), [])
    write_tsv(sources, list(ALLELES.SOURCE_COLUMNS), [])
    write_fasta(fasta, ["Aax_HD1_pred_augustus_g1_p1_ScOne_F_SAMN1"])
    return clusters, sources, fasta


def test_yaml_accepts_one_or_multiple_fasta_inputs(tmp_path: Path) -> None:
    clusters, sources, fasta_a = minimal_input_files(tmp_path)
    one_config = write_config(tmp_path, clusters, sources, [fasta_a])
    assert ALLELES.load_config(one_config)["inputs"]["fastas"] == [str(fasta_a)]

    fasta_b = tmp_path / "predictions_b.faa"
    write_fasta(fasta_b, ["Abx_HD1_pred_augustus_g2_p2_ScTwo_R_SAMN2"])
    multiple_config = write_config(tmp_path, clusters, sources, [fasta_a, fasta_b])
    assert ALLELES.load_config(multiple_config)["inputs"]["fastas"] == [
        str(fasta_a), str(fasta_b)
    ]


def test_yaml_rejects_unknown_keys(tmp_path: Path) -> None:
    clusters, sources, fasta = minimal_input_files(tmp_path)
    config = write_config(tmp_path, clusters, sources, [fasta])
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["inputs"]["fuzzy_join"] = True
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ALLELES.AlleleDefinitionError, match="unknown keys"):
        ALLELES.load_config(config)


def test_current_prediction_metadata_header_is_parsed() -> None:
    identifier = "contig__r000001__abc.aug.protein.007"
    record = ALLELES.FastaRecord(
        protein_id=identifier,
        header=(
            identifier
            + " source=augustus sample=SAMN42 locus=mat_Ab "
              "inferred_sublocus=mat_Ab hd_type=HD2 "
              "work_unit_id=contig__r000001__abc "
              "gene_id=contig__r000001__abc.aug.gene.007"
        ),
        sequence="MPEPTIDE",
        source_fasta="predictions.faa",
    )
    parsed = ALLELES.parse_prediction_record(record)
    assert parsed.sample == "SAMN42"
    assert parsed.sublocus == "mat_Ab"
    assert parsed.hd_type == "HD2"
    assert parsed.work_unit_id == "contig__r000001__abc"
    assert parsed.gene_id.endswith("gene.007")


def test_renamed_ids_preserve_true_and_artificial_instance_identity() -> None:
    first = ALLELES.parse_prediction_id(
        "Aax_HD2_pred_augustus_g107_p107_ScX-69_S85ai1_R_GCA_019142975"
    )
    second = ALLELES.parse_prediction_id(
        "Aax_HD1_pred_augustus_g012_p012_ScX-69_S85ai2_R_GCA_019142975"
    )
    true_instance = ALLELES.parse_prediction_id(
        "Abx_HD1_pred_augustus_g7_p7_ScBN1601_28_A1ti2_F"
    )
    assert first.sample == second.sample == "GCA_019142975"
    assert (first.instance, second.instance) == ("ai1", "ai2")
    assert first.strain_token == "ScX-69_S85ai1"
    assert true_instance.sample == "ScBN1601_28_A1"
    assert true_instance.strain_token == "ScBN1601_28_A1ti2"
    assert true_instance.instance == "ti2"


def test_duplicate_protein_id_across_fastas_is_detected(tmp_path: Path) -> None:
    clusters, sources, fasta_a = minimal_input_files(tmp_path)
    duplicate_id = "Aax_HD1_pred_augustus_g1_p1_ScOne_F_SAMN1"
    write_tsv(
        clusters,
        list(ALLELES.CLUSTER_COLUMNS),
        [[duplicate_id, "pred", "target", "Aa HD1", "1", "False"]],
    )
    fasta_b = tmp_path / "second.faa"
    write_fasta(fasta_b, [duplicate_id])
    config = ALLELES.load_config(
        write_config(tmp_path, clusters, sources, [fasta_a, fasta_b])
    )
    with pytest.raises(ALLELES.ValidationFailed, match="strict validation"):
        ALLELES.run_pipeline(config)
    issues = read_tsv(ALLELES.output_path(tmp_path / "out", "validation_issues.tsv"))
    duplicate = [row for row in issues if row["issue_type"] == "duplicate_protein_id"]
    assert duplicate and str(fasta_a) in duplicate[0]["source"]
    assert str(fasta_b) in duplicate[0]["source"]
    assert not (ALLELES.output_path(tmp_path / "out", "allele_assigned_all.faa")).exists()


@pytest.fixture
def completed_run(tmp_path: Path) -> Path:
    """Create one run covering known, novel, incomplete, noise, and collision cases."""
    clusters = tmp_path / "clusters.tsv"
    sources = tmp_path / "sources.tsv"
    aa_fasta = tmp_path / "mat_Aa.renamed.faa"
    ab_fasta = tmp_path / "mat_Ab.renamed.faa"

    source_rows = [
        ["Aa4_HD1_ref", "ScRef", "A-alpha", "4", "Z4", "1", "manual", "z4", "p", "l"],
        ["Aa4_HD2_ref", "ScRef", "A-alpha", "4", "Y4", "2", "manual", "y4", "p", "l"],
        ["Ab6_HD1_ref", "ScRef", "A-beta", "6", "Q6", "1", "manual", "q6", "p", "l"],
        ["Ab6_HD2_ref", "ScRef", "A-beta", "6", "R6", "2", "manual", "r6", "p", "l"],
        ["Aa8_HD1a_ref", "ScRef", "A-alpha", "8", "Z8a", "1", "manual", "z8a", "p", "l"],
        ["Aa8_HD1b_ref", "ScRef", "A-alpha", "8", "Z8b", "1", "manual", "z8b", "p", "l"],
        ["Aa8_HD2_ref", "ScRef", "A-alpha", "8", "Y8", "2", "manual", "y8", "p", "l"],
        ["Aa9_HD1_ref", "ScRef", "A-alpha", "9", "Z9", "1", "manual", "z9", "p", "l"],
        ["Aa9_HD2_ref", "ScRef", "A-alpha", "9", "Y9", "2", "manual", "y9", "p", "l"],
        ["Aa10_HD1_ref", "ScRef", "A-alpha", "10", "Z10", "1", "manual", "z10", "p", "l"],
        ["Aa10_HD2_ref", "ScRef", "A-alpha", "10", "Y10", "2", "manual", "y10", "p", "l"],
    ]
    write_tsv(sources, list(ALLELES.SOURCE_COLUMNS), source_rows)

    aa_ids = [
        "Aax_HD1_pred_augustus_g1_p1_ScKnownAati1_F_SAMN100",
        "Aax_HD2_pred_augustus_g2_p2_ScKnownAati1_R_SAMN100",
        "Aax_HD1_pred_augustus_g3_p3_ScNovelOneai1_F_SAMN200",
        "Aax_HD2_pred_augustus_g4_p4_ScNovelOneai1_R_SAMN200",
        "Aax_HD1_pred_augustus_g5_p5_ScNovelTwoai2_F_SAMN201",
        "Aax_HD2_pred_augustus_g6_p6_ScNovelTwoai2_R_SAMN201",
        "Aax_HD1_pred_augustus_g7_p7_ScCross_F_SAMN300",
        "Aax_HD2_pred_augustus_g8_p8_ScCross_R_SAMN300",
        "Aax_HD1_pred_augustus_g9_p9_ScIncomplete_F_SAMN400",
        "Aax_HD1_pred_augustus_g10_p10_ScNoise_F_SAMN500",
        "Aax_HD2_pred_augustus_g11_p11_ScNoise_R_SAMN500",
        "Aax_HD1_pred_augustus_g12_p12_ScCollision_F_SAMN600",
        "Aax_HD2_pred_augustus_g13_p13_ScCollision_R_SAMN600",
    ]
    ab_ids = [
        "Abx_HD1_pred_augustus_g14_p14_ScKnownAb_F_SAMN700",
        "Abx_HD2_pred_augustus_g15_p15_ScKnownAb_R_SAMN700",
    ]
    write_fasta(aa_fasta, aa_ids)
    write_fasta(ab_fasta, ab_ids)

    cluster_rows: list[list[object]] = []
    reference_clusters = {
        "Aa4_HD1_ref": ("Aa HD1", "1"),
        "Aa4_HD2_ref": ("Aa HD2", "2"),
        "Ab6_HD1_ref": ("Ab HD1", "3"),
        "Ab6_HD2_ref": ("Ab HD2", "4"),
        "Aa8_HD1a_ref": ("Aa HD1", "5"),
        "Aa8_HD1b_ref": ("Aa HD1", "7"),
        "Aa8_HD2_ref": ("Aa HD2", "6"),
        "Aa9_HD1_ref": ("Aa HD1", "8"),
        "Aa9_HD2_ref": ("Aa HD2", "9"),
        "Aa10_HD1_ref": ("Aa HD1", "8"),
        "Aa10_HD2_ref": ("Aa HD2", "9"),
    }
    for identifier, (bio_class, cluster) in reference_clusters.items():
        cluster_rows.append([identifier, "ref", "target", bio_class, cluster, "False"])

    prediction_clusters = {
        aa_ids[0]: ("Aa HD1", "1", False),
        aa_ids[1]: ("Aa HD2", "2", False),
        aa_ids[2]: ("Aa HD1", "20", False),
        aa_ids[3]: ("Aa HD2", "21", False),
        aa_ids[4]: ("Aa HD1", "20", False),
        aa_ids[5]: ("Aa HD2", "21", False),
        aa_ids[6]: ("Aa HD1", "3", False),
        aa_ids[7]: ("Aa HD2", "4", False),
        aa_ids[8]: ("Aa HD1", "30", False),
        aa_ids[9]: ("Aa HD1", "31", True),
        aa_ids[10]: ("Aa HD2", "32", False),
        aa_ids[11]: ("Aa HD1", "8", False),
        aa_ids[12]: ("Aa HD2", "9", False),
        ab_ids[0]: ("Ab HD1", "3", False),
        ab_ids[1]: ("Ab HD2", "4", False),
    }
    for identifier, (bio_class, cluster, noise) in prediction_clusters.items():
        cluster_rows.append([identifier, "pred", "target", bio_class, cluster, str(noise)])
    write_tsv(clusters, list(ALLELES.CLUSTER_COLUMNS), cluster_rows)

    config = ALLELES.load_config(
        write_config(tmp_path, clusters, sources, [aa_fasta, ab_fasta])
    )
    summary = ALLELES.run_pipeline(config)
    assert summary["status"] == "completed"
    return tmp_path / "out"


def test_known_aa_and_ab_reference_signatures_assign_exactly(completed_run: Path) -> None:
    rows = read_tsv(ALLELES.output_path(completed_run, "gene_cluster_consistency.tsv"))
    by_sample = {row["sample"]: row for row in rows}
    assert by_sample["SAMN100"]["assigned_allele"] == "Aa4"
    assert by_sample["SAMN100"]["assignment_type"] == "known_reference_match"
    assert by_sample["SAMN700"]["assigned_allele"] == "Ab6"
    assert by_sample["SAMN700"]["assignment_type"] == "known_reference_match"


def test_multi_gene_reference_uses_full_cluster_sets(completed_run: Path) -> None:
    rows = read_tsv(ALLELES.output_path(completed_run, "reference_allele_signatures.tsv"))
    aa8 = next(row for row in rows if row["sublocus"] == "mat_Aa" and row["known_allele"] == "Aa8")
    assert aa8["HD1_clusters"] == "AaH1C03,AaH1C04"
    assert aa8["HD2_clusters"] == "AaH2C03"
    assert aa8["cluster_signature"] == "HD1:AaH1C03,AaH1C04|HD2:AaH2C03"


def test_identical_novel_signature_across_strains_gets_same_id(completed_run: Path) -> None:
    rows = read_tsv(ALLELES.output_path(completed_run, "gene_cluster_consistency.tsv"))
    novel = [row for row in rows if row["sample"] in {"SAMN200", "SAMN201"}]
    assert len({row["assigned_allele"] for row in novel}) == 1
    assert next(iter({row["assigned_allele"] for row in novel})).startswith("AaNOVEL")
    assert {row["cluster_signature"] for row in novel} == {
        "HD1:AaH1C06|HD2:AaH2C05"
    }


def test_novel_numbers_skip_reference_allele_numbers() -> None:
    candidates = {
        "mat_Aa": {"signature_b", "signature_a", "signature_c"},
        "mat_Ab": {"signature_a"},
    }
    references = [
        {"sublocus": "mat_Aa", "known_allele": "Aa1"},
        {"sublocus": "mat_Aa", "known_allele": "Aa3"},
        {"sublocus": "mat_Ab", "known_allele": "Ab2"},
    ]
    config = {
        "allele_assignment": {
            "novel_prefix": {"mat_Aa": "AaNOVEL", "mat_Ab": "AbNOVEL"},
            "novel_number_width": 3,
        }
    }
    labels = ALLELES._allocate_novel_ids(candidates, references, config)
    assert labels[("mat_Aa", "signature_a")] == "AaNOVEL002"
    assert labels[("mat_Aa", "signature_b")] == "AaNOVEL004"
    assert labels[("mat_Aa", "signature_c")] == "AaNOVEL005"
    assert labels[("mat_Ab", "signature_a")] == "AbNOVEL001"


def test_aa_signature_never_matches_ab_reference(completed_run: Path) -> None:
    rows = read_tsv(ALLELES.output_path(completed_run, "gene_cluster_consistency.tsv"))
    cross = next(row for row in rows if row["sample"] == "SAMN300")
    assert cross["cluster_signature"] == "HD1:AaH1C02|HD2:AaH2C02"
    assert cross["assignment_type"] == "novel_signature"
    assert cross["assigned_allele"].startswith("AaNOVEL")


def test_incomplete_and_noise_instances_are_unresolved(completed_run: Path) -> None:
    rows = read_tsv(ALLELES.output_path(completed_run, "gene_cluster_consistency.tsv"))
    by_sample = {row["sample"]: row for row in rows}
    assert by_sample["SAMN400"]["consistency_status"] == "missing_HD2"
    assert by_sample["SAMN400"]["assignment_type"] == "unresolved_incomplete"
    assert by_sample["SAMN400"]["assigned_allele"] == ""
    assert by_sample["SAMN500"]["consistency_status"] == "noise_present"
    assert by_sample["SAMN500"]["assignment_type"] == "unresolved_noise"
    assert by_sample["SAMN500"]["assigned_allele"] == ""


def test_reference_signature_collision_is_ambiguous(completed_run: Path) -> None:
    references = read_tsv(ALLELES.output_path(completed_run, "reference_allele_signatures.tsv"))
    colliding = [row for row in references if row["known_allele"] in {"Aa9", "Aa10"}]
    assert {row["consistency_status"] for row in colliding} == {
        "ambiguous_reference_signature"
    }
    instances = read_tsv(ALLELES.output_path(completed_run, "gene_cluster_consistency.tsv"))
    collision = next(row for row in instances if row["sample"] == "SAMN600")
    assert collision["assignment_type"] == "ambiguous_reference_signature"
    assert collision["assigned_allele"] == ""


def test_renaming_changes_only_initial_token_and_preserves_instance_strand(completed_run: Path) -> None:
    assignments = read_tsv(ALLELES.output_path(completed_run, "allele_assignment.tsv"))
    row = next(row for row in assignments if row["sample"] == "SAMN100" and row["hd_type"] == "HD1")
    assert row["renamed_protein_id"] == row["original_protein_id"].replace("Aax_HD1", "Aa4_HD1-1", 1)
    assert row["numbered_hd_gene"] == "HD1-1"
    assert "ti1_F_SAMN100" in row["renamed_protein_id"]
    novel = next(row for row in assignments if row["sample"] == "SAMN201" and row["hd_type"] == "HD2")
    assert "ai2_R_SAMN201" in novel["renamed_protein_id"]
    assert novel["renamed_protein_id"].startswith("AaNOVEL")
    assert "_HD2-1_" in novel["renamed_protein_id"]


def test_source_fasta_provenance_and_final_ids_are_unique(completed_run: Path) -> None:
    assignments = read_tsv(ALLELES.output_path(completed_run, "allele_assignment.tsv"))
    assert {Path(row["source_fasta"]).name for row in assignments} == {
        "mat_Aa.renamed.faa", "mat_Ab.renamed.faa"
    }
    final_ids = [row["renamed_protein_id"] for row in assignments]
    assert len(final_ids) == len(set(final_ids))
    combined_headers = [
        line[1:].split()[0]
        for line in (ALLELES.output_path(completed_run, "allele_assigned_all.faa")).read_text().splitlines()
        if line.startswith(">")
    ]
    assert combined_headers == [row["renamed_protein_id"] for row in assignments if row["assigned_allele"]]
    assert all(not identifier.startswith(("Aax_", "Abx_")) for identifier in combined_headers)


def test_new_sublocus_alert_support_and_plot_outputs_exist(completed_run: Path) -> None:
    aa_rows = read_tsv(ALLELES.output_path(completed_run, "matAa_sublocus_assignments.tsv"))
    ab_rows = read_tsv(ALLELES.output_path(completed_run, "matAb_sublocus_assignments.tsv"))
    assert aa_rows and all(row["inferred_sublocus"] == "mat_Aa" for row in aa_rows)
    assert ab_rows and all(row["inferred_sublocus"] == "mat_Ab" for row in ab_rows)
    alerts = read_tsv(ALLELES.output_path(completed_run, "allele_assignment_alerts.tsv"))
    noise = next(row for row in alerts if row["sample"] == "SAMN500")
    assert noise["action"] == "excluded_this_sublocus_only"
    support = read_tsv(ALLELES.output_path(completed_run, "allele_support.tsv"))
    repeated = next(row for row in support if row["supporting_strains"] == "2")
    assert repeated["assigned_allele"].startswith("AaNOVEL")
    for locus in ["matAa", "matAb"]:
        assert (ALLELES.output_path(completed_run, f"{locus}_allele_support.png")).is_file()
        assert (ALLELES.output_path(completed_run, f"{locus}_allele_support.pdf")).is_file()
    assert not (ALLELES.output_path(completed_run, "allele_support.png")).exists()
    assert (ALLELES.output_path(completed_run, "matAb_cluster_sharing_circle.png")).is_file()
    assert (ALLELES.output_path(completed_run, "matAb_cluster_sharing_circle.pdf")).is_file()
    for stem in (
        "cluster_prevalence", "balanced_jaccard_heatmap",
        "allele_cluster_bipartite", "cluster_ego_subgraphs",
    ):
        assert (ALLELES.output_path(completed_run, f"matAb_{stem}.png")).is_file()
        assert (ALLELES.output_path(completed_run, f"matAb_{stem}.pdf")).is_file()
    assert read_tsv(ALLELES.output_path(completed_run, "gene_numbering.tsv"))
    assert read_tsv(ALLELES.output_path(completed_run, "allele_gene_patterns.tsv"))


def test_balanced_jaccard_and_christofides_order_are_deterministic() -> None:
    left = {"HD1": {"H1"}, "HD2": {"H2a", "H2b", "H2c"}}
    right = {"HD1": {"H1"}, "HD2": {"H2a"}}
    # HD1 contributes 1 and HD2 contributes 1/3, with equal family weight.
    assert ALLELES._balanced_jaccard(left, right) == pytest.approx(2 / 3)
    rows = [
        {"assigned_allele": "Ab1", "hd_type": "HD1", "cluster_label": "H1"},
        {"assigned_allele": "Ab1", "hd_type": "HD2", "cluster_label": "H2a"},
        {"assigned_allele": "Ab2", "hd_type": "HD1", "cluster_label": "H1"},
        {"assigned_allele": "Ab2", "hd_type": "HD2", "cluster_label": "H2b"},
        {"assigned_allele": "Ab3", "hd_type": "HD1", "cluster_label": "H3"},
        {"assigned_allele": "Ab3", "hd_type": "HD2", "cluster_label": "H2b"},
    ]
    first = ALLELES._circular_allele_order(rows)
    assert first == ALLELES._circular_allele_order(rows)
    assert first[0] == "Ab1"
    assert set(first) == {"Ab1", "Ab2", "Ab3"}


def test_cluster_cooccurrence_assigns_stable_gene_slots_across_strains():
    def prediction(identifier, cluster):
        record = ALLELES.FastaRecord(identifier, identifier, "MPEPTIDE", "test.faa")
        parsed = ALLELES.parse_prediction_record(record)
        return ALLELES.Prediction(record, parsed, biological_class="Ab HD1",
                                  cluster_label=cluster, is_noise=False)
    proteins = [
        prediction("Abx_HD1_pred_augustus_g1_p1_ScAti1_F_SAMN1", "AbH1C01"),
        prediction("Abx_HD1_pred_augustus_g2_p2_ScAti1_F_SAMN1", "AbH1C02"),
        prediction("Abx_HD1_pred_augustus_g3_p3_ScBti1_F_SAMN2", "AbH1C01"),
        prediction("Abx_HD1_pred_augustus_g4_p4_ScBti1_F_SAMN2", "AbH1C03"),
    ]
    rows = [
        {"_group_key": ("SAMN1", "mat_Ab", "ti1"), "inferred_sublocus": "mat_Ab",
         "assigned_allele": "Ab1"},
        {"_group_key": ("SAMN2", "mat_Ab", "ti1"), "inferred_sublocus": "mat_Ab",
         "assigned_allele": "Ab2"},
    ]
    mapping, table = ALLELES.assign_gene_numbers(proteins, rows)
    labels = {(p.cluster_label, p.parsed.sample): mapping[(p.record.protein_id, p.record.source_fasta)]["numbered_hd_gene"]
              for p in proteins}
    assert labels[("AbH1C01", "SAMN1")] == labels[("AbH1C01", "SAMN2")] == "HD1-1"
    assert labels[("AbH1C02", "SAMN1")] == labels[("AbH1C03", "SAMN2")] == "HD1-2"
    assert {row["numbered_hd_gene"] for row in table} == {"HD1-1", "HD1-2"}


def test_resume_accepts_same_result_configuration(completed_run: Path) -> None:
    payload = yaml.safe_load(
        (ALLELES.output_path(completed_run, "run_config.resolved.yaml")).read_text(encoding="utf-8")
    )
    payload["execution"] = {"overwrite": False, "resume": True}
    resume_config = completed_run.parent / "resume.yaml"
    resume_config.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    summary = ALLELES.run_pipeline(ALLELES.load_config(resume_config))
    assert summary["status"] == "completed"


def test_sbatch_uses_fixed_config_and_no_external_arguments() -> None:
    script = (ROOT / "scripts" / "allele_definition" / "run_allele_definition.sh").read_text()
    assert 'CONFIG_PATH="${PROJECT_ROOT}/configs/allele_definition.yaml"' in script
    assert "CONFIG=$1" not in script
    assert '"$@"' not in script
    assert "if [[ $# -ne 0 ]]" in script
    assert "python scripts/allele_definition/define_alleles.py" in script
    assert '--config "${CONFIG_PATH}"' in script
    assert "--gres=gpu" not in script


def test_alpha_only_filters_references_predictions_and_outputs(completed_run: Path, tmp_path: Path) -> None:
    payload = yaml.safe_load((ALLELES.output_path(completed_run, "run_config.resolved.yaml")).read_text())
    payload["inputs"]["subloci"] = ["mat_Aa"]
    payload["output"]["directory"] = str(tmp_path / "alpha_only")
    payload["output"]["plot_formats"] = ["png"]
    path = tmp_path / "alpha.yaml"
    path.write_text(yaml.safe_dump(payload))
    summary = ALLELES.run_pipeline(ALLELES.load_config(path))
    out = Path(payload["output"]["directory"])
    assert summary["selected_subloci"] == ["mat_Aa"]
    assert not (ALLELES.output_path(out, "matAb_allele_assigned.faa")).exists()
    assert not (ALLELES.output_path(out, "matAb_allele_support.png")).exists()
    assert not (ALLELES.output_path(out, "matAb_sublocus_assignments.tsv")).exists()
    assert all(r["normalized_sublocus"] == "mat_Aa"
               for r in read_tsv(ALLELES.output_path(out, "reference_cluster_membership.tsv")))
    headers = [line for line in (ALLELES.output_path(out, "matAa_allele_assigned.faa")).read_text().splitlines()
               if line.startswith(">")]
    assert headers
    assert all(line.startswith(">Aa") and not line.startswith(">Aax_") for line in headers)


def test_noise_excludes_all_instances_of_affected_sublocus():
    def prediction(identifier, noise):
        record = ALLELES.FastaRecord(identifier, identifier, "MPEPTIDE", "test.faa")
        parsed = ALLELES.parse_prediction_record(record)
        return ALLELES.Prediction(record, parsed, biological_class="Aa HD1",
                                 cluster_label="AaH1C01", is_noise=noise)
    predictions = [
        prediction("Aax_HD1_pred_augustus_g1_p1_ScFooti1_F_SAMN1", True),
        prediction("Aax_HD1_pred_augustus_g2_p2_ScFooti2_F_SAMN1", False),
        prediction("Abx_HD1_pred_augustus_g3_p3_ScFoo_F_SAMN1", False),
    ]
    import copy
    config = copy.deepcopy(ALLELES.DEFAULT_CONFIG)
    config["allele_assignment"]["require_complete_signature"] = False
    _, rows = ALLELES.build_prediction_tables(predictions, [], config)
    assert all(not r["assigned_allele"] for r in rows if r["inferred_sublocus"] == "mat_Aa")
    assert next(r for r in rows if r["inferred_sublocus"] == "mat_Ab")["assigned_allele"]


def test_support_plot_counts_unique_strains_not_instances(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    observed = []
    original = Axes.barh
    def capture(self, y, width, *args, **kwargs):
        observed.extend(width)
        return original(self, y, width, *args, **kwargs)
    monkeypatch.setattr(Axes, "barh", capture)
    ALLELES.render_support_plot([{
        "sublocus": "mat_Aa", "assigned_allele": "Aa6", "supporting_strains": 2,
        "supporting_instances": 4, "assignment_type": "known_reference_match",
    }], tmp_path, ["png"], ["mat_Aa"])
    assert observed == [2]


def distance_module():
    path = ROOT / "scripts/allele_definition/allele_distance_qc.py"
    spec = importlib.util.spec_from_file_location("allele_distance_qc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_centroid_distances_leave_one_out_and_singletons():
    import numpy as np
    qc = distance_module()
    rows = [
        {"original_protein_id": key, "assigned_allele": allele, "sample": key,
         "instance": "", "hd_type": "HD1", "inferred_sublocus": "mat_Aa"}
        for key, allele in [("p1", "Aa1"), ("p2", "Aa1"), ("p3", "Aa2")]
    ]
    vectors = {"p1": np.array([0., 1.]), "p2": np.array([2., 1.]), "p3": np.array([10., 1.])}
    comparisons, pairs, summary, centroids = qc.compute_class(rows, vectors, "euclidean")
    own = [r["distance"] for r in comparisons if r["comparison"] == "own_leave_one_out"]
    assert own == [2., 2.]  # Not distance 1 to a centroid containing the focal protein.
    assert pairs[0]["distance"] == 9
    singleton = next(r for r in comparisons if r["comparison"] == "own_singleton_undefined")
    assert singleton["distance"] == ""
    assert summary[0]["within_pair_mean"] == 2
    assert np.allclose(centroids["Aa1"], [1., 1.])
    with pytest.raises(ValueError, match="missing"):
        qc.compute_class(rows, {"p1": vectors["p1"]}, "cosine")


def test_shared_hd_components_can_have_zero_distance():
    import numpy as np
    qc = distance_module()
    rows = [{"original_protein_id": p, "assigned_allele": allele, "sample": p,
             "instance": "", "hd_type": "HD2", "inferred_sublocus": "mat_Aa"}
            for p, allele in [("p1", "Aa1"), ("p2", "Aa2")]]
    _, pairs, _, _ = qc.compute_class(rows, {"p1": np.array([1., 2.]), "p2": np.array([1., 2.])}, "cosine")
    assert pairs[0]["distance"] == 0
    with pytest.raises(ValueError, match="zero"):
        qc.distances([0., 0.], [1., 2.], "cosine")


def test_explicit_exclusion_is_audited_without_modifying_input(completed_run, tmp_path):
    payload = yaml.safe_load(ALLELES.output_path(completed_run, 'run_config.resolved.yaml').read_text())
    rows = read_tsv(ALLELES.output_path(completed_run, 'allele_assignment.tsv'))
    excluded_id = rows[0]['original_protein_id']
    original = Path(rows[0]['source_fasta']).read_bytes()
    payload['inputs']['exclude_protein_ids'] = [excluded_id]
    payload['output']['directory'] = str(tmp_path / 'excluded_run')
    payload['output']['plot_formats'] = ['png']
    config_path = tmp_path / 'excluded.yaml'
    config_path.write_text(yaml.safe_dump(payload))
    summary = ALLELES.run_pipeline(ALLELES.load_config(config_path))
    out = Path(payload['output']['directory'])
    assert summary['manually_excluded_proteins'] == 1
    assert excluded_id not in {r['original_protein_id'] for r in read_tsv(ALLELES.output_path(out, 'allele_assignment.tsv'))}
    assert read_tsv(ALLELES.output_path(out, 'excluded_proteins.tsv'))[0]['protein_id'] == excluded_id
    assert Path(rows[0]['source_fasta']).read_bytes() == original
    assert not list(out.glob('*.tsv'))
    assert not list(out.glob('*.faa'))
    payload['inputs']['exclude_protein_ids'] = ['does_not_exist']
    payload['output']['directory'] = str(tmp_path / 'invalid_exclusion')
    config_path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ALLELES.AlleleDefinitionError, match='exclusions not found'):
        ALLELES.run_pipeline(ALLELES.load_config(config_path))


def test_distance_qc_complete_output_and_id_join(completed_run, tmp_path):
    payload = yaml.safe_load((ALLELES.output_path(completed_run, "run_config.resolved.yaml")).read_text())
    payload["inputs"]["subloci"] = ["mat_Aa"]
    payload["output"]["directory"] = str(tmp_path / "distance_output")
    payload["output"]["plot_formats"] = ["png"]
    coordinates = {}
    assignments = read_tsv(ALLELES.output_path(completed_run, "allele_assignment.tsv"))
    for hd in ["HD1", "HD2"]:
        ids = [r["original_protein_id"] for r in assignments
               if r["inferred_sublocus"] == "mat_Aa" and r["hd_type"] == hd]
        path = tmp_path / f"{hd}.tsv"
        # Deliberately reverse order: joining must be by protein ID, not row order.
        write_tsv(path, ["protein_id", "coordinate_1", "coordinate_2"],
                  [[key, i + 1, 1] for i, key in enumerate(reversed(ids))])
        coordinates["Aa " + hd] = str(path)
    payload["distance_qc"] = {"enabled": True, "metric": "euclidean", "coordinates": coordinates}
    config_path = tmp_path / "distance.yaml"
    config_path.write_text(yaml.safe_dump(payload))
    summary = ALLELES.run_pipeline(ALLELES.load_config(config_path))
    assert summary["status"] == "completed"
    out = Path(payload["output"]["directory"])
    for hd in ["HD1", "HD2"]:
        for suffix in ["allele_distances", "centroid_distances"]:
            assert (ALLELES.output_path(out, f"matAa_{hd}_{suffix}.png")).is_file()
    assert read_tsv(ALLELES.output_path(out, "allele_distance_proteins.tsv"))
    assert read_tsv(ALLELES.output_path(out, "allele_centroids.tsv"))
