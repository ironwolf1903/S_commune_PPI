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
    issues = read_tsv(tmp_path / "out" / "validation_issues.tsv")
    duplicate = [row for row in issues if row["issue_type"] == "duplicate_protein_id"]
    assert duplicate and str(fasta_a) in duplicate[0]["source"]
    assert str(fasta_b) in duplicate[0]["source"]
    assert not (tmp_path / "out" / "allele_assigned_all.faa").exists()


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
    rows = read_tsv(completed_run / "gene_cluster_consistency.tsv")
    by_sample = {row["sample"]: row for row in rows}
    assert by_sample["SAMN100"]["assigned_allele"] == "4"
    assert by_sample["SAMN100"]["assignment_type"] == "known_reference_match"
    assert by_sample["SAMN700"]["assigned_allele"] == "6"
    assert by_sample["SAMN700"]["assignment_type"] == "known_reference_match"


def test_multi_gene_reference_uses_full_cluster_sets(completed_run: Path) -> None:
    rows = read_tsv(completed_run / "reference_allele_signatures.tsv")
    aa8 = next(row for row in rows if row["sublocus"] == "mat_Aa" and row["known_allele"] == "8")
    assert aa8["HD1_clusters"] == "5,7"
    assert aa8["HD2_clusters"] == "6"
    assert aa8["cluster_signature"] == "HD1:5,7|HD2:6"


def test_identical_novel_signature_across_strains_gets_same_id(completed_run: Path) -> None:
    rows = read_tsv(completed_run / "gene_cluster_consistency.tsv")
    novel = [row for row in rows if row["sample"] in {"SAMN200", "SAMN201"}]
    assert {row["assigned_allele"] for row in novel} == {"AaNOVEL001"}
    assert {row["cluster_signature"] for row in novel} == {"HD1:20|HD2:21"}


def test_aa_signature_never_matches_ab_reference(completed_run: Path) -> None:
    rows = read_tsv(completed_run / "gene_cluster_consistency.tsv")
    cross = next(row for row in rows if row["sample"] == "SAMN300")
    assert cross["cluster_signature"] == "HD1:3|HD2:4"
    assert cross["assignment_type"] == "novel_signature"
    assert cross["assigned_allele"].startswith("AaNOVEL")


def test_incomplete_and_noise_instances_are_unresolved(completed_run: Path) -> None:
    rows = read_tsv(completed_run / "gene_cluster_consistency.tsv")
    by_sample = {row["sample"]: row for row in rows}
    assert by_sample["SAMN400"]["consistency_status"] == "missing_HD2"
    assert by_sample["SAMN400"]["assignment_type"] == "unresolved_incomplete"
    assert by_sample["SAMN400"]["assigned_allele"] == ""
    assert by_sample["SAMN500"]["consistency_status"] == "noise_present"
    assert by_sample["SAMN500"]["assignment_type"] == "unresolved_noise"
    assert by_sample["SAMN500"]["assigned_allele"] == ""


def test_reference_signature_collision_is_ambiguous(completed_run: Path) -> None:
    references = read_tsv(completed_run / "reference_allele_signatures.tsv")
    colliding = [row for row in references if row["known_allele"] in {"9", "10"}]
    assert {row["consistency_status"] for row in colliding} == {
        "ambiguous_reference_signature"
    }
    instances = read_tsv(completed_run / "gene_cluster_consistency.tsv")
    collision = next(row for row in instances if row["sample"] == "SAMN600")
    assert collision["assignment_type"] == "ambiguous_reference_signature"
    assert collision["assigned_allele"] == ""


def test_renaming_changes_only_initial_token_and_preserves_instance_strand(completed_run: Path) -> None:
    assignments = read_tsv(completed_run / "allele_assignment.tsv")
    row = next(row for row in assignments if row["sample"] == "SAMN100" and row["hd_type"] == "HD1")
    assert row["renamed_protein_id"] == row["original_protein_id"].replace("Aax", "Aa4", 1)
    assert "ti1_F_SAMN100" in row["renamed_protein_id"]
    novel = next(row for row in assignments if row["sample"] == "SAMN201" and row["hd_type"] == "HD2")
    assert "ai2_R_SAMN201" in novel["renamed_protein_id"]
    assert novel["renamed_protein_id"].startswith("AaNOVEL001_HD2_")


def test_source_fasta_provenance_and_final_ids_are_unique(completed_run: Path) -> None:
    assignments = read_tsv(completed_run / "allele_assignment.tsv")
    assert {Path(row["source_fasta"]).name for row in assignments} == {
        "mat_Aa.renamed.faa", "mat_Ab.renamed.faa"
    }
    final_ids = [row["renamed_protein_id"] for row in assignments]
    assert len(final_ids) == len(set(final_ids))
    combined_headers = [
        line[1:].split()[0]
        for line in (completed_run / "allele_assigned_all.faa").read_text().splitlines()
        if line.startswith(">")
    ]
    assert combined_headers == final_ids


def test_resume_accepts_same_result_configuration(completed_run: Path) -> None:
    payload = yaml.safe_load(
        (completed_run / "run_config.resolved.yaml").read_text(encoding="utf-8")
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
