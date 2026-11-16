"""Original reference-name extraction does not infer names from allele labels."""
import importlib

import pytest


labels = importlib.import_module("scripts.tree.04_visualization.reference_labels")


@pytest.mark.parametrize("identifier, expected", [
    ("Aa5_HD1_ref_uniprot_Z5_ScUVM1-43_Q02530", "Z5"),
    ("Aa4_HD1_cand_manual_Z4_Sc20R-7-F01Sy4_JBMBGP010000310.1", "Z4"),
    ("Aa1_HD2_ref_uniprot_Y1_Sc9-1_P37936Y1", "Y1"),
    ("Ab6_HD1.3_ref_ncbi_U6_ScH4-8_XP_050202145.1_SCHCODRAFT_02610293", "U6"),
    ("Ab4_HD1.1_ref_ncbi_Q4_Sc20R-7-F01S4y_XRB46329.1", "Q4"),
    ("Ab6_HD2.2_ref_NCBI_V6_ScH4-8_XP_003037495.1_SCHCODRAFT_02565082", "V6"),
    ("Ab4_HD2.1_ref_ncbi_R4_Sc20R-7-F01S4y_XRB46326.1", "R4"),
    ("Y1", "Y1"),
    ("Aa1_HD2_ref_unknown_P37936", "Aa1_HD2_ref_unknown_P37936"),
    ("Aa6_HD1_ref_ncbi_XP_050202145.1", "Aa6_HD1_ref_ncbi_XP_050202145.1"),
    ("Aa6_HD1_pred_augustus_g001", "Aa6_HD1_pred_augustus_g001"),
])
def test_original_gene_name_or_explicit_fallback(identifier, expected):
    assert labels.short_reference_name(identifier) == expected


@pytest.mark.parametrize("identifier", ["", "   ", None])
def test_empty_identifiers_are_not_fabricated(identifier):
    with pytest.raises(ValueError, match="nonempty"):
        labels.short_reference_name(identifier)


def test_all_unique_reference_names_survive_mixed_source_membership():
    rows = [
        dict(role="reference", original_protein_id="Aa4_HD2_ref_ncbi_Y4_ScH4-8"),
        dict(role="reference", original_protein_id="Aa4_HD2_cand_manual_Y4_Sc20R"),
        dict(role="reference", original_protein_id="Aa1_HD2_ref_uniprot_Y1_Sc9-1"),
        dict(role="predicted", original_protein_id="Aa6_HD2_pred_Y6"),
        dict(role="outgroup", original_protein_id="other_HD2_ref_ncbi_Q9"),
    ]
    assert labels.reference_names(rows) == ["Y1", "Y4"]
    assert labels.reference_names(reversed(rows)) == ["Y1", "Y4"]


def test_reference_sorting_is_natural_and_unknown_ids_are_visible():
    rows = [dict(role="reference", original_protein_id=name) for name in (
        "unknown_reference", "Aa10_HD2_ref_ncbi_Y10_ScX", "Aa2_HD2_ref_ncbi_Y2_ScY",
        "Ab2_HD1_ref_ncbi_Q2_ScZ", "Aa1_HD2_ref_uniprot_Y1_ScQ")]
    assert labels.reference_names(rows) == ["Q2", "Y1", "Y2", "Y10", "unknown_reference"]


def test_predicted_only_membership_has_no_reference_names():
    assert labels.reference_names([dict(role="predicted"), dict(role="outgroup")]) == []


def test_missing_reference_original_id_is_actionable():
    with pytest.raises(ValueError, match="original_protein_id"):
        labels.reference_names([dict(role="reference", assigned_protein_id="Aa1_HD2_assigned")])
