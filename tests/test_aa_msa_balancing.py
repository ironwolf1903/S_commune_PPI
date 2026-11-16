"""MSA downsampling gives each represented allele the same sequence count."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location('aa_msa',
    Path(__file__).resolve().parents[1] / 'scripts/visualization/render_aa_pre_hd_all_grouped.py')
MSA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MSA)


def test_balance_to_minimum_is_order_independent():
    rows = pd.DataFrame([{'assigned_allele': allele, 'original_protein_id': f'{allele}_{i}'}
                         for allele, n in [('Aa1', 33), ('Aa3', 17), ('AaNOVEL008', 6)]
                         for i in range(n)])
    selected, audit = MSA.balance_alleles(rows, 42)
    assert selected.groupby('assigned_allele').size().to_dict() == {'Aa1': 6, 'Aa3': 6, 'AaNOVEL008': 6}
    shuffled, _ = MSA.balance_alleles(rows.sample(frac=1, random_state=7), 42)
    assert selected.original_protein_id.tolist() == shuffled.original_protein_id.tolist()
    assert len(audit) == 56 and audit.selected_for_msa.sum() == 18
    assert set(audit.target_per_allele) == {6}
    changed, _ = MSA.balance_alleles(rows, 43)
    assert set(changed.original_protein_id) != set(selected.original_protein_id)


def test_missing_family_is_not_zero_support_and_duplicate_ids_fail():
    rows = pd.DataFrame([{'assigned_allele': 'Aa3', 'original_protein_id': f'p{i}'} for i in range(3)])
    selected, audit = MSA.balance_alleles(rows, 42)
    assert len(selected) == 3
    assert set(audit.target_per_allele) == {3}
    with pytest.raises(ValueError, match='Duplicate'):
        MSA.balance_alleles(pd.concat([rows, rows]), 42)
    with pytest.raises(ValueError, match='No assigned'):
        MSA.balance_alleles(rows.iloc[:0], 42)
