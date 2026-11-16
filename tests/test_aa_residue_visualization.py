"""Cached residue visualizations preserve positions and never mix HD classes."""
import importlib.util
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location('aa_residue_plot',
    Path(__file__).resolve().parents[1] / 'scripts/visualization/plot_aa_residue_embeddings.py')
PLOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLOT)


def test_edges_do_not_bridge_proteins_or_missing_positions():
    frame = pd.DataFrame([
        dict(protein_id='p1', allele='Aa1', position=3, label='K3'),
        dict(protein_id='p2', allele='Aa3', position=2, label='L2'),
        dict(protein_id='p1', allele='Aa1', position=1, label='M1'),
        dict(protein_id='p1', allele='Aa1', position=2, label='A2'),
        dict(protein_id='p1', allele='Aa1', position=5, label='G5'),
        dict(protein_id='p2', allele='Aa3', position=3, label='Q3'),
    ])
    edges = PLOT.sequence_edges(frame)
    assert [(e['protein_id'], e['from_position'], e['to_position']) for e in edges] == [
        ('p1', 1, 2), ('p1', 2, 3), ('p2', 2, 3)]
    assert edges[0]['from_label'] == 'M1' and edges[0]['to_label'] == 'A2'
    assert PLOT.sequence_edges(frame.iloc[:1]) == []


def test_umap_projection_uses_full_vectors_and_no_variance(monkeypatch):
    calls = {}
    class StubUMAP:
        def __init__(self, **kwargs):
            calls.update(kwargs)
        def fit_transform(self, vectors):
            assert vectors.shape == (10, 1024)
            return vectors[:, :2]
    monkeypatch.setitem(sys.modules, 'umap', SimpleNamespace(UMAP=StubUMAP))
    args = SimpleNamespace(method='umap', seed=42, n_neighbors=15, min_dist=.1, metric='cosine')
    coordinates, columns, axes, metadata = PLOT.project_residues(np.ones((10, 1024)), args)
    assert coordinates.shape == (10, 2)
    assert columns == ['UMAP1', 'UMAP2']
    assert axes == ['UMAP 1', 'UMAP 2']
    assert metadata['explained_variance_ratio'] is None
    assert calls['n_neighbors'] == 9 and calls['n_jobs'] == 1
    assert calls['random_state'] == 42 and calls['metric'] == 'cosine'


def test_cached_plot_uses_original_positions_and_excludes_beta(tmp_path):
    alleles, slices, output = [tmp_path / name for name in ('alleles', 'slices', 'plots')]
    (alleles / 'tables/assignments').mkdir(parents=True)
    slices.mkdir()
    pd.DataFrame([
        dict(original_protein_id='p1', inferred_sublocus='mat_Aa', assigned_allele='Aa1', hd_type='HD1'),
        dict(original_protein_id='p2', inferred_sublocus='mat_Aa', assigned_allele='Aa3', hd_type='HD1'),
        dict(original_protein_id='beta', inferred_sublocus='mat_Ab', assigned_allele='Ab1', hd_type='HD1'),
        dict(original_protein_id='noise', inferred_sublocus='mat_Aa', assigned_allele='', hd_type='HD2'),
    ]).to_csv(alleles / 'tables/assignments/allele_assignment.tsv', sep='\t', index=False)
    pd.DataFrame([dict(protein_id=p, residue_dataset=p) for p in ('p1', 'p2')]).to_csv(
        slices / 'metadata.tsv', sep='\t', index=False)
    pd.DataFrame([dict(protein_id=p, start=11, end=16) for p in ('p1', 'p2')]).to_csv(
        slices / 'slice_manifest.tsv', sep='\t', index=False)
    (slices / 'sequences.faa').write_text('>p1\nKLMNAR\n>p2\nKLPNAR\n')
    with h5py.File(slices / 'per_residue_embeddings.h5', 'w') as handle:
        rng = np.random.default_rng(1)
        for p in ('p1', 'p2'):
            handle.create_dataset(p, data=rng.normal(size=(6, 4)))
    assert PLOT.main(['--allele-dir', str(alleles), '--slice-dir', str(slices),
                      '--output-dir', str(output), '--method', 'pca']) == 0
    rows = pd.read_csv(output / 'AaHD1.residue_coordinates.tsv', sep='\t')
    assert len(rows) == 12
    assert set(rows.protein_id) == {'p1', 'p2'}
    assert rows.position.min() == 11 and rows.position.max() == 16
    assert rows.iloc[0].label == 'K11'
    assert not (output / 'AaHD2.residue_labels.png').exists()
    assert (output / 'AaHD1.residue_labels_by_allele.png').exists()
    before = rows[['PC1', 'PC2']].to_numpy()
    PLOT.main(['--allele-dir', str(alleles), '--slice-dir', str(slices), '--output-dir', str(output), '--method', 'pca'])
    after = pd.read_csv(output / 'AaHD1.residue_coordinates.tsv', sep='\t')
    np.testing.assert_allclose(before, after[['PC1', 'PC2']])
    summary = json.loads((output / 'provenance.json').read_text())
    assert summary['classes']['HD1']['residues'] == 12
    assert summary['classes']['HD1']['sequence_edges'] == 10
    edges = pd.read_csv(output / 'AaHD1.sequence_edges.tsv', sep='\t')
    assert len(edges) == 10 and set(edges.to_position - edges.from_position) == {1}
    assert PLOT.allele_color('Aa3') == summary['classes']['HD1']['allele_colors']['Aa3']
