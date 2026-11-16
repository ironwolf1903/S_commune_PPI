#!/usr/bin/env python3
"""Plot cached pre-HD residue vectors as amino-acid/position text, not markers.

One shared, seeded UMAP (or optional PCA) fit per HD type. By default select one predicted
protein per allele nearest its pooled pre-HD embedding centroid (not consensus
residues). Use --proteins-per-allele 0 for every assigned protein. No inference
or MSA is performed. Positions refer to the original full-length protein.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
ALLELES = ROOT / 'data/embeddings/analysis/full_context_pre_homeodomain/alleles/hdbscan_native'
SLICES = ROOT / 'data/embeddings/Schizophyllum_commune/predicted/full_context_matAa/slices/pre_homeodomain'
# Stable allele-number palette: known and novel numeric IDs never overlap.
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#6A3D9A',
           '#A65E00', '#008B8B', '#D62728', '#556B2F', '#9467BD',
           '#1F77B4', '#8C564B', '#E377C2', '#737373', '#BCBD22', '#17BECF']


def allele_color(allele):
    number = re.search(r'(\d+)$', allele)
    if not number:
        raise ValueError(f'Allele lacks numeric suffix: {allele}')
    return PALETTE[(int(number.group(1)) - 1) % len(PALETTE)]


def select_proteins(rows, handle, metadata, count):
    selected = []
    for allele, group in rows.groupby('assigned_allele', sort=True):
        ids = sorted(group.original_protein_id)
        pooled = np.stack([np.asarray(handle[metadata.loc[p, 'residue_dataset']], dtype=np.float32).mean(0)
                           for p in ids])
        distances = np.linalg.norm(pooled - pooled.mean(0), axis=1)
        order = sorted(range(len(ids)), key=lambda i: (float(distances[i]), ids[i]))
        for i in order[:count or len(ids)]:
            selected.append((allele, ids[i], float(distances[i])))
    return selected


def project_residues(vectors, args):
    if args.method == 'pca':
        model = PCA(n_components=2, svd_solver='randomized', random_state=args.seed)
        coordinates = model.fit_transform(vectors)
        variance = model.explained_variance_ratio_.tolist()
        return coordinates, ['PC1', 'PC2'], [
            f'PC{i + 1} ({v:.1%})' for i, v in enumerate(variance)], {'explained_variance_ratio': variance}
    from umap import UMAP
    if len(vectors) < 4:
        raise ValueError('UMAP requires at least four residue vectors')
    neighbors = min(args.n_neighbors, len(vectors) - 1)
    model = UMAP(n_components=2, n_neighbors=neighbors, min_dist=args.min_dist,
                 metric=args.metric, random_state=args.seed, n_jobs=1, init='random')
    coordinates = model.fit_transform(vectors)
    if not np.isfinite(coordinates).all():
        raise ValueError('UMAP returned non-finite coordinates')
    return coordinates, ['UMAP1', 'UMAP2'], ['UMAP 1', 'UMAP 2'], {
        'n_neighbors': neighbors, 'min_dist': args.min_dist, 'metric': args.metric,
        'init': 'random', 'n_jobs': 1, 'explained_variance_ratio': None}


def sequence_edges(frame):
    """Sequence-adjacent positions only: never bridge proteins or missing sites."""
    edges = []
    for protein, group in frame.groupby('protein_id', sort=True):
        ordered = group.sort_values('position')
        if ordered.position.duplicated().any():
            raise ValueError(f'Duplicate residue positions: {protein}')
        indices = list(ordered.index)
        for left, right in zip(indices, indices[1:]):
            a, b = frame.loc[left], frame.loc[right]
            if int(b.position) != int(a.position) + 1:
                continue
            edges.append({'protein_id': protein, 'allele': a.allele,
                          'from_position': int(a.position), 'to_position': int(b.position),
                          'from_label': a.label, 'to_label': b.label,
                          'from_index': left, 'to_index': right})
    return edges


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allele-dir', type=Path, default=ALLELES)
    parser.add_argument('--slice-dir', type=Path, default=SLICES)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'data/visualizations/alleles/matAa/residue_embeddings')
    parser.add_argument('--proteins-per-allele', type=int, default=1,
                        help='Nearest pooled-centroid representatives per allele; 0 = all.')
    parser.add_argument('--font-size', type=float, default=5)
    parser.add_argument('--method', choices=['umap', 'pca'], default='umap')
    parser.add_argument('--n-neighbors', type=int, default=15)
    parser.add_argument('--min-dist', type=float, default=.1)
    parser.add_argument('--metric', choices=['cosine', 'euclidean'], default='cosine')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sequence-edges', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--edge-alpha', type=float, default=.25)
    parser.add_argument('--edge-width', type=float, default=.5)
    args = parser.parse_args(argv)
    if args.proteins_per_allele < 0 or args.font_size <= 0:
        parser.error('Protein count must be nonnegative and font size positive')
    if args.n_neighbors < 2 or not 0 <= args.min_dist <= 1:
        parser.error('n-neighbors must be >=2 and min-dist must be in [0, 1]')
    if not 0 <= args.edge_alpha <= 1 or args.edge_width <= 0:
        parser.error('edge-alpha must be in [0, 1] and edge-width must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.allele_dir / 'tables/assignments/allele_assignment.tsv', sep='\t').fillna('')
    table = table.loc[table.inferred_sublocus.eq('mat_Aa') & table.assigned_allele.ne('')]
    metadata = pd.read_csv(args.slice_dir / 'metadata.tsv', sep='\t').set_index('protein_id')
    manifest = pd.read_csv(args.slice_dir / 'slice_manifest.tsv', sep='\t').set_index('protein_id')
    if not metadata.index.is_unique or not manifest.index.is_unique:
        raise ValueError('Duplicate protein IDs in cached metadata or slice manifest')
    sequences = SeqIO.to_dict(SeqIO.parse(args.slice_dir / 'sequences.faa', 'fasta'))
    missing = set(table.original_protein_id) - (set(metadata.index) & set(manifest.index) & set(sequences))
    if missing:
        raise ValueError(f'Missing cached slice inputs: {sorted(missing)[:5]}')
    summary = {'representation': 'full-context pre-HD residue embeddings',
               'projection': args.method,
               'definition': 'Actual residue vectors, separate fit per HD type; no scaling or pre-PCA',
               'seed': args.seed, 'proteins_per_allele': args.proteins_per_allele,
               'sequence_edges': {'enabled': args.sequence_edges, 'alpha': args.edge_alpha,
                                  'width': args.edge_width, 'definition': 'within-protein consecutive positions, not structural contacts'},
               'classes': {}}
    with h5py.File(args.slice_dir / 'per_residue_embeddings.h5', 'r') as handle:
        for hd in ('HD1', 'HD2'):
            rows = table.loc[table.hd_type.eq(hd)]
            if rows.empty:
                continue
            selected = select_proteins(rows, handle, metadata, args.proteins_per_allele)
            vectors, labels, representatives = [], [], []
            for allele, protein, distance in selected:
                seq = str(sequences[protein].seq)
                values = np.asarray(handle[metadata.loc[protein, 'residue_dataset']], dtype=np.float32)
                start, end = int(manifest.loc[protein, 'start']), int(manifest.loc[protein, 'end'])
                if values.ndim != 2 or len(values) != len(seq) or end - start + 1 != len(seq) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid residue/sequence/boundary correspondence: {protein}')
                vectors.append(values)
                representatives.append({'allele': allele, 'protein_id': protein,
                                        'distance_to_pooled_centroid': distance})
                labels.extend({'allele': allele, 'protein_id': protein, 'amino_acid': aa,
                               'position': start + i, 'label': f'{aa}{start + i}'}
                              for i, aa in enumerate(seq))
            coordinates, columns, axis_labels, projection_metadata = project_residues(np.concatenate(vectors), args)
            result = pd.DataFrame(labels)
            for i, column in enumerate(columns):
                result[column] = coordinates[:, i]
            result.to_csv(args.output_dir / f'Aa{hd}.residue_coordinates.tsv', sep='\t', index=False)
            edges = sequence_edges(result) if args.sequence_edges else []
            pd.DataFrame(edges, columns=['protein_id', 'allele', 'from_position', 'to_position',
                'from_label', 'to_label', 'from_index', 'to_index']).to_csv(
                    args.output_dir / f'Aa{hd}.sequence_edges.tsv', sep='\t', index=False)
            pd.DataFrame(representatives).to_csv(args.output_dir / f'Aa{hd}.selected_proteins.tsv', sep='\t', index=False)
            alleles = sorted(result.allele.unique(), key=lambda a: int(re.search(r'(\d+)$', a).group(1)))
            colors = {a: allele_color(a) for a in alleles}
            xmin, ymin = coordinates.min(0)
            xmax, ymax = coordinates.max(0)
            dx, dy = max(xmax - xmin, 1e-3), max(ymax - ymin, 1e-3)

            def draw(axis, frame):
                visible = set(frame.index)
                shown_edges = [edge for edge in edges if edge['from_index'] in visible and edge['to_index'] in visible]
                if shown_edges:
                    segments = [result.loc[[edge['from_index'], edge['to_index']], columns].to_numpy()
                                for edge in shown_edges]
                    axis.add_collection(LineCollection(segments,
                        colors=[colors[edge['allele']] for edge in shown_edges],
                        linewidths=args.edge_width, alpha=args.edge_alpha, zorder=1))
                for row in frame.itertuples():
                    axis.text(getattr(row, columns[0]), getattr(row, columns[1]), row.label, color=colors[row.allele],
                              fontsize=args.font_size, ha='center', va='center', alpha=.85, zorder=2)
                axis.set(xlim=(xmin - .06 * dx, xmax + .06 * dx),
                         ylim=(ymin - .06 * dy, ymax + .06 * dy),
                         xlabel=axis_labels[0], ylabel=axis_labels[1])
                axis.spines[['top', 'right']].set_visible(False)

            fig, axis = plt.subplots(figsize=(20, 16))
            draw(axis, result)
            axis.set_title(f'Aα {hd}: pre-HD residue {args.method.upper()} | n={len(result)} residues, '
                           f'{len(selected)} proteins, {len(alleles)} alleles\n'
                           'Labels = amino acid + full-protein position; representative sampling' if args.proteins_per_allele else
                           f'Aα {hd}: all assigned residue embeddings | n={len(result)} residues, {len(selected)} proteins')
            axis.legend(handles=[Line2D([], [], color=colors[a], label=a, linewidth=3) for a in alleles],
                        loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
            fig.savefig(args.output_dir / f'Aa{hd}.residue_labels.png', dpi=220, bbox_inches='tight')
            plt.close(fig)
            fig, axes = plt.subplots(math.ceil(len(alleles) / 3), 3,
                                     figsize=(21, 6 * math.ceil(len(alleles) / 3)), squeeze=False)
            for axis, allele in zip(axes.flat, alleles):
                subset = result.loc[result.allele.eq(allele)]
                draw(axis, subset)
                axis.set_title(f'{allele} | n={len(subset)} residues, {subset.protein_id.nunique()} proteins')
            for axis in list(axes.flat)[len(alleles):]:
                fig.delaxes(axis)
            caption = '\nLines = consecutive residues within a protein, not structural contacts' if args.sequence_edges else ''
            fig.suptitle(f'Aα {hd}: same residue-{args.method.upper()} space, separated by allele{caption}', fontsize=18)
            fig.tight_layout(rect=(0, 0, 1, .97))
            fig.savefig(args.output_dir / f'Aa{hd}.residue_labels_by_allele.png', dpi=220)
            plt.close(fig)
            summary['classes'][hd] = {'available_proteins': len(rows), 'plotted_proteins': len(selected),
                'residues': len(result), 'sequence_edges': len(edges), 'allele_colors': colors,
                **projection_metadata}
    inputs = [args.allele_dir / 'tables/assignments/allele_assignment.tsv'] + [
        args.slice_dir / name for name in ('metadata.tsv', 'slice_manifest.tsv', 'sequences.faa', 'per_residue_embeddings.h5')]
    summary['inputs'] = {}
    for path in inputs:
        with path.open('rb') as source:
            summary['inputs'][str(path.resolve())] = hashlib.file_digest(source, 'sha256').hexdigest()
    (args.output_dir / 'provenance.json').write_text(json.dumps(summary, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
