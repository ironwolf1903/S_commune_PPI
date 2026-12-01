"""Combine exact shared reference comparisons from two explicit production runs."""
import argparse
import json
from pathlib import Path

from ..quality_control.qc import plt, COLORS
from .reference import compare_reference
from ..common import file_sha, read_tsv, selected_path, target_directory, write_tsv
from ..prediction.predict import run_root
from .submission import pair_inputs


def combine(aa, ab, output):
    rows = []
    manifests, _ = pair_inputs(aa, ab)
    for manifest in manifests:
        root = run_root(manifest)
        summary = json.loads((root/'qc/summary.json').read_text())
        af3 = manifest['config']['qc']['af3']
        if summary['incomplete_proteins'] or summary['complete_proteins'] != len(manifest['targets']) or not af3['enabled']:
            raise ValueError(f'Complete QC and enabled AF3 comparison required for {root}')
        records = read_tsv(af3['submission_manifest'])
        submitted = {r['sequence_id']: r for r in records}
        if len(records) != len(submitted):
            raise ValueError('Duplicate AF3 submission sequence ID')
        for target in manifest['targets']:
            refs = [m for m in target.get('members',[target]) if m.get('af3_reference')]
            if not refs:
                continue
            cif = selected_path(root,target)
            selection = json.loads((target_directory(root,target)/'selection.json').read_text())
            if file_sha(cif) != selection['selected_cif_sha256']:
                raise ValueError(f'Selected structure checksum mismatch: {cif}')
            for member in refs:
                row = compare_reference({**target,**member},cif,submitted,af3['output_directory'])
                rows.append(dict(run=manifest['fingerprint'],hd_class=target['hd_class'],**row))
    if not rows:
        raise ValueError('No reference records in supplied comparisons')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_tsv(output/'reference_controls.tsv',rows,fields)
    fig,ax = plt.subplots(figsize=(7,6),layout='constrained')
    compared = [r for r in rows if r['status']=='compared']
    for label,color in COLORS.items():
        group = [r for r in compared if r['hd_class']==label]
        ax.scatter([float(r['af3_mean_plddt_matched']) for r in group],
                   [float(r['esm_mean_plddt_matched']) for r in group],color=color,
                   edgecolor='black',label=f'{label} (n={len(group)})')
    ax.plot([0,100],[0,100],'--',color='.6')
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='AF3 mean pLDDT over matched residues',
           ylabel='ESMFold2 mean pLDDT over matched residues',title=f'Both subloci · shared references (n={len(compared)})')
    ax.legend()
    fig.savefig(output/'shared_reference_confidence.png',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['aa','ab','output']: parser.add_argument(name,type=Path)
    args=parser.parse_args()
    combine(args.aa,args.ab,args.output)
