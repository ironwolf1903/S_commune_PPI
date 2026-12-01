"""Queue one comparison for an explicitly selected pair of monomer manifests."""
import json
from pathlib import Path
import subprocess

from ..common import PIPELINE, load_manifest, lock, save_json
from ..prediction.predict import run_root


def pair_inputs(aa, ab):
    manifests = [load_manifest(path, verify_code=False) for path in (aa, ab)]
    for locus, m in zip(('Aa','Ab'), manifests):
        run = m['config'].get('run', {})
        if m.get('smoke') or run.get('mode') != 'monomer' or run.get('name') != locus+'_monomer':
            raise ValueError(f'Expected a production {locus} monomer manifest')
    if manifests[0]['config']['qc']['af3'] != manifests[1]['config']['qc']['af3']:
        raise ValueError('Both monomer manifests must use the same AF3 comparison settings')
    parents = {Path(m['config']['output']['directory']).parent for m in manifests}
    if len(parents) != 1:
        raise ValueError('Expected both monomer runs under one output root')
    key = '_'.join(m['fingerprint'][:16] for m in manifests)
    return manifests, parents.pop()/'comparisons'/'af3'/key


def schedule(aa, ab):
    manifests, output = pair_inputs(aa, ab)
    if not manifests[0]['config']['qc']['af3']['enabled']:
        return
    with lock(output/'submit.lock'):
        receipt = output/'submission.json'
        deps = []
        for m in manifests:
            root = run_root(m)
            record = json.loads((root/'submission.json').read_text())
            job = str(record['qc_job_id'])
            if not job.isdecimal():
                raise ValueError(f'Invalid QC job ID: {job}')
            deps.append(job)
        if receipt.exists():
            prev = json.loads(receipt.read_text())
            if prev['qc_jobs'] == deps:
                print(f"AF3 comparison already submitted: {prev['job_id']}")
                return
        slurm = manifests[0]['config']['slurm']
        command = ['sbatch','--parsable','--job-name=esmfold2_af3','--cpus-per-task=2','--mem=4G',
                   '--time=00:20:00','--kill-on-invalid-dep=yes','--dependency=afterok:'+':'.join(deps),
                   '--partition='+slurm['qc_partition'],f'--output={output}/slurm_%j.log']
        if slurm['qc_qos']:
            command.append('--qos='+slurm['qc_qos'])
        command += [str(PIPELINE/'af3_comparison/run.sh'),str(Path(aa).resolve()),str(Path(ab).resolve()),str(output)]
        job_id = subprocess.check_output(command,text=True).strip().split(';')[0]
        if not job_id.isdecimal():
            raise RuntimeError(f'Unexpected AF3 sbatch response: {job_id}')
        save_json(receipt,dict(job_id=job_id,qc_jobs=deps,command=command))
        print(f'Combined AF3 comparison: {job_id} (after both QC jobs)')
