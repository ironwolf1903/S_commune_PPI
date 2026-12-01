"""Geometry and domain-boundary contracts for exploratory structure overlays."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from esmfold2.visualization.overlays import rigid_fit, residue_pairs, boundary, draw, fit_model
from esmfold2.visualization.cartoon import geometry, secondary_structure
from esmfold2.pipeline import visualization_command


def test_fit_preserves_chirality_and_recovers_transform():
    moving = np.random.default_rng(7).normal(size=(30,3))
    rotation = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    fixed = moving @ rotation + np.array([3,8,-1])
    r,t,rmsd = rigid_fit(moving,fixed)
    assert rmsd < 1e-12
    assert np.linalg.det(r) == pytest.approx(1)
    np.testing.assert_allclose(moving@r+t, fixed, atol=1e-12)


def test_alignment_pairs_do_not_fabricate_gaps():
    a,b = 'ACDEFGHIKLMNPQRSTVWY', 'ACDEFGHIKAAALMNPQRSTVWY'
    i,j = residue_pairs(a,b)
    assert len(i) == len(a)
    assert ''.join(a[k] for k in i) == ''.join(b[k] for k in j)


def test_boundary_uses_envelope_and_original_alias():
    t = dict(protein_id='renamed',length=300,members=[dict(protein_id='renamed',original_protein_id='original')])
    row=dict(protein_length='300',has_homeodomain='True',selected_env_from='120',selected_env_to='190')
    assert boundary(t,{'original':[row]}) == (119,190)
    with pytest.raises(ValueError,match='boundaries'):
        boundary(t,{})
    with pytest.raises(ValueError,match='boundaries'):
        boundary(t,{'original':[row,{**row,'selected_env_to':'192'}]})


def test_optional_visualization_submission():
    m={'fingerprint':'example','config':{'visualization':{'enabled':True,'subloci':['Aa']},
        'inputs':{'subloci':['Aa']},'output':{'directory':'/tmp/test'},
        'slurm':{'qc_partition':'cpu','qc_qos':'cpu'}}}
    cmd=visualization_command('/tmp/manifest.json',m,'123')
    assert '--dependency=afterok:123' in cmd
    assert '--kill-on-invalid-dep=yes' in cmd
    m['smoke']=True
    assert visualization_command('/tmp/manifest.json',m,'123') is None


def test_render_panel(tmp_path):
    coords=np.random.default_rng(1).normal(size=(20,3)).cumsum(0)
    model={'display':coords,'activation':np.linspace(0,1,20),'plddt':np.ones(20)*90,
           'anchor':True,'rmsd':0.,'target':{'protein_id':'reference','member_count':2,'reference_count':1}}
    output=tmp_path/'overlay.png'
    draw({'Aa1':[model]},'HD2','Aa',1,11986,output,{'dpi':40,'min_plddt':70})
    assert output.stat().st_size>1000


@pytest.mark.parametrize('region,first,last', [('pre_hd',0,10),('hd',10,20),('pre_hd_plus_hd',0,20)])
def test_fit_regions_keep_same_display(region, first, last):
    ca=np.random.default_rng(71).normal(size=(20,3)).cumsum(0)
    model={'ca':ca,'plddt':np.full(20,90.),'bounds':(10,20),
           'target':{'sequence':'ACDEFGHIKLMNPQRSTVWYA','protein_id':'test'}}
    anchor={**model,'ca':ca+[4,1,-2]}
    display,rmsd,i,j=fit_model(model,anchor,{'fit_region':region,'min_plddt':70,'min_fit_positions':3})
    assert display.shape==(20,3)
    assert rmsd<1e-12
    np.testing.assert_array_equal(i,np.arange(first,last))
    np.testing.assert_array_equal(i,j)
    np.testing.assert_allclose(display,anchor['ca'],atol=1e-12)


def test_pre_hd_insufficient_confidence_is_not_hd_fallback():
    ca=np.random.default_rng(9).normal(size=(20,3))
    model={'ca':ca,'plddt':np.r_[np.full(10,30.),np.full(10,90.)],'bounds':(10,20),
           'target':{'sequence':'ACDEFGHIKLMNPQRSTVWYA','protein_id':'test'}}
    with pytest.raises(ValueError,match='Too few confident pre_hd pairs'):
        fit_model(model,model,{'fit_region':'pre_hd','min_plddt':70,'min_fit_positions':3})


def test_cartoon_geometry_and_render(tmp_path):
    t=np.arange(24)*np.deg2rad(100)
    ca=np.column_stack([2.3*np.cos(t),2.3*np.sin(t),np.arange(24)*1.5])
    sse=secondary_structure(ca)
    assert np.count_nonzero(sse=='a')>10
    mesh,pos=geometry(ca,sse)
    assert mesh.shape[1:]==(4,3) and np.isfinite(mesh).all()
    assert len(pos)==len(mesh) and pos.min()>=0 and pos.max()<24
    broken=np.vstack([ca[:10],ca[10:]+[100,0,0]])
    mesh,_=geometry(broken,sse)
    assert np.ptp(mesh,axis=1).max()<10  # no polygon bridges a chain break
    model={'display':ca,'sse':sse,'activation':np.linspace(0,1,24),'plddt':np.ones(24)*90,
           'anchor':True,'rmsd':0.,'target':{'protein_id':'ref','reference_count':1}}
    output=tmp_path/'cartoon.png'
    draw({'Aa1':[model]},'HD2','Aa',1,11986,output,
         {'dpi':40,'min_plddt':70,'representation':'cartoon','fit_region':'pre_hd_plus_hd','panel_fill':.94})
    assert output.stat().st_size>1000


@pytest.mark.parametrize('key,value', [('fit_region','tail'),('representation','unknown'),
                                     ('panel_fill',1.2),('panel_fill',True)])
def test_visualization_config_rejects_invalid_options(tmp_path, key, value):
    import yaml
    from esmfold2.common import DEFAULT_CONFIG, load_config
    config=yaml.safe_load(DEFAULT_CONFIG.read_text())
    config['visualization'][key]=value
    path=tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='visualization.'+key):
        load_config(path,'Aa_monomer')


def test_report_end_to_end_with_array_dictionary_metadata(tmp_path, monkeypatch):
    import json
    import esmfold2.visualization.overlays as module
    from esmfold2.common import save_json, file_sha, write_tsv
    root=tmp_path/'runs'/'test'
    directory=root/'proteins/Aa1/HD2_1/target'
    directory.mkdir(parents=True)
    model=directory/'selected.cif'
    model.write_text('synthetic geometry supplied by fixture')
    save_json(directory/'selection.json',{'seed':1,'selected_cif_sha256':file_sha(model)})
    target={'protein_id':'Aa1_HD2_ref_test','sequence':'ACDEFGHIKLMNPQRSTVWY',
            'sequence_sha256':'test','length':20,'sublocus':'Aa','hd_type':'HD2',
            'allele':'Aa1','member_count':1,'reference_count':1,
            'relative_directory':'proteins/Aa1/HD2_1/target'}
    cache=directory/'sae/activations.npz'
    cache.parent.mkdir()
    np.savez(cache,feature_ids=np.full((20,1),11986),normalized=np.ones((20,1)))
    save_json(cache.parent/'provenance.json',{'sha256':file_sha(cache),'sequence_sha256':'test'})
    ann=tmp_path/'annotations.tsv'
    row={'protein_id':target['protein_id'],'protein_length':20,'has_homeodomain':'True',
         'selected_env_from':4,'selected_env_to':20}
    write_tsv(ann,[row],list(row))
    settings={'enabled':True,'subloci':['Aa'],'annotations_tsv':str(ann),'feature_id':11986,
              'min_plddt':70,'min_fit_positions':12,'dpi':40}
    manifest={'targets':[target],'fingerprint':'test','config':{'output':{'directory':str(tmp_path)},
               'sae':{},'visualization':settings}}
    path=tmp_path/'manifest.json'
    save_json(path,manifest)
    monkeypatch.setattr(module,'load_manifest',lambda *a,**k:manifest)
    monkeypatch.setattr(module,'valid_sample',lambda *a:True)
    coords=np.random.default_rng(7).normal(size=(20,3)).cumsum(0)
    monkeypatch.setattr(module,'read_structure',lambda text:(target['sequence'],coords,np.ones(20)*90))
    dictionary=[{} for _ in range(16384)]
    dictionary[11986]={'summary':'N-terminal regions','category':'regulation','unused_array':np.ones(3)}
    monkeypatch.setattr(module,'feature_dictionary',lambda config:(dictionary,np.ones(16384),np.ones(16384)))
    output=module.render(path)
    assert (output/'overlays/Aa_HD2_allele_overlays.png').exists()
    summary=json.loads((output/'summary.json').read_text())
    assert summary['complete'] and summary['models']==1
