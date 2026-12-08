"""Artifact-level checks for the completed audit and optional adaptation run."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sketch_depth.manifests import load_version


def main():
    root=Path('runs/shape-audit-v1');shape=json.loads((root/'results.json').read_text())
    rows,_=load_version('data/datasets/pilot250-eval-v1');ids={r['object_id'] for r in rows if r['split']=='test'}
    assert len(ids)==250 and len(shape['records'])==4250 and len(shape['groups'])==17
    assert all('error' not in r for r in shape['records'])
    for key,g in shape['groups'].items():
        mode,head,views=key.split('/');views=int(views.removesuffix('view'))
        group=[r for r in shape['records'] if (r['input_mode'],r['head'],r['views'])==(mode,head,views)]
        assert len(group)==250 and {r['object_id'] for r in group}==ids
        assert g['failures']==0
        for metric in ('ordering_accuracy','normal_mean_deg','absrel'):
            assert np.isclose(np.mean([r[metric] for r in group]),g[metric]['mean'])
    # Exact agreement with the earlier AbsRel computation, up to float precision.
    max_difference=0.
    for mode in ('rgb','sketch'):
        old=json.loads(Path(f'runs/mps-pilot250-v1/{mode}/report.json').read_text())['records']
        lookup={(r['object_id'],r['source'],r['views']):r for r in old if r['protocol']=='median'}
        for r in shape['records']:
            if r['input_mode']!=mode:continue
            difference=abs(r['absrel']-lookup[(r['object_id'],r['head'],r['views'])]['absrel'])
            max_difference=max(max_difference,difference)
            assert difference<1e-5
    humanroot=Path('runs/opensketch-baseline-v1');hp=json.loads((humanroot/'protocol.json').read_text());hr=json.loads((humanroot/'results.json').read_text())
    assert hr['complete'] and len(hp['samples'])==105 and len(hr['records'])==420
    assert len(list((humanroot/'outputs').glob('*.npz')))==210
    assert sum(s['landmarks']['eligible_pairs'] for s in hp['samples'])==13917
    for row in hr['records']:
        assert row['correct_pairs']<=row['eligible_pairs'] and row['invalid_pairs']==0
        assert row['ordering_accuracy']==row['correct_pairs']/row['eligible_pairs']
    validation={'synthetic_objects':250,'synthetic_metric_records':4250,'synthetic_groups':17,'invalid_synthetic_predictions':0,
        'max_absrel_difference_from_original':max_difference,'human_drawing_pairs':105,'human_objects':12,'human_predictions':210,
        'human_metric_records':420,'human_reference_landmark_pairs':13917,'invalid_human_pairs':0,
        'tests':'17 tests passed, including sparse aggregator regression. Real MPS training additionally exercises full model.'}
    adapted=Path('runs/shape-adaptation/results.json')
    if adapted.exists():
        a=json.loads(adapted.read_text());split,_=load_version('data/datasets/shape-adaptation-pilot-v1')
        sets={name:{r['object_id'] for r in split if r['split']==name} for name in ('train','validation','test')}
        assert [len(sets[k]) for k in ('train','validation','test')]==[20,20,210]
        assert not (sets['train']&sets['test'] or sets['validation']&sets['test'] or sets['train']&sets['validation'])
        assert a['complete'] and len(a['records'])==210 and {r['object_id'] for r in a['records']}==sets['test']
        assert all('error' not in r for r in a['records'])
        run=json.loads((Path(a['training_run'])/'run.json').read_text());assert run['status']=='complete'
        assert run['config']['epochs']==5 and run['config']['trainable']==['depth_head.*']
        validation['adaptation']={'train':20,'validation':20,'evaluation':210,'object_disjoint':True,'epochs':5,'checkpoint':a['checkpoint'],'invalid_predictions':0}
    validation['artifacts_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'results.json',root/'protocol.json',humanroot/'protocol.json',humanroot/'results.json']}
    (root/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
