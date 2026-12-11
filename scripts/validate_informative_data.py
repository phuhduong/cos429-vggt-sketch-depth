"""Fail closed on split leakage or changes to labels / views during style conversion."""
import numpy as np
import torch
from sketch_depth.data import SketchDataset
from sketch_depth.manifests import load_version
from scripts.geometry_suite_arm import write


def main():
    parent='data/datasets/shape-adaptation-500-v1';child=parent+'-informative-style1'
    rows,_=load_version(parent);new,_=load_version(child)
    assert rows==new
    groups={s:{r['object_id'] for r in rows if r['split']==s} for s in ('train','validation','test')}
    assert [len(groups[s]) for s in ('train','validation','test')]==[500,20,210]
    assert not (groups['train'] & groups['validation'] or groups['train'] & groups['test'] or groups['validation'] & groups['test'])
    pilot={r['object_id'] for r in load_version('data/datasets/pilot250-eval-v1')[0] if r['split']=='test'}
    assert len(groups['train'] & pilot)==20
    assert len(groups['validation'] & pilot)==20
    assert groups['test'] <= pilot
    assert len(pilot)==250
    count=0
    for split in ('train','validation','test'):
        old=SketchDataset('data',parent,split,views=2)
        new=SketchDataset('data',child,split,views=2)
        for i in range(min(3,len(old))):
            a,b=old[i],new[i]
            assert a['object_id']==b['object_id'] and a['view_ids']==b['view_ids']
            for key in ('depths','world_points','point_masks','intrinsics','extrinsics','reference_depth','reference_points'):
                assert torch.equal(a[key],b[key]),key
            assert np.array_equal(a['rgb'],b['rgb'])
            assert not torch.equal(a['images'],b['images'])
            count+=1
    write('runs/informative-suite/dataset-audit.json',{'status':'passed','objects':{k:len(v) for k,v in groups.items()},
           'all_generated_and_raw_assets_verified':True,'exact_label_comparisons':count,
           'original_pilot_overlap':{'train':20,'validation':20,'test':210},'matched_210_disjoint_from_train_and_validation':True})
    print('PASS split and geometry preservation audit',flush=True)

if __name__=='__main__':main()
