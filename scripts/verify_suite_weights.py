"""Check fixed update budget and exact preservation of all frozen tensors."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from scripts.geometry_suite_arm import write


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--weights',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());torch.set_num_threads(1)
    from sketch_depth.manifests import load_version
    rows,_=load_version(cfg['dataset']);n=sum(r['split']=='train' for r in rows)
    state=torch.load(a.weights,map_location='cpu',weights_only=True,mmap=True)
    assert state['step']==n*cfg['epochs'] and state['epoch']==cfg['epochs']-1
    prefixes=('depth_head.','point_head.') if cfg['mode']=='joint' else (cfg['mode']+'_head.',)
    changed=[];frozen=0
    with safe_open('data/models/VGGT-1B/model.safetensors',framework='pt',device='cpu') as base:
        assert set(base.keys())==set(state['model'])
        for name,value in state['model'].items():
            same=torch.equal(value,base.get_tensor(name).to(value.dtype))
            if name.startswith(prefixes):
                if not same:changed.append(name)
            else:
                assert same,f'Frozen tensor changed: {name}'
                frozen+=1
    for prefix in prefixes:assert any(n.startswith(prefix) for n in changed),f'No adapted weights in {prefix}'
    write(a.out,{'status':'passed','steps':state['step'],'epochs':cfg['epochs'],'training_objects':n,
                 'changed_tensors':changed,'identical_frozen_tensors':frozen,'checkpoint':a.weights})
    print('PASS frozen weights and fixed budget',cfg['mode'],flush=True)


if __name__=='__main__':main()
