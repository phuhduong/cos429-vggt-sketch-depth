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
    n=sum(sum(r['split']=='train' for r in load_version(v)[0]) for v in (cfg.get('sources') or [cfg['dataset']]))
    state=torch.load(a.weights,map_location='cpu',weights_only=True,mmap=True)
    if cfg.get('max_updates'):
        import math
        assert state['step']==cfg['max_updates'] and state['epoch']==math.ceil(cfg['max_updates']/n)-1
    else:
        assert state['step']==n*cfg['epochs'] and state['epoch']==cfg['epochs']-1
    if cfg.get('trainable'):
        prefixes=tuple(p[:-1] if p.endswith('*') else p+'.' for p in cfg['trainable'])
    else:
        prefixes=('depth_head.','point_head.') if cfg['mode']=='joint' else (cfg['mode']+'_head.',)
    # The optional mask head is new (absent from the base): it must be saved, and is not compared.
    extra=('mask_head.',) if cfg.get('mask_weight') else ()
    changed=[];frozen=0
    from sketch_depth.model import TRAINED_ONLY,file_sha256,pretrained_file
    weights_file=pretrained_file()
    head_only=state.get('weights_format')==TRAINED_ONLY
    with safe_open(str(weights_file),framework='pt',device='cpu') as base:
        if head_only:
            # Frozen tensors are not stored: they are the base itself, checked by hash.
            assert state['base']['weights']=='pretrained' and state['base']['sha256']==file_sha256(weights_file),'Base weights mismatch'
            assert all(n.startswith(prefixes+extra) for n in state['model']),'Head-only checkpoint stores untrained tensors'
            assert {n for n in base.keys() if n.startswith(prefixes)}<=set(state['model']),'Trained head incomplete'
            frozen=len(set(base.keys())-set(state['model']))
        else:
            assert set(base.keys())=={n for n in state['model'] if not n.startswith(extra or ('\0',))}
        if extra:assert any(n.startswith(extra) for n in state['model']),'Mask head missing from checkpoint'
        for name,value in state['model'].items():
            if extra and name.startswith(extra):continue
            same=torch.equal(value,base.get_tensor(name).to(value.dtype))
            if name.startswith(prefixes):
                if not same:changed.append(name)
            else:
                assert same,f'Frozen tensor changed: {name}'
                frozen+=1
    for prefix in prefixes:assert any(n.startswith(prefix) for n in changed),f'No adapted weights in {prefix}'
    write(a.out,{'status':'passed','checkpoint_format':'head-only' if head_only else 'full','steps':state['step'],'epochs':cfg['epochs'],'training_objects':n,
                 'changed_tensors':changed,'identical_frozen_tensors':frozen,'checkpoint':a.weights})
    print('PASS frozen weights and fixed budget',cfg['mode'],flush=True)


if __name__=='__main__':main()
