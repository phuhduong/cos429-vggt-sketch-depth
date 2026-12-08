"""Fixed-budget, depth-head-only adaptation, followed by object-disjoint diagnostics."""
import json
import gc
import argparse
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from sketch_depth.data import SketchDataset
from sketch_depth.evaluate import predict
from sketch_depth.model import load_model
from sketch_depth.shape_metrics import prepare_reference,measure_shape
from sketch_depth.train import train
from scripts.analyze_shape import summarize,save,METRICS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/shape-adaptation-pilot.json')
    parser.add_argument('--out',default='runs/shape-adaptation')
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    device=torch.device(cfg.get('device','mps'))
    warnings.filterwarnings('ignore',message='.*torch.cuda.amp.autocast.*',category=FutureWarning)
    plan=out/'experiment.json'
    planned={'config':cfg,'checkpoint_rule':'Last checkpoint after fixed epoch budget; no test-based selection.'}
    if plan.exists() and json.loads(plan.read_text())!=planned:raise ValueError('Changed experiment plan')
    if not plan.exists():save(plan,planned)
    marker=out/'selected-run.json'
    if marker.exists():run=Path(json.loads(marker.read_text())['run'])
    else:
        # Recover a completed run if evaluation was interrupted before the marker.
        matching=[]
        for meta in sorted(Path(cfg['runs']).glob('*/run.json')):
            recorded=json.loads(meta.read_text())
            if all(recorded['config'].get(k)==v for k,v in cfg.items()) and ((meta.parent/'last.pt').exists() or (meta.parent/'latest.pt').exists()):matching.append((meta.parent,recorded))
        if matching and matching[-1][1]['status']=='complete':run=matching[-1][0]
        else:
            effective=dict(cfg)
            if matching:
                previous=matching[-1][0]
                effective['resume']=str(previous/('latest.pt' if (previous/'latest.pt').exists() else 'last.pt'))
            run=train(effective)
        save(marker,{'run':str(run),'checkpoint':str(run/'last.pt'),'selection':f"Fixed {cfg['epochs']} epochs; last checkpoint, not best validation or test result."})
    gc.collect()
    if device.type=='mps':torch.mps.empty_cache()
    model=load_model(str(run/'last.pt'),device);model.eval()
    records=[]
    baseline=json.loads(Path('runs/shape-audit-v1/results.json').read_text())['records']
    ds=SketchDataset(cfg['root'],cfg['dataset'],'test',size=cfg['size'],views=1,verify=True)
    for i,sample in enumerate(ds):
        oid=sample['object_id'];dest=out/'evaluation'/f'{oid}.json';array=out/'outputs'/f'{oid}.npz'
        if dest.exists():records.append(json.loads(dest.read_text()));continue
        pred=predict(model,sample,device)
        depth=pred['depth'][0,...,0]
        ref=prepare_reference(sample['reference_depth'][0].numpy(),sample['point_masks'][0].numpy(),sample['intrinsics'][0].numpy(),oid)
        try:metrics=measure_shape(depth,ref)
        except ValueError as e:metrics={'error':str(e)}
        row=dict(object_id=oid,input_mode='adapted_sketch',head='depth',views=1,**metrics)
        dest.parent.mkdir(exist_ok=True);save(dest,row);records.append(row)
        array.parent.mkdir(exist_ok=True);np.savez(array,predicted_depth=depth)
        if (i+1)%10==0:print(f'Adaptation eval {i+1}/{len(ds)}',flush=True)
    ids={r['object_id'] for r in records}
    before=[r for r in baseline if r['object_id'] in ids and r['input_mode']=='sketch' and r['head']=='depth' and r['views']==1]
    paired={};lookup={r['object_id']:r for r in before};rng=np.random.default_rng(42)
    for metric in METRICS:
        delta=np.array([r[metric]-lookup[r['object_id']][metric] for r in records if r.get(metric) is not None])
        boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
        paired[metric]={'adapted_minus_pretrained':float(delta.mean()),'object_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist()}
    save(out/'results.json',{'complete':len(records)==len(ds),'training_run':str(run),'checkpoint':str(run/'last.pt'),
        'selection':f"Fixed last checkpoint at {cfg['epochs']} epochs; no tuning on these results.",
        'groups':summarize(before+records),'paired':paired,'records':records,
        'limitation':'Exploratory object-disjoint pilot, not a blind final test. Training objects, seed, budget and last-checkpoint rule fixed before optimization.'})
    print('COMPLETE adaptation',flush=True)


if __name__=='__main__':main()
