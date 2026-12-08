# AI-generated resumable MPS benchmark. No weights are changed.
import argparse
import gc
import json
import os
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

from sketch_depth.data import SketchDataset
from sketch_depth.evaluate import predict, score_sample, summarize
from sketch_depth.manifests import digest, load_version, utc_id
from sketch_depth.model import VGGT_COMMIT, load_model


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def assemble(run, info, asset_hash, size):
    for mode in ('rgb','sketch'):
        records=[];timings=[];baseline={}
        for file in sorted((run/mode/'samples').glob('*.json')):
            value=json.loads(file.read_text())
            records.extend(value['records']);timings.append(value['timing'])
            baseline[value['object_id']]=value['constant_depth_absrel']
        worst={}
        summary=summarize(records)
        for key in summary:
            head,protocol,view=key.split('/')
            group=[r for r in records if r['source']==head and r['protocol']==protocol and f"{r['views']}view"==view]
            worst[key]=sorted(group,key=lambda r:float('inf') if 'error' in r else r['absrel'],reverse=True)[:10]
        report={'dataset':info,'asset_hashes':{'all':asset_hash},'split':'test','size':size,'input_mode':mode,
                'device':'mps','view_counts':[1,2,3,4],'oracle_intrinsics':False,'summary':summary,'worst':worst,'records':records,'timings':timings,
                'reference_baselines':[{'object_id':k,'constant_median_depth_absrel':v} for k,v in baseline.items()],
                'scale_note':'Oracle median alignment or one known GT distance; neither measures zero-shot metric scale. Anchors excluded from known-distance scoring.'}
        write_json(run/mode/'report.json',report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',default='data/datasets/pilot250-eval-v1')
    parser.add_argument('--out',default='runs/mps-pilot250-v1')
    parser.add_argument('--size',type=int,default=518)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    warnings.filterwarnings('ignore',message='.*torch.cuda.amp.autocast.*',category=FutureWarning)
    if not torch.backends.mps.is_available():raise RuntimeError('Host MPS access required')
    run=Path(args.out);run.mkdir(parents=True,exist_ok=True)
    rows,info=load_version(args.dataset)
    ds=SketchDataset('data',args.dataset,'test',size=args.size,views=4,verify=True)
    weights=json.loads(Path('data/models/VGGT-1B/download-provenance.json').read_text())
    signature={'dataset_hash':info['version_hash'],'asset_hash':ds.asset_hash,'size':args.size,'weights':weights,'upstream':VGGT_COMMIT,'dtype':'float32','views':[1,2,3,4]}
    manifest=run/'benchmark.json'
    if manifest.exists():
        meta=json.loads(manifest.read_text())
        if meta['signature']!=signature:raise ValueError('Cannot resume changed data/model/protocol')
    else:
        meta={'started_at':utc_id(),'signature':signature,'objects':len(ds),'expected_predictions':len(ds)*8,
              'device':'mps','torch':str(torch.__version__),'trained':False,
              'cpu_fallback_environment':os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','not set'),
              'recommended_mps_memory_bytes':torch.mps.recommended_max_memory(),'session_loads':[]}
    meta['status']='running';write_json(manifest,meta)
    print('Loading pretrained VGGT on MPS',flush=True)
    start=time.perf_counter();model=load_model('pretrained',torch.device('mps'));model.eval();torch.mps.synchronize()
    load={'started_at':utc_id(),'load_seconds':time.perf_counter()-start}
    # Warm up the largest condition, also testing four-view MPS compatibility.
    first=ds[0];start=time.perf_counter();warmup=predict(model,first,torch.device('mps'))
    load['warmup_four_view_seconds']=time.perf_counter()-start;del warmup
    meta['session_loads'].append(load);write_json(manifest,meta)
    print('Warmup complete',load,flush=True)
    done=0;started=time.perf_counter()
    try:
        for oi,sample4 in enumerate(ds):
            reference=sample4['reference_depth'][0].numpy()[sample4['point_masks'][0].numpy()]
            baseline=float(np.mean(np.abs(np.median(reference)-reference)/reference))
            for views in (1,2,3,4):
                for mode in ('rgb','sketch'):
                    oid=sample4['object_id'];dest=run/mode/'samples'/f'{oid}_{views}view.json'
                    arrays=run/mode/'outputs'/f'{oid}_{views}view.npz'
                    if dest.exists() and arrays.exists():
                        done+=1;continue
                    sample={**sample4,'view_ids':sample4['view_ids'][:views],'images':sample4['images'][:views]}
                    if mode=='rgb':sample['images']=torch.from_numpy(sample4['rgb'][:views].transpose(0,3,1,2).copy()).float()/255
                    torch.mps.synchronize();t=time.perf_counter()
                    pred=predict(model,sample,torch.device('mps'))
                    seconds=time.perf_counter()-t
                    timing={'object_id':oid,'views':views,'seconds':seconds,
                            'mps_driver_allocated_bytes_after_prediction':torch.mps.driver_allocated_memory()}
                    records=[]
                    for head in ('depth','point'):
                        for protocol in ('median','known_distance'):
                            try:record=score_sample(pred,sample,protocol,head)
                            except ValueError as e:record={'object_id':oid,'views':views,'view_ids':sample['view_ids'],'source':head,'protocol':protocol,'error':str(e)}
                            records.append(record)
                    arrays.parent.mkdir(parents=True,exist_ok=True)
                    # Uncompressed arrays avoid expensive compression in the GPU evaluation loop.
                    with arrays.with_suffix('.partial').open('wb') as f:
                        np.savez(f,sketch=sample4['images'][0].numpy(),input_image=sample['images'][0].numpy(),
                                 reference_depth=sample4['reference_depth'][0].numpy(),mask=sample4['point_masks'][0].numpy(),
                                 predicted_depth=pred['depth'][0,...,0],predicted_points=pred['world_points'][0],pose_enc=pred['pose_enc'])
                    arrays.with_suffix('.partial').replace(arrays)
                    write_json(dest,{'object_id':oid,'input_mode':mode,'views':views,'timing':timing,'records':records,'constant_depth_absrel':baseline})
                    del pred;done+=1
                    progress={'completed_predictions':done,'expected_predictions':len(ds)*8,'completed_objects':done//8,
                              'last_object':oid,'last_condition':f'{mode}/{views}view','last_seconds':seconds,'session_elapsed_seconds':time.perf_counter()-started}
                    write_json(run/'progress.json',progress)
                    print(f"{done}/{len(ds)*8} | {mode} {views}view | {oid} | {seconds:.2f}s",flush=True)
            # Keep the browser's summary reports current and bound MPS allocator cache.
            assemble(run,info,ds.asset_hash,args.size)
            gc.collect();torch.mps.empty_cache()
        meta['status']='complete';meta['completed_at']=utc_id();meta['completed_predictions']=done
    except BaseException as e:
        meta['status']='interrupted';meta['error']=f'{type(e).__name__}: {e}';raise
    finally:
        assemble(run,info,ds.asset_hash,args.size)
        write_json(manifest,meta)
    progress_path=run/'progress.json'
    final_progress=json.loads(progress_path.read_text()) if progress_path.exists() else {}
    write_json(progress_path,{**final_progress,'completed_predictions':done,'completed_objects':len(ds),'status':'complete'})
    print('COMPLETE',run,flush=True)


if __name__=='__main__':main()
