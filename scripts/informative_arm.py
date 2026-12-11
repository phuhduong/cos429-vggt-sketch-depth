"""Informative Drawings evaluation using the established geometry metrics."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sketch_depth.data import SketchDataset
from sketch_depth.evaluate import predict, score_sample
from sketch_depth.model import load_model
from sketch_depth.train import train
from sketch_depth.shape_metrics import prepare_reference, measure_shape
from sketch_depth.reprojection import diagnose
from scripts.analyze_shape import summarize
from scripts.diagnose_reprojection import overlays


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


from scripts.geometry_suite_arm import train_fixed


def evaluate(cfg,out,weights,limit=None):
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    from sketch_depth.model import upstream
    upstream()
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    view_counts=cfg.get('eval_views',[1,2])
    mode=cfg.get('input_mode','informative')
    ds=SketchDataset(cfg['root'],cfg['dataset'],'test',size=cfg['size'],views=max(view_counts),verify=True)
    signature={'weights':weights if weights=='pretrained' else str(Path(weights).resolve()),'dataset_hash':ds.info['version_hash'],
               'asset_hash':ds.asset_hash,'views':view_counts,'input_mode':mode,'size':cfg['size'],'limit':limit,
               'code':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                       ['scripts/informative_arm.py','sketch_depth/data.py','sketch_depth/drawing_inputs.py','sketch_depth/reprojection.py','sketch_depth/shape_metrics.py']}}
    if (out/'evaluation-protocol.json').exists() and json.loads((out/'evaluation-protocol.json').read_text())!=signature:
        raise ValueError('Changed evaluation protocol')
    write(out/'evaluation-protocol.json',signature)
    device=torch.device(cfg['device']);model=None;rows=[];geometry=[];repro=[]
    for i,sample in enumerate(ds):
        if limit is not None and i>=limit:break
        oid=sample['object_id']
        ref=prepare_reference(sample['reference_depth'][0].numpy(),sample['point_masks'][0].numpy(),sample['intrinsics'][0].numpy(),oid)
        for views in view_counts:
            dest=out/'evaluation'/f'{oid}_{views}view.json';array=out/'outputs'/f'{oid}_{views}view.npz'
            if dest.exists():r=json.loads(dest.read_text())
            else:
                if array.exists():
                    with np.load(array) as z:d=z['predicted_depth'];p=z['predicted_points'];pose=z['pose_enc']
                else:
                    if model is None:model=load_model(weights,device);model.eval()
                    pred=predict(model,{**sample,'images':sample['images'][:views]},device)
                    d=pred['depth'][0,...,0];p=pred['world_points'][0];pose=pred['pose_enc']
                    array.parent.mkdir(parents=True,exist_ok=True)
                    temp=array.with_suffix('.partial.npz');np.savez_compressed(temp,predicted_depth=d,predicted_points=p,pose_enc=pose);temp.replace(array)
                    del pred
                e,k=pose_encoding_to_extri_intri(torch.from_numpy(pose)[None],d.shape)
                r={'shape':[],'geometry':[]}
                for head in ('depth','point'):
                    try:m=measure_shape(d if head=='depth' else p[...,2],ref,None if head=='depth' else p)
                    except ValueError as err:m={'error':str(err)}
                    r['shape'].append(dict(object_id=oid,input_mode=mode,head=head,views=views,**m))
                    for protocol in ('median','known_distance'):
                        try:
                            m=score_sample({'depth':d[None,...,None],'world_points':p[None],'pose_enc':pose},
                                           {**sample,'view_ids':sample['view_ids'][:views]},protocol,head)
                        except ValueError as err:m={'error':str(err),'object_id':oid,'views':views,'source':head,'protocol':protocol}
                        r['geometry'].append(m)
                if views==2:
                    try:m,_,_=diagnose(d,p,e[0].numpy(),k[0].numpy(),sample)
                    except ValueError as err:m={'error':str(err)}
                    r['reprojection']={'object_id':oid,'views':views,'input_mode':mode,'metrics':m}
                write(dest,r)
            rows.extend(r['shape']);geometry.extend(r['geometry'])
            if 'reprojection' in r:repro.append(r['reprojection'])
        write(out/'evaluation-progress.json',{'objects':i+1,'total':len(ds),'checkpoint':weights})
        if (i+1)%10==0:print(f'Suite eval {i+1}/{len(ds)}',flush=True)
    del model;gc.collect()
    if device.type=='mps':torch.mps.empty_cache()
    valid=[r for r in repro if 'error' not in r['metrics']]
    worst=sorted(valid,key=lambda r:r['metrics']['native']['median_pixel_error'],reverse=True)[:3]
    (out/'overlays').mkdir(exist_ok=True)
    for r in worst:
        s=ds[next(j for j,row in enumerate(ds.rows) if row['object_id']==r['object_id'])]
        with np.load(out/'outputs'/f"{r['object_id']}_2view.npz") as z:
            d=z['predicted_depth'];p=z['predicted_points'];pose=z['pose_enc']
        e,k=pose_encoding_to_extri_intri(torch.from_numpy(pose)[None],d.shape)
        m,proj,ref=diagnose(d,p,e[0].numpy(),k[0].numpy(),s)
        overlays(out/'overlays',r,s,m,proj,ref,ds.indices[r['object_id']])
    result={'complete':limit is None and len(rows)==2*len(view_counts)*len(ds),'checkpoint':weights,
            'records':rows,'groups':summarize(rows),'geometry':geometry,'reprojection':repro,'worst_reprojection':worst,
            'limitations':['Exploratory reused test objects','Reference scaling is not unaided metric depth',
                           'Backbone and cameras frozen; only selected dense head adapted; generated drawings are not human sketches']}
    write(out/'results.json',result)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--weights');ap.add_argument('--limit',type=int);args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text());out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    weights=args.weights or train_fixed(cfg,out)
    evaluate(cfg,out,weights,args.limit)
    print('COMPLETE suite arm',out,flush=True)


if __name__=='__main__':main()
