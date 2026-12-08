"""Re-score saved pilot outputs without model inference. All units documented in protocol.json."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sketch_depth.geometry import camera
from sketch_depth.manifests import load_version
from sketch_depth.shape_metrics import prepare_reference, measure_shape

METRICS=['absrel','mae_over_visible_diagonal','rmse_over_depth_relief','depth_relief_ratio',
         'normal_mean_deg','normal_below_30deg','ordering_accuracy']


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False))


def summarize(rows):
    groups={}
    for r in rows:groups.setdefault(f"{r['input_mode']}/{r['head']}/{r['views']}view",[]).append(r)
    out={}
    for key,group in groups.items():
        result={'objects':len(group),'failures':sum('error' in r for r in group)}
        for metric in METRICS:
            vals=np.array([r[metric] for r in group if r.get(metric) is not None])
            result[metric]={'n':len(vals),**({stat:float(fn(vals)) for stat,fn in [('mean',np.mean),('median',np.median),('min',np.min),('max',np.max)]} if len(vals) else {})}
        out[key]=result
    return out


def paired_deltas(rows):
    result={}
    rng=np.random.default_rng(42)
    for head in ('depth','point'):
        for v in range(1,5):
            rgb={r['object_id']:r for r in rows if r['input_mode']=='rgb' and r['head']==head and r['views']==v}
            sketch={r['object_id']:r for r in rows if r['input_mode']=='sketch' and r['head']==head and r['views']==v}
            for metric in METRICS:
                delta=np.array([sketch[o][metric]-rgb[o][metric] for o in sorted(rgb.keys() & sketch.keys())
                                if sketch[o].get(metric) is not None and rgb[o].get(metric) is not None])
                if not len(delta):continue
                boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
                result[f'{head}/{v}view/{metric}']={'n':len(delta),'sketch_minus_rgb_mean':float(delta.mean()),
                    'bootstrap_object_95ci':np.quantile(boot,[.025,.975]).tolist()}
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='runs/mps-pilot250-v1')
    ap.add_argument('--dataset',default='data/datasets/pilot250-eval-v1')
    ap.add_argument('--out',default='runs/shape-audit-v1')
    args=ap.parse_args()
    root,run,out=Path('data'),Path(args.run),Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    rows,info=load_version(args.dataset)
    objects=[r for r in rows if r['split']=='test']
    protocol={'version':1,'dataset_hash':info['version_hash'],'source_run':str(run),
        'source_benchmark_sha256':hashlib.sha256((run/'benchmark.json').read_bytes()).hexdigest(),
        'code_sha256':hashlib.sha256(Path('sketch_depth/shape_metrics.py').read_bytes()).hexdigest(),
        'reference':'First input view only; same reference foreground pixels in all eight conditions.',
        'scale':'GT/predicted foreground median ratio; no translation, rotation or affine depth fitting.',
        'object_size':'Diagonal of bounding box of GT visible foreground points, not full mesh size.',
        'depth_relief':'GT foreground depth p95-p5; RMSE uses median-centered, scale-aligned depths.',
        'normals':'5x5 central stencil; reference intrinsics for depth head (oracle-camera diagnostic); raw XYZ for point head. Exclude GT stencil depth range >5% visible diagonal and silhouette; degenerate predicted normals count as 180 degrees.',
        'ordering':'20000 deterministic uniform foreground pixel pairs with replacement; retain GT gaps >1% visible diagonal. Same pairs across inputs/heads. Ties incorrect.',
        'flat_baseline':'GT median-depth plane, reference intrinsics; oracle diagnostic, not learned model.',
        'statistics':'Equal object weights. Paired sketch-RGB bootstrap resamples objects, 2000 draws; exploratory intervals, no multiple-testing correction.',
        'limitations':['Synthetic Canny edges, not human drawings','Visible reference surface only','Not metric-scale recovery','Selected pilot; not population estimate','GT normals derived from resized depth; finite-difference diagnostics, not original mesh normals']}
    save(out/'protocol.json',protocol)
    records=[]
    for i,row in enumerate(objects):
        oid=row['object_id']
        first=run/'rgb'/'outputs'/f'{oid}_1view.npz'
        index=json.loads((root/'index'/f'{oid}.json').read_text())
        rec=index['views']['00000']
        # Source assets are square 512 px; recreate resize_aligned intrinsics exactly.
        from PIL import Image
        with Image.open(root/rec['rgb']) as im:w,h=im.size
        k,_=camera(root/rec['camera'],h,w)
        with np.load(first) as z:
            hh,ww=z['reference_depth'].shape
            k[0]*=ww/w;k[1]*=hh/h
            k[0,2]+=(ww/w-1)/2;k[1,2]+=(hh/h-1)/2
            ref=prepare_reference(z['reference_depth'],z['mask'],k,oid)
        baseline=measure_shape(np.full_like(ref['depth'],np.median(ref['depth'][ref['mask']])),ref)
        records.append(dict(object_id=oid,input_mode='flat',head='depth',views=0,**baseline))
        for mode in ('rgb','sketch'):
            for views in range(1,5):
                with np.load(run/mode/'outputs'/f'{oid}_{views}view.npz') as z:
                    assert np.array_equal(z['mask'],ref['mask']) and np.array_equal(z['reference_depth'],ref['depth'])
                    for head in ('depth','point'):
                        points=z['predicted_points'] if head=='point' else None
                        d=points[...,2] if head=='point' else z['predicted_depth']
                        try:metrics=measure_shape(d,ref,points)
                        except ValueError as e:metrics={'error':str(e)}
                        records.append(dict(object_id=oid,input_mode=mode,head=head,views=views,**metrics))
        if (i+1)%10==0:print(f'{i+1}/{len(objects)} objects scored',flush=True)
    fields=list(dict.fromkeys(k for r in records for k in r))
    with (out/'per-object-shape.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
    save(out/'results.json',{'protocol':protocol,'records':records,'groups':summarize(records),'paired':paired_deltas(records)})
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
