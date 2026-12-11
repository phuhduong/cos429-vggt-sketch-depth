"""Prepare and freeze a human-drawing protocol, then run pretrained/full-checkpoint VGGT."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from sketch_depth.opensketch import landmark_protocol, image_input, score_landmarks


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False))


def prepare(root,out,view=1):
    cameras={p.stem.lower().replace('_camparam',''):p for p in (root/'camera_parameters').glob('*.json')}
    points={p.stem.lower().replace('_points','').replace('_v1','_view1').replace('_v2','_view2'):p for p in (root/'correspondanciesJSON').glob('*.json')}
    # view=1: the frozen protocol (first-view concept drawing, second-view drawing as the 2-view partner).
    # view=2: second-view concept drawings scored with their own camera/landmarks; partner = first view.
    other = 2 if view == 1 else 1
    folder = {1: 'sketches_json_first_viewpoint', 2: 'sketches_json_second_viewpoint'}
    first=sorted((root/folder[view]).glob(f'*/*/view{view}_concept_opaque.png'))
    rows=[];exclusions=[]
    for image in first:
        artist,obj=image.parts[-3:-1]
        key=f'{artist}_{obj}_view{view}'.lower()
        second=root/folder[other]/artist/obj/f'view{other}_concept_opaque.png'
        try:
            if not second.exists():raise ValueError('No second concept drawing')
            if key not in cameras or key not in points:raise ValueError(f"Missing {'first' if view==1 else 'second'}-view camera/landmark annotation")
            with Image.open(image) as im:w,h=im.size
            proto=landmark_protocol(json.loads(points[key].read_text()),json.loads(cameras[key].read_text()),w,h)
            paths=[image,second,cameras[key],points[key]]
            rows.append({'sample_id':f'{artist}_{obj}'.lower(),'object_id':obj,'artist':artist,'images':[str(image),str(second)],
                'camera_path':str(cameras[key]),'landmark_path':str(points[key]),'landmarks':proto,
                'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
        except ValueError as e:exclusions.append({'sample_id':key,'reason':str(e)})
    result={'protocol_version':1,'samples':rows,'exclusions':exclusions,'objects':len(set(r['object_id'] for r in rows)),
        'selection':'All available first-view concept drawings with paired same-artist second drawing and valid A annotations. No prediction-based selection.' if view==1 else
            'All available second-view concept drawings with paired same-artist first drawing and valid A annotations. No prediction-based selection. Not in the CAD2Sketch stroke library (first-view only); same designers and objects.',
        'scoring':'A only. All valid landmark pairs on which restricted/general camera fits agree, gap >=1% median valid landmark depth in each fit. Bilinear predictions; ties/invalid predictions wrong. Equal sketches within object then equal objects.',
        'limitations':['Camera fits are estimates from sparse annotations, not exact depth ground truth','Pairs sharing landmarks are not independent','12 object designs limit generalization','No dense surface or metric depth claim','Pixel-coordinate convention treated as zero-based; overlay checked'],
        'source_urls':['https://repo-sam.inria.fr/d3/OpenSketch/Data/sketches/downloads.html','https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html']}
    dest=out/'protocol.json'
    if dest.exists() and json.loads(dest.read_text())!=result:raise ValueError('Refusing to change frozen protocol')
    write(dest,result)
    print('Prepared',len(rows),'drawings;',result['objects'],'objects;',len(exclusions),'excluded',flush=True)
    return result


def aggregate(out,protocol,expected=None):
    rows=[json.loads(p.read_text()) for p in sorted((out/'samples').glob('*.json'))]
    expected=len(protocol['samples'])*4 if expected is None else expected
    groups={}
    for head in ('depth','point'):
        for views in (1,2):
            selected=[r for r in rows if r['head']==head and r['views']==views]
            byobject={}
            for r in selected:byobject.setdefault(r['object_id'],[]).append(r['ordering_accuracy'])
            means={o:float(np.mean(v)) for o,v in byobject.items()}
            groups[f'{head}/{views}view']={'samples':len(selected),'objects':len(means),'object_means':means,
                'object_macro_accuracy':float(np.mean(list(means.values()))) if means else None,
                'min_sketch_accuracy':min((r['ordering_accuracy'] for r in selected),default=None),
                'max_sketch_accuracy':max((r['ordering_accuracy'] for r in selected),default=None),
                'invalid_pairs':sum(r['invalid_pairs'] for r in selected)}
    groups={k:v for k,v in groups.items() if v['samples']}
    write(out/'results.json',{'complete':len(rows)==expected,'groups':groups,'records':rows})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--root',default='data/opensketch/raw')
    ap.add_argument('--out',default='runs/opensketch-baseline-v1')
    ap.add_argument('--weights',default='pretrained')
    ap.add_argument('--device',default='mps')
    ap.add_argument('--view',type=int,choices=(1,2),default=1,help='1 = frozen first-view protocol; 2 = second-view drawings')
    ap.add_argument('--backbone-checkpoint',help='Score a conventional-backbone depth model (sketch_depth.backbone_train) instead of VGGT; single view, depth only')
    args=ap.parse_args();out=Path(args.out)
    protocol=prepare(Path(args.root),out,args.view)
    if args.prepare_only:return
    import torch
    backbone=args.backbone_checkpoint is not None
    if backbone:
        from sketch_depth.backbone_train import load_checkpoint_model,predict as predict_backbone
        from sketch_depth.model import device_for
        device=device_for(args.device)
        signature={'model':'backbone','checkpoint':str(Path(args.backbone_checkpoint).resolve()),
            'checkpoint_sha256':hashlib.sha256(Path(args.backbone_checkpoint).read_bytes()).hexdigest(),'device':str(device),'size':518,
            'protocol_sha256':hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest(),
            'scoring_code_sha256':hashlib.sha256(Path('sketch_depth/opensketch.py').read_bytes()).hexdigest()}
        view_counts=(1,)
    else:
        from sketch_depth.model import load_model,VGGT_COMMIT
        from sketch_depth.evaluate import predict
        signature={'weights':args.weights,'upstream_commit':VGGT_COMMIT,'device':args.device,'size':518,'dtype':'float32',
            'protocol_sha256':hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest(),
            'scoring_code_sha256':hashlib.sha256(Path('sketch_depth/opensketch.py').read_bytes()).hexdigest()}
        view_counts=(1,2)
    if (out/'run.json').exists() and json.loads((out/'run.json').read_text())['signature']!=signature:
        raise ValueError('Changed run signature')
    metadata={'signature':signature,'status':'running','fine_tuned':backbone or args.weights!='pretrained',
              'expected_records':len(protocol['samples'])*(1 if backbone else 4)}
    write(out/'run.json',metadata)
    if backbone:
        model,cfg,ckpt=load_checkpoint_model(args.backbone_checkpoint,device);metadata['label']=ckpt['label'];metadata['training_config']=cfg
    else:
        model=load_model(args.weights,torch.device(args.device));model.eval()
    try:
        for i,row in enumerate(protocol['samples']):
            imgs=torch.from_numpy(np.stack([image_input(p) for p in row['images']]))
            for views in view_counts:
                sid=row['sample_id'];dest=out/'outputs'/f'{sid}_{views}view.npz'
                if dest.exists():
                    with np.load(dest) as z:depth=z['depth'];point_z=z['point_z'] if 'point_z' in z else None
                    seconds=None
                else:
                    for path,sha in row['sha256'].items():
                        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:raise ValueError('Changed asset')
                    start=time.perf_counter()
                    if backbone:
                        depth=predict_backbone(model,imgs[:1],device,cfg['amp'])[0].numpy();point_z=None;seconds=time.perf_counter()-start
                        dest.parent.mkdir(parents=True,exist_ok=True);np.savez(dest,depth=depth,input_image=imgs[0].numpy(),seconds=seconds)
                    else:
                        pred=predict(model,{'images':imgs[:views]},torch.device(args.device));seconds=time.perf_counter()-start
                        depth=pred['depth'][0,...,0];point_z=pred['world_points'][0,...,2]
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        np.savez(dest,depth=depth,point_z=point_z,input_image=imgs[0].numpy(),seconds=seconds)
                        del pred
                for head,d in [('depth',depth)]+([('point',point_z)] if point_z is not None else []):
                    metrics=score_landmarks(d,row['landmarks'])
                    write(out/'samples'/f'{sid}_{views}view_{head}.json',dict(sample_id=sid,object_id=row['object_id'],artist=row['artist'],head=head,views=views,**metrics))
            if (i+1)%5==0:aggregate(out,protocol,metadata['expected_records']);print(f'{i+1}/{len(protocol["samples"])} sketches done',flush=True)
        aggregate(out,protocol,metadata['expected_records']);metadata['status']='complete'
    except BaseException as e:
        metadata['status']='failed';metadata['error']=str(e);raise
    finally:write(out/'run.json',metadata)
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
