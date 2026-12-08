"""Camera interventions and independently predicted geometry overlaid on original images."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sketch_depth.data import SketchDataset
from sketch_depth.model import upstream
from sketch_depth.reprojection import diagnose


def decode(path):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    with np.load(path) as z:
        depth=z['predicted_depth'];points=z['predicted_points'];pose=z['pose_enc']
    e,k=pose_encoding_to_extri_intri(torch.from_numpy(pose)[None],depth.shape)
    return depth,points,e[0].numpy(),k[0].numpy()


def overlays(out,case,sample,metrics,projections,reference,index):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target=Path('data')/index['views'][sample['view_ids'][1]]['rgb']
    with Image.open(target) as im:
        rgba=im.convert('RGBA');native=np.array(Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB'))
    h,w=native.shape[:2];hh,ww=reference['shape']
    eligible=np.flatnonzero(reference['selected'])
    chosen=eligible[np.linspace(0,len(eligible)-1,min(120,len(eligible))).astype(int)]
    gt=reference['uv'].reshape(-1,2)[chosen]
    def native_coords(uv):return (uv+.5)*np.array([w/ww,h/hh])-.5
    fig,axs=plt.subplots(2,2,figsize=(11,10))
    panels=[('native','Depth + predicted cameras'),('reference_cameras','Depth + reference cameras'),
            ('point_native','Point head + predicted cameras')]
    axs[0,0].imshow(sample['images'][0].numpy().transpose(1,2,0));axs[0,0].set_title('Source A input (geometry originates here)');axs[0,0].axis('off')
    for ax,(variant,title) in zip([axs[0,1],axs[1,0],axs[1,1]],panels):
        uv,valid=projections[variant];pr=uv.reshape(-1,2)[chosen];good=valid.ravel()[chosen]
        ax.imshow(native);g=native_coords(gt);p=native_coords(pr)
        ax.scatter(g[:,0],g[:,1],s=13,c='#168D6A',label='Reference correspondence',zorder=3)
        inside=good&(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)
        ax.scatter(p[inside,0],p[inside,1],s=10,c='#C34B35',marker='x',label='Predicted projection',zorder=4)
        for a,b,ok in zip(g,p,good):
            if ok:ax.plot([a[0],b[0]],[a[1],b[1]],color='#C34B35',alpha=.25,lw=.6,clip_on=True)
        ax.set_xlim(0,w-1);ax.set_ylim(h-1,0);ax.set_title(f"{title}\nMedian error {metrics[variant]['median_pixel_error']:.1f} model pixels",fontsize=10);ax.axis('off')
    axs[0,1].legend(loc='lower right',fontsize=7)
    fig.suptitle(f"{case['input_mode']} / {case['views']} views | target B original RGB\n{case['object_id']}",fontsize=11)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/f"{case['input_mode']}-{case['views']}view-{case['object_id']}.png",dpi=170);plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='runs/geometry-suite/diagnostics');args=ap.parse_args()
    out=Path(args.out);(out/'samples').mkdir(parents=True,exist_ok=True);(out/'overlays').mkdir(exist_ok=True)
    torch.set_num_threads(1);upstream()
    ds=SketchDataset('data','data/datasets/shape-adaptation-1000-v1','test',views=2,verify=False)
    rows=[]
    for i,sample in enumerate(ds):
        oid=sample['object_id']
        for mode in ('rgb','sketch'):
            for views in (2,4):
                dest=out/'samples'/f'{mode}_{views}view_{oid}.json'
                if dest.exists():r=json.loads(dest.read_text())
                else:
                    path=Path(f'runs/mps-pilot250-v1/{mode}/outputs/{oid}_{views}view.npz')
                    depth,points,e,k=decode(path)
                    metrics,_,_=diagnose(depth,points,e,k,sample)
                    r={'object_id':oid,'input_mode':mode,'views':views,'metrics':metrics}
                    dest.write_text(json.dumps(r,indent=2,allow_nan=False))
                rows.append(r)
        if (i+1)%10==0:print(f'Cross-view diagnostics {i+1}/{len(ds)}',flush=True)
    groups={}
    for mode in ('rgb','sketch'):
        for v in (2,4):
            selected=[r for r in rows if r['input_mode']==mode and r['views']==v];summary={}
            for section in selected[0]['metrics']:
                summary[section]={}
                for metric in selected[0]['metrics'][section]:
                    vals=[r['metrics'][section][metric] for r in selected if r['metrics'][section][metric] is not None]
                    summary[section][metric]={'objects':len(vals),'mean':float(np.mean(vals)) if vals else None,'median':float(np.median(vals)) if vals else None}
            groups[f'{mode}/{v}view']=summary
    result={'complete':len(rows)==len(ds)*4,'objects':len(ds),'groups':groups,'records':rows,
        'protocol':{'source':'A=00000','target':'B=00003','resolution':518,'reference_visibility':'Inside target foreground; projected GT depth agrees within 2% with target depth.',
        'native':'Unproject source predicted depth with predicted intrinsics; transform by predicted relative pose; project with predicted target intrinsics. No test-time fitting beyond a shared depth/translation scale that cancels in native projection.',
        'camera_interventions':'Reference intrinsics only, reference relative pose only, or both. Reference median depth scale makes translations commensurate.',
        'independent_point_head':'Project its native predicted world points with predicted target camera; no point-head rescaling.',
        'invalid':'Invalid/behind-camera predictions receive one image-diagonal error. Finite out-of-frame errors are retained without clipping.',
        'overlay':'Predicted source geometry lands on original target RGB; green reference correspondences, red predictions, connecting error vectors. Invalid/out-of-frame counts remain in metrics even when absent from image.',
        'warning':'Same-view depth lift-and-reproject is an identity and is not used as reconstruction-quality evidence.'}}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    # Worst and median native reprojection cases per mode; model-independent foreground selection.
    cases=[]
    for mode in ('rgb','sketch'):
        ranked=sorted([r for r in rows if r['input_mode']==mode and r['views']==2],key=lambda r:r['metrics']['native']['median_pixel_error'])
        chosen=[('median',ranked[len(ranked)//2]),('worst',ranked[-1])]
        if mode=='sketch':
            gain=max(ranked,key=lambda r:r['metrics']['native']['median_pixel_error']-r['metrics']['reference_cameras']['median_pixel_error'])
            chosen.append(('largest_reference_camera_gain',gain))
        for role,r in chosen:
            s=ds[next(j for j,row in enumerate(ds.rows) if row['object_id']==r['object_id'])]
            path=Path(f"runs/mps-pilot250-v1/{mode}/outputs/{r['object_id']}_2view.npz")
            d,p,e,k=decode(path);m,proj,ref=diagnose(d,p,e,k,s)
            if mode=='rgb':s={**s,'images':torch.from_numpy(s['rgb'].transpose(0,3,1,2).copy()).float()/255}
            overlays(out/'overlays',r,s,m,proj,ref,ds.indices[r['object_id']]);cases.append({'role':role,**r})
    (out/'overlay-cases.json').write_text(json.dumps(cases,indent=2));print('COMPLETE camera and head consistency diagnostics',flush=True)


if __name__=='__main__':main()
