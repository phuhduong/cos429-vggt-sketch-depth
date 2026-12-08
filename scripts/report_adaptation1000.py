"""Matched-object comparison of pretrained, 20-object, and 1000-object adaptation."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path('runs/shape-adaptation-1000')
FIG=ROOT/'figures'
METRICS={'absrel':('Depth AbsRel (%)',100),'ordering_accuracy':('Depth-order accuracy (%)',100),
         'normal_mean_deg':('Normal error (degrees)',1),'depth_relief_ratio':('Depth variation ratio',1),
         'mae_over_visible_diagonal':('Depth MAE / visible diagonal (%)',100)}


def figures():
    import numpy as np
    import torch
    from safetensors import safe_open
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sketch_depth.manifests import load_version
    from sketch_depth.shape_metrics import prepare_reference,surface_normals
    from sketch_depth.data import SketchDataset
    from sketch_depth.geometry import unproject
    FIG.mkdir(exist_ok=True)
    large=json.loads((ROOT/'results.json').read_text());small=json.loads(Path('runs/shape-adaptation/results.json').read_text())
    base=json.loads(Path('runs/shape-audit-v1/results.json').read_text())
    assert large['complete'] and small['complete']
    lr,li=load_version('data/datasets/shape-adaptation-1000-v1');sr,si=load_version('data/datasets/shape-adaptation-pilot-v1')
    splits={s:{r['object_id'] for r in lr if r['split']==s} for s in ('train','validation','test')}
    old={s:{r['object_id'] for r in sr if r['split']==s} for s in splits}
    assert [len(splits[s]) for s in splits]==[1000,20,210]
    assert splits['validation']==old['validation'] and splits['test']==old['test'] and old['train']<=splits['train']
    assert not (splits['train']&splits['test'] or splits['train']&splits['validation'])
    ids=sorted(splits['test'])
    records={'Pretrained':{r['object_id']:r for r in base['records'] if r['object_id'] in ids and r['input_mode']=='sketch' and r['head']=='depth' and r['views']==1},
             '20 objects':{r['object_id']:r for r in small['records']},'1000 objects':{r['object_id']:r for r in large['records']}}
    assert all(set(v)==set(ids) for v in records.values())
    assert all('error' not in r for rows in records.values() for r in rows.values())
    summary={name:{m:{'mean':float(np.mean([r[m] for r in rows.values()])),
                           'median':float(np.median([r[m] for r in rows.values()])),
                           'min':float(np.min([r[m] for r in rows.values()])),
                           'max':float(np.max([r[m] for r in rows.values()]))} for m in METRICS} for name,rows in records.items()}
    rng=np.random.default_rng(42);paired={}
    for other in ('Pretrained','20 objects'):
        for metric in METRICS:
            delta=np.array([records['1000 objects'][i][metric]-records[other][i][metric] for i in ids])
            boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
            paired[f'1000 minus {other}/{metric}']={'mean':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
    hp=Path('runs/opensketch-baseline-v1');ha=Path('runs/opensketch-adapted1000-v1')
    humanbase=json.loads((hp/'results.json').read_text());humanadapt=json.loads((ha/'results.json').read_text())
    assert humanbase['complete'] and humanadapt['complete']
    assert (hp/'protocol.json').read_bytes()==(ha/'protocol.json').read_bytes()
    human={}
    for v in (1,2):
        a=humanbase['groups'][f'depth/{v}view'];b=humanadapt['groups'][f'depth/{v}view']
        objects=sorted(a['object_means']);assert set(objects)==set(b['object_means'])
        delta=np.array([b['object_means'][o]-a['object_means'][o] for o in objects]);boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
        human[str(v)]={'pretrained':a['object_macro_accuracy'],'adapted1000':b['object_macro_accuracy'],
            'difference':float(delta.mean()),'object_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),
            'pretrained_by_object':a['object_means'],'adapted_by_object':b['object_means']}
    checkpoint=Path(large['checkpoint']);torch.set_num_threads(1)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    assert state['step']==5000 and state['epoch']==4
    changed=[];unchanged=0
    with safe_open('data/models/VGGT-1B/model.safetensors',framework='pt',device='cpu') as original:
        assert set(state['model'])==set(original.keys())
        for k,v in state['model'].items():
            equal=torch.equal(v,original.get_tensor(k).to(v.dtype))
            if k.startswith('depth_head.'):
                if not equal:changed.append(k)
            else:assert equal,k;unchanged+=1
    assert changed
    metadata={'dataset_hash':li['version_hash'],'training_objects':1000,'validation_objects':20,'evaluation_objects':210,
        'new_training_objects':980,'epochs':5,'steps':5000,'previous_steps':100,'selected_checkpoint':str(checkpoint),
        'checkpoint_rule':'Fixed last checkpoint; no selection using evaluation results.',
        'changed_depth_state_tensors':len(changed),'identical_frozen_state_tensors':unchanged,
        'limitations':['More data and 50x more optimizer updates at equal epochs; not an equal-step data ablation.',
            'Same previously inspected exploratory evaluation objects; not a new blind final test.',
            'One seed; surface normals use oracle reference intrinsics; depth metrics use GT median scale.',
            'OpenSketch uses sparse fitted-camera labels and may include occluded design landmarks.']}
    result={'complete':True,'metadata':metadata,'synthetic':summary,'paired':paired,'human':human}
    (ROOT/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(10,8))
    colors=['#607D83','#C28B54','#16788C']
    for ax,(metric,(label,mult)) in zip(axs.ravel(),list(METRICS.items())[:4]):
        vals=[[r[metric]*mult for r in rows.values()] for rows in records.values()]
        bp=ax.boxplot(vals,labels=list(records),patch_artist=True,flierprops={'markersize':2,'alpha':.5},medianprops={'color':'black'})
        for patch,color in zip(bp['boxes'],colors):patch.set(facecolor=color,alpha=.7)
        ax.set_title(label);ax.set_ylabel(label);ax.set_xlabel('Training condition');ax.grid(axis='y',alpha=.15)
        if metric in ('depth_relief_ratio','absrel'):ax.set_yscale('log')
    fig.suptitle('Same 210 evaluation objects | single synthetic sketch | depth head');fig.tight_layout(rect=(0,0,1,.95));fig.savefig(FIG/'comparison-boxplots.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axs,['ordering_accuracy','normal_mean_deg']):
        label,mult=METRICS[metric];x=np.array([records['Pretrained'][i][metric] for i in ids])*mult;y=np.array([records['1000 objects'][i][metric] for i in ids])*mult
        ax.scatter(x,y,s=12,alpha=.5,color='#16788C');lo=min(x.min(),y.min());hi=max(x.max(),y.max());ax.plot([lo,hi],[lo,hi],ls='--',color='gray');ax.set_xlabel('Pretrained: '+label);ax.set_ylabel('1000 objects: '+label)
        ax.set_title('Above diagonal is better' if metric=='ordering_accuracy' else 'Below diagonal is better')
    fig.tight_layout();fig.savefig(FIG/'paired-scatter.png',dpi=180);plt.close(fig)
    # Worst post-training normal error, selected without hiding any evaluation object.
    worst=max(records['1000 objects'].values(),key=lambda r:r['normal_mean_deg']);oid=worst['object_id']
    ds=SketchDataset('data','data/datasets/shape-adaptation-1000-v1','test',views=1,verify=False)
    sample=ds[next(i for i,r in enumerate(ds.rows) if r['object_id']==oid)]
    gt=sample['reference_depth'][0].numpy();mask=sample['point_masks'][0].numpy();ref=prepare_reference(gt,mask,sample['intrinsics'][0].numpy(),oid)
    depths=[]
    for name,path in [('Pretrained',Path(f'runs/mps-pilot250-v1/sketch/outputs/{oid}_1view.npz')),('20 objects',Path(f'runs/shape-adaptation/outputs/{oid}.npz')),('1000 objects',ROOT/'outputs'/f'{oid}.npz')]:
        with np.load(path) as z:depths.append(z['predicted_depth']*records[name][oid]['scale'])
    y,x=np.where(mask);crop=np.s_[max(0,y.min()-12):min(518,y.max()+13),max(0,x.min()-12):min(518,x.max()+13)]
    lo,hi=np.percentile(gt[mask],[1,99]);fig,axs=plt.subplots(2,3,figsize=(10,7))
    axs[0,0].imshow(sample['images'][0].numpy().transpose(1,2,0)[crop]);axs[0,0].set_title('Sketch input')
    for ax,d,label in [(axs[0,1],gt,'Reference depth'),(axs[0,2],depths[0],'Pretrained'),(axs[1,0],depths[1],'20 training objects'),(axs[1,1],depths[2],'1000 training objects')]:
        im=ax.imshow(np.ma.masked_where(~mask,d)[crop],vmin=lo,vmax=hi,cmap='viridis');ax.set_title(label);fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
    normals,_=surface_normals(unproject(depths[2],ref['k']));angle=np.degrees(np.arccos(np.clip(np.sum(normals*ref['normals'],axis=-1),-1,1)))
    im=axs[1,2].imshow(np.ma.masked_where(~ref['normal_mask'],angle)[crop],vmin=0,vmax=90,cmap='magma');axs[1,2].set_title('Normal error (degrees)');fig.colorbar(im,ax=axs[1,2],fraction=.04,pad=.02)
    for ax in axs.ravel():ax.axis('off');ax.title.set_fontsize(10)
    fig.suptitle('Worst normal error after 1000-object adaptation');fig.tight_layout(rect=(0,0,1,.94));fig.savefig(FIG/'worst-normal.png',dpi=180);plt.close(fig)
    (ROOT/'worst-case.json').write_text(json.dumps({'object_id':oid,'selection':'Largest post-training mean normal error','models':{n:r[oid] for n,r in records.items()}},indent=2))
    # Human benchmark uses object-level averages, not independent-pair confidence intervals.
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,v in zip(axs,(1,2)):
        h=human[str(v)];objects=sorted(h['pretrained_by_object']);x=np.arange(len(objects))
        ax.bar(x-.17,[100*h['pretrained_by_object'][o] for o in objects],.32,label='Pretrained',color=colors[0]);ax.bar(x+.17,[100*h['adapted_by_object'][o] for o in objects],.32,label='1000 objects',color=colors[2])
        ax.set_xticks(x,[o.replace('_',' ') for o in objects],rotation=60,ha='right',fontsize=8);ax.set_ylim(0,100);ax.set_ylabel('Landmark ordering accuracy (%)');ax.set_xlabel('Object design');ax.set_title(f'{v} sketch'+('es' if v==2 else ''));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'human-comparison.png',dpi=180);plt.close(fig)
    print(json.dumps({'synthetic':summary,'human':human},indent=2))


def pdf():
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak,Table,TableStyle
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from PIL import Image as PILImage
    x=json.loads((ROOT/'comparison.json').read_text());assert x['complete']
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='BodyRun',fontSize=10,leading=14,spaceAfter=10));styles.add(ParagraphStyle(name='SmallRun',fontSize=8,leading=11,spaceAfter=7))
    story=[]
    def p(s,style='BodyRun'):story.append(Paragraph(s,styles[style]))
    def title(s):p(s,'Heading1')
    def pic(name,width=480):
        path=FIG/name
        with PILImage.open(path) as im:w,h=im.size
        story.append(Image(str(path),width=width,height=width*h/w));story.append(Spacer(1,10))
    def table(rows,widths):
        t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DFEBEB')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.append(t);story.append(Spacer(1,12))
    title('VGGT: scaling adaptation to 1,000 objects')
    p('Exploratory experiment record | 7 December 2026','SmallRun')
    p('Training expanded from 20 to 1,000 distinct G-Objaverse objects. The original 20 training objects are retained and 980 new objects added. The same 20 validation and 210 evaluation objects remain excluded from training. All runs start from pretrained VGGT, use single-view synthetic sketches at 518 pixels, and update only the depth head for five epochs at learning rate 1e-5.')
    rows=[['Metric: same 210 evaluation objects','Pretrained','20 objects','1000 objects']]
    for metric,(label,mult) in METRICS.items():rows.append([label]+[f"{x['synthetic'][name][metric]['mean']*mult:.2f}" for name in ('Pretrained','20 objects','1000 objects')])
    table(rows,[240,80,80,80])
    p('<b>Interpretation:</b> lower depth and normal error is better; higher ordering accuracy is better. A depth-variation ratio of one matches the reference range, but matching this scalar does not establish correct shape. This experiment changes both training diversity and optimization budget: 5,000 updates versus 100 at the same five epochs.')
    for metric in ('ordering_accuracy','normal_mean_deg'):
        label,mult=METRICS[metric];d=x['paired'][f'1000 minus Pretrained/{metric}'];lo,hi=d['ci95']
        p(f"<b>{label}, adapted minus pretrained:</b> {mult*d['mean']:+.2f}; paired object-bootstrap 95% interval {mult*lo:+.2f} to {mult*hi:+.2f}. Intervals are exploratory, with 2,000 object resamples and no multiple-testing adjustment.")
    p('The fixed final checkpoint is reported regardless of validation or evaluation performance. The evaluation objects were inspected in earlier pilots, so this is not a new blind final test. One seed and one recipe do not establish the best achievable adaptation performance.','SmallRun')
    p('AI-generated experiment record and figures, not student-authored course-report prose.','SmallRun')
    story.append(PageBreak());title('Distributions and paired outcomes');pic('comparison-boxplots.png',450);pic('paired-scatter.png',450)
    p('Each point is an object. Boxplots show quartiles, median, Tukey whiskers and all outliers. AbsRel and depth-variation ratio use logarithmic axes. Scatterplots compare the same object before and after the 1,000-object adaptation.','SmallRun')
    story.append(PageBreak());title('Worst remaining surface-normal error');pic('worst-normal.png')
    case=json.loads((ROOT/'worst-case.json').read_text());p('Object: '+case['object_id'],'SmallRun')
    rows=[['Model','Depth AbsRel (%)','Ordering (%)','Normal error (deg)']]
    for name,r in case['models'].items():rows.append([name,f"{r['absrel']*100:.2f}",f"{r['ordering_accuracy']*100:.2f}",f"{r['normal_mean_deg']:.2f}"])
    table(rows,[120,120,120,120]);p('Selected by largest adapted mean normal error. This is a failure example, not a typical case. Depth colors share the reference p1-p99 range in rendering units. Normal error display clips at 90 degrees; numerical metrics remain unclipped. Foreground and valid normal stencils come from reference geometry only.','SmallRun')
    story.append(PageBreak());title('Transfer to real hand-drawn sketches');pic('human-comparison.png')
    rows=[['Input','Pretrained (%)','1000 objects (%)','Change (pp) / 95% CI']]
    for v,h in x['human'].items():
        lo,hi=h['object_bootstrap_ci95'];rows.append([v+' view(s)',f"{100*h['pretrained']:.2f}",f"{100*h['adapted1000']:.2f}",f"{100*h['difference']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"])
    table(rows,[70,105,105,200])
    p('OpenSketch: 105 paired concept drawings, 12 object designs, 13,917 eligible first-view landmark pairs. Score A with A alone and with A+B. Average drawings within object, then objects equally. Paired intervals resample the 12 objects, not correlated landmark pairs (10,000 draws). The same frozen protocol and source images are used before and after adaptation.')
    p('Labels use published 3D landmarks and two fitted cameras. Only pairs with agreeing orders and a depth gap of at least 1% of median valid landmark depth in both fits are scored. These are estimated sparse labels and can include occluded design points or construction lines. They are not measured dense visible-surface depth. Human and synthetic scores are therefore not directly comparable.','SmallRun')
    p('Source: <link href="https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html">OpenSketch landmark and camera documentation</link>. Assets, hashes, pair lists and outputs are saved under data/opensketch and runs/opensketch-adapted1000-v1.','SmallRun')
    story.append(PageBreak());title('Reproducibility and checks')
    p('The dataset manifest is immutable and object-disjoint. Additional training objects were selected from a seeded candidate order using reference geometry and download/QC checks, independent of model errors. Category selection and RGB-to-Canny sketch preprocessing match the earlier pilot. Prepared reserves and rejected candidates are retained as excluded rows.')
    p('Checkpoint: '+x['metadata']['selected_checkpoint'],'SmallRun')
    p(f"Training verification: 5,000 steps; five epochs; {x['metadata']['changed_depth_state_tensors']} changed depth-head state tensors; {x['metadata']['identical_frozen_state_tensors']} unchanged non-depth tensors. Periodic resumable checkpoints are written every 250 steps. A regression test verifies exact equivalence between interrupted/resumed and uninterrupted training on the deterministic fixture. W&B logs remain offline.")
    p('Synthetic metrics use reference foreground pixels in view A. Median depth scale is fitted from ground truth; no rotation, translation or affine-depth fit is performed. Normal error uses reference camera intrinsics and depth-derived normals on 5x5 reference-valid stencils, excluding silhouette and large reference-depth jumps. Degenerate predicted normals count as 180 degrees. Depth ordering uses the same deterministic foreground pairs with reference gaps exceeding 1% of visible object diagonal.')
    p('Both normal estimation and object-size normalization concern the visible reference surface. These scores do not measure complete meshes, unseen surfaces, or unaided metric scale. More data and more optimizer updates are coupled in this equal-epoch experiment; a separate equal-update experiment would be needed to isolate data diversity.')
    p('Reproduce: .venv/bin/python scripts/run_adaptation1000.py. Machine-readable comparison: runs/shape-adaptation-1000/comparison.json. Run state: runs/shape-adaptation-1000/job.json. Configuration: configs/shape-adaptation-1000.json.','SmallRun')
    path=Path('output/pdf/vggt-1000-object-adaptation-report.pdf')
    def footer(canvas,doc):canvas.setFont('Helvetica',8);canvas.setFillColor(colors.grey);canvas.drawString(42,25,'VGGT | 1000-object adaptation | exploratory');canvas.drawRightString(570,25,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=38,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer);print(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['figures','pdf']);a=p.parse_args();figures() if a.mode=='figures' else pdf()
