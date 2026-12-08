"""Figures and PDF for the shape audit. Run figures with project Python, pdf with reportlab runtime."""
import argparse
import json
from pathlib import Path

ROOT=Path('runs/shape-audit-v1')
FIG=ROOT/'figures'


def figures():
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/matplotlib').resolve()))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sketch_depth.geometry import camera,unproject
    from sketch_depth.shape_metrics import prepare_reference,surface_normals
    from PIL import Image
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    FIG.mkdir(exist_ok=True)
    result=json.loads((ROOT/'results.json').read_text());rows=result['records']
    metrics=[('ordering_accuracy','Depth-order accuracy (%)',100),('normal_mean_deg','Mean normal error (degrees)',1),
             ('mae_over_visible_diagonal','Depth MAE / visible object diagonal (%)',100),
             ('depth_relief_ratio','Predicted / reference depth variation',1)]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,(metric,title,mult) in zip(axs.ravel(),metrics):
        for mode,offset,color in [('rgb',-.17,'#16788C'),('sketch',.17,'#C06437')]:
            values=[[r[metric]*mult for r in rows if r['input_mode']==mode and r['head']=='depth' and r['views']==v] for v in range(1,5)]
            bp=ax.boxplot(values,positions=np.arange(1,5)+offset,widths=.29,patch_artist=True,
                showfliers=True,flierprops={'markersize':2,'alpha':.4},medianprops={'color':'black'})
            for box in bp['boxes']:box.set(facecolor=color,alpha=.6)
            ax.plot([],[],color=color,lw=6,label=mode.upper() if mode=='rgb' else 'Synthetic sketch')
        ax.set_title(title,fontsize=11);ax.set_xlabel('Input views');ax.set_ylabel(title)
        ax.set_xticks([1,2,3,4],['1','2','3','4']);ax.grid(axis='y',alpha=.15)
        if metric=='ordering_accuracy':ax.axhline(50,color='gray',ls='--',lw=1,label='Random ordering expectation');ax.set_ylim(0,102)
        if metric=='mae_over_visible_diagonal':ax.set_yscale('log')
        if metric=='depth_relief_ratio':ax.axhline(1,color='gray',ls='--',lw=1);ax.set_yscale('log')
    axs[0,0].legend(fontsize=8,loc='lower right')
    fig.suptitle('Visible shape: 250 matched objects, pretrained VGGT depth head',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(FIG/'shape-boxplots.png',dpi=180);plt.close(fig)
    # Cases selected reproducibly from metrics, without exclusion of hard predictions.
    candidates=[r for r in rows if r['input_mode']=='sketch' and r['head']=='depth' and r['views']==1]
    selected=[('worst-ordering',min(candidates,key=lambda r:r['ordering_accuracy'])),
              ('low-depth-error-high-normal-error',max([r for r in candidates if r['absrel']<.03],key=lambda r:r['normal_mean_deg']))]
    case_info=[]
    for name,r in selected:
        oid=r['object_id'];base=Path('runs/mps-pilot250-v1')
        with np.load(base/'sketch/outputs'/f'{oid}_1view.npz') as z:
            sketch=z['input_image'].transpose(1,2,0);gt=z['reference_depth'];mask=z['mask'];sd=z['predicted_depth']*r['scale']
        rgbrow=next(q for q in rows if q['object_id']==oid and q['input_mode']=='rgb' and q['views']==1 and q['head']=='depth')
        with np.load(base/'rgb/outputs'/f'{oid}_1view.npz') as z:rgb=z['input_image'].transpose(1,2,0);rd=z['predicted_depth']*rgbrow['scale']
        index=json.loads(Path(f'data/index/{oid}.json').read_text());rec=index['views']['00000']
        with Image.open(Path('data')/rec['rgb']) as im:w,h=im.size
        k,_=camera(Path('data')/rec['camera'],h,w);k[0]*=518/w;k[1]*=518/h;k[0,2]+=(518/w-1)/2;k[1,2]+=(518/h-1)/2
        ref=prepare_reference(gt,mask,k,oid);n,v=surface_normals(unproject(sd,k))
        angles=np.degrees(np.arccos(np.clip(np.sum(n*ref['normals'],axis=-1),-1,1)))
        yy,xx=np.where(mask);crop=np.s_[max(0,yy.min()-15):min(518,yy.max()+16),max(0,xx.min()-15):min(518,xx.max()+16)]
        lo,hi=np.percentile(gt[mask],[1,99]);fig,axs=plt.subplots(2,3,figsize=(10,6.5))
        axs[0,0].imshow(rgb[crop]);axs[0,0].set_title('RGB input')
        axs[0,1].imshow(sketch[crop]);axs[0,1].set_title('Synthetic sketch input')
        for ax,depth,title in [(axs[0,2],gt,'Reference depth'),(axs[1,0],rd,'RGB predicted depth'),(axs[1,1],sd,'Sketch predicted depth')]:
            im=ax.imshow(np.ma.masked_where(~mask,depth)[crop],vmin=lo,vmax=hi,cmap='viridis');ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
        im=axs[1,2].imshow(np.ma.masked_where(~ref['normal_mask'],angles)[crop],vmin=0,vmax=90,cmap='magma');axs[1,2].set_title('Normal error (degrees)');fig.colorbar(im,ax=axs[1,2],fraction=.04,pad=.02)
        for ax in axs.ravel():
            ax.axis('off');ax.title.set_fontsize(10)
        fig.suptitle(f"{name.replace('-',' ').capitalize()}\nSketch AbsRel {100*r['absrel']:.2f}% | ordering {100*r['ordering_accuracy']:.1f}% | normal error {r['normal_mean_deg']:.1f} deg",fontsize=12)
        fig.tight_layout(rect=(0,0,1,.91));fig.savefig(FIG/f'{name}.png',dpi=180);plt.close(fig)
        case_info.append({'selection':name,'object_id':oid,'metrics':r,'rgb_metrics':rgbrow,'display_note':'Depth colors share reference p1-p99 range, in rendering units. Normal display clips at 90 degrees; metrics remain unclipped.'})
    (ROOT/'cases.json').write_text(json.dumps(case_info,indent=2))
    human=Path('runs/opensketch-baseline-v1/results.json')
    if human.exists() and json.loads(human.read_text())['complete']:
        human_figures(plt,np)
    adaptation=Path('runs/shape-adaptation/results.json')
    if adaptation.exists():
        a=json.loads(adaptation.read_text());before={r['object_id']:r for r in rows if r['input_mode']=='sketch' and r['views']==1 and r['head']=='depth'}
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,metric,label,mult in [(axs[0],'ordering_accuracy','Depth-order accuracy (%)',100),(axs[1],'normal_mean_deg','Mean normal error (degrees)',1)]:
            x=np.array([before[r['object_id']][metric] for r in a['records']])*mult;y=np.array([r[metric] for r in a['records']])*mult
            ax.scatter(x,y,s=12,alpha=.5,color='#16788C');lo=min(x.min(),y.min());hi=max(x.max(),y.max());ax.plot([lo,hi],[lo,hi],ls='--',color='gray')
            ax.set_xlabel('Pretrained '+label.lower());ax.set_ylabel('Adapted '+label.lower());ax.set_title('Above diagonal is better' if metric=='ordering_accuracy' else 'Below diagonal is better',fontsize=10)
        fig.suptitle('Fixed five-epoch adaptation: 210 separate evaluation objects');fig.tight_layout(rect=(0,0,1,.92));fig.savefig(FIG/'adaptation-comparison.png',dpi=180);plt.close(fig)


def human_figures(plt,np):
    from sketch_depth.opensketch import image_input,sample_landmarks
    root=Path('runs/opensketch-baseline-v1');result=json.loads((root/'results.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text());idx={r['sample_id']:r for r in protocol['samples']}
    objects=sorted(result['groups']['depth/1view']['object_means'])
    fig,ax=plt.subplots(figsize=(10,4.5));x=np.arange(len(objects))
    for views,offset,color in [(1,-.17,'#16788C'),(2,.17,'#C06437')]:
        values=[100*result['groups'][f'depth/{views}view']['object_means'][o] for o in objects]
        ax.bar(x+offset,values,.32,color=color,label=f'{views} view'+('s' if views==2 else ''))
    ax.axhline(50,color='gray',ls='--',label='Random ordering expectation');ax.set_ylim(0,100)
    ax.set_xticks(x,[o.replace('_',' ') for o in objects],rotation=35,ha='right');ax.set_xlabel('Object design');ax.set_ylabel('Landmark depth-order accuracy (%)')
    ax.legend(loc='lower right',fontsize=8);ax.set_title('Human concept sketches: 105 drawing pairs, 12 object designs')
    fig.tight_layout();fig.savefig(FIG/'human-ordering.png',dpi=180);plt.close(fig)
    candidates=[r for r in result['records'] if r['head']=='depth' and r['views']==1]
    cases=[]
    for rank,r in enumerate(sorted(candidates,key=lambda r:r['ordering_accuracy'])[:2]):
        row=idx[r['sample_id']];p=row['landmarks'];xy=np.asarray(p['xy']);xy=(xy+.5)*518/p['width']-.5
        with np.load(root/'outputs'/f"{row['sample_id']}_1view.npz") as z:d1=z['depth'];im=z['input_image'].transpose(1,2,0)
        with np.load(root/'outputs'/f"{row['sample_id']}_2view.npz") as z:d2=z['depth']
        z1=sample_landmarks(d1,p);z2=sample_landmarks(d2,p)
        d1=d1/np.median(z1);d2=d2/np.median(z2)
        lo,hi=np.percentile(np.r_[z1/np.median(z1),z2/np.median(z2)],[5,95])
        fig,axs=plt.subplots(1,3,figsize=(11,4));axs[0].imshow(im);axs[0].set_title('Drawing A + annotated landmarks')
        axs[0].scatter(xy[:,0],xy[:,1],s=30,facecolors='none',edgecolors='#C06437')
        for j,(xx,yy) in enumerate(xy):axs[0].text(xx+3,yy,str(j),fontsize=6,color='#16788C')
        second=next(q for q in result['records'] if q['sample_id']==r['sample_id'] and q['views']==2 and q['head']=='depth')
        for ax,depth,label in [(axs[1],d1,f"A only: {r['ordering_accuracy']*100:.1f}% correct"),(axs[2],d2,f"A + B: {second['ordering_accuracy']*100:.1f}% correct")]:
            plot=ax.imshow(depth,cmap='viridis',vmin=lo,vmax=hi);ax.scatter(xy[:,0],xy[:,1],s=7,c='white');ax.set_title(label);fig.colorbar(plot,ax=ax,fraction=.04,pad=.02)
        for ax in axs:ax.axis('off')
        fig.suptitle(r['sample_id'].replace('_',' '));fig.tight_layout(rect=(0,0,1,.92));fig.savefig(FIG/f'human-worst-{rank+1}.png',dpi=180);plt.close(fig)
        cases.append({'sample_id':r['sample_id'],'one_view':r,'two_view':second,'display_note':'Depths divided by each prediction landmark median for visualization only; colors clipped to pooled landmark p5-p95. No dense reference available.'})
    (ROOT/'human-cases.json').write_text(json.dumps(cases,indent=2))


def pdf():
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak,Table,TableStyle
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from PIL import Image as PILImage
    result=json.loads((ROOT/'results.json').read_text());g=result['groups'];story=[]
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='BodyAudit',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=9,textColor=colors.HexColor('#24383D')))
    styles.add(ParagraphStyle(name='SmallAudit',fontSize=8,leading=11,spaceAfter=6,textColor=colors.HexColor('#46585C')))
    def p(text,style='BodyAudit'):story.append(Paragraph(text,styles[style]))
    def title(text):p(text,'Heading1')
    def pic(name,width=480):
        path=FIG/name
        with PILImage.open(path) as im:w,h=im.size
        story.append(Image(str(path),width=width,height=width*h/w));story.append(Spacer(1,9))
    def table(rows,widths):
        t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DFEBEB')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('LEADING',(0,0),(-1,-1),11),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.5,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP')]))
        story.append(t);story.append(Spacer(1,12))
    title('VGGT sketch geometry: a stronger test')
    p('Follow-up experiment record | 7 December 2026','SmallAudit')
    p('<b>There is a measurable shape deficit on sketches.</b> Low camera-distance-relative depth error concealed larger differences in depth ordering, surface orientation and depth variation. The small adaptation experiment below tests whether a simple depth-head update can close that gap.')
    rows=[['Input / views','Depth order\ncorrect (%)','Normal error\n(degrees)','Depth variation\nratio']]
    for mode in ('rgb','sketch'):
        for v in (1,4):
            q=g[f'{mode}/depth/{v}view'];rows.append([f'{mode.upper() if mode=="rgb" else "Sketch"} / {v}',f"{q['ordering_accuracy']['mean']*100:.1f}",f"{q['normal_mean_deg']['mean']:.1f}",f"{q['depth_relief_ratio']['mean']:.2f}"])
    table(rows,[120,115,115,130])
    p('Depth variation ratio = predicted foreground p95-p5 depth range divided by the reference range after median scale alignment. One means matching variation; less than one means reduced variation. The single-sketch mean is 0.70 and median is 0.58. Correct ordering does not require metric scale.')
    p('The one-view sketch-RGB gap is 16.7 percentage points in ordering accuracy (paired object-bootstrap 95% interval: 14.2-19.0 points) and 12.9 degrees in normal error (11.4-14.5 degrees). Intervals describe this selected pilot and are exploratory; they do not establish population-wide performance.')
    p('VGGT still extracts useful geometry: single-sketch surface-normal error beats the flat-plane baseline on 186 of 250 objects. The deficit concerns reliability and detail, not a complete failure to understand sketches. Missing sketch cues and uncertainty in reference labels mean the entire observed gap is not necessarily recoverable by training.')
    if Path('runs/shape-adaptation/results.json').exists():
        quick=json.loads(Path('runs/shape-adaptation/results.json').read_text())['groups']
        pre=quick['sketch/depth/1view'];post=quick['adapted_sketch/depth/1view']
        p(f"<b>Adaptation pilot:</b> five depth-head-only epochs on 20 training objects changed ordering from {100*pre['ordering_accuracy']['mean']:.2f}% to {100*post['ordering_accuracy']['mean']:.2f}% and normal error from {pre['normal_mean_deg']['mean']:.2f} to {post['normal_mean_deg']['mean']:.2f} degrees on 210 separate evaluation objects. See the adaptation page for paired uncertainty and limitations.")
        p('<b>This training recipe did not help:</b> ordering was essentially unchanged and surface-normal error worsened. This short, single-seed test does not determine whether a different adaptation method or training budget could improve geometry.')
    p('<b>Why the first metric understated the issue:</b> a ground-truth-median flat plane gets 6.58% AbsRel, despite having no relief. It scores 0% ordering here because ties count as wrong, and 37.8 degrees normal error. Random non-tied ordering has a 50% expectation. These are different baselines.')
    p('Scope: 250 G-Objaverse objects; all eight RGB/sketch x 1-4-view conditions; 2,000 saved inferences; both depth and point outputs re-scored. The main figures use the depth head. Reference A alone is scored. Human sketches are evaluated separately; see following pages.','SmallAudit')
    p('AI-generated experiment record and figures. Intended as supporting analysis, not student-authored course-report prose.','SmallAudit')
    story.append(PageBreak());title('Distributions across all 250 objects');pic('shape-boxplots.png')
    p('Boxes: Q1-Q3; center line: median; Tukey whiskers: 1.5 IQR; all outliers shown. Normalized MAE and depth-variation ratio use logarithmic axes. Each observation is one object, not one pixel. MAE is divided by the visible reference surface bounding-box diagonal, not the whole mesh diameter.','SmallAudit')
    p('Additional views improve ordering, but surface-normal errors remain substantially larger for sketch inputs. A plausible target is preserving local surface orientation and foreground depth variation, rather than only reducing camera-distance-relative error.')
    story.append(PageBreak());title('A small average error can hide a shape failure');pic('low-depth-error-high-normal-error.png')
    case=next(r for r in json.loads((ROOT/'cases.json').read_text()) if r['selection']=='low-depth-error-high-normal-error')
    p(f"Object: {case['object_id']}. Selected as the largest sketch normal error among one-view cases with AbsRel below 3%. This is a diagnostic counterexample, not a typical case.",'SmallAudit')
    p(case['display_note'],'SmallAudit')
    pic('worst-ordering.png',width=390)
    p('Second example: worst one-view sketch depth ordering. Examples are selected by predeclared metric rules; numerical errors are not clipped.','SmallAudit')
    human=Path('runs/opensketch-baseline-v1/results.json')
    if human.exists() and json.loads(human.read_text())['complete']:
        h=json.loads(human.read_text());proto=json.loads(Path('runs/opensketch-baseline-v1/protocol.json').read_text())
        story.append(PageBreak());title('Real hand-drawn sketches: OpenSketch')
        a=h['groups']['depth/1view']['object_macro_accuracy'];b=h['groups']['depth/2view']['object_macro_accuracy']
        p(f'<b>Depth-order accuracy: {100*a:.1f}% with one sketch; {100*b:.1f}% with two sketches.</b> These are equal-object averages over {len(proto["samples"])} paired drawings from {proto["objects"]} object designs. Each object first averages its artists. All first-view drawings with usable paired inputs and reference labels are included; {len(proto["exclusions"])} first-view candidates were excluded before inference.')
        pic('human-ordering.png')
        human_analysis=Path('runs/opensketch-baseline-v1/analysis.json')
        if human_analysis.exists():
            ha=json.loads(human_analysis.read_text());delta=ha['summary']['depth'];ci=delta['paired_object_bootstrap_95ci']
            p(f"The two-view change is {100*delta['two_minus_one']:+.2f} percentage points; its paired 12-object bootstrap interval is {100*ci[0]:+.2f} to {100*ci[1]:+.2f} points. There is no clear average benefit from a second human drawing in this sample. Shifting annotation x/y by +/-1 original pixel changes the overall scores by less than 0.2 percentage points.",'SmallAudit')
        p('Reference labels use the annotated 3D landmarks and both published camera fits. A pair is scored only when both fits agree on its order and each depth gap is at least 1% of that fit\'s median valid landmark depth. Predictions are sampled bilinearly at annotated coordinates; ties and invalid values count as wrong. The same A landmarks are scored with A and A+B.')
        p('<b>Limits:</b> these are sparse, camera-fit-derived labels, not measured dense depth. Construction lines and landmarks on occluded parts may differ from a visible-surface depth-map interpretation. Human-drawing ordering scores therefore test agreement with annotated design geometry; they cannot establish full surface reconstruction accuracy. There is no matched RGB comparison for this benchmark.','SmallAudit')
        p('Sources: <link href="https://repo-sam.inria.fr/d3/OpenSketch/Data/sketches/downloads.html">OpenSketch drawing archives</link>; <link href="https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html">landmarks and camera-fit documentation</link>. Download URLs and SHA-256 hashes are saved in data/opensketch/downloads.json.','SmallAudit')
        story.append(PageBreak());title('Hand-drawn failure examples');pic('human-worst-1.png');pic('human-worst-2.png')
        p('Two lowest-scoring one-view drawings. Circles on the input mark published 2D landmarks. Depth images are predicted outputs, not reference depth. Each prediction is divided by its landmark-depth median for display, with shared colors clipped to pooled landmark p5-p95. Ordering scores do not use this display normalization.','SmallAudit')
    adaptation=Path('runs/shape-adaptation/results.json')
    if adaptation.exists():
        a=json.loads(adaptation.read_text());story.append(PageBreak());title('Small adaptation experiment')
        p('Fixed budget: 20 training objects, 20 validation objects, 210 separate evaluation objects. Five epochs, depth head only, single-view synthetic sketches, learning rate 1e-5. The final checkpoint is evaluated regardless of validation performance. No hyperparameter search. The objects were already used in the earlier baseline pilot, so this is exploratory, not a blind final test.')
        before=a['groups']['sketch/depth/1view'];after=a['groups']['adapted_sketch/depth/1view']
        rows=[['Metric (210 evaluation objects)','Pretrained','Adapted']]
        for key,label,mult in [('absrel','AbsRel (%)',100),('ordering_accuracy','Depth-order accuracy (%)',100),('normal_mean_deg','Normal error (degrees)',1),('depth_relief_ratio','Depth variation ratio',1)]:
            rows.append([label,f"{before[key]['mean']*mult:.2f}",f"{after[key]['mean']*mult:.2f}"])
        table(rows,[270,105,105])
        if (FIG/'adaptation-comparison.png').exists():pic('adaptation-comparison.png')
        order=a['paired']['ordering_accuracy'];normal=a['paired']['normal_mean_deg']
        oi=order['object_bootstrap_95ci'];ni=normal['object_bootstrap_95ci']
        p(f"Paired adapted-minus-pretrained changes: ordering {100*order['adapted_minus_pretrained']:+.2f} percentage points (95% object-bootstrap interval {100*oi[0]:+.2f} to {100*oi[1]:+.2f}); normal error {normal['adapted_minus_pretrained']:+.2f} degrees ({ni[0]:+.2f} to {ni[1]:+.2f}). These are exploratory intervals for one seed and one training budget.",'SmallAudit')
        p('Training run: '+a['training_run'],'SmallAudit')
        p('32,654,562 trainable parameters. Checkpoint verification found 62 changed depth-head state tensors and 1,735 identical non-depth state tensors. W&B tracking was offline; no account credentials or cloud GPU were required.','SmallAudit')
        p('A decrease in depth error alone is not sufficient evidence of better geometry. Compare ordering, normal orientation and depth variation together. This one seed and short training budget cannot establish whether further adaptation will succeed or fail.')
    story.append(PageBreak());title('Protocol, checks and interpretation')
    for key in ['reference','scale','object_size','depth_relief','normals','ordering','statistics']:
        p(f'<b>{key.replace("_"," ").capitalize()}:</b> {result["protocol"][key]}')
    p('Normal reference comes from finite differences of resized reference depth, not original mesh normals. The 5x5 reference stencil must lie entirely on foreground, and its depth range must be no more than 5% of visible object diagonal. These filters use only reference geometry. Depth-head normals use reference camera intrinsics to isolate shape; this is an oracle-camera diagnostic. Predicted degenerate normals are penalized at 180 degrees.')
    p('Scientific checks: global scale invariance; exact shape; flat and inverted depth; deterministic reference-only pairs; degenerate predicted normals; camera direction agrees with published OpenSketch view matrices; pixel-center resize mapping. Reference masks and depths match across all saved input conditions.')
    p('<b>Decision:</b> the project has a specific failure to target: missing or distorted depth variation and surface orientation from sketch inputs. A successful model must improve those measures on objects it did not train on and transfer to human drawings. The baseline alone does not demonstrate this improvement. Preserve a new, untouched final evaluation set for any subsequent claim.')
    p('Machine-readable records: runs/shape-audit-v1/results.json and per-object-shape.csv; runs/opensketch-baseline-v1/protocol.json and results.json. Reproduction commands are in docs/shape-audit.md.','SmallAudit')
    path=Path('output/pdf/vggt-shape-audit-report.pdf')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.grey);canvas.drawString(42,25,'VGGT sketch geometry | exploratory experiment record');canvas.drawRightString(570,25,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=38,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
    print(path)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['figures','pdf']);args=ap.parse_args()
    figures() if args.mode=='figures' else pdf()
