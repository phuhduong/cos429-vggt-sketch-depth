"""Build an explicitly partial or complete report from measured suite results only."""
import argparse
import json
from pathlib import Path
from datetime import datetime,timezone
from xml.sax.saxutils import escape

ROOT=Path('runs/geometry-suite')
FIG=ROOT/'figures'
MEASURES={'absrel':('Depth AbsRel (%)',100),'ordering_accuracy':('Depth-order accuracy (%)',100),
          'normal_mean_deg':('Normal error (degrees)',1),'depth_relief_ratio':('Depth variation / reference',1)}


def load(path):return json.loads(Path(path).read_text())
def arm_path(e):return ROOT/f"{e['id']}-{e['name']}"


def stats(values):
    import numpy as np
    a=np.asarray(values,dtype=float)
    return {k:float(f(a)) for k,f in [('mean',np.mean),('median',np.median),('min',np.min),('max',np.max)]} if len(a) else {}


def figures():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sketch_depth.manifests import load_version
    FIG.mkdir(parents=True,exist_ok=True)
    plan=load(ROOT/'plan.json');rows,_=load_version('data/datasets/shape-adaptation-1000-v1')
    ids={r['object_id'] for r in rows if r['split']=='test'}
    base=[r for r in load('runs/shape-audit-v1/results.json')['records'] if r['object_id'] in ids and r['input_mode'] in ('rgb','sketch')]
    diag=load(ROOT/'diagnostics/results.json')
    assert diag['complete'] and diag['objects']==len(ids)==210
    summary={'generated_at':datetime.now(timezone.utc).isoformat(),'plan':plan,'diagnostics':diag['groups'],
             'arms':{},'baseline':{},'complete':False}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def box(ax,values,labels,title):
        ax.boxplot(values,tick_labels=labels,showfliers=True,flierprops={'markersize':2,'alpha':.4})
        ax.set_title(title);ax.tick_params(axis='x',labelrotation=25);ax.grid(axis='y',alpha=.2)
    for head in ('depth','point'):
        fig,axs=plt.subplots(2,2,figsize=(11,8))
        for ax,(metric,(title,mult)) in zip(axs.ravel(),MEASURES.items()):
            vals=[];labels=[]
            for views in (1,2,3,4):
                for mode in ('rgb','sketch'):
                    selected=[r for r in base if r['head']==head and r['views']==views and r['input_mode']==mode]
                    a=[r[metric]*mult for r in selected if r.get(metric) is not None]
                    vals.append(a);labels.append(f'{mode} {views}')
                    key=f'{mode}/{head}/{views}view'
                    summary['baseline'].setdefault(key,{'failures':sum('error' in r for r in selected)})[metric]=stats(a)
            box(ax,vals,labels,title)
            if metric in ('absrel','depth_relief_ratio'):ax.set_yscale('log')
        fig.suptitle(f'E01-E02 | {head} head | same 210 objects, RGB vs sketch, 1-4 views')
        fig.tight_layout(rect=(0,0,1,.95));fig.savefig(FIG/f'baseline-{head}.png',dpi=175);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,mode in zip(axs,('rgb','sketch')):
        records=[r for r in diag['records'] if r['input_mode']==mode and r['views']==2]
        variants=['native','reference_intrinsics','reference_pose','reference_cameras']
        vals=[[r['metrics'][v]['median_pixel_error'] for r in records] for v in variants]
        box(ax,vals,['Predicted','Ref. intrinsics','Ref. pose','Ref. both'],f'{mode}: cross-view error (pixels)');ax.set_yscale('log')
    fig.tight_layout();fig.savefig(FIG/'camera-interventions.png',dpi=175);plt.close(fig)
    baseline_human=load('runs/opensketch-baseline-v1/results.json')
    for e in plan['experiments'][4:]:
        out=arm_path(e);result=out/'results.json';item={'status':'pending','out':str(out)}
        if result.exists():
            r=load(result);item.update(status='complete' if r['complete'] else 'partial',shape={},paired={},geometry={},reprojection={},human={})
            rng=np.random.default_rng(42)
            for head in ('depth','point'):
                for views in (1,2):
                    selected=[x for x in r['records'] if x['head']==head and x['views']==views]
                    prior={x['object_id']:x for x in base if x['head']==head and x['views']==views and x['input_mode']=='sketch'}
                    key=f'{head}/{views}view'
                    item['shape'][key]={'objects':len(selected),'failures':sum('error' in x for x in selected)}
                    for metric,(label,mult) in MEASURES.items():
                        item['shape'][key][metric]=stats([x[metric]*mult for x in selected if x.get(metric) is not None])
                        valid=[x for x in selected if x.get(metric) is not None and prior[x['object_id']].get(metric) is not None]
                        if valid:
                            delta=np.array([(x[metric]-prior[x['object_id']][metric])*mult for x in valid])
                            boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
                            item['paired'][key+'/'+metric]={'mean':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'valid_pairs':len(delta)}
            for head in ('depth','point'):
                for views in (1,2):
                    for protocol in ('median','known_distance'):
                        selected=[x for x in r['geometry'] if x['source']==head and x['views']==views and x['protocol']==protocol]
                        item['geometry'][f'{head}/{views}view/{protocol}']={'failures':sum('error' in x for x in selected),
                            **{m:stats([x[m] for x in selected if x.get(m) is not None]) for m in ('absrel','point_l2_render_units')}}
            for variant in ('native','reference_pose','reference_cameras','point_native','point_camera_same_view'):
                item['reprojection'][variant]=stats([x['metrics'][variant]['median_pixel_error'] for x in r['reprojection'] if 'error' not in x['metrics']])
            item['reprojection_failures']=sum('error' in x['metrics'] for x in r['reprojection'])
            item['camera']={metric:stats([z['metrics']['camera'][metric] for z in r['reprojection'] if 'error' not in z['metrics'] and z['metrics']['camera'].get(metric) is not None])
                            for metric in ('relative_rotation_error_deg','translation_direction_error_deg','mean_relative_focal_error')}
            human=Path('runs/opensketch-adapted1000-v1') if e['id']=='e06' else out/'human'
            if (human/'results.json').exists():
                h=load(human/'results.json');item['human_complete']=h['complete']
                assert (human/'protocol.json').read_bytes()==Path('runs/opensketch-baseline-v1/protocol.json').read_bytes()
                for key,a in h['groups'].items():
                    b=baseline_human['groups'][key];common=sorted(set(a['object_means'])&set(b['object_means']))
                    if common:
                        delta=np.array([a['object_means'][o]-b['object_means'][o] for o in common])*100
                        boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
                        item['human'][key]={'accuracy':a['object_macro_accuracy']*100,'change_pp':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'objects':len(common)}
            else:item['human_complete']=False
            item['checkpoint']=r['checkpoint']
            item['verification']=load(out/'weight-verification.json') if (out/'weight-verification.json').exists() else {'status':'not yet checked'}
            # Both heads and both view counts are shown, even when one head was frozen.
            fig,axs=plt.subplots(2,2,figsize=(11,8))
            for ax,(metric,(title,mult)) in zip(axs.ravel(),MEASURES.items()):
                values=[];labels=[]
                for head,views in [('depth',1),('depth',2),('point',1),('point',2)]:
                    for label,source in [('Base',base),('Tuned',r['records'])]:
                        values.append([x[metric]*mult for x in source if x['head']==head and x['views']==views and x['input_mode'] in ('sketch','adapted_sketch') and x.get(metric) is not None]);labels.append(f'{label} {head[0]}{views}')
                box(ax,values,labels,title)
                if metric in ('absrel','depth_relief_ratio'):ax.set_yscale('log')
            fig.suptitle(f"{e['id'].upper()} {e['name']} | paired object distributions; d=depth, p=point")
            fig.tight_layout(rect=(0,0,1,.95));fig.savefig(FIG/f"{e['id']}-boxes.png",dpi=175);plt.close(fig)
        if (out/'failure.json').exists():item['failure']=load(out/'failure.json')
        summary['arms'][e['id']]=item
    summary['complete']=all(x['status']=='complete' and x.get('human_complete') and x.get('verification',{}).get('status')=='passed' and not x.get('failure') for x in summary['arms'].values())
    (ROOT/'report-data.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Report figures ready; complete =',summary['complete'],flush=True)


def pdf(output=None):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak
    x=load(ROOT/'report-data.json');styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='SmallNote',parent=styles['BodyText'],fontSize=8,leading=11,spaceAfter=7))
    styles['BodyText'].fontSize=9;styles['BodyText'].leading=13;styles['BodyText'].spaceAfter=8
    story=[]
    def p(text,style='BodyText'):story.append(Paragraph(escape(str(text)),styles[style]))
    def title(text):p(text,'Heading1')
    def fig(path,width=504):
        from PIL import Image as PI
        with PI.open(path) as im:w,h=im.size
        story.append(Image(str(path),width=width,height=width*h/w));story.append(Spacer(1,8))
    def table(rows,widths=None):
        wrapped=[[Paragraph(escape(str(v)),styles['SmallNote']) for v in row] for row in rows]
        t=Table(wrapped,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3eff1')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.grey),('BOTTOMPADDING',(0,0),(-1,-1),4)]));story.append(t);story.append(Spacer(1,8))
    title('VGGT: ten geometry experiments')
    p('Completed suite' if x['complete'] else 'INTERIM REPORT - fine-tuning results remain pending','Heading2')
    p('AI-generated experimental record. Exploratory analysis; not student-authored course submission text. Generated '+x['generated_at'],'SmallNote')
    g=x['diagnostics'];rgb=g['rgb/2view'];sk=g['sketch/2view']
    p(f"The concrete baseline failure is cross-view geometry: two-view sketch inputs average {sk['native']['median_pixel_error']['mean']:.2f} pixels of per-object median reprojection error, versus {rgb['native']['median_pixel_error']['mean']:.2f} for RGB. Substituting reference camera intrinsics and relative pose reduces sketch error to {sk['reference_cameras']['median_pixel_error']['mean']:.2f} pixels. This intervention implicates camera estimation as a major contributor, alongside remaining shape error.")
    p('These are 518-pixel model-coordinate errors averaged equally over 210 objects, not pooled pixel errors. Reference cameras and scale are diagnostic oracles. Improvements under this intervention do not demonstrate that learned adaptation has worked.')
    rows=[['ID','Condition','Status']]
    for e in x['plan']['experiments']:
        status='Measured (pretrained)' if e['kind']=='diagnostic' else x['arms'][e['id']]['status']
        if e['kind']!='diagnostic' and x['arms'][e['id']].get('failure'):status='Failed; see run log'
        rows.append([e['id'].upper(),e['name'].replace('_',' '),status])
    table(rows,[40,290,174])
    p('Six adaptation conditions: depth on 500 and 1,000 objects; point on 500; joint on 500; camera-only on 500 with paired views; joint on 500 with a depth/point consistency loss. All start from pretrained weights and use five epochs, LR 1e-5, batch one, seed 20261207, fixed last checkpoint. The backbone stays frozen.')
    p('Plan version 2 replaces the initially proposed mixed-view joint condition with camera-only adaptation after inspecting the camera diagnostic, before launching any new 500-object run. The original plan is preserved. The existing 1,000-object run is reused, not restarted.','SmallNote')
    story.append(PageBreak());title('E01-E02 | appearance and view count')
    fig(FIG/'baseline-depth.png')
    p('Box: interquartile range; center: median; whiskers: 1.5 IQR; dots: outlying objects. Log axes are explicitly labeled by tick scale. All eight conditions use the same 210 objects and nested source views. Each object contributes one first-view score. Normal error uses reference intrinsics for the depth head, so it isolates surface shape from camera estimation.')
    table([['Condition','AbsRel mean / min / max (%)','Order accuracy (%)','Normal error (deg)']]+[[f'{mode}, {v} view',
           ' / '.join(f"{x['baseline'][f'{mode}/depth/{v}view']['absrel'][s]:.2f}" for s in ('mean','min','max')),
           f"{x['baseline'][f'{mode}/depth/{v}view']['ordering_accuracy']['mean']:.2f}",
           f"{x['baseline'][f'{mode}/depth/{v}view']['normal_mean_deg']['mean']:.2f}"] for mode in ('rgb','sketch') for v in (1,4)],[95,175,120,114])
    story.append(PageBreak());title('E02-E04 | independent point geometry');fig(FIG/'baseline-point.png')
    p('Point-head shape is evaluated from its independently predicted XYZ coordinates. Positive first-camera Z is used for ordering; normals are computed from the point map. Agreement with the depth head is not assumed. These are visible-surface diagnostics, not complete meshes or unseen-shape evaluation.')
    table([['Input / views','Point-camera self projection (px)','Native cross-view point error (px)']]+[[key,
           f"{val['point_camera_same_view']['median_pixel_error']['mean']:.2f}",f"{val['point_native']['median_pixel_error']['mean']:.2f}"] for key,val in g.items()],[120,192,192])
    p('Same-view depth unprojection followed by projection with the same camera is an identity; it is never counted as evidence of reconstruction quality. Point-camera self projection is informative because XYZ and cameras are independently predicted.')
    story.append(PageBreak());title('E03 | camera interventions');fig(FIG/'camera-interventions.png')
    table([['Input / views','Native','Ref. intrinsics','Ref. pose','Ref. both']]+[[key]+[f"{val[v]['median_pixel_error']['mean']:.2f}" for v in ('native','reference_intrinsics','reference_pose','reference_cameras')] for key,val in g.items()],[120,80,105,95,104])
    p('Source A is projected into target B. Ground-truth geometry alone selects shared visible surfaces: inside B foreground with projected reference Z within 2% of observed B depth. Behind-camera or invalid predictions receive one image-diagonal penalty; finite out-of-frame errors remain uncapped. They are not discarded because they look bad.')
    p('The intervention changes intrinsics, relative pose, or both while holding predicted depth fixed. A reference foreground-median depth scale puts reference translations in compatible units. That scale cancels for native predictions. Effects are coupled, so columns are not an additive error decomposition; correcting only intrinsics can worsen an otherwise compensating prediction.')
    p('Depth and point heads cannot repair camera parameters when the camera head and backbone are frozen. E09 targets cameras directly; dense-head arms target the residual shape and consistency failures. With camera-only adaptation, raw depth/point predictions should remain unchanged, even if native projections improve.')
    cases=load(ROOT/'diagnostics/overlay-cases.json')
    for case in cases:
        if case['role'] not in ('worst','largest_reference_camera_gain'):continue
        story.append(PageBreak());title(f"Worst native projection | {case['input_mode']}" if case['role']=='worst' else 'Largest benefit from reference cameras')
        fig(ROOT/'diagnostics/overlays'/f"{case['input_mode']}-{case['views']}view-{case['object_id']}.png",width=490)
        p('Green: reference target positions. Red: predicted source geometry projected into the original target RGB image. Lines connect corresponding points. Same 120 reference-selected correspondences across panels. Off-image and invalid predictions remain in scores even when not visible. '+('Selected by largest per-object median native cross-view error.' if case['role']=='worst' else 'Selected by the largest decrease in median error when reference cameras replace predicted cameras; an explanatory best-intervention case, not a typical example.'),'SmallNote')
    for e in x['plan']['experiments'][4:]:
        a=x['arms'][e['id']]
        if a['status'] not in ('complete','partial'):continue
        story.append(PageBreak());title(f"{e['id'].upper()} | {e['name']}");fig(FIG/f"{e['id']}-boxes.png")
        table([['Head / views','AbsRel mean / min / max (%)','Order accuracy (%)','Normal error (deg)']]+[[key,
             ' / '.join(f"{v.get('absrel',{}).get(s,float('nan')):.2f}" for s in ('mean','min','max')),
             f"{v.get('ordering_accuracy',{}).get('mean',float('nan')):.2f}",f"{v.get('normal_mean_deg',{}).get('mean',float('nan')):.2f}"] for key,v in a['shape'].items()],[95,175,120,114])
        failures=sum(v['failures'] for v in a['shape'].values())
        p(f"Shape failures: {failures}; reprojection failures: {a['reprojection_failures']}. If nonzero, displayed summaries are valid-only diagnostics, not an overall successful score. Paired changes and 95% object-bootstrap intervals for every metric are in report-data.json.",'SmallNote')
        story.append(PageBreak());title(f"{e['id'].upper()} | paired changes and calibration")
        table([['Head / views','Order change (pp), 95% CI','Normal change (deg), 95% CI']]+[[key]+[
             (lambda z:f"{z['mean']:+.2f} [{z['ci95'][0]:+.2f}, {z['ci95'][1]:+.2f}]")(a['paired'][key+'/'+metric]) if key+'/'+metric in a['paired'] else 'Unavailable'
             for metric in ('ordering_accuracy','normal_mean_deg')] for key in a['shape']],[100,202,202])
        table([['Head / views / scale','Depth AbsRel (%)','Point error (render units)']]+[[key,f"{v['absrel'].get('mean',float('nan'))*100:.2f}",f"{v['point_l2_render_units'].get('mean',float('nan')):.4f}"] for key,v in a['geometry'].items()],[210,140,154])
        p('Median: reference foreground Z scale. Known distance: a single distance between two reference-selected points; those anchors are excluded from scoring. These are rendering units, not verified real-world meters. Neither protocol demonstrates unaided metric scale recovery.','SmallNote')
        table([['Projection variant','Mean object median (px)','Min / max object median (px)']]+[[key,f"{v.get('mean',float('nan')):.2f}",f"{v.get('min',float('nan')):.2f} / {v.get('max',float('nan')):.2f}"] for key,v in a['reprojection'].items()],[200,140,164])
        if a.get('camera'):
            table([['Camera quantity','Mean','Median']]+[[key.replace('_',' '),f"{v.get('mean',float('nan')):.3f}",f"{v.get('median',float('nan')):.3f}"] for key,v in a['camera'].items()],[304,100,100])
        shown_overlay=False
        for overlay in sorted((Path(a['out'])/'overlays').glob('*.png'))[:1]:
            # Explicitly use the highest-ranked case, not lexicographic object order.
            rr=load(Path(a['out'])/'results.json');worst=rr['worst_reprojection'][0]
            overlay=Path(a['out'])/'overlays'/f"adapted_sketch-2view-{worst['object_id']}.png"
            story.append(PageBreak());title(f"{e['id'].upper()} | worst cross-view projection");fig(overlay,width=440);shown_overlay=True
            p('Selected by native per-object median reprojection error. Three worst cases are saved per arm. Reference correspondences and image conventions match the baseline diagnostics.','SmallNote')
        if a.get('human'):
            if not shown_overlay:story.append(PageBreak())
            p('Human-drawing transfer (OpenSketch)','Heading2')
            table([['Head / views','Accuracy (%)','Change (pp), 95% CI']]+[[key,f"{v['accuracy']:.2f}",f"{v['change_pp']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"] for key,v in a['human'].items()],[125,120,259])
    story.append(PageBreak());title('Protocol, provenance and limitations')
    p('Training objects are disjoint from 20 validation and 210 test objects. The 500-object set is nested within the 1,000-object set. All previously inspected test objects remain exploratory. Model outputs were not used to select additional training objects; public geometry/QC and seeded ordering determine inclusion. G-Objaverse Daily-Used categories and synthetic RGB-derived Canny sketches limit generalization to actual human drawings.')
    p('Five epochs mean 2,500 updates for 500 objects and 5,000 for 1,000 objects. This compares practical budgets, not data diversity at equal updates. Single seed; no multiple-testing correction. All final checkpoints are selected by fixed training budget, regardless of evaluation outcome. Validation is logged but does not select the reported checkpoint.')
    p('E10 adds the mean foreground distance between point-head XYZ and depth unprojected with reference intrinsics, in the same normalized first-camera frame (weight 1). Only training uses these labels. E09 uses the upstream camera loss with reference relative extrinsics normalized by the same scene scale as depth and points; translation, rotation and focal terms are logged separately.')
    p('OpenSketch: 105 drawing pairs from 12 object designs. Score first-view landmarks with one or two input drawings. Average artists within design, then designs equally; intervals resample designs. Sparse camera-fit labels can include occluded or construction landmarks and are not exact dense depth. Synthetic and human percentages should not be compared as the same task.')
    p('Scale alignment uses reference information. Geometry errors are not meters. Ordering pairs and normal stencils are selected from reference geometry only. Point-head and depth-head scales are evaluated independently where specified. Incorrect, degenerate or missing predictions are recorded; failures must accompany valid-only summaries.')
    p('Symmetric objects and drawings with missing texture can admit ambiguous poses. Reference-camera interventions identify an error source under the labeled correspondence convention; they do not prove that every labeled pose is recoverable from the sketch inputs.')
    p('Pinned model: facebook/VGGT-1B; source commit a288dd0f14786c93483e45524328726ab7b1b4ce. W&B logs are offline. Each training run records selected parameter names, dataset and asset hashes, configuration, source-file hashes, timestamps and resumable optimizer state. Per-arm checks verify expected update counts and that frozen model tensors remain unchanged.','SmallNote')
    p('Reproduce / resume: .venv/bin/python -m scripts.run_geometry_suite. Machine-readable results: runs/geometry-suite/report-data.json. Frozen plans: plan-v1.json and plan.json. Progress: runs/geometry-suite/job.json. Source imagery: public G-Objaverse; human annotations: https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html.','SmallNote')
    name='vggt-ten-experiment-report.pdf' if x['complete'] else 'vggt-geometry-diagnostics-interim.pdf'
    path=Path(output) if output else Path('output/pdf')/name;path.parent.mkdir(parents=True,exist_ok=True)
    def footer(c,doc):
        c.setFont('Helvetica',8);c.setFillColor(colors.grey);c.drawString(44,23,'VGGT | exploratory geometry suite | '+('complete' if x['complete'] else 'interim'));c.drawRightString(568,23,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=38,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer)
    print(path,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['figures','pdf']);args=ap.parse_args()
    figures() if args.mode=='figures' else pdf()
