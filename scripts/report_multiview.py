# AI-generated statistics, scientific figures and PDF from saved benchmark outputs.
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT=Path(__file__).resolve().parents[1]
MODES=('rgb','sketch')
COUNTS=(1,2,3,4)


def load(run,partial=False):
    meta=json.loads((run/'benchmark.json').read_text())
    if not partial and meta['status']!='complete':raise RuntimeError('Benchmark is incomplete; final reports require all predictions')
    reports={mode:json.loads((run/mode/'report.json').read_text()) for mode in MODES}
    if not partial:
        expected_ids=None
        for mode,report in reports.items():
            for head in ('depth','point'):
                for protocol in ('median','known_distance'):
                    for views in COUNTS:
                        records=[r for r in report['records'] if r['source']==head and r['protocol']==protocol and r['views']==views]
                        ids={r['object_id'] for r in records}
                        if len(records)!=meta['objects'] or len(ids)!=meta['objects']:
                            raise ValueError(f'Incomplete or duplicate predictions: {mode}/{head}/{protocol}/{views}')
                        if expected_ids is None:expected_ids=ids
                        elif ids!=expected_ids:raise ValueError('Conditions do not contain identical object sets')
    return meta,reports


def analyze(run,partial=False):
    import numpy as np
    meta,reports=load(run,partial)
    groups={};export=[]
    for mode,report in reports.items():
        export.extend([{**r,'input_mode':mode,'absrel_unit':'fraction'} for r in report['records']])
        for head in ('depth','point'):
            for protocol in ('median','known_distance'):
                for views in COUNTS:
                    records=[r for r in report['records'] if r['source']==head and r['protocol']==protocol and r['views']==views]
                    good=[r for r in records if 'error' not in r]
                    key=f'{mode}/{head}/{protocol}/{views}view'
                    values=np.array([r['absrel'] for r in good])
                    g={'input_mode':mode,'head':head,'protocol':protocol,'views':views,'attempted':len(records),'valid':len(good),'invalid':len(records)-len(good),'absrel_unit':'fraction'}
                    if good:
                        for name,value in [('min',values.min()),('q1',np.quantile(values,.25)),('median',np.median(values)),('mean',values.mean()),('q3',np.quantile(values,.75)),('p95',np.quantile(values,.95)),('max',values.max())]:g[name]=float(value)
                        g['min_object_id']=min(good,key=lambda r:r['absrel'])['object_id']
                        g['max_object_id']=max(good,key=lambda r:r['absrel'])['object_id']
                        g['max_pixel_absrel']=max(r.get('max_pixel_absrel',0) for r in good)
                    groups[key]=g
    fields=sorted(set().union(*(r.keys() for r in export)))
    with (run/'per-object-metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(export)
    fields=sorted(set().union(*(g.keys() for g in groups.values())))
    with (run/'summary-statistics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(groups.values())
    paired={}
    for mode,report in reports.items():
        for head in ('depth','point'):
            byview={v:{r['object_id']:r['absrel'] for r in report['records'] if r['source']==head and r['protocol']=='median' and r['views']==v and 'error' not in r} for v in COUNTS}
            for v in (2,3,4):
                common=sorted(set(byview[1])&set(byview[v]))
                paired[f'{mode}/{head}/{v}vs1']={'paired_valid':len(common),'improved':sum(byview[v][k]<byview[1][k] for k in common),
                                                 'mean_change':float(np.mean([byview[v][k]-byview[1][k] for k in common])) if common else None}
    baseline=np.mean([x['constant_median_depth_absrel'] for x in reports['rgb']['reference_baselines']])
    timings={}
    for mode,report in reports.items():
        for v in COUNTS:
            times=[t for t in report['timings'] if t['views']==v]
            if times:timings[f'{mode}/{v}view']={'mean_seconds':float(np.mean([t['seconds'] for t in times])),
                                               'median_seconds':float(np.median([t['seconds'] for t in times])),
                                               'max_observed_driver_GiB':max(t['mps_driver_allocated_bytes_after_prediction'] for t in times)/2**30}
    analysis={'groups':groups,'paired':paired,'constant_depth_absrel':float(baseline),'timings':timings,'partial':partial,
              'boxplot_rule':'Quartiles of raw per-object AbsRel; Tukey whiskers (1.5 IQR); all finite outliers shown. Logarithmic display axis.',
              'metric_unit':'AbsRel fractions in CSV/JSON, percentages in figures/PDF. Min/max describe per-object mean errors; per-pixel extrema retained separately.'}
    (run/'analysis.json').write_text(json.dumps(analysis,indent=2,allow_nan=False))
    return meta,reports,analysis


def figures(run,partial=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    import numpy as np
    from sketch_depth.manifests import load_version
    from sketch_depth.data import preview_sample
    meta,reports,a=analyze(run,partial)
    out=run/('draft-figures' if partial else 'figures');out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for head in ('depth','point'):
        for protocol in ('median','known_distance'):
            fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
            allvalues=[]
            for mode,shift,color in [('rgb',-.18,'#668598'),('sketch',.18,'#26866F')]:
                values=[]
                for v in COUNTS:
                    values.append(np.array([r['absrel']*100 for r in reports[mode]['records'] if r['source']==head and r['protocol']==protocol and r['views']==v and 'error' not in r]))
                if any(len(x)==0 for x in values):raise RuntimeError('Every view count needs observations before plotting')
                allvalues.extend(values)
                positive=[x[x>0] for x in values]
                if any(len(x)!=len(y) for x,y in zip(positive,values)):raise ValueError('Log boxplot needs a documented zero-value treatment')
                ax.boxplot(values,positions=np.array(COUNTS)+shift,widths=.29,patch_artist=True,whis=1.5,showfliers=True,showmeans=True,
                           boxprops={'facecolor':color,'alpha':.55,'edgecolor':color},medianprops={'color':'#172D32','linewidth':1.6},
                           whiskerprops={'color':color},capprops={'color':color},
                           flierprops={'marker':'.','markersize':3,'alpha':.5,'markeredgecolor':color},
                           meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'#172D32','markersize':4})
            ax.set_yscale('log');ax.set_xticks(COUNTS,[str(v) for v in COUNTS])
            ax.set_xlabel('Number of input views (same reference view A scored)')
            ax.set_ylabel('Per-object depth AbsRel (%) - log scale')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
            ax.grid(axis='y',alpha=.18)
            title=('Depth head' if head=='depth' else 'Point head: first-camera Z')+' | '+('median scale alignment' if protocol=='median' else 'known-distance calibration')
            ax.set_title(title,loc='left',fontweight='bold')
            handles=[Patch(facecolor='#668598',alpha=.55,label='RGB'),Patch(facecolor='#26866F',alpha=.55,label='Sketch')]
            if protocol=='median':
                baseline=ax.axhline(a['constant_depth_absrel']*100,color='#A05A34',ls='--',lw=1,label='Oracle constant depth');handles.append(baseline)
            ax.legend(handles=handles,frameon=False,fontsize=9,loc='best')
            count=min(g['attempted'] for g in a['groups'].values())
            fig.text(.5,-.035,f"{'PARTIAL | ' if partial else ''}{count} attempted objects/condition; finite scores plotted. Boxes: Q1-Q3; line: median; diamond: mean.\nWhiskers: 1.5 IQR; dots: outliers. Pretrained VGGT; 518px; float32. No observations hidden by zoom limits.",ha='center',fontsize=8)
            fig.savefig(out/f'boxplot-{head}-{protocol}.png',dpi=200,bbox_inches='tight');plt.close(fig)

    rows,_=load_version(PROJECT/'data/datasets/pilot250-eval-v1')
    rowmap={r['object_id']:r for r in rows}
    worst=[]
    for mode in MODES:
        for views in COUNTS:
            valid=[r for r in reports[mode]['records'] if r['source']=='depth' and r['protocol']=='median' and r['views']==views and 'error' not in r]
            record=max(valid,key=lambda r:r['absrel']);oid=record['object_id']
            sample=preview_sample(PROJECT/'data',rowmap[oid],views=views)
            with np.load(run/mode/'outputs'/f'{oid}_{views}view.npz') as saved:
                pred=saved['predicted_depth']*record['depth_scale'];target=saved['reference_depth'];mask=saved['mask']
            error=np.abs(pred-target)/np.maximum(target,1e-8)*100
            yy,xx=np.where(mask);crop=np.s_[max(0,yy.min()-12):min(518,yy.max()+13),max(0,xx.min()-12):min(518,xx.max()+13)]
            lo,hi=np.percentile(target[mask],[1,99]);error_hi=max(float(np.percentile(error[mask],99)),.01)
            fig=plt.figure(figsize=(7.25,5.1),layout='constrained')
            gs=fig.add_gridspec(3,4,height_ratios=[1,1.35,.06])
            for i in range(views):
                ax=fig.add_subplot(gs[0,i]);image=sample['rgb'][i] if mode=='rgb' else sample['images'][i].numpy().transpose(1,2,0)
                ax.imshow(image);ax.set_title(f"Input {'ABCD'[i]}\nview {sample['view_ids'][i]}",fontsize=8);ax.axis('off')
            if views<4:
                ax=fig.add_subplot(gs[0,views:]);ax.axis('off');ax.text(.05,.55,f"Worst finite object error\n{record['absrel']*100:.2f}% AbsRel\n\nReference A is scored\nfor every view count.",fontsize=10,va='center')
            panels=[('Reference RGB',sample['rgb'][0],None),('Reference depth',target,'depth'),('Aligned prediction',pred,'depth'),('Pixel error (%)',error,'error')]
            depthimage=None;errorimage=None
            for i,(label,image,kind) in enumerate(panels):
                ax=fig.add_subplot(gs[1,i]);ax.set_title(label,fontsize=8.5);ax.axis('off')
                if kind=='depth':
                    depthimage=ax.imshow(np.ma.masked_where(~mask,image)[crop],vmin=lo,vmax=hi,cmap='viridis')
                elif kind=='error':
                    errorimage=ax.imshow(np.ma.masked_where(~mask,image)[crop],vmin=0,vmax=error_hi,cmap='magma')
                else:ax.imshow(image[crop])
            bar=fig.colorbar(errorimage,cax=fig.add_subplot(gs[2,3]),orientation='horizontal');bar.ax.tick_params(labelsize=6.5)
            bar=fig.colorbar(depthimage,cax=fig.add_subplot(gs[2,1:3]),orientation='horizontal')
            bar.ax.tick_params(labelsize=7);bar.set_label('Camera Z (render units)',fontsize=7)
            file=f'worst-{mode}-{views}view.png';fig.savefig(out/file,dpi=220,bbox_inches='tight',pad_inches=.12);plt.close(fig)
            worst.append({**record,'input_mode':mode,'figure':file,'display_error_p99_percent':error_hi,
                          'reference_depth_display_range':[float(lo),float(hi)],'input_view_ids':sample['view_ids']})
    (out/'worst-cases.json').write_text(json.dumps(worst,indent=2))
    print('FIGURES',out,flush=True)


def pdf(run,partial=False):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from PIL import Image as PILImage
    meta,reports=load(run,partial)
    a=json.loads((run/'analysis.json').read_text())
    if a['partial']!=partial:raise ValueError('Analysis/report completeness mismatch')
    asset=run/('draft-figures' if partial else 'figures')
    cases=json.loads((asset/'worst-cases.json').read_text())
    output=PROJECT/('tmp/pdfs/vggt-250-draft.pdf' if partial else 'output/pdf/vggt-250-object-multiview-report.pdf')
    output.parent.mkdir(parents=True,exist_ok=True)
    fonts=PROJECT/'.venv/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf'
    pdfmetrics.registerFont(TTFont('BenchBody',str(fonts/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('BenchBold',str(fonts/'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily('BenchBody',normal='BenchBody',bold='BenchBold',italic='BenchBody',boldItalic='BenchBold')
    teal=colors.HexColor('#236A72');ink=colors.HexColor('#182D32');muted=colors.HexColor('#56656B')
    styles=getSampleStyleSheet()
    for name,size,leading,font,color in [('B',9.3,13,'BenchBody',ink),('T',23,27,'BenchBold',ink),('H',15,20,'BenchBold',teal),('S',10.5,14,'BenchBold',ink),('Small',8,11,'BenchBody',muted),('Cell',8,10.5,'BenchBody',ink),('TH',8,10.5,'BenchBold',colors.white)]:
        styles.add(ParagraphStyle(name='Bench'+name,fontName=font,fontSize=size,leading=leading,textColor=color,spaceAfter=8 if name not in ('Cell','TH') else 0))
    story=[];W=524
    def p(text,style='B'):story.append(Paragraph(text,styles['Bench'+style]))
    def page(title):story.append(PageBreak());p(title,'H')
    def pic(file,width=W):
        with PILImage.open(file) as im:h=width*im.height/im.width
        story.append(Image(str(file),width=width,height=h));story.append(Spacer(1,7))
    def table(headers,rows,widths):
        t=Table([[Paragraph(str(c),styles['BenchTH']) for c in headers]]+[[Paragraph(str(c),styles['BenchCell']) for c in row] for row in rows],colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),teal),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F0F4F3'),colors.white]),('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#CCD8D6'))]))
        story.append(t);story.append(Spacer(1,10))
    def g(mode,head,protocol,views):return a['groups'][f'{mode}/{head}/{protocol}/{views}view']
    def pct(value):return f'{100*value:,.2f}%' if value is not None else 'n/a'
    date=datetime.now(ZoneInfo('America/New_York')).strftime('%d %B %Y')
    completed=len(reports['rgb']['timings'])+len(reports['sketch']['timings'])
    n=meta['objects']
    p('VGGT on RGB and sketches<br/>250-object multi-view pilot','T')
    p(f"{'PARTIAL DRAFT | ' if partial else ''}{date} | PRETRAINED BASELINE | MPS | FLOAT32 | 518px",'Small')
    p(f"<b>{completed:,} saved predictions across eight conditions.</b> RGB and synthetic sketch inputs are compared at one, two, three and four views. Every condition scores the same reference view A; the full run uses {n} distinct objects. No training or fine-tuning was performed.")
    pic(asset/'boxplot-depth-median.png')
    p('How to read the box-and-whisker plots','S')
    p('Each observation is one object\'s mean foreground depth error. Boxes span the first and third quartiles; the horizontal line is the median; diamonds are means. Tukey whiskers reach the outermost observations within 1.5 IQR. Points beyond the whiskers remain visible. The vertical axis is logarithmic; minimum and maximum object errors are tabulated separately.')
    d1=g('sketch','depth','median',1);d4=g('sketch','depth','median',4);r1=g('rgb','depth','median',1);r4=g('rgb','depth','median',4)
    paired=a['paired']['sketch/depth/4vs1']
    p(f"<b>Observed means:</b> RGB {pct(r1.get('mean'))} (one view) to {pct(r4.get('mean'))} (four); sketches {pct(d1.get('mean'))} to {pct(d4.get('mean'))}. Four sketches improve on one for {paired['improved']}/{paired['paired_valid']} objects with valid paired scores. The oracle constant-depth baseline averages {pct(a['constant_depth_absrel'])}.")
    k4=g('sketch','depth','known_distance',4)
    p(f"All primary scores use reference-median scale alignment and the reference foreground mask. They measure relative depth shape under oracle scale correction, not unaided metric reconstruction. Single-distance calibration is much less stable: four-sketch depth error has median {pct(k4.get('median'))} and mean {pct(k4.get('mean'))}. These inputs are generated edge maps, not hand-drawn sketches.",'Small')

    page('01 / Minimum, maximum and distribution statistics')
    p('All error columns are percentages of per-object AbsRel. N is the number of valid object scores. Finite extrema are retained, not trimmed. Invalid predictions, if any, are counted separately and are not silently included as zero errors.','Small')
    for head,label in [('depth','Depth head'),('point','Point head: first-camera Z')]:
        p(label,'S');rows=[]
        for mode in MODES:
            for v in COUNTS:
                s=g(mode,head,'median',v)
                rows.append([f"{'RGB' if mode=='rgb' else 'Sketch'} / {v}",s['valid']]+[f"{100*s[k]:,.2f}" if k in s else 'n/a' for k in ('min','q1','median','mean','q3','max')])
        table(['Input / views','N','Min','Q1','Median','Mean','Q3','Max'],rows,[108,34,63,63,65,64,63,64])
    bad=sum(g(m,h,'median',v)['invalid'] for m in MODES for h in ('depth','point') for v in COUNTS)
    p(f"Invalid primary scores across both heads: {bad}. Each condition has {n} attempted objects in a completed run. CSV AbsRel values are fractions (0.01 = 1%); they include pixel extrema, RMSE and point L2 where valid. The min/max table above concerns object averages, not individual pixels.",'Small')

    page('02 / Point-head distribution and scale calibration')
    pic(asset/'boxplot-point-median.png')
    p('Known-distance calibration: mean AbsRel (%)','S')
    rows=[]
    for mode in MODES:
        for v in COUNTS:
            rows.append([f"{'RGB' if mode=='rgb' else 'Sketch'} / {v}",pct(g(mode,'depth','known_distance',v).get('mean')),pct(g(mode,'point','known_distance',v).get('mean'))])
    table(['Input / views','Depth + predicted intrinsics','Raw point-head Z'],rows,[146,195,183])
    p('This diagnostic supplies one reference 3D distance between two deterministic foreground anchors, applies s = L / predicted distance, and excludes both anchor pixels from scoring. It does not fit rotation or translation. Errors depend on predicted shape, cameras and anchor conditioning; a known distance alone does not establish an accurate reconstruction. Units remain rendering units, not verified meters.','Small')

    page('03 / Protocol, runtime and reproducibility')
    info=reports['rgb']['dataset'];metadata=info['metadata']
    rows_manifest=[]
    with (PROJECT/'data/datasets/pilot250-eval-v1/objects.csv').open() as f:rows_manifest=list(csv.DictReader(f))
    excluded=sum(r['split']=='excluded' for r in rows_manifest)
    p(f"<b>Dataset:</b> {n} G-Objaverse Daily-Used objects passed preparation; {excluded} additional candidates were excluded and retained in the audit. Explicit Poor-quality labels were filtered first. The previous pilot was considered first, followed by a seed-42 shuffled list of canonical IDs; {metadata['previous_pilot_objects_retained']} of the earlier 20 objects are retained. Selection was fixed before model inference and was not based on model errors.")
    p('<b>Views:</b> A = 00000, B = 00003, C = 00001, D = 00002. The nested inputs are A; A+B; A+B+C; A+B+C+D. The model receives images only; reference cameras and depths are used for preparation and evaluation. Geometry checks cover adjacent selected pairs in both directions. Requiring shared visible geometry can bias the retained sample; this pilot is not a representative population estimate.')
    p('<b>Metric:</b> fit s = median(Z_ref) / median(Z_pred) on reference foreground, then compute mean |s Z_pred - Z_ref| / Z_ref per object. Aggregate objects equally. Raw point-head Z receives an independent scale. The sketch recipe composites RGB onto white, resizes and applies blur plus Canny edges; no reference depth or normals enter the sketch input.')
    rows=[]
    for v in COUNTS:
        rgb=a['timings'][f'rgb/{v}view'];sk=a['timings'][f'sketch/{v}view']
        rows.append([v,f"{rgb['mean_seconds']:.2f}",f"{sk['mean_seconds']:.2f}",f"{max(rgb['max_observed_driver_GiB'],sk['max_observed_driver_GiB']):.2f}"])
    table(['Input views','RGB mean (s)','Sketch mean (s)','Observed allocation (GiB)'],rows,[98,118,134,174])
    p('Inference timing includes output transfer to CPU, but excludes loading and saving assets. These are shared-host timings, not a controlled hardware benchmark. Allocation is sampled after prediction and includes allocator caches; it is not peak or training memory. MPS CPU fallback was not enabled by this benchmark.','Small')
    sig=meta['signature']
    p('Limits and evidence','S')
    p('The dataset is labeled test for this evaluation-only pilot. Prior-model exposure through VGGT pretraining is not ruled out. RGB versus sketch changes texture and shading as well as color, so it is not a color-only ablation. These scores assess visible reference depth, not mesh completeness or unseen surfaces. No fine-tuning comparison, uncertainty interval or hand-drawn generalization claim is established. Follow-up work needs a separate final test set and calibration sensitivity checks.')
    p(f"Run: {run.name}<br/>Dataset hash: {sig['dataset_hash']}<br/>VGGT code: {sig['upstream']}<br/>Weights: {sig['weights']['revision']}<br/>Runtime: PyTorch {meta['torch']}, MPS, float32. Saved evidence: per-object-metrics.csv, summary-statistics.csv, analysis.json, per-condition report.json and all prediction NPZ files.",'Small')
    p('<link href="https://github.com/facebookresearch/vggt" color="#236A72">VGGT source</link> | <link href="https://huggingface.co/facebook/VGGT-1B" color="#236A72">Model weights</link> | <link href="https://huggingface.co/datasets/3DAIGC/gobjaverse" color="#236A72">G-Objaverse release</link>','Small')

    for number,head,label in [(4,'depth','depth head'),(5,'point','point-head Z')]:
        page(f'{number:02d} / Known-distance calibration: {label}')
        pic(asset/f'boxplot-{head}-known_distance.png')
        rows=[]
        for mode in MODES:
            for v in COUNTS:
                s=g(mode,head,'known_distance',v)
                cells=[]
                for k in ('min','q1','median','mean','q3','max'):
                    value=s.get(k)
                    cells.append('n/a' if value is None else f'{100*value:,.2f}' if abs(value)<1000 else f'{100*value:.2e}')
                rows.append([f"{'RGB' if mode=='rgb' else 'Sketch'} / {v}",s['valid']]+cells)
        table(['Input / views','N','Min','Q1','Median','Mean','Q3','Max'],rows,[108,34,63,63,65,64,63,64])
        invalid=sum(g(m,head,'known_distance',v)['invalid'] for m in MODES for v in COUNTS)
        p(f'All error columns are percentages. Invalid scores: {invalid}. This protocol uses one reference 3D distance to set scale and excludes the two calibration anchors from evaluation. Camera and shape errors remain; distances are in rendering units. Outliers are retained.','Small')

    for i,case in enumerate(cases,1):
        mode=case['input_mode'];v=case['views'];s=g(mode,'depth','median',v)
        page(f"Worst example / {'RGB' if mode=='rgb' else 'Sketch'} / {v} view{'s' if v>1 else ''}")
        p(f"Object: {case['object_id']}<br/><b>Maximum finite object AbsRel: {pct(case['absrel'])}</b> | Condition minimum: {pct(s.get('min'))} | Valid objects: {s['valid']}",'Small')
        pic(asset/case['figure'])
        p('The top row shows every image supplied to the model. The bottom row compares the scored reference view with the aligned prediction and its pixelwise error map. This object is selected because it has the largest finite mean foreground depth error in this condition, not because it is a typical example.')
        p(f"Reference and prediction share a depth color scale set to the reference 1st-99th percentiles. Pixel-error colors clip at this example's 99th percentile ({case['display_error_p99_percent']:.2f}%). Numerical errors remain unclipped. Background is removed using the reference mask, and lower-row panels use matching foreground crops.",'Small')
        p(f"Predicted-depth alignment scale: {case['depth_scale']:.6g}. Valid scored pixels: {case['pixels']:,}. Maximum individual-pixel relative error: {pct(case.get('max_pixel_absrel'))}. Finite object extrema and outliers remain in the plots and summary statistics.",'Small')

    screenshot=asset/'ui-worst-case.jpg'
    screenshot_info=asset/'ui-worst-case.json'
    if screenshot.exists() and screenshot_info.exists():
        captured=json.loads(screenshot_info.read_text())
        page('Browser view / saved worst-case result')
        p(f"Screenshot of the local experiment viewer: {captured['input_mode']}, {captured['views']} view(s), object {captured['object_id']}. Mean foreground depth AbsRel: {pct(captured['absrel'])} after median scale alignment.")
        with PILImage.open(screenshot) as im:width=min(300,500*im.width/im.height)
        pic(screenshot,width=width)
        p('Captured from the saved evaluation in the browser. The preceding case pages provide the same comparison at full report resolution.','Small')

    def footer(c,doc):
        c.saveState();c.setStrokeColor(colors.HexColor('#CCD8D6'));c.setLineWidth(.4);c.line(44,752,568,752);c.line(44,37,568,37)
        c.setFont('BenchBody',7);c.setFillColor(muted);c.drawString(44,763,'VGGT MULTI-VIEW PILOT / 250 OBJECTS');c.drawRightString(568,763,date)
        c.drawString(44,25,'AI-generated experiment record from saved predictions; no fine-tuning.');c.drawRightString(568,25,str(doc.page));c.restoreState()
    doc=SimpleDocTemplate(str(output),pagesize=(612,792),leftMargin=44,rightMargin=44,topMargin=54,bottomMargin=49,
                          title='VGGT: 250-object RGB and sketch multi-view pilot',author='AI-assisted experiment record')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print('PDF',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['figures','pdf']);parser.add_argument('--run',default='runs/mps-pilot250-v1');parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
    run=Path(args.run).resolve()
    figures(run,args.allow_partial) if args.step=='figures' else pdf(run,args.allow_partial)
