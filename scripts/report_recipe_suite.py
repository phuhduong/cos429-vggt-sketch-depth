"""Compare scheduling and confidence-loss ablations against the completed controls."""
import html
import json
from pathlib import Path
from scripts.report_informative_suite import table, shape_table, paired, stats
from scripts.geometry_suite_arm import write
from sketch_depth.manifests import load_version

ROOT=Path('runs/recipe-suite')
OUT=Path('output/recipe-suite')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ids={r['object_id'] for r in load_version('data/datasets/shape-adaptation-500-v1')[0] if r['split']=='test'}
    paths={'Pretrained Informative':Path('runs/informative-suite/baseline')}
    for mode in ('depth','point'):
        paths[mode+' control']=Path(f'runs/informative-suite/{mode}-lr1e-05')
        for variant in ('schedule','no-confidence','both'):paths[mode+' '+variant]=ROOT/f'{mode}-{variant}'
    sources={};status=[];validation=[];shape=[];differences=[];geometry=[];projection=[];human=[]
    for label,p in paths.items():
        marker=p/'selected-run.json';state='pending';score=None
        if marker.exists():
            run=Path(json.loads(marker.read_text())['run']);state='trained'
            events=[json.loads(l) for l in (run/'metrics.jsonl').read_text().splitlines()]
            scores=[e for e in events if 'selection_score' in e]
            if scores:
                score=scores[-1]['selection_score'];validation.append({'experiment':label,'epoch':scores[-1]['epoch']+1,'validation_score':score,
                    'metric':'depth AbsRel' if label.startswith('depth') else 'point L2 / scene scale'})
        elif any(p.glob('*/progress.json')):
            progress=json.loads(sorted(p.glob('*/progress.json'))[-1].read_text());state=f"{progress['status']}: {progress['step']}/{progress['total_steps']} updates"
        result=p/'results.json'
        if result.exists():
            v=json.loads(result.read_text())
            if v.get('complete'):
                state='synthetic evaluated';sources[label]=v['records'];shape.extend(shape_table(label,v['records'],ids))
                for head in ('depth','point'):
                    for views in (1,2):
                        for protocol in ('median','known_distance'):
                            group=[r for r in v['geometry'] if r['object_id'] in ids and r['source']==head and r['views']==views and r['protocol']==protocol]
                            for metric in ('absrel','rmse_render_units','point_l2_render_units'):
                                geometry.append({'experiment':label,'head':head,'views':views,'protocol':protocol,'metric':metric,
                                    'failures':sum('error' in r for r in group),**stats([r[metric] for r in group if r.get(metric) is not None])})
                for variant in ('native','reference_cameras','point_native'):
                    group=[r for r in v['reprojection'] if r['object_id'] in ids]
                    projection.append({'experiment':label,'variant':variant,'metric':'per-object median pixel error, 518px',
                        'failures':sum('error' in r['metrics'] for r in group),
                        **stats([r['metrics'][variant]['median_pixel_error'] for r in group if 'error' not in r['metrics']])})
        hp=p/'human/results.json'
        if label=='Pretrained Informative':hp=Path('runs/opensketch-baseline-v1/results.json')
        if hp.exists():
            v=json.loads(hp.read_text())
            if v.get('complete'):
                if state=='synthetic evaluated':state='evaluated'
                for key,row in v['groups'].items():human.append({'experiment':label,'group':key,**{k:v for k,v in row.items() if not isinstance(v,(dict,list))}})
        verification=p/'weight-verification.json'
        status.append({'experiment':label,'status':state,'weight_check':json.loads(verification.read_text())['status'] if verification.exists() else 'not yet / pretrained'})
    for mode in ('depth','point'):
        control=mode+' control'
        for variant in ('schedule','no-confidence','both'):
            label=mode+' '+variant
            if label in sources and control in sources:differences.extend(paired(label+' minus '+control,sources[control],sources[label],ids))
    tables={'Run status':status,'Final validation scores':validation,'Matched 210-object shape metrics':shape,
            'Paired differences vs fixed-LR confidence control':differences,'Scale calibration protocols':geometry,
            'Cross-view reprojection':projection,'Human-sketch transfer':human}
    write(OUT/'tables.json',{'tables':tables})
    body='<!doctype html><meta charset="utf-8"><title>VGGT fine-tuning recipe ablations</title><style>body{font:14px system-ui;margin:30px;color:#18202a;background:white}h1{font-size:24px}h2{font-size:18px;margin-top:32px}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#eee}p{max-width:1000px}</style><h1>VGGT fine-tuning recipe ablations</h1>'
    body+='<p>500 identical training objects; 20 validation / 210 evaluation objects. Five epochs, 2,500 updates, independent pretrained initialization, fixed or peak LR 1e-5. Controls reuse the prior Informative Drawings runs. Schedule: 5% linear warmup from 1e-8, then cosine decay to 1e-8. No-confidence: remove only confidence loss; keep regression and spatial losses. Final checkpoints reported for every arm. One seed; exploratory reused evaluation set. Normals are degrees; ordering is a fraction (higher is better); errors lower is better. Reference calibration does not establish metric scale recovery. Human results use sparse fitted landmarks, not dense ground-truth depth.</p>'
    body+=''.join(table(k,v) for k,v in tables.items())
    if any(label.endswith(('schedule','no-confidence','both')) for label in sources):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for head in ('depth','point'):
            for metric in ('normal_mean_deg','ordering_accuracy','absrel'):
                labels=[];values=[]
                for label,records in sources.items():
                    if label!='Pretrained Informative' and not label.startswith(head):continue
                    group=[r[metric] for r in records if r['object_id'] in ids and r['head']==head and r['views']==1 and r.get(metric) is not None]
                    if group:labels.append(label);values.append(group)
                fig,ax=plt.subplots(figsize=(10,5));ax.boxplot(values,labels=labels,whis=1.5,showfliers=True)
                ax.set_title(f'{head} head: 210 matched objects, one view');ax.set_xlabel('Fine-tuning recipe')
                ax.set_ylabel(metric+(' (degrees)' if metric=='normal_mean_deg' else ' (fraction)'));ax.tick_params(axis='x',labelrotation=25)
                fig.tight_layout();name=f'{head}-{metric}.png';fig.savefig(OUT/name,dpi=140);plt.close(fig)
                body+=f'<h2>{head}: {metric}</h2><img style="max-width:100%" src="{name}">'
    import os
    for label,p in paths.items():
        if p.parent!=ROOT:continue
        for image in sorted((p/'overlays').glob('*.png')):
            body+=f'<h2>{html.escape(label)}: worst cross-view projection</h2><img style="max-width:100%" src="{html.escape(os.path.relpath(image,OUT))}">'
    temp=OUT/'results.partial.html';temp.write_text(body);temp.replace(OUT/'results.html')
    print('Updated',OUT/'results.html',flush=True)

if __name__=='__main__':main()
