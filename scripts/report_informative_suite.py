"""Build auditable result tables from completed arms, never invent pending metrics."""
import html
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sketch_depth.manifests import load_version
from scripts.geometry_suite_arm import write

ROOT = Path('runs/informative-suite')
OUTPUT = Path('output/informative-suite')
METRICS = ('absrel','ordering_accuracy','normal_mean_deg','mae_over_visible_diagonal','rmse_over_depth_relief')


def stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a): return {}
    return {'n': len(a), 'min': float(a.min()), 'median': float(np.median(a)),
            'mean': float(a.mean()), 'max': float(a.max())}


def shape_table(label, records, ids):
    groups = defaultdict(list)
    for r in records:
        if r['object_id'] in ids: groups[(r['head'],r['views'])].append(r)
    rows = []
    for (head, views), group in sorted(groups.items()):
        for metric in METRICS:
            values = [r[metric] for r in group if r.get(metric) is not None]
            rows.append({'experiment':label,'head':head,'views':views,'metric':metric,
                         'objects':len(group),'failures':sum('error' in r for r in group),**stats(values)})
    return rows


def paired(label, base, adapted, ids):
    a = {(r['object_id'],r['head'],r['views']):r for r in base if r['object_id'] in ids}
    b = {(r['object_id'],r['head'],r['views']):r for r in adapted if r['object_id'] in ids}
    rows=[]; rng=np.random.default_rng(429)
    for head in ('depth','point'):
        for views in (1,2,3,4):
            for metric in METRICS:
                deltas=[b[k][metric]-a[k][metric] for k in sorted(a.keys() & b.keys())
                        if k[1:]==(head,views) and a[k].get(metric) is not None and b[k].get(metric) is not None]
                if not deltas: continue
                d=np.array(deltas); boot=d[rng.integers(len(d),size=(2000,len(d)))].mean(1)
                rows.append({'comparison':label,'head':head,'views':views,'metric':metric,'paired_objects':len(d),
                             'mean_delta':float(d.mean()),'ci_low':float(np.quantile(boot,.025)),
                             'ci_high':float(np.quantile(boot,.975))})
    return rows


def table(title, rows):
    if not rows: return ''
    keys=list(dict.fromkeys(k for r in rows for k in r))
    def fmt(v):
        if v is None: return '—'
        if isinstance(v,float): return f'{v:.6g}'
        return str(v)
    return '<h2>'+html.escape(title)+'</h2><div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(r.get(k)))+'</td>' for k in keys)+'</tr>' for r in rows)+'</tbody></table></div>'


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    pilot={r['object_id'] for r in load_version('data/datasets/pilot250-eval-v1')[0] if r['split']=='test'}
    test={r['object_id'] for r in load_version('data/datasets/shape-adaptation-500-v1')[0] if r['split']=='test'}
    sources={}; status=[]; validation=[]; repro=[]; geometry=[]; human=[]
    baseline=Path('runs/shape-audit-v1/results.json')
    if baseline.exists():
        raw=json.loads(baseline.read_text())['records']
        sources['RGB pretrained']=[r for r in raw if r['input_mode']=='rgb']
        sources['Canny pretrained']=[r for r in raw if r['input_mode']=='sketch']
    paths={'Informative pretrained':ROOT/'baseline'}
    for mode in ('depth','point'):
        for lr in (1e-5,5e-5,1e-4): paths[f'Informative {mode} {lr:.0e}']=ROOT/f'{mode}-lr{lr:.0e}'
    paths.update({'Canny depth 1e-05':Path('runs/geometry-suite/e05-depth500'),
                  'Canny point 1e-05':Path('runs/geometry-suite/e07-point500')})
    for p in sorted(ROOT.glob('canny-*')):
        if p.is_dir():paths[p.name]=p
    for label,p in paths.items():
        result=p/'results.json'; complete=result.exists() and json.loads(result.read_text()).get('complete',False)
        status.append({'experiment':label,'status':'complete' if complete else 'pending / incomplete','source':str(p)})
        if complete:
            value=json.loads(result.read_text());sources[label]=value['records']
            for head in ('depth','point'):
                for protocol in ('median','known_distance'):
                    for views in sorted({r['views'] for r in value['geometry']}):
                        group=[r for r in value['geometry'] if r['object_id'] in test and r.get('source')==head and r.get('protocol')==protocol and r.get('views')==views]
                        for metric in ('absrel','rmse_render_units','point_l2_render_units'):
                            geometry.append({'experiment':label,'head':head,'protocol':protocol,'views':views,'metric':metric,
                                             'failures':sum('error' in r for r in group),**stats([r[metric] for r in group if r.get(metric) is not None])})
            for variant in ('native','reference_cameras','point_native'):
                group=[r for r in value['reprojection'] if r['object_id'] in test]
                vals=[r['metrics'][variant]['median_pixel_error'] for r in group if 'error' not in r['metrics']]
                repro.append({'experiment':label,'camera_protocol':variant,'metric':'per-object median pixel error at 518px',
                              'objects':len(group),'failures':sum('error' in r['metrics'] for r in group),**stats(vals)})
        selected=p/'selected-run.json'
        if selected.exists():
            run=Path(json.loads(selected.read_text())['run']);meta=json.loads((run/'run.json').read_text())
            events=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
            final=[e for e in events if 'selection_score' in e][-1]
            validation.append({'experiment':label,'mode':meta['config']['mode'],'lr':meta['config']['lr'],
                               'final_epoch_validation_score':final['selection_score'],'updates':final['step'],
                               'score_definition':'depth AbsRel' if meta['config']['mode']=='depth' else 'point L2 / scene scale'})
        hp=p/'human/results.json'
        if hp.exists():
            hv=json.loads(hp.read_text())
            if hv.get('complete'):
                for group,values in hv.get('groups',{}).items():human.append({'experiment':label,'group':group,**{k:v for k,v in values.items() if not isinstance(v,(list,dict))}})
    all250=[]; matched=[]; deltas=[]
    for label,records in sources.items():
        matched.extend(shape_table(label,records,test))
        if label.endswith('pretrained'):all250.extend(shape_table(label,records,pilot))
    if 'Informative pretrained' in sources:
        for baseline in ('RGB pretrained','Canny pretrained'):
            if baseline in sources:deltas.extend(paired('Informative pretrained minus '+baseline,sources[baseline],sources['Informative pretrained'],test))
        for label,records in sources.items():
            if label.startswith('Informative ') and label!='Informative pretrained':
                deltas.extend(paired(label+' minus Informative pretrained',sources['Informative pretrained'],records,test))
    for mode in ('depth','point'):
        a=f'Canny {mode} 1e-05';b=f'Informative {mode} 1e-05'
        if a in sources and b in sources:deltas.extend(paired(b+' minus '+a,sources[a],sources[b],test))
    for mode in ('depth','point'):
        for lr in (5e-5,1e-4):
            a=f'canny-{mode}-lr{lr:.0e}';b=f'Informative {mode} {lr:.0e}'
            if a in sources and b in sources:deltas.extend(paired(b+' minus '+a,sources[a],sources[b],test))
    baseline_human=Path('runs/opensketch-baseline-v1/results.json')
    if baseline_human.exists():
        hv=json.loads(baseline_human.read_text())
        if hv.get('complete'):
            for group,values in hv.get('groups',{}).items():
                human.insert(0,{'experiment':'VGGT pretrained on human sketches','group':group,
                                **{k:v for k,v in values.items() if not isinstance(v,(list,dict))}})
    tables={'Experiment status':status,'Validation learning-rate selection':validation,
            'Pretrained input and view ablation — 250 pilot objects':all250,
            'Matched comparison — 210 evaluation objects':matched,'Paired differences and object-bootstrap 95% intervals':deltas,
            'Geometry by scale calibration protocol':geometry,'Cross-view reprojection — 210 objects':repro,
            'Human sketches — exploratory transfer':human}
    payload={'tables':tables,'selection':json.loads((ROOT/'lr-selection.json').read_text()) if (ROOT/'lr-selection.json').exists() else None}
    write(OUTPUT/'tables.json',payload)
    note='All means weight objects equally. Ordering accuracy is a fraction (higher is better); other listed errors are lower-is-better. Normals are degrees. Scale uses reference information; render units are not verified meters. Paired intervals are exploratory, with one seed and no multiple-testing correction. Learning rates are selected using final-epoch validation only. The reused evaluation set is exploratory. The full 250-object pilot includes 20 training and 20 validation objects; only the matched 210 are used for adapted-model comparisons. Empty metrics are not reported as zero.'
    body='<!doctype html><meta charset="utf-8"><title>Informative Drawings × VGGT results</title><style>body{font:14px system-ui;margin:32px;color:#18202a;background:#fff}h1{font-size:24px}h2{font-size:18px;margin-top:32px}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap}td,th{text-align:left;padding:7px 10px;border-bottom:1px solid #ddd}th{background:#eee}p{max-width:1000px;line-height:1.5}</style><h1>Informative Drawings × VGGT</h1><p>'+html.escape(note)+'</p>'
    body+=''.join(table(title,rows) for title,rows in tables.items())
    if (OUTPUT/'input-qc-ten.png').exists():
        body+='<h2>Input inspection — ten objects</h2><img style="max-width:900px;width:100%" src="input-qc-ten.png">'
    for label,path in paths.items():
        for overlay in sorted((path/'overlays').glob('*.png')):
            import os
            relative=os.path.relpath(overlay,OUTPUT)
            body+=f'<h2>{html.escape(label)} — worst reprojection example</h2><img style="max-width:100%" src="{html.escape(relative)}">'
    plots=[]
    if 'Informative pretrained' in sources:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for head in ('depth','point'):
            for metric in ('absrel','normal_mean_deg','ordering_accuracy'):
                fig,ax=plt.subplots(figsize=(12,5));labels=[];values=[]
                for label,records in sources.items():
                    group=[r[metric] for r in records if r['object_id'] in test and r['head']==head and r['views']==1 and r.get(metric) is not None]
                    if group:labels.append(label);values.append(group)
                ax.boxplot(values,labels=labels,whis=1.5,showfliers=True)
                ax.set_ylabel(metric+(' (degrees)' if metric=='normal_mean_deg' else ' (fraction)'))
                ax.set_xlabel('Input / trained head / learning rate; one-view inference')
                ax.set_title(f'{head} head — matched 210 objects');ax.tick_params(axis='x',labelrotation=65)
                fig.tight_layout();name=f'{head}-{metric}.png';fig.savefig(OUTPUT/name,dpi=140);plt.close(fig);plots.append(name)
    body+=''.join(f'<h2>{html.escape(p)}</h2><img style="max-width:100%" src="{p}">' for p in plots)
    tmp=OUTPUT/'results.partial.html';tmp.write_text(body);tmp.replace(OUTPUT/'results.html')
    print('Updated',OUTPUT/'results.html',flush=True)


if __name__=='__main__':main()
