"""Object-level uncertainty and annotation-coordinate sensitivity; no label fitting."""
import copy
import json
from pathlib import Path
import numpy as np
from sketch_depth.opensketch import score_landmarks


def main():
    root=Path('runs/opensketch-baseline-v1')
    r=json.loads((root/'results.json').read_text())
    if not r['complete']:raise ValueError('Wait for complete baseline')
    proto=json.loads((root/'protocol.json').read_text());rng=np.random.default_rng(42)
    results={}
    for head in ('depth','point'):
        objects=sorted(r['groups'][f'{head}/1view']['object_means'])
        a=np.array([r['groups'][f'{head}/1view']['object_means'][o] for o in objects])
        b=np.array([r['groups'][f'{head}/2view']['object_means'][o] for o in objects])
        ix=rng.integers(len(objects),size=(10000,len(objects)))
        results[head]={'objects':len(objects),'one_view_accuracy':float(a.mean()),'two_view_accuracy':float(b.mean()),
            'one_view_object_bootstrap_95ci':np.quantile(a[ix].mean(1),[.025,.975]).tolist(),
            'two_view_object_bootstrap_95ci':np.quantile(b[ix].mean(1),[.025,.975]).tolist(),
            'two_minus_one':float((b-a).mean()),'paired_object_bootstrap_95ci':np.quantile((b-a)[ix].mean(1),[.025,.975]).tolist()}
    sensitivity={}
    # A one-pixel source annotation shift tests Matlab/zero-based convention sensitivity.
    # Keep all pairs unchanged: never select easier landmarks based on outputs.
    for shift in (-1,0,1):
        grouped={1:{},2:{}}
        for row in proto['samples']:
            p=copy.deepcopy(row['landmarks']);p['xy']=(np.asarray(p['xy'])+shift).tolist()
            for views in (1,2):
                with np.load(root/'outputs'/f"{row['sample_id']}_{views}view.npz") as z:
                    score=score_landmarks(z['depth'],p)['ordering_accuracy']
                grouped[views].setdefault(row['object_id'],[]).append(score)
        sensitivity[str(shift)]={str(v):float(np.mean([np.mean(scores) for scores in groups.values()])) for v,groups in grouped.items()}
    result={'summary':results,'xy_shift_original_pixels':sensitivity,
            'eligible_landmark_pairs':sum(s['landmarks']['eligible_pairs'] for s in proto['samples']),
            'bootstrap_note':'Exploratory nonparametric bootstrap of only 12 object designs; pairs/artists are not independent replicates.',
            'visibility_note':'Annotations do not provide landmark visibility labels. Construction/occluded landmark interpretation remains unresolved; do not equate these scores with dense visible-surface accuracy.'}
    (root/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
