import json
from pathlib import Path
import pytest
from scripts.report_informative_suite import paired, shape_table
import scripts.run_informative_suite as queue


def test_report_excludes_training_overlap_and_pairs_by_object():
    base=[{'object_id':o,'head':'depth','views':1,'absrel':v} for o,v in [('train',999.),('test-a',.2),('test-b',.4)]]
    adapted=[{'object_id':o,'head':'depth','views':1,'absrel':v} for o,v in [('test-b',.3),('train',0.),('test-a',.1)]]
    ids={'test-a','test-b'}
    r=paired('adapted minus baseline',base,adapted,ids)
    assert len(r)==1 and r[0]['paired_objects']==2
    assert r[0]['mean_delta']==pytest.approx(-.1)
    table=shape_table('baseline',base,ids)
    metric=next(r for r in table if r['metric']=='absrel')
    assert metric['objects']==2 and metric['mean']==pytest.approx(.3)


def test_lr_selection_uses_final_validation_only(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'OUT',tmp_path)
    for mode in ('depth','point'):
        for lr,score in ((1e-5,.3),(5e-5,.1),(1e-4,.2)):
            arm=tmp_path/f'{mode}-lr{lr:.0e}';run=arm/'train';run.mkdir(parents=True)
            (arm/'selected-run.json').write_text(json.dumps({'run':str(run)}))
            (run/'run.json').write_text(json.dumps({'status':'complete','config':{'mode':mode,'lr':lr}}))
            (run/'metrics.jsonl').write_text(json.dumps({'selection_score':0.001})+'\n'+json.dumps({'selection_score':score}))
            # Deliberately misleading test data must never affect selection.
            (arm/'results.json').write_text(json.dumps({'test_error':0 if lr==1e-4 else 999}))
    value=queue.selection()
    assert all(v['selected']['lr']==5e-5 for v in value['heads'].values())
