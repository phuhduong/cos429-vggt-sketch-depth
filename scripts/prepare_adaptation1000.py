"""Expand the existing 20-object training split without changing held-out membership."""
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from sketch_depth.manifests import load_version,save_version
from sketch_depth.source import catalog,fetch_object,prepare_object,RECIPE

ROOT=Path('data')
WORK=ROOT/'adaptation1000-preparation'
DEST=ROOT/'datasets/shape-adaptation-1000-v1'


def write(path,value):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def prepare(row):
    row={**row,'views':'00000;00003;00001;00002','split':'train','notes':''}
    cached=WORK/'objects'/f"{row['object_id']}.json"
    if cached.exists():return json.loads(cached.read_text())
    for attempt in range(3):
        try:
            fetch_object(ROOT,row);index=prepare_object(ROOT,row)
            failed=[k for k,v in index['pair_checks'].items() if not v['passes']]
            if failed:row.update(split='excluded',notes='Reference geometry/overlap QC failed: '+','.join(failed))
            result={'row':row,'pair_checks':index['pair_checks']};break
        except Exception as e:
            if attempt==2:
                row.update(split='excluded',notes=f'Preparation failed: {type(e).__name__}: {str(e)[:300]}')
                result={'row':row,'error':row['notes']}
            else:time.sleep(2*(attempt+1))
    write(cached,result);return result


def main():
    cv2.setNumThreads(1);(WORK/'objects').mkdir(parents=True,exist_ok=True)
    old,info=load_version(ROOT/'datasets/shape-adaptation-pilot-v1')
    if DEST.exists():
        rows,_=load_version(DEST);assert sum(r['split']=='train' for r in rows)==1000
        print('Already frozen',DEST,flush=True);return
    plan=WORK/'plan.json'
    if plan.exists():candidates=json.loads(plan.read_text())['candidates']
    else:
        previous,_=load_version(ROOT/'datasets/pilot250-eval-v1')
        blocked={r['object_id'] for r in old+previous}
        candidates=sorted([r for r in catalog(ROOT) if r['object_id'] not in blocked and 'Poor-quality' not in r['category'].split(';')],key=lambda r:r['object_id'])
        random.Random(20261207).shuffle(candidates)
        write(plan,{'seed':20261207,'target_training_objects':1000,'parent':info['version_hash'],'candidates':candidates})
    rows=[dict(r) for r in old];accepted=sum(r['split']=='train' for r in rows)
    with ThreadPoolExecutor(8) as pool:
        for offset in range(0,len(candidates),8):
            for result in pool.map(prepare,candidates[offset:offset+8]):
                row=result['row']
                if row['split']=='train' and accepted>=1000:
                    row={**row,'split':'excluded','notes':'Prepared reserve beyond first 1000 training objects'}
                elif row['split']=='train':accepted+=1
                rows.append(row)
                write(WORK/'progress.json',{'training_objects':accepted,'target':1000,'new_attempted':len(rows)-len(old),'excluded':sum(r['split']=='excluded' for r in rows),'last_object':row['object_id']})
            print(f'Training objects {accepted}/1000; new attempted {len(rows)-len(old)}',flush=True)
            if accepted>=1000:break
    if accepted!=1000:raise ValueError('Not enough eligible objects')
    for split in ('validation','test'):
        assert {r['object_id'] for r in rows if r['split']==split}=={r['object_id'] for r in old if r['split']==split}
    save_version(DEST.parent,DEST.name,rows,parent=info['version_hash'],seed=20261207,purpose='pilot',metadata={
        'training_objects':1000,'validation_objects':20,'evaluation_objects':210,'nested_previous_training':20,
        'selection':'Previous 20 training objects plus first 980 passing reference-only QC from seed-shuffled Daily-Used catalog; validation/test membership unchanged.',
        'sketch_recipe':RECIPE,'views':[0,3,1,2],'purpose_note':'Exploratory scaling experiment, not a new blind final test. Training count refers to distinct objects, not image views.'})
    print('FROZEN',DEST,flush=True)


if __name__=='__main__':main()
