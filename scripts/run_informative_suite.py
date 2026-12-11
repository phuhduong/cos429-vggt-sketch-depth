"""Serial, resumable local MPS queue for the drawing representation / LR ablation."""
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from scripts.geometry_suite_arm import write

OUT = Path('runs/informative-suite')
CONFIGS = Path('configs/informative-suite')
NAMES = [f'{mode}-lr{lr:.0e}' for mode in ('depth','point') for lr in (1e-5,5e-5,1e-4)]


def selection():
    chosen={}
    for mode in ('depth','point'):
        candidates=[]
        for name in NAMES:
            if not name.startswith(mode+'-'):continue
            marker=OUT/name/'selected-run.json'
            if not marker.exists():continue
            run=Path(json.loads(marker.read_text())['run'])
            meta=json.loads((run/'run.json').read_text())
            if meta['status']!='complete':continue
            vals=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
            last=[x for x in vals if 'selection_score' in x][-1]
            candidates.append({'name':name,'lr':meta['config']['lr'],'validation':last['selection_score']})
        if len(candidates)!=3:raise ValueError(f'Cannot select {mode} LR: not all three runs completed')
        chosen[mode]={'selected':min(candidates,key=lambda c:(c['validation'],c['lr'])), 'candidates':candidates}
    value={'rule':'Lowest final-epoch validation score; lower LR breaks exact ties. No test scores used.', 'heads':chosen}
    write(OUT/'lr-selection.json',value);return value


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root);OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan={'baseline_objects':250,'training_objects':500,'validation_objects':20,'test_objects':210,
          'training_views':1,'baseline_views':[1,2,3,4],'adapted_eval_views':[1,2],
          'epochs':5,'updates':2500,'lrs':[1e-5,5e-5,1e-4],'seed':20261207,
          'arms':NAMES,'initialization':'Independent pretrained VGGT for every arm',
          'controls':'Reuse Canny 1e-5; if a higher LR wins validation, train the corresponding Canny head at that LR.',
          'selection':'Final checkpoint; final validation selects LR separately for each head before test evaluation.'}
    if (OUT/'plan.json').exists() and json.loads((OUT/'plan.json').read_text())!=plan:raise ValueError('Suite plan changed')
    write(OUT/'plan.json',plan)
    info={'pid':os.getpid(),'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'stage':'initializing','stages':[],'failures':[]}
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(root/'tmp/matplotlib'),
         'PYTHONWARNINGS':'ignore::FutureWarning'}
    def save():write(OUT/'job.json',info)
    def stage(name,cmd):
        info['stage']=name;save();print('STAGE',name,flush=True);start=time.perf_counter()
        with (OUT/(name+'.log')).open('a') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        info['stages'].append({'name':name,'exit_code':r.returncode,'seconds':time.perf_counter()-start});save()
        if r.returncode:raise RuntimeError(f'{name} failed; see {OUT/name}.log')
    def report():stage('report',[sys.executable,'-m','scripts.report_informative_suite'])
    def train(name,config):
        stage(name+'_train',[sys.executable,'-m','scripts.informative_train','--config',str(config),'--out',str(OUT/name)])
        selected=json.loads((OUT/name/'selected-run.json').read_text())
        stage(name+'_verify',[sys.executable,'-m','scripts.verify_suite_weights','--config',str(config),
                             '--weights',selected['checkpoint'],'--out',str(OUT/name/'weight-verification.json')])
    def evaluate(name,config,human=True):
        stage(name+'_evaluate',[sys.executable,'-m','scripts.informative_arm','--config',str(config),'--out',str(OUT/name)])
        if human:
            hp=OUT/name/'human/results.json'
            if not hp.exists() or not json.loads(hp.read_text()).get('complete'):
                ckpt=json.loads((OUT/name/'selected-run.json').read_text())['checkpoint']
                stage(name+'_human',[sys.executable,'scripts/benchmark_opensketch.py','--weights',ckpt,'--out',str(hp.parent),'--device','mps'])
        report()
    inhibitor=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())]) if sys.platform=='darwin' else None
    try:
        # The preceding queue owns this lock for all its GPU work, including its final evaluations.
        previous=Path('runs/geometry-suite/queue.lock').open('a')
        info['stage']='waiting_for_geometry_suite';save()
        while True:
            try:fcntl.flock(previous,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:time.sleep(20)
        # Keep the lock until this suite is done, preventing a restart of the older queue on MPS.
        stage('generate_drawings',[sys.executable,'-m','scripts.prepare_informative_drawings','--device','mps'])
        stage('dataset_audit',[sys.executable,'-m','scripts.validate_informative_data'])
        stage('baseline_evaluate',[sys.executable,'-m','scripts.informative_arm','--config',str(CONFIGS/'baseline.json'),
                                   '--out',str(OUT/'baseline'),'--weights','pretrained'])
        report()
        for name in NAMES:
            train(name,CONFIGS/(name+'.json'));report()
        selection_result=selection()  # Persist before any adapted model is evaluated on the test set.
        for name in NAMES:evaluate(name,CONFIGS/(name+'.json'))
        for mode,decision in selection_result['heads'].items():
            best=decision['selected']
            if best['lr']==1e-5:continue
            name=f'canny-{mode}-lr{best["lr"]:.0e}'
            cfg=json.loads((CONFIGS/(best['name']+'.json')).read_text())
            cfg.update(dataset='data/datasets/shape-adaptation-500-v1',runs=str(OUT/name),input_mode='canny')
            config=OUT/(name+'.json');write(config,cfg)
            train(name,config);evaluate(name,config)
        info.update(status='complete',stage='complete',finished_at=datetime.now(timezone.utc).isoformat());save();report()
    except BaseException as err:
        info.update(status='failed',error=f'{type(err).__name__}: {err}');save()
        try:report()
        except Exception:pass
        raise
    finally:
        if inhibitor:inhibitor.terminate()


if __name__=='__main__':main()
